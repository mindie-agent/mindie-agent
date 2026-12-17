# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workflow 2: Resumable Ascend stack calibration (`calibrate-stack` S1-S5 + bundle/1).

[Role]
  Orchestrate the crash-resumable 5-stage stack-calibration pipeline over the
  unified Layer-3 ``CampaignKernel``:
    - Stage 1 (``env_abi``): environment, CANN/MSPTI & operator ABI fingerprint
      using shared ``env_fingerprint.static_bucket_key()`` (Seam W10).
    - Stage 2 (``l0_curves``): resumable per-``(op_family, dtype, capture_mode)``
      L0 operator micro-benchmark capture from ``mindie_profiler.bench.profile_plans``
      with per-unit OOM/ABI isolation and thermal clock-band rejection.
    - Stage 3 (``hccl_fabric``): per-``(tier, collective, size_bucket)`` HCCL
      collective fabric calibration and piecewise ``(alpha, beta)`` fitting.
    - Stage 4 (``one_layer_subgraph``, Phase B optional): timing-free 1-layer
      probe summary export (`mindie-sim.one-layer-probe-summary/1`) via lazy ``sim_bridge`` and
      privacy-scrubbed `subgraph/one_layer_alignment.json` capture.
    - Stage 5 (``sim_reconcile``, Phase B pure-CPU `DEV-ZERO-CTX`): baseline
      parity diff via lazy ``sim_bridge.reconcile_sim_calibration_bundle()``,
      measured primitive and fabric overlays, executive
      `diff_report.md` (< 64 KiB), and atomic upgrade to `phase_b_sim_aligned`.
  Publishes a portable, SHA-256-sealed user-space ``mindie-calibration-bundle/1``
  under ``$MINDIE_DATA_HOME/calibrations/<stack_fingerprint>/`` (or ``--out``)
  via atomic ``os.replace()``, and provides ``load_calibration_bundle()`` with
  Phase A/B transparent loading, artifact SHA-256 validation, and fail-closed
  SKU-mismatch enforcement.

[Invariants]
  * Zero top-level imports of ``mindie_profiler``, ``mindie_sim``, ``torch``, or
    ``torch_npu``; ``mindie_sim`` is NEVER imported directly and is called ONLY
    lazily via ``mindie_agent.integrations.sim_adapter`` inside functions (`ISO-03`).
  * Never mutates installed package ``_data/`` or ``mindie_profiler/knowledge/``.
  * ``--dry-run`` performs zero disk writes.
  * Every ``except OSError:`` is preceded by ``except TimeoutError: raise``.
  * Cross-SKU bundle loads fail closed with ``CalibrationSkuMismatchError``
    (exit 2, ``CALIBRATION_SKU_MISMATCH``) unless ``allow_cross_sku_overlay=True``.

[Timeouts & Locks]
  Enforces ``outer_timeout_s >= inner_budget + cleanup_grace_s`` on every work
  unit; delegates SQLite WAL & ``campaign.lock`` locking to ``CampaignKernel``.

[Side-Effect Policy]
  Writes campaign state strictly under ``<state_dir>/<campaign_id>/`` and
  publishes sealed calibration bundles strictly under user-space
  ``$MINDIE_DATA_HOME/calibrations/<stack_fingerprint>/`` or explicit ``out_dir``.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import importlib
import importlib.util
import json
import logging
import math
import os
import re
import shlex
import shutil
import sqlite3
import statistics
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from mindie_agent.contracts.calibration_custody import (
    CALIBRATION_BUNDLE_SCHEMAS,
    CalibrationBundleCustody,
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.contracts.wire import ONE_LAYER_PROBE_SUMMARY_SCHEMA
from mindie_agent.core.io import (
    atomic_write_bytes,
    atomic_write_text,
    safe_read_bounded,
    sha256_file_with_size,
)
from mindie_agent.core.json_stream import iter_records
from mindie_agent.core.locks import FileLock
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import (
    Deadline,
    EffectState,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    PreconditionError,
)
from mindie_agent.core.platform import is_subpath, resolve_data_home
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction
from mindie_agent.core.timestamps import parse_iso_epoch_or_warn
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    CalibrationBundleManifest,
    CalibrationSimAlignment,
    CalibrationSkuMismatchError,
    CampaignError,
    CampaignLockedError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    FailureClass,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel, compute_idempotency_key

__all__ = (
    "CALIBRATION_BUNDLE_SCHEMA",
    "CALIBRATION_MANIFEST_SCHEMA",
    "CALIBRATION_PHASE_A_STAGE_IDS",
    "CALIBRATION_STAGE_IDS",
    "ONE_LAYER_ALIGNMENT_SCHEMA",
    "WORKFLOW_TYPE",
    "CalibrationBundleIntegrityError",
    "CalibrationUsageError",
    "build_calibrate_stack_campaign_spec",
    "discover_calibration_bundle",
    "load_calibration_bundle",
    "read_calibration_manifest",
    "resolve_calibrations_root",
    "resume_calibrate_stack",
    "run_calibrate_stack",
)

WORKFLOW_TYPE: WorkflowType = WorkflowType.CALIBRATE_STACK
CALIBRATION_BUNDLE_SCHEMA: str = "mindie-calibration-bundle/1"
_MAX_BUNDLE_BYTES: int = 50 * 1024 * 1024


def read_calibration_manifest(
    calibration_bundle: Path | str, *, failure: Callable[..., Exception],
) -> tuple[dict[str, Any], Path]:
    """Read and schema-validate a portable calibration bundle manifest with bounded I/O."""
    raw_path = Path(calibration_bundle).expanduser()
    manifest = raw_path
    if raw_path.is_dir():
        latest = raw_path / "calibration_bundle.v2.json"
        manifest = latest if latest.is_file() else raw_path / "calibration_bundle.v1.json"
    try:
        if not manifest.is_file():
            raise failure(
                f"Calibration bundle not found: {manifest}",
                error_code="CALIBRATION_BUNDLE_NOT_FOUND",
                remediation="Pass an existing calibration_bundle.v1.json path or bundle directory.",
            )
        if not manifest.resolve().is_relative_to(manifest.parent.resolve()):
            raise failure(f"Calibration bundle manifest escapes bundle directory: {manifest}")
        result = safe_read_bounded(manifest, root=manifest.parent, max_bytes=_MAX_BUNDLE_BYTES)
    except TimeoutError:
        raise
    except PreconditionError as exc:
        raise failure(str(exc)) from exc
    except OSError as exc:
        raise failure(
            f"Cannot read calibration bundle {manifest}: {exc}",
            error_code="CALIBRATION_BUNDLE_UNREADABLE",
            remediation="Verify file permissions and path for --calibration-bundle.",
        ) from exc
    if result.truncated:
        raise failure(
            f"Calibration bundle exceeds {_MAX_BUNDLE_BYTES} bytes: {manifest} ({result.total_bytes} bytes)",
            error_code="CALIBRATION_BUNDLE_TOO_LARGE",
        )
    try:
        doc = json.loads(result.data.decode("utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise failure(f"Invalid JSON in calibration bundle {manifest}: {exc}") from exc
    if not isinstance(doc, dict):
        raise failure(f"Calibration bundle {manifest} must contain a JSON object.")
    schema = str(doc.get("schema") or doc.get("schema_version") or "").strip()
    if schema not in CALIBRATION_BUNDLE_SCHEMAS:
        raise failure(f"Unsupported calibration bundle schema {schema!r}.")
    try:
        assert_no_blackbox_luts(doc)
    except ValueError as exc:
        raise failure(str(exc), error_code="CALIBRATION_FIREWALL_BLACKBOX_REJECTED") from exc
    return doc, manifest
CALIBRATION_MANIFEST_SCHEMA: str = "mindie-calibration-manifest/1"
ONE_LAYER_ALIGNMENT_SCHEMA: str = "mindie-calibrate-one-layer-alignment/1"
CALIBRATION_PHASE_A_STAGE_IDS: tuple[str, ...] = ("env_abi", "l0_curves", "hccl_fabric")
CALIBRATION_STAGE_IDS: tuple[str, ...] = (
    "env_abi",
    "l0_curves",
    "hccl_fabric",
    "one_layer_subgraph",
    "sim_reconcile",
)

_LOGGER = logging.getLogger(__name__)
_UNIT_CLEANUP_GRACE_S: float = 60.0
_STAGE1_OUTER_TIMEOUT_S: float = 120.0
_STAGE4_OUTER_TIMEOUT_S: float = 360.0
_STAGE5_OUTER_TIMEOUT_S: float = 180.0
_STAGE_ALIASES: dict[str, str] = {
    "1": "env_abi",
    "env": "env_abi",
    "env_abi": "env_abi",
    "2": "l0_curves",
    "l0": "l0_curves",
    "l0_curves": "l0_curves",
    "3": "hccl_fabric",
    "hccl": "hccl_fabric",
    "hccl_fabric": "hccl_fabric",
    "4": "one_layer_subgraph",
    "subgraph": "one_layer_subgraph",
    "1layer": "one_layer_subgraph",
    "one_layer": "one_layer_subgraph",
    "one_layer_subgraph": "one_layer_subgraph",
    "5": "sim_reconcile",
    "reconcile": "sim_reconcile",
    "sim_reconcile": "sim_reconcile",
}
_PHASE_B_STAGE_IDS: frozenset[str] = frozenset({"one_layer_subgraph", "sim_reconcile"})
_DEFAULT_ONE_LAYER_ARCHETYPES: tuple[str, ...] = ("dense_gqa", "mla_moe")
_ONE_LAYER_ARCHETYPE_CONFIGS: Mapping[str, dict[str, Any]] = {
    "dense_gqa": {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 1,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
    },
    "mla_moe": {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 8192,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 1,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 32,
        "num_experts_per_tok": 4,
        "n_shared_experts": 1,
        "first_k_dense_replace": 0,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
    },
}
_FAMILY_RESOURCE_SPEC: Mapping[str, tuple[str, str]] = {
    "matmul": ("cube", "flops"),
    "gmm": ("cube", "flops"),
    "mla": ("cube", "flops"),
    "fia": ("cube", "flops"),
    "moe": ("hbm", "bytes"),
    "norm": ("hbm", "bytes"),
    "quant": ("hbm", "bytes"),
    "recurrent": ("hbm", "bytes"),
    "dma": ("hbm", "bytes"),
    "hccl": ("hccl", "bytes"),
}
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CLUSTER_PROFILE_BY_ARCH: dict[str, str] = {
    "A2": "atlas-800i-a2",
    "A3": "atlas-800i-a3",
    "A5": "atlas-950-superpod-cann9.2",
    "unknown": "ascend-generic",
}
_ARCH_SHORTHANDS: frozenset[str] = frozenset({"A2", "A3", "A5"})


class CalibrationUsageError(CampaignError, ValueError):
    """Raised for invalid calibration command inputs."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            error_code="CALIBRATION_USAGE_ERROR",
            remediation="Pass a qualified primitive capture archive file to --fit-capture.",
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )


class CalibrationBundleIntegrityError(CampaignError, ValueError):
    """Raised when a calibration bundle fails schema, digest, path, or privacy checks."""

    def __init__(self, message: str, *, error_code: str = "CALIBRATION_BUNDLE_INTEGRITY_ERROR") -> None:
        CampaignError.__init__(
            self,
            message,
            error_code=error_code,
            remediation="Re-run `mindie-agent workflow calibrate-stack` to publish a fresh verified bundle.",
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )


def verify_workflow_calibration_bundle(path: Path | str) -> CalibrationBundleCustody:
    try:
        return verify_calibration_bundle(path)
    except TimeoutError:
        raise
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise CalibrationBundleIntegrityError(
            f"Calibration bundle custody failed for {path}: {exc}", error_code="CALIBRATION_BUNDLE_INVALID",
        ) from exc


def _require_acquisition_environment(
    stage1: Mapping[str, Any], receipt: Mapping[str, Any], *, acquisition: Mapping[str, Any] | None = None,
) -> None:
    # The Stage 2 device probe adds runtime/device fields and uses its own bucket ID.
    # Compare the shared driver/CANN identity and bind each row to its acquisition bucket.
    expected_env_id = (acquisition or {}).get("env_fingerprint_id") or stage1.get("env_fingerprint_id")
    identity = ("driver_version", "cann_version", "cann_innerversion", "cann_packages", "stack_fingerprint")
    mismatched = [
        key for key in identity if key in stage1 and any(
            key in evidence and evidence[key] != stage1[key] for evidence in (acquisition or {}, receipt)
        )
    ]
    if expected_env_id and receipt.get("env_fingerprint_id", expected_env_id) != expected_env_id:
        mismatched.append("env_fingerprint_id")
    if mismatched:
        raise CalibrationBundleIntegrityError(
            f"Calibration acquisition differs from the probed environment ({', '.join(mismatched)}). "
            "Run a fresh calibration from env_abi.",
            error_code="CALIBRATION_ENVIRONMENT_CHANGED",
        )


def _validate_l0_capture(
    ctx: UnitContext, manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
) -> None:
    stage1 = _load_stage1_env_from_units(_load_campaign_units_readonly(ctx.campaign_dir, ctx.campaign_id))
    acquisition = manifest.get("version_fingerprint") or manifest.get("env")
    for receipt in (manifest, *rows):
        _require_acquisition_environment(stage1["env"], receipt, acquisition=acquisition)


def _validate_l0_acquisitions(units: Sequence[Mapping[str, Any]], env: Mapping[str, Any]) -> None:
    for unit in units:
        if unit.get("stage_id") != "l0_curves" or unit.get("state") != UnitState.SUCCEEDED.value:
            continue
        artifacts = {art["kind"]: Path(art["path"]) for art in unit.get("artifacts") or ()}
        manifest_path = artifacts.get("l0_campaign_manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path else {}
        acquisition = manifest.get("version_fingerprint")
        _require_acquisition_environment(env, manifest, acquisition=acquisition)
        curve_path = artifacts.get("l0_curve")
        if curve_path:
            for row in _iter_calibration_rows(curve_path):
                _require_acquisition_environment(env, row, acquisition=acquisition)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _import_sim_bridge() -> Any:
    """Lazy import of the sole mindie_sim boundary (ISO-03: never import mindie_sim directly)."""
    return importlib.import_module("mindie_agent.integrations.sim_adapter")


def _import_profiler_bridge() -> Any:
    """Lazy import of profiler_bridge for Stage 4 capture/trace ingestion (ISO-03)."""
    return importlib.import_module("mindie_agent.integrations.profiler_adapter")


def _require_sim_engine() -> Any:
    bridge = _import_sim_bridge()
    available, reason = bridge.sim_engine_available()
    if not available:
        raise MindieCoreError(
            f"Simulation engine unavailable: {reason}",
            error_code="SIM_ENGINE_UNAVAILABLE",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    return bridge


def _safe_slug(raw: str, *, default: str = "default") -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("._-")
    return cleaned[:48] if cleaned else default


def _serialize_model_spec_param(model_spec_or_id: Any) -> Any:
    if model_spec_or_id is None:
        return None
    if isinstance(model_spec_or_id, Path):
        return str(model_spec_or_id)
    if isinstance(model_spec_or_id, Mapping):
        return json.loads(json.dumps(dict(model_spec_or_id), sort_keys=True, allow_nan=False))
    return str(model_spec_or_id)


def resolve_calibrations_root(out_dir: Path | str | None = None) -> Path:
    """Resolve user-space calibrations root without creating directories on disk."""
    if out_dir is not None:
        return Path(out_dir).expanduser()
    return resolve_data_home() / "calibrations"


def _assert_safe_user_bundle_dir(bundle_dir: Path) -> None:
    """Forbid writing calibration bundles into installed package `_data/` or `knowledge/` trees."""
    resolved = bundle_dir.resolve()
    parts_lower = tuple(part.lower() for part in resolved.parts)
    if "_data" in parts_lower and any("mindie" in p for p in parts_lower):
        raise CalibrationBundleIntegrityError(
            f"Refusing to publish calibration bundle inside package _data directory: {resolved}",
            error_code="FORBIDDEN_PACKAGE_DATA_WRITE",
        )
    from mindie_agent.core.cli_kit import InputPayloadError
    from mindie_agent.integrations.context import guard_resource_write

    try:
        guard_resource_write(resolved)
    except InputPayloadError as exc:
        raise CalibrationBundleIntegrityError(
            f"Refusing to publish a calibration bundle inside package data: {resolved}",
            error_code="FORBIDDEN_PACKAGE_DATA_WRITE",
        ) from exc


def _normalize_from_stage(stage: str | None) -> str | None:
    if stage is None:
        return None
    token = str(stage).strip().lower()
    return _STAGE_ALIASES.get(token, str(stage).strip())


def _normalize_str_sequence(raw: Sequence[str] | str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
        return tuple(items) if items else None
    items = [str(part).strip() for part in raw if str(part).strip()]
    return tuple(items) if items else None


def _normalize_int_sequence(raw: Sequence[int] | str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(",") if part.strip()]
        return tuple(int(tok) for tok in tokens) if tokens else None
    return tuple(int(v) for v in raw)


def _normalize_s4_capture_cmd(raw: str | Sequence[str] | None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned if cleaned else None
    tokens = [str(tok) for tok in raw if str(tok).strip()]
    return shlex.join(tokens) if tokens else None


def _normalize_s4_trace_dir(raw: Path | str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return str(Path(text).expanduser())


def _build_phase_b_stages_and_units(
    *,
    start_order_idx: int,
    profile: str,
    sku: str,
    soc_arch: str,
    framework_name: str,
    host: str,
    stage4_enabled: bool,
    archetypes: Sequence[str],
    model_spec_or_id: Any = None,
    batch_size: int = 1,
    input_len: int = 2048,
    output_len: int = 128,
    with_1layer_explicit: bool = False,
    s4_capture_cmd: str | None = None,
    s4_trace_dir: str | None = None,
    require_sim_alignment: bool = False,
) -> tuple[tuple[StageSpec, ...], list[WorkUnitSpec]]:
    """Build canonical Phase B Stage 4 (`one_layer_subgraph`) and Stage 5 (`sim_reconcile`) specs."""
    serialized_model = _serialize_model_spec_param(model_spec_or_id)
    phase_b_stages = (
        StageSpec(
            stage_id="one_layer_subgraph",
            stage_order=3,
            depends_on=("env_abi",),
            description="Stage 4: Optional 1-layer subgraph capture and structural alignment",
        ),
        StageSpec(
            stage_id="sim_reconcile",
            stage_order=4,
            depends_on=("env_abi", "l0_curves", "hccl_fabric", "one_layer_subgraph"),
            description="Stage 5: Pure-CPU simulator baseline parity diff and calibration overlay",
        ),
    )
    units: list[WorkUnitSpec] = []
    order_idx = start_order_idx
    if stage4_enabled:
        selected_archs = tuple(archetypes) if archetypes else (("dense_gqa",) if profile == "quick" else _DEFAULT_ONE_LAYER_ARCHETYPES)
        for arch_name in selected_archs:
            slug = _safe_slug(arch_name, default="archetype")
            s4_params: dict[str, Any] = {
                "enabled": True,
                "archetype": arch_name,
                "model_spec_or_id": serialized_model,
                "profile": profile,
                "sku": sku,
                "soc_arch": soc_arch,
                "framework_name": framework_name,
                "batch_size": int(batch_size),
                "input_len": int(input_len),
                "output_len": int(output_len),
                "with_1layer_explicit": bool(with_1layer_explicit),
            }
            if s4_capture_cmd:
                s4_params["s4_capture_cmd"] = s4_capture_cmd
            if s4_trace_dir:
                s4_params["s4_trace_dir"] = s4_trace_dir
            units.append(
                WorkUnitSpec(
                    unit_id=f"s4_one_layer_{slug}",
                    stage_id="one_layer_subgraph",
                    unit_order=order_idx,
                    params=s4_params,
                    upstream_unit_ids=("s1_env_abi",),
                    max_retries=1,
                    target_host=host,
                    outer_timeout_s=_STAGE4_OUTER_TIMEOUT_S,
                    cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
                )
            )
            order_idx += 1
    else:
        units.append(
            WorkUnitSpec(
                unit_id="s4_one_layer_disabled",
                stage_id="one_layer_subgraph",
                unit_order=order_idx,
                params={
                    "enabled": False,
                    "skip_reason": "disabled_by_profile",
                    "profile": profile,
                    "sku": sku,
                    "soc_arch": soc_arch,
                    "framework_name": framework_name,
                },
                upstream_unit_ids=("s1_env_abi",),
                max_retries=0,
                target_host="local",
                outer_timeout_s=_STAGE1_OUTER_TIMEOUT_S,
                cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
            )
        )
        order_idx += 1

    s5_params: dict[str, Any] = {
        "profile": profile,
        "sku": sku,
        "soc_arch": soc_arch,
        "framework_name": framework_name,
        "model_spec_or_id": serialized_model,
    }
    if require_sim_alignment:
        s5_params["require_sim_alignment"] = True
    units.append(
        WorkUnitSpec(
            unit_id="s5_sim_reconcile",
            stage_id="sim_reconcile",
            unit_order=order_idx,
            params=s5_params,
            upstream_unit_ids=("s1_env_abi",),
            max_retries=1,
            target_host="local",
            outer_timeout_s=_STAGE5_OUTER_TIMEOUT_S,
            cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
        )
    )
    return phase_b_stages, units


_FIT_CAPTURE_SCHEMA = "mindie-sim.primitive-fit-capture/1"
_FIT_BUNDLE_SCHEMA = "mindie-calibration-bundle/2"
_FIT_BUNDLE_NAME = "calibration_bundle.v2.json"


def _read_fit_capture(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    if type(doc) is not dict or doc.get("schema_version") != _FIT_CAPTURE_SCHEMA:
        raise CalibrationBundleIntegrityError(
            f"Expected {_FIT_CAPTURE_SCHEMA} in {path.name}", error_code="PRIMITIVE_FIT_CAPTURE_SCHEMA_INVALID",
        )
    _reject_calibration_predictions(doc)
    return doc, hashlib.sha256(raw).hexdigest()


def _offline_capture_sources(
    paths: Sequence[Path | str],
) -> tuple[list[dict[str, str]], Mapping[str, Any], set[str]]:
    from mindie_agent.integrations.sim_adapter import stage_primitive_fit

    sources: list[dict[str, str]] = []
    documents = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise CalibrationUsageError(f"--fit-capture requires a file: {path}")
        capture, digest = _read_fit_capture(path)
        documents.append({**capture, "archive_sha256": digest})
        sources.append({"path": str(path), "sha256": digest})
    try:
        stage_primitive_fit(documents, None, campaign_id="preflight")
    except (KeyError, TypeError, ValueError) as exc:
        raise _fit_capture_error(exc) from exc
    return sources, documents[0]["environment"], {row["sha256"] for row in sources}.union(
        *(_capture_measurement_hashes({"capture_uri": doc["capture_uri"], "source_sha256": doc.get("source_sha256")})
          for doc in documents)
    )


def _fit_capture_error(exc: Exception) -> CalibrationBundleIntegrityError:
    reason = str(exc)
    code = reason if reason.startswith("CALIBRATION_") and ":" not in reason else "PRIMITIVE_FIT_CAPTURE_INVALID"
    return CalibrationBundleIntegrityError(reason, error_code=code)


def _register_live_fit_capture(ctx: UnitContext, payload: Mapping[str, Any]) -> tuple[ArtifactRecord, ...]:
    capture = payload.get("primitive_fit_capture")
    if capture is None:
        return ()
    _reject_calibration_predictions(capture)
    if capture.get("schema_version") != _FIT_CAPTURE_SCHEMA:
        raise CalibrationBundleIntegrityError(f"Live fit capture must use {_FIT_CAPTURE_SCHEMA}")
    env = _load_stage1_env_from_units(_load_campaign_units_readonly(ctx.campaign_dir, ctx.campaign_id))["env"]
    _require_acquisition_environment(env, capture["environment"])
    path = ctx.work_dir / "primitive_fit_capture.json"
    atomic_write_text(path, json.dumps(capture, sort_keys=True) + "\n", mode=0o600)
    return (ctx.register_artifact(path.name, path, kind="primitive_fit_capture", schema_version=_FIT_CAPTURE_SCHEMA),)


def _run_primitive_fit(ctx: UnitContext, captures: Sequence[Mapping[str, str]]) -> UnitExecutionResult:
    from mindie_agent.integrations.sim_adapter import stage_primitive_fit

    documents = []
    for source in captures:
        capture, digest = _read_fit_capture(Path(source["path"]))
        if digest != source["sha256"]:
            raise CalibrationBundleIntegrityError("Fit capture has changed since campaign creation")
        capture["archive_sha256"] = digest
        documents.append(capture)
    root = ctx.work_dir / "fit"
    try:
        custody = stage_primitive_fit(documents, root, campaign_id=ctx.campaign_id)
    except (KeyError, TypeError, ValueError) as exc:
        raise _fit_capture_error(exc) from exc
    artifacts = []
    for index, capture in enumerate(documents):
        path = ctx.work_dir / f"fit_capture_{index:04d}.json"
        atomic_write_text(path, json.dumps(capture, sort_keys=True) + "\n", mode=0o600)
        artifacts.append(ctx.register_artifact(
            path.name, path, kind="primitive_fit_capture", schema_version=_FIT_CAPTURE_SCHEMA,
        ))
    for member in custody.verified_members:
        artifacts.append(ctx.register_artifact(
            member.relative_path, member.resolved_path, kind=member.role,
        ))
    manifest = root / _FIT_BUNDLE_NAME
    artifacts.append(ctx.register_artifact(
        manifest.name, manifest, kind="primitive_fit_bundle", schema_version=_FIT_BUNDLE_SCHEMA,
    ))
    return UnitExecutionResult(
        state=UnitState.SUCCEEDED, artifacts=tuple(artifacts),
        summary={"fit_capture_hashes": [source["sha256"] for source in captures], "bundle_sha256": custody.bundle_sha256},
    )


def build_calibrate_stack_campaign_spec(
    *,
    framework: str | None = None,
    cann: str = "auto",
    sku: str = "auto",
    host: str = "local",
    profile: str = "quick",
    out_dir: Path | str | None = None,
    allow_cross_sku_overlay: bool = False,
    with_1layer: bool | None = None,
    enable_phase_b: bool | None = None,
    archetypes: Sequence[str] | str | None = None,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    s4_capture_cmd: str | Sequence[str] | None = None,
    s4_trace_dir: Path | str | None = None,
    require_sim_alignment: bool = False,
    **kwargs: Any,
) -> CampaignSpec:
    """[Cohesive-Pipeline] Compile a deterministic ``CampaignSpec`` for ``calibrate-stack`` (Phase A S1-S3 / Phase B S1-S5)."""
    if framework is None:
        from mindie_agent.integrations.sim_adapter import DEFAULT_SERVING_STACK

        framework = DEFAULT_SERVING_STACK
    offline = kwargs.get("offline", False)
    fit_captures = kwargs.get("fit_captures", ())
    if bool(fit_captures) != offline:
        raise CalibrationBundleIntegrityError("--offline requires one or more --fit-capture archives")
    if offline and s4_capture_cmd is not None:
        raise CalibrationBundleIntegrityError("--offline requires archived observations for Stage 4")
    fit_sources: list[dict[str, str]] = []
    fit_environment: Mapping[str, Any] = {}
    fit_measurement_hashes: set[str] = set()
    if offline:
        fit_sources, fit_environment, fit_measurement_hashes = _offline_capture_sources(fit_captures)
        resolved = _calibration_hardware(fit_environment["sku"])
        if resolved.sku != fit_environment["sku"] or (
            sku != "auto" and _resolve_calibration_sku(sku) != resolved.sku
        ):
            raise CalibrationBundleIntegrityError("Offline capture SKU differs from the exact requested SKU")
        if cann != "auto" and cann != fit_environment["cann_version"]:
            raise CalibrationBundleIntegrityError("Offline capture CANN differs from the requested CANN")
        sku, cann, host = resolved.sku, fit_environment["cann_version"], "local"
    env_fp_mod = _import_profiler_bridge().load_env_fingerprint()
    plans_mod = _import_profiler_bridge().load_profile_plans()

    ops = _normalize_str_sequence(kwargs.get("ops"))
    dtypes = _normalize_str_sequence(kwargs.get("dtypes"))
    capture_modes = _normalize_str_sequence(kwargs.get("capture_modes"))
    ranks = _normalize_int_sequence(kwargs.get("ranks"))
    multi_node_hosts = _normalize_str_sequence(kwargs.get("multi_node_hosts")) or ()
    allow_declared_mismatch = bool(kwargs.get("allow_declared_mismatch", False))
    raw_with_1layer = with_1layer if with_1layer is not None else kwargs.get("with_1layer")
    raw_phase_b = enable_phase_b if enable_phase_b is not None else kwargs.get("enable_phase_b")
    raw_archetypes = _normalize_str_sequence(
        archetypes if archetypes is not None else kwargs.get("archetypes")
    )
    eff_model_spec = model_spec_or_id if model_spec_or_id is not None else kwargs.get("model_spec_or_id")
    eff_s4_cmd = _normalize_s4_capture_cmd(
        s4_capture_cmd if s4_capture_cmd is not None else kwargs.get("s4_capture_cmd")
    )
    eff_s4_trace_dir = _normalize_s4_trace_dir(
        s4_trace_dir if s4_trace_dir is not None else kwargs.get("s4_trace_dir")
    )
    eff_require_sim_alignment = bool(
        require_sim_alignment or kwargs.get("require_sim_alignment", False)
    )
    campaign_id = kwargs.get("campaign_id")
    explicit_max_failures = kwargs.get("max_failures")
    out_override = out_dir if out_dir is not None else kwargs.get("out")
    probe_batch_size = int(kwargs.get("one_layer_batch_size", 1))
    probe_input_len = int(kwargs.get("one_layer_input_len", 2048))
    probe_output_len = int(kwargs.get("one_layer_output_len", 128))

    try:
        plan = plans_mod.get_calibration_profile_plan(
            profile,
            sku=sku,
            ops=ops,
            dtypes=dtypes,
            capture_modes=capture_modes,
            ranks=ranks,
            multi_node=bool(multi_node_hosts),
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid calibrate-stack specification: {exc}") from exc

    fw_name, fw_ver = env_fp_mod.parse_framework_spec(framework)
    resolved_sku_label = str(sku or "auto").strip() or "auto"
    resolved_cann_label = str(cann or "auto").strip() or "auto"
    resolved_host = str(host or "local").strip() or "local"

    # Phase B activation: disabled by default on `quick` (preserving Phase A quick-smoke
    # 3-stage contract), enabled automatically on `standard`/`full` or when explicitly
    # requested via `enable_phase_b=True`, `with_1layer=True`, or Stage 4 capture/trace input.
    has_s4_input = bool(eff_s4_cmd) or (eff_s4_trace_dir is not None)
    with_1layer_explicit = raw_with_1layer is True
    if eff_require_sim_alignment and raw_phase_b is False:
        raise CalibrationBundleIntegrityError(
            "Required Sim alignment needs the Phase B reconciliation stage",
            error_code="INVALID_CALIBRATION_ALIGNMENT_REQUEST",
        )
    if raw_phase_b is not None:
        phase_b_enabled = bool(raw_phase_b)
    elif eff_require_sim_alignment or with_1layer_explicit or has_s4_input:
        phase_b_enabled = True
    else:
        phase_b_enabled = plan.profile in {"standard", "full"}

    if offline:
        stage4_enabled = eff_s4_trace_dir is not None
    elif raw_with_1layer is not None:
        stage4_enabled = bool(raw_with_1layer)
    elif has_s4_input:
        stage4_enabled = True
    else:
        stage4_enabled = plan.profile in {"standard", "full"}

    selected_archetypes = (
        raw_archetypes
        if raw_archetypes
        else (("dense_gqa",) if plan.profile == "quick" else _DEFAULT_ONE_LAYER_ARCHETYPES)
    )
    if stage4_enabled and eff_s4_trace_dir:
        archive = Path(eff_s4_trace_dir)
        target_sku = _resolve_calibration_sku(resolved_sku_label) if resolved_sku_label != "auto" else "auto"
        named_archives = tuple(
            arch for arch in selected_archetypes
            if (archive / arch).is_dir() or (archive / _safe_slug(arch, default="arch")).is_dir()
        )
        if named_archives:
            selected_archetypes = named_archives
        elif archive.exists():
            selected_archetypes = selected_archetypes[:1]
            directory = archive if archive.is_dir() else archive.parent
            if archive.is_file() and archive.suffix.casefold() == ".json":
                if structured := _extract_structured_s4_json(archive):
                    _check_stage4_skus(structured, target_sku)
                    rows = structured.get("cases") or structured.get("phases") or ()
                    _require_disjoint_capture_sources(
                        fit_measurement_hashes, (structured, *(row for row in rows if isinstance(row, Mapping))),
                    )
            elif (directory / "capture_meta.json").is_file():
                receipt = json.loads((directory / "capture_meta.json").read_bytes())
                _require_holdout_sku(receipt.get("hardware_sku"), target_sku, archived=True)
                model = json.loads((directory / "config.json").read_bytes())
                if not raw_archetypes:
                    selected_archetypes = ("mla_moe" if model.get("kv_lora_rank") else "dense_gqa",)

    # Seam W10: compute shared env_fingerprint_id via static_bucket_key()
    static_seed: dict[str, Any] = {
        "sku": resolved_sku_label if resolved_sku_label != "auto" else "unknown",
        "soc_arch": plan.soc_arch,
        "cann_version": resolved_cann_label if resolved_cann_label != "auto" else "unknown",
        "framework_name": fw_name,
        "framework_version": fw_ver or "absent",
        "framework_commit": "absent",
        "timing_protocol_id": plan.timing_protocol_id,
    }
    bucket_key = env_fp_mod.static_bucket_key(static_seed)
    shared_env_fp_id = fit_environment["env_fingerprint_id"] if offline else env_fp_mod.compute_env_fingerprint_id(bucket_key)

    stages_list: list[StageSpec] = [
        StageSpec(
            stage_id="env_abi",
            stage_order=0,
            depends_on=(),
            description="Stage 1: Environment, CANN/MSPTI & operator ABI fingerprint",
        ),
        StageSpec(
            stage_id="l0_curves",
            stage_order=1,
            depends_on=("env_abi",),
            description="Stage 2: Resumable per-op-family L0 operator curve capture",
        ),
        StageSpec(
            stage_id="hccl_fabric",
            stage_order=2,
            depends_on=("env_abi",),
            description="Stage 3: Per-(tier, collective, size_bucket) HCCL fabric calibration",
        ),
    ]

    units: list[WorkUnitSpec] = []
    units.append(
        WorkUnitSpec(
            unit_id="s1_env_abi",
            stage_id="env_abi",
            unit_order=0,
            params={
                "framework": framework,
                "framework_name": fw_name,
                "framework_version": fw_ver or "auto",
                "cann": resolved_cann_label,
                "sku": resolved_sku_label,
                "soc_arch": plan.soc_arch,
                "host": resolved_host,
                "profile": plan.profile,
                "allow_declared_mismatch": allow_declared_mismatch,
            },
            upstream_unit_ids=(),
            max_retries=1,
            target_host=resolved_host,
            outer_timeout_s=_STAGE1_OUTER_TIMEOUT_S,
            cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
        )
    )

    order_idx = 1
    unit_outer_timeout = float(plan.unit_timeout_s) + _UNIT_CLEANUP_GRACE_S
    for family in (() if offline else plan.op_families):
        for dtype in plan.dtypes:
            for mode in plan.capture_modes:
                units.append(
                    WorkUnitSpec(
                        unit_id=f"s2_l0_{family}_{dtype}_{mode}",
                        stage_id="l0_curves",
                        unit_order=order_idx,
                        params={
                            "op_family": family,
                            "dtype": dtype,
                            "capture_mode": mode,
                            "profile": plan.profile,
                            "sku": resolved_sku_label,
                            "soc_arch": plan.soc_arch,
                            "warmups": plan.warmups,
                            "trials": plan.trials,
                            "repeats": plan.repeats,
                            "max_cases": plan.max_cases_per_family,
                            "timing_protocol_id": plan.timing_protocol_id,
                        },
                        upstream_unit_ids=("s1_env_abi",),
                        max_retries=2,
                        target_host=resolved_host,
                        outer_timeout_s=unit_outer_timeout,
                        cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
                    )
                )
                order_idx += 1

    for tier in (() if offline else plan.fabric_tiers):
        for collective in plan.fabric_collectives:
            for bucket_name in plans_mod.FABRIC_SIZE_BUCKET_NAMES:
                bucket_sizes = plan.fabric_size_buckets.get(bucket_name, ())
                if not bucket_sizes:
                    continue
                units.append(
                    WorkUnitSpec(
                        unit_id=f"s3_hccl_{tier}_{collective}_{bucket_name}",
                        stage_id="hccl_fabric",
                        unit_order=order_idx,
                        params={
                            "tier": tier,
                            "collective": collective,
                            "size_bucket": bucket_name,
                            "sizes_bytes": list(bucket_sizes),
                            "rank_groups": list(plan.fabric_rank_groups),
                            "regimes": list(plan.fabric_regimes),
                            "profile": plan.profile,
                            "sku": resolved_sku_label,
                            "soc_arch": plan.soc_arch,
                            "multi_node_hosts": list(multi_node_hosts),
                        },
                        upstream_unit_ids=("s1_env_abi",),
                        max_retries=2,
                        target_host=resolved_host,
                        outer_timeout_s=unit_outer_timeout,
                        cleanup_grace_s=_UNIT_CLEANUP_GRACE_S,
                    )
                )
                order_idx += 1

    if offline:
        stages_list = stages_list[:1] + [StageSpec("primitive_fit", 1, depends_on=("env_abi",))]
        units.append(WorkUnitSpec(
            unit_id="primitive_fit", stage_id="primitive_fit", unit_order=order_idx,
            params={"captures": fit_sources}, upstream_unit_ids=("s1_env_abi",), max_retries=0,
        ))
        order_idx += 1
    if phase_b_enabled:
        phase_b_stages, phase_b_units = _build_phase_b_stages_and_units(
            start_order_idx=order_idx,
            profile=plan.profile,
            sku=resolved_sku_label,
            soc_arch=plan.soc_arch,
            framework_name=fw_name,
            host=resolved_host,
            stage4_enabled=stage4_enabled,
            archetypes=selected_archetypes,
            model_spec_or_id=eff_model_spec,
            batch_size=probe_batch_size,
            input_len=probe_input_len,
            output_len=probe_output_len,
            with_1layer_explicit=with_1layer_explicit,
            s4_capture_cmd=eff_s4_cmd,
            s4_trace_dir=eff_s4_trace_dir,
            require_sim_alignment=eff_require_sim_alignment,
        )
        if offline:
            phase_b_stages = tuple(
                replace(stage, depends_on=("primitive_fit", "one_layer_subgraph"))
                if stage.stage_id == "sim_reconcile" else stage for stage in phase_b_stages
            )
            phase_b_units = [
                replace(unit, upstream_unit_ids=("s1_env_abi", "primitive_fit"))
                if unit.stage_id == "sim_reconcile" else unit for unit in phase_b_units
            ]
        stages_list.extend(phase_b_stages)
        units.extend(phase_b_units)

    default_max_failures = max(3, len(units))
    effective_max_failures = (
        int(explicit_max_failures) if explicit_max_failures is not None else default_max_failures
    )

    metadata: dict[str, Any] = {
        "framework": framework,
        "offline": offline,
        "fit_environment": dict(fit_environment),
        "fit_captures": fit_sources,
        "framework_name": fw_name,
        "framework_version": fw_ver,
        "cann": resolved_cann_label,
        "sku": resolved_sku_label,
        "soc_arch": plan.soc_arch,
        "host": resolved_host,
        "profile": plan.profile,
        "out_dir": str(Path(out_override).expanduser()) if out_override is not None else None,
        "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
        "allow_declared_mismatch": allow_declared_mismatch,
        "enable_phase_b": phase_b_enabled,
        "with_1layer": stage4_enabled if phase_b_enabled else False,
        "with_1layer_explicit": with_1layer_explicit,
        "s4_capture_cmd": eff_s4_cmd,
        "s4_trace_dir": eff_s4_trace_dir,
        "require_sim_alignment": eff_require_sim_alignment,
        "archetypes": list(selected_archetypes),
        "model_spec_or_id": _serialize_model_spec_param(eff_model_spec),
        "op_families": list(plan.op_families),
        "dtypes": list(plan.dtypes),
        "capture_modes": list(plan.capture_modes),
        "fabric_tiers": list(plan.fabric_tiers),
        "fabric_collectives": list(plan.fabric_collectives),
        "fabric_rank_groups": list(plan.fabric_rank_groups),
        "multi_node_hosts": list(multi_node_hosts),
        "timing_protocol_id": plan.timing_protocol_id,
    }

    return CampaignSpec(
        workflow_type=WORKFLOW_TYPE,
        units=tuple(units),
        schema_version="mindie-calibrate-stack-spec/1",
        campaign_id=str(campaign_id) if campaign_id is not None else None,
        env_fingerprint_id=shared_env_fp_id,
        stages=tuple(stages_list),
        metadata=metadata,
        max_failures=effective_max_failures,
        concurrency=1,
        oom_prune_enabled=True,
    )


def _matches_cann_selector(version: str, selector: str) -> bool:
    version, selector = version.lower(), selector.lower()
    return version == selector or version.startswith(f"{selector}.")


def _check_declared_stack_alignment(
    env_doc: Mapping[str, Any],
    *,
    declared_sku: str,
    declared_cann: str,
    allow_declared_mismatch: bool,
) -> tuple[str, str] | None:
    """Return ``(error_code, message)`` if probed live stack contradicts declared SKU or CANN."""
    env_fp_mod = _import_profiler_bridge().load_env_fingerprint()
    probed_sku = str(env_doc.get("sku") or "unknown").strip()
    probed_arch = str(env_doc.get("soc_arch") or env_fp_mod.infer_soc_arch(probed_sku)).strip()

    decl_sku = str(declared_sku or "auto").strip()
    if decl_sku and decl_sku.lower() not in {"auto", "unknown"}:
        decl_upper = decl_sku.upper()
        decl_arch = env_fp_mod.infer_soc_arch(decl_sku)
        if decl_upper in _ARCH_SHORTHANDS:
            if probed_arch != "unknown" and probed_arch.upper() != decl_upper:
                return (
                    "SILICON_PROFILE_CONFLICT",
                    f"Declared arch {decl_upper!r} contradicts probed hardware arch {probed_arch!r} (sku={probed_sku!r})",
                )
        else:
            if probed_sku != "unknown" and probed_sku.lower() != decl_sku.lower():
                return (
                    "SILICON_PROFILE_CONFLICT",
                    f"Declared SKU {decl_sku!r} contradicts probed hardware SKU {probed_sku!r}",
                )
            if probed_arch != "unknown" and decl_arch != "unknown" and probed_arch != decl_arch:
                return (
                    "SILICON_PROFILE_CONFLICT",
                    f"Declared SKU {decl_sku!r} ({decl_arch}) contradicts probed arch {probed_arch!r}",
                )

    decl_cann = str(declared_cann or "auto").strip()
    probed_cann = str(env_doc.get("cann_version") or "unknown").strip()
    if (
        not allow_declared_mismatch
        and decl_cann
        and decl_cann.lower() not in {"auto", "unknown"}
        and probed_cann.lower() != "unknown"
        and not _matches_cann_selector(probed_cann, decl_cann)
    ):
        return (
            "CANN_VERSION_MISMATCH",
            f"Declared CANN {decl_cann!r} contradicts probed CANN {probed_cann!r} "
            "(pass allow_declared_mismatch=True to record both explicitly)",
        )
    return None


class CalibrationStageEvidence(TypedDict, total=False):
    env: Mapping[str, Any]
    abi_summary: Mapping[str, Any]
    topology: Mapping[str, Any]
    observations: Sequence[Mapping[str, Any]]
    samples: Sequence[Mapping[str, Any]]
    cases: Sequence[Mapping[str, Any]]
    sim_alignment: Mapping[str, Any]


CalibrationStageHandler = Callable[[UnitContext], CalibrationStageEvidence]
CalibrationStageRunner = CalibrationStageHandler | Mapping[str, CalibrationStageHandler]


def _select_custom_stage_runner(
    stage_runner: CalibrationStageRunner | None, stage_id: str,
) -> CalibrationStageHandler | None:
    if isinstance(stage_runner, Mapping):
        if stage_id not in stage_runner:
            return None
        handler = stage_runner[stage_id]
        if not callable(handler):
            raise CalibrationBundleIntegrityError(
                f"Stage {stage_id!r} handler must be callable",
                error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
            )
        return handler
    if stage_runner is not None and not callable(stage_runner):
        raise CalibrationBundleIntegrityError(
            "Calibration stage runner must be callable or map stage names to handlers",
            error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
        )
    return stage_runner


def _dispatch_custom_stage_runner(handler: CalibrationStageHandler, ctx: UnitContext) -> CalibrationStageEvidence:
    evidence = handler(ctx)
    if not isinstance(evidence, Mapping):
        raise CalibrationBundleIntegrityError(
            f"Stage {ctx.unit_spec.stage_id!r} requires an evidence payload, got {type(evidence).__name__}",
            error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
        )
    return evidence


def _is_remote_host(host: Any) -> bool:
    clean = str(host or "local").strip()
    return bool(clean and clean.lower() != "local")


_LOOPBACK_HOST_TOKENS = frozenset({
    "",
    "localhost",
    "localhost.localdomain",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "<host-address>",
    "unknown",
})
_PORTABLE_HOST_ID_RE = re.compile(r"^host-[0-9a-f]{12}$")


def _normalize_physical_host_token(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text or text.lower() in _LOOPBACK_HOST_TOKENS or text.startswith("127."):
        return None
    return text.lower()


def _portable_host_identity(raw_host: str) -> str:
    norm = raw_host.strip().lower()
    if _PORTABLE_HOST_ID_RE.match(norm):
        return norm
    return f"host-{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:12]}"


def _is_loopback_endpoint(endpoint: str) -> bool:
    raw = str(endpoint or "").strip().lower()
    if not raw:
        return True
    host_part = raw.rsplit(":", 1)[0].strip("[]") if ":" in raw else raw
    return _normalize_physical_host_token(host_part) is None


def _normalize_gang_node_entry(raw_node: Any, *, idx: int, default_rpn: int) -> dict[str, Any]:
    if isinstance(raw_node, Mapping):
        allowed = [int(v) for v in (raw_node.get("allowed_phy_ids") or ())]
        rpn = int(raw_node.get("nproc_per_node") or len(allowed) or default_rpn)
        vis = str(raw_node.get("ascend_rt_visible_devices") or "").strip()
        if not vis and allowed:
            vis = ",".join(str(v) for v in allowed)
        return {
            "host": str(raw_node.get("host") or raw_node.get("host_alias") or "").strip(),
            "host_alias": str(raw_node.get("host_alias") or raw_node.get("host") or "").strip(),
            "canonical_host_id": str(raw_node.get("canonical_host_id") or "").strip(),
            "node_rank": int(raw_node.get("node_rank", idx)),
            "nproc_per_node": max(1, rpn),
            "lease_id": str(raw_node.get("lease_id") or "").strip(),
            "coordination_epoch": str(raw_node.get("coordination_epoch") or "default").strip() or "default",
            "fence_token": raw_node.get("fence_token"),
            "allowed_phy_ids": allowed or list(range(max(1, rpn))),
            "ascend_rt_visible_devices": vis or ",".join(str(i) for i in range(max(1, rpn))),
            "service_ports": [int(p) for p in (raw_node.get("service_ports") or ())],
        }
    allowed = [int(v) for v in (getattr(raw_node, "allowed_phy_ids", ()) or ())]
    rpn = int(getattr(raw_node, "nproc_per_node", 0) or len(allowed) or default_rpn)
    vis = str(getattr(raw_node, "ascend_rt_visible_devices", "") or "").strip()
    if not vis and allowed:
        vis = ",".join(str(v) for v in allowed)
    return {
        "host": str(getattr(raw_node, "host", "") or getattr(raw_node, "host_alias", "") or "").strip(),
        "host_alias": str(getattr(raw_node, "host_alias", "") or getattr(raw_node, "host", "") or "").strip(),
        "canonical_host_id": str(getattr(raw_node, "canonical_host_id", "") or "").strip(),
        "node_rank": int(getattr(raw_node, "node_rank", idx)),
        "nproc_per_node": max(1, rpn),
        "lease_id": str(getattr(raw_node, "lease_id", "") or "").strip(),
        "coordination_epoch": str(getattr(raw_node, "coordination_epoch", "default") or "default").strip(),
        "fence_token": getattr(raw_node, "fence_token", None),
        "allowed_phy_ids": allowed or list(range(max(1, rpn))),
        "ascend_rt_visible_devices": vis or ",".join(str(i) for i in range(max(1, rpn))),
        "service_ports": [int(p) for p in (getattr(raw_node, "service_ports", ()) or ())],
    }


def _normalize_gang_lease_info(raw: Any, *, hosts: Sequence[str], default_rpn: int) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        state = str(raw.get("state") or "active").strip().lower()
        lease_id = str(raw.get("lease_id") or "").strip()
        raw_nodes = raw.get("nodes") or ()
        gang_block = raw.get("gang") if isinstance(raw.get("gang"), Mapping) else {}
        master_addr = str(raw.get("master_addr") or gang_block.get("master_addr") or "").strip()
        raw_port = raw.get("master_port") or gang_block.get("master_port")
        fence_token = raw.get("fence_token")
        coord_epoch = str(raw.get("coordination_epoch") or "default").strip() or "default"
    else:
        state = str(getattr(raw, "state", "active") or "active").strip().lower()
        lease_id = str(getattr(raw, "lease_id", "") or "").strip()
        raw_nodes = getattr(raw, "nodes", ()) or ()
        gang_block = getattr(raw, "gang", None)
        master_addr = str(
            getattr(raw, "master_addr", None)
            or (getattr(gang_block, "master_addr", None) if gang_block is not None else None)
            or ""
        ).strip()
        raw_port = getattr(raw, "master_port", None)
        if raw_port is None and gang_block is not None:
            raw_port = getattr(gang_block, "master_port", None)
        fence_token = getattr(raw, "fence_token", None)
        coord_epoch = str(getattr(raw, "coordination_epoch", "default") or "default").strip()

    if state != "active":
        raise RuntimeError(f"Gang lease {lease_id or '<unknown>'} is not active (state={state!r}).")
    nodes = [
        _normalize_gang_node_entry(node, idx=idx, default_rpn=default_rpn)
        for idx, node in enumerate(raw_nodes)
    ]
    nodes.sort(key=lambda item: int(item["node_rank"]))
    if len(nodes) < 2:
        raise RuntimeError(
            f"Gang lease {lease_id or '<unknown>'} returned {len(nodes)} node(s); >= 2 distinct hosts required."
        )
    if not master_addr:
        master_addr = str(nodes[0].get("host") or nodes[0].get("host_alias") or "").strip()
    if _normalize_physical_host_token(master_addr) is None:
        raise RuntimeError(
            f"Gang lease {lease_id or '<unknown>'} resolved loopback/empty master_addr={master_addr!r}."
        )
    master_port = int(raw_port) if isinstance(raw_port, int) and not isinstance(raw_port, bool) and raw_port > 0 else 0
    if master_port <= 0 and nodes[0]["service_ports"]:
        master_port = int(nodes[0]["service_ports"][0])
    if master_port <= 0:
        master_port = 29500
    return {
        "lease_id": lease_id,
        "state": state,
        "master_addr": master_addr,
        "master_port": master_port,
        "nnodes": len(nodes),
        "fence_token": fence_token if fence_token is not None else nodes[0].get("fence_token"),
        "coordination_epoch": coord_epoch,
        "hosts": tuple(hosts),
        "nodes": nodes,
    }


class _CalibrateLeaseLifecycle:
    """Lazy exclusive single-host & multi-host gang NPU lease holder for remote Stages 2-3."""

    __slots__ = ("_active_info", "_gang_info", "_host", "_lease_manager", "_released")

    def __init__(self, host: str, *, lease_manager: Any | None = None) -> None:
        self._host = str(host or "local").strip() or "local"
        self._lease_manager = lease_manager
        self._active_info: dict[str, Any] | None = None
        self._gang_info: dict[str, Any] | None = None
        self._released = False

    def ensure_acquired(self, *, cards: int = 1) -> dict[str, Any]:
        req_cards = max(1, int(cards))
        if self._active_info is not None and not self._released:
            cur_ids = self._active_info.get("allowed_phy_ids") or ()
            if len(cur_ids) == req_cards:
                return dict(self._active_info)
            # Change the lease to the exact rank count of the next acquisition.
            self._release_single_host()

        # Release any active multi-host gang lease before acquiring a single-host lease.
        self._release_gang()

        if self._lease_manager is not None:
            raw = self._lease_manager.acquire(host=self._host, cards=req_cards)
            info = dict(raw) if isinstance(raw, Mapping) else {
                "lease_id": getattr(raw, "lease_id", None),
                "fence_token": getattr(raw, "fence_token", None),
                "coordination_epoch": getattr(raw, "coordination_epoch", "default"),
                "allowed_phy_ids": list(getattr(raw, "allowed_phy_ids", tuple(range(req_cards)))),
                "ascend_rt_visible_devices": getattr(
                    raw, "ascend_rt_visible_devices", ",".join(str(i) for i in range(req_cards))
                ),
            }
            self._active_info = info
            self._released = False
            return dict(info)

        from mindie_agent.coord.api import LeaseRequest
        from mindie_agent.coord.host_queue_client import HostQueueClient
        from mindie_agent.coord.identity import resolve_owner

        client = HostQueueClient()
        req = LeaseRequest(
            host_alias=self._host,
            owner=resolve_owner(None),
            mode="exclusive",
            requested_count=req_cards,
        )
        receipt = client.submit_acquire(req)
        info = {
            "lease_id": receipt.lease_id,
            "fence_token": receipt.fence_token,
            "coordination_epoch": receipt.coordination_epoch,
            "allowed_phy_ids": list(receipt.allowed_phy_ids),
            "ascend_rt_visible_devices": receipt.ascend_rt_visible_devices,
            "_client": client,
        }
        self._active_info = info
        self._released = False
        return {k: v for k, v in info.items() if k != "_client"}

    def ensure_gang_acquired(
        self,
        hosts: Sequence[str],
        *,
        ranks_per_node: int = 1,
    ) -> dict[str, Any]:
        """Acquire or reuse an atomic multi-host gang lease across declared RoCE hosts."""
        distinct_hosts = tuple(dict.fromkeys(str(h).strip() for h in hosts if str(h).strip()))
        if len(distinct_hosts) < 2:
            raise ValueError("Multi-node gang lease requires >= 2 distinct target hosts.")
        req_rpn = max(1, int(ranks_per_node))
        if self._gang_info is not None:
            same_hosts = tuple(self._gang_info.get("hosts") or ()) == distinct_hosts
            min_rpn = min((int(n.get("nproc_per_node", 0)) for n in self._gang_info.get("nodes") or ()), default=0)
            if same_hosts and min_rpn >= req_rpn:
                return {k: v for k, v in self._gang_info.items() if not k.startswith("_")}
            self._release_gang()

        # Release any single-host lease first so an overlapping host never self-blocks gang admission.
        self._release_single_host()

        if self._lease_manager is not None:
            acquire_gang_fn = getattr(self._lease_manager, "acquire_gang", None)
            if not callable(acquire_gang_fn):
                raise RuntimeError(
                    "Injected lease_manager does not implement acquire_gang() required for multi-node calibration."
                )
            raw = acquire_gang_fn(hosts=distinct_hosts, cards_per_node=req_rpn)
            info = _normalize_gang_lease_info(raw, hosts=distinct_hosts, default_rpn=req_rpn)
            info["_raw"] = raw
            self._gang_info = info
            return {k: v for k, v in info.items() if not k.startswith("_")}

        from mindie_agent.coord.api import GangLeaseSpec
        from mindie_agent.coord.gang_lease import acquire_gang_lease
        from mindie_agent.coord.host_queue_client import HostQueueClient
        from mindie_agent.coord.identity import resolve_owner

        client = HostQueueClient()
        gang_spec = GangLeaseSpec(
            hosts=distinct_hosts,
            total_count=len(distinct_hosts) * req_rpn,
            topology="multi_node_roce",
            service_port_per_node=1,
            owner=resolve_owner(None),
        )
        receipt = acquire_gang_lease(gang_spec, client=client)
        info = _normalize_gang_lease_info(receipt, hosts=distinct_hosts, default_rpn=req_rpn)
        info["_client"] = client
        info["_receipt"] = receipt
        self._gang_info = info
        return {k: v for k, v in info.items() if not k.startswith("_")}

    @staticmethod
    def gang_node_env_overrides(
        node: Mapping[str, Any],
        gang_info: Mapping[str, Any],
    ) -> tuple[tuple[str, str], ...]:
        pairs: list[tuple[str, str]] = []
        vis = str(node.get("ascend_rt_visible_devices") or "").strip()
        if vis:
            pairs.append(("ASCEND_RT_VISIBLE_DEVICES", vis))
        lid = str(node.get("lease_id") or gang_info.get("lease_id") or "").strip()
        if lid:
            pairs.append(("MINDIE_LEASE_ID", lid))
        gang_lid = str(gang_info.get("lease_id") or "").strip()
        if gang_lid:
            pairs.append(("MINDIE_GANG_LEASE_ID", gang_lid))
        ft = node.get("fence_token")
        if isinstance(ft, int) and not isinstance(ft, bool) and ft > 0:
            pairs.append(("MINDIE_FENCE_TOKEN", str(ft)))
        ep = str(node.get("coordination_epoch") or gang_info.get("coordination_epoch") or "").strip()
        if ep:
            pairs.append(("MINDIE_COORDINATION_EPOCH", ep))
        pairs.extend(
            (
                ("NNODES", str(int(gang_info["nnodes"]))),
                ("NODE_RANK", str(int(node["node_rank"]))),
                ("MASTER_ADDR", str(gang_info["master_addr"])),
                ("MASTER_PORT", str(int(gang_info["master_port"]))),
            )
        )
        return tuple(pairs)

    def env_overrides(self) -> tuple[tuple[str, str], ...]:
        if self._active_info is None or self._released:
            return ()
        pairs: list[tuple[str, str]] = []
        vis = str(self._active_info.get("ascend_rt_visible_devices") or "").strip()
        if vis:
            pairs.append(("ASCEND_RT_VISIBLE_DEVICES", vis))
        lid = str(self._active_info.get("lease_id") or "").strip()
        if lid:
            pairs.append(("MINDIE_LEASE_ID", lid))
        ft = self._active_info.get("fence_token")
        if isinstance(ft, int) and not isinstance(ft, bool) and ft > 0:
            pairs.append(("MINDIE_FENCE_TOKEN", str(ft)))
        ep = str(self._active_info.get("coordination_epoch") or "").strip()
        if ep:
            pairs.append(("MINDIE_COORDINATION_EPOCH", ep))
        return tuple(pairs)

    def _release_single_host(self) -> None:
        if self._active_info is None or self._released:
            return
        info = self._active_info
        self._released = True
        self._active_info = None
        try:
            if self._lease_manager is not None and hasattr(self._lease_manager, "release"):
                self._lease_manager.release(info)
                return
            client = info.get("_client")
            lid = info.get("lease_id")
            if client is not None and lid:
                client.release(
                    self._host,
                    lease_id=str(lid),
                    coordination_epoch=str(info.get("coordination_epoch") or "default"),
                    fence_token=info.get("fence_token"),
                    quiet=True,
                )
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Failed releasing calibrate-stack lease on %s: %s", self._host, exc)

    def _release_gang(self) -> None:
        if self._gang_info is None:
            return
        info = self._gang_info
        self._gang_info = None
        try:
            if self._lease_manager is not None:
                rel_gang = getattr(self._lease_manager, "release_gang", None)
                if callable(rel_gang):
                    rel_gang(info.get("_raw", info))
                    return
                if hasattr(self._lease_manager, "release"):
                    self._lease_manager.release(info.get("_raw", info))
                return
            client = info.get("_client")
            receipt = info.get("_receipt")
            if client is not None and receipt is not None:
                from mindie_agent.coord.gang_lease import release_gang_lease

                release_gang_lease(receipt, client=client, quiet=True)
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Failed releasing calibrate-stack gang lease %s: %s", info.get("lease_id"), exc)

    def release(self) -> None:
        self._release_single_host()
        self._release_gang()


def _merge_remote_pythonpath(
    env_pairs: Sequence[tuple[str, str]],
    remote_pythonpath: str | None,
) -> list[tuple[str, str]]:
    merged = list(env_pairs)
    if not remote_pythonpath:
        return merged
    updated: list[tuple[str, str]] = []
    found = False
    for key, val in merged:
        if key == "PYTHONPATH":
            parts = [part for part in val.split(":") if part]
            if remote_pythonpath not in parts:
                parts.insert(0, remote_pythonpath)
            updated.append((key, ":".join(parts)))
            found = True
        else:
            updated.append((key, val))
    if not found:
        updated.append(("PYTHONPATH", remote_pythonpath))
    return updated


def _resolve_remote_profiler_runtime(
    host: str,
    *,
    env_overrides: Sequence[tuple[str, str]] = (),
) -> tuple[str | None, list[tuple[str, str]], str | None, str | None]:
    """Sync `mindie-profiler` and resolve the verified Python >= 3.11 interpreter before dispatch."""
    try:
        from mindie_agent.offload.executor import _sync_remote_package_cached

        synced, _, _ = _sync_remote_package_cached("mindie-profiler", target_host=host)
    except TimeoutError:
        raise
    except MindieCoreError as exc:
        return (
            None,
            [],
            str(exc.error_code or "WHEEL_SYNC_FAILED"),
            f"Remote mindie-profiler sync failed on {host!r} before dispatch: {exc}",
        )
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        return (
            None,
            [],
            "REMOTE_PROFILER_SYNC_FAILED",
            f"Remote mindie-profiler sync failed on {host!r} before dispatch: {type(exc).__name__}: {exc}",
        )

    if getattr(synced, "import_smoke_passed", True) is False:
        return (
            None,
            [],
            "REMOTE_SMOKE_FAILED",
            f"Remote mindie-profiler import smoke did not pass on {host!r}; refusing stage dispatch.",
        )
    resolved_python = str(getattr(synced, "remote_python_bin", "") or "").strip()
    if not resolved_python:
        return (
            None,
            [],
            "REMOTE_PYTHON_NOT_FOUND",
            f"Remote mindie-profiler sync on {host!r} returned no verified Python interpreter; refusing bare python3 fallback.",
        )
    merged_env = _merge_remote_pythonpath(
        env_overrides,
        str(getattr(synced, "remote_pythonpath", "") or "").strip() or None,
    )
    return resolved_python, merged_env, None, None


def _run_remote_calibrate_python(
    host: str,
    script: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float,
    env_overrides: Sequence[tuple[str, str]] = (),
    remote_runner: Any | None = None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Execute a self-contained JSON-returning Python stage snippet on a remote Ascend host."""
    script_b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    payload_b64 = base64.b64encode(
        json.dumps(dict(payload), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).decode("ascii")

    if remote_runner is None:
        resolved_py, merged_env, sync_err_code, sync_err_msg = _resolve_remote_profiler_runtime(
            host,
            env_overrides=env_overrides,
        )
        if resolved_py is None:
            return None, (sync_err_code or "REMOTE_PROFILER_SYNC_FAILED"), sync_err_msg
        remote_python_bin = resolved_py
    else:
        merged_env = list(env_overrides)
        remote_python_bin = "python3"

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in merged_env)
    py_one_liner = (
        f"import base64, os; "
        f"os.environ['MINDIE_CAL_PAYLOAD_B64'] = {payload_b64!r}; "
        f"exec(compile(base64.b64decode({script_b64!r}).decode('utf-8'), '<remote_calibrate>', 'exec'))"
    )
    cmd = f"{shlex.quote(remote_python_bin)} -c {shlex.quote(py_one_liner)}"
    if env_prefix:
        cmd = f"env {env_prefix} {cmd}"

    if remote_runner is not None:
        raw_res = remote_runner(host, cmd, None, float(timeout_s))
        if isinstance(raw_res, Mapping):
            ok = bool(raw_res.get("ok", raw_res.get("exit_code", 1) == 0))
            stdout_str = str(raw_res.get("stdout") or "")
            stderr_str = str(raw_res.get("stderr") or "")
            err_code = str(raw_res.get("error_code") or "") or None
            err_msg = str(raw_res.get("error_message") or "") or None
        else:
            ok = bool(getattr(raw_res, "ok", False))
            stdout_str = str(getattr(raw_res, "stdout", "") or "")
            stderr_str = str(getattr(raw_res, "stderr", "") or "")
            err_code = getattr(raw_res, "error_code", None)
            err_msg = getattr(raw_res, "error_message", None)
    else:
        from mindie_agent.core.outcome import OutcomeState
        from mindie_agent.remote.api import RemoteBashRequest
        from mindie_agent.remote.ops_exec import remote_bash

        eff_s = max(15.0, float(timeout_s))
        res = remote_bash(
            RemoteBashRequest(
                command=cmd,
                target=host,
                yield_ms=int(eff_s * 1000),
                timeout_ms=int(eff_s * 1000),
                description=f"calibrate-stack remote stage on {host}",
            ),
            deadline=Deadline.from_timeout(eff_s + 20.0),
        )
        res_payload = res.payload if isinstance(res.payload, Mapping) else {}
        ok = (not res.is_error) and res.outcome is OutcomeState.SUCCEEDED and int(res_payload.get("exit_code", 1)) == 0
        stdout_str = str(res_payload.get("stdout") or "")
        stderr_str = str(res_payload.get("stderr") or "")
        err_code = res.error_code
        err_msg = res.message

    if not ok:
        detail = (err_msg or stderr_str.strip() or stdout_str.strip() or f"remote stage failed on {host!r}")[:1024]
        return None, (err_code or "REMOTE_CALIBRATE_STAGE_FAILED"), detail

    # Parse last non-empty JSON object line from stdout (tolerating harmless banners).
    parsed: dict[str, Any] | None = None
    for line in reversed([ln.strip() for ln in stdout_str.splitlines() if ln.strip()]):
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except json.JSONDecodeError as exc:
                _LOGGER.debug("Skipping non-JSON remote stdout line on %s: %s", host, exc)
                continue
    if parsed is None:
        return (
            None,
            "REMOTE_STAGE_BAD_JSON",
            f"Remote calibration stage on {host!r} emitted non-JSON stdout: {stdout_str[:256]!r}",
        )
    return parsed, None, None


def _remote_stage_script(stage: int) -> str:
    from mindie_agent.integrations.calibration_worker import stage_script

    return stage_script(stage)


def _collect_stage1_env_abi_record(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical Stage-1 env/ABI collector shared by local and remote execution."""
    return _import_profiler_bridge().collect_stack_fingerprint_and_abi(payload)


def _default_stage1_env_abi(
    ctx: UnitContext,
    *,
    remote_runner: Any | None = None,
) -> dict[str, Any] | UnitExecutionResult:
    from mindie_agent.integrations.sim_adapter import DEFAULT_SERVING_STACK

    params = ctx.unit_spec.params
    declared_sku = str(params.get("sku") or "auto")
    declared_cann = str(params.get("cann") or "auto")
    framework = str(params.get("framework") or DEFAULT_SERVING_STACK)
    host = str(ctx.unit_spec.target_host or params.get("host") or "local").strip() or "local"
    resolved_sku: str | None = None if declared_sku.lower() == "auto" else declared_sku
    resolved_cann: str | None = None if declared_cann.lower() == "auto" else declared_cann
    stage1_payload = {
        "framework": framework,
        "cann": resolved_cann,
        "sku": resolved_sku,
        "allow_npu_smi": True,
    }

    if _is_remote_host(host):
        data, err_code, err_msg = _run_remote_calibrate_python(
            host,
            _remote_stage_script(1),
            stage1_payload,
            timeout_s=max(20.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S),
            remote_runner=remote_runner,
        )
        if data is None:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=err_code or "REMOTE_ENV_PROBE_FAILED",
                message=(
                    f"Remote Stage 1 (env_abi) failed on host {host!r} "
                    f"(will never silently measure local machine): {err_msg}"
                ),
            )
        return data

    return _collect_stage1_env_abi_record(stage1_payload)


def _extract_campaign_observation_rows(
    manifest: Mapping[str, Any],
    store_dir: Path,
) -> list[dict[str, Any]]:
    """Collect actual JSONL observation rows produced by campaign_runner shards (never pretty manifest)."""
    rows: list[dict[str, Any]] = []
    env_id = str(manifest.get("env_fingerprint_id") or "").strip()
    bucket_dir = store_dir / "buckets" / env_id if env_id else None
    seen_paths: set[Path] = set()

    if bucket_dir is not None and bucket_dir.is_dir():
        for shard in manifest.get("run_shards") or ():
            if not isinstance(shard, Mapping):
                continue
            rel = str(shard.get("path") or "").strip()
            if not rel:
                continue
            cand = bucket_dir / rel
            if cand.is_file() and cand not in seen_paths:
                seen_paths.add(cand)
                rows.extend(_iter_calibration_rows(cand))
        obs_rel = str(manifest.get("observations_jsonl") or "").strip()
        if not rows and obs_rel:
            cand = bucket_dir / obs_rel
            if cand.is_file() and cand not in seen_paths:
                seen_paths.add(cand)
                rows.extend(_iter_calibration_rows(cand))

    if not rows:
        for item in manifest.get("cases") or ():
            if isinstance(item, Mapping):
                rows.append(dict(item))
    return rows


def _is_l0_row_qualified(row: Mapping[str, Any]) -> bool:
    return row.get("qualified") is True and row.get("status") == "ok"


def _default_stage2_l0_unit(
    ctx: UnitContext,
    *,
    remote_runner: Any | None = None,
    lease_lifecycle: _CalibrateLeaseLifecycle | None = None,
) -> UnitExecutionResult:
    plans_mod = _import_profiler_bridge().load_profile_plans()
    abi_portable = _import_profiler_bridge().load_abi_portable()
    params = ctx.unit_spec.params
    family = str(params["op_family"])
    dtype = str(params["dtype"])
    mode = str(params["capture_mode"])
    profile = str(params.get("profile") or "quick")
    sku = str(params.get("sku") or "DAV_2201")
    host = str(ctx.unit_spec.target_host or params.get("host") or "local").strip() or "local"

    plan = plans_mod.build_calibration_plan(
        profile,
        family,
        sku=sku,
        dtypes=(dtype,),
        capture_modes=(mode,),
    )
    plan_path = ctx.work_dir / f"plan_{family}_{dtype}_{mode}.json"
    atomic_write_text(plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n", mode=0o600)

    out_json = ctx.work_dir / f"campaign_{family}_{dtype}_{mode}.json"
    store_dir = ctx.campaign_dir / "profiler_bench_store"

    if _is_remote_host(host):
        lease_env: tuple[tuple[str, str], ...] = ()
        if lease_lifecycle is not None:
            try:
                lease_info = lease_lifecycle.ensure_acquired(cards=1)
                lease_env = lease_lifecycle.env_overrides()
                ctx.register_pre_dispatch(
                    remote_host=host,
                    lease_id=str(lease_info["lease_id"]) if lease_info.get("lease_id") else None,
                    fence_token=(
                        int(lease_info["fence_token"])
                        if isinstance(lease_info.get("fence_token"), int)
                        and not isinstance(lease_info.get("fence_token"), bool)
                        else None
                    ),
                    metadata={"stage": "l0_curves", "host": host, "op_family": family},
                )
            except TimeoutError:
                raise
            except Exception as exc:
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="HOST_LEASE_ACQUIRE_FAILED",
                    message=(
                        f"Cannot acquire NPU lease on remote host {host!r} for Stage 2 "
                        f"({family}/{dtype}/{mode}): {type(exc).__name__}: {exc}"
                    ),
                )
        remote_data, err_code, err_msg = _run_remote_calibrate_python(
            host,
            _remote_stage_script(2),
            {"plan": plan},
            timeout_s=max(30.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S),
            env_overrides=lease_env,
            remote_runner=remote_runner,
        )
        if remote_data is None:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=err_code or "REMOTE_L0_CALIBRATE_FAILED",
                message=(
                    f"Remote Stage 2 (l0_curves) failed on host {host!r} for {family}/{dtype}/{mode}: {err_msg}"
                ),
            )
        if str(remote_data.get("status") or "").strip().lower() == "torch_npu_unavailable":
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_ABI,
                error_code="TORCH_NPU_UNAVAILABLE",
                message=(
                    f"Cannot execute live L0 calibration on remote host {host!r} for {family}/{dtype}/{mode}: "
                    f"{remote_data.get('reason') or 'torch_npu is not installed on remote host.'}"
                ),
                summary={"op_family": family, "dtype": dtype, "capture_mode": mode, "quarantined": True},
            )
        rc = int(remote_data.get("rc", 0))
        manifest = remote_data.get("manifest") if isinstance(remote_data.get("manifest"), Mapping) else {}
        remote_obs = [
            dict(r) for r in (remote_data.get("observations") or ()) if isinstance(r, Mapping)
        ]
        atomic_write_text(out_json, json.dumps(manifest, indent=2, sort_keys=True) + "\n", mode=0o600)
        obs_rows = remote_obs or [
            dict(c) for c in (manifest.get("cases") or ()) if isinstance(c, Mapping)
        ]
    else:
        # Local execution: fail honestly with TORCH_NPU_UNAVAILABLE instead of fabricating numbers
        if not _import_profiler_bridge().local_npu_runtime_available():
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_ABI,
                error_code="TORCH_NPU_UNAVAILABLE",
                message=(
                    f"Cannot execute live L0 calibration for {family}/{dtype}/{mode}: "
                    "torch_npu is not installed in this environment."
                ),
                summary={"op_family": family, "dtype": dtype, "capture_mode": mode, "quarantined": True},
            )

        rc = _import_profiler_bridge().run_calibration_bench(
            [
                "--plan",
                str(plan_path),
                "--campaign-dir",
                str(store_dir),
                "--out",
                str(out_json),
            ]
        )
        if rc != 0 or not out_json.is_file():
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="BENCH_RUNNER_FAILED",
                message=f"Profiler bench runner exited with code {rc}",
                exit_code=int(rc),
            )

        try:
            manifest = json.loads(out_json.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="BENCH_MANIFEST_UNREADABLE",
                message=f"Cannot parse campaign_runner output {out_json}: {exc}",
                exit_code=int(rc),
            )
        obs_rows = _extract_campaign_observation_rows(manifest, store_dir) if isinstance(manifest, Mapping) else []

    if not isinstance(manifest, Mapping):
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="BENCH_MANIFEST_INVALID",
            message=f"Expected JSON object in campaign_runner output {out_json}",
            exit_code=int(rc),
        )
    if str(manifest.get("status") or "").strip().lower() in {"torch_npu_unavailable", "failed", "error"}:
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_ABI,
            error_code=str(manifest.get("status") or "BENCH_RUNNER_UNAVAILABLE").upper(),
            message=str(manifest.get("reason") or f"campaign_runner reported status={manifest.get('status')!r}"),
            summary={"op_family": family, "dtype": dtype, "capture_mode": mode, "quarantined": True},
        )

    _validate_l0_capture(ctx, manifest, obs_rows)

    cases = [c for c in (manifest.get("cases") or ()) if isinstance(c, Mapping)]
    blocked = [c for c in (manifest.get("blocked_cases") or ()) if isinstance(c, Mapping)]
    scrubbed_rows = [abi_portable.portable_receipt(dict(row)) for row in obs_rows]

    qualified_cnt = sum(1 for row in scrubbed_rows if _is_l0_row_qualified(row))
    all_items = (*cases, *blocked)
    abi_unsup_cnt = sum(
        1
        for item in all_items
        if str(item.get("status") or "").lower() in {"abi_unsupported", "abi_rejected"}
        or "abi" in str(item.get("reason") or "").lower()
    )
    over_budget_cnt = sum(
        1
        for item in all_items
        if str(item.get("status") or "").lower() in {"over_budget", "oom"}
        or "oom" in str(item.get("reason") or "").lower()
        or "over_budget" in str(item.get("reason") or "").lower()
    )
    blocked_cnt = len(blocked)

    manifest_art = ctx.register_artifact(
        name=f"l0_{family}_{dtype}_{mode}_manifest",
        path=out_json,
        kind="l0_campaign_manifest",
        schema_version="mindie-bench-campaign/1",
        qualified=qualified_cnt > 0,
    )

    if qualified_cnt <= 0:
        is_oom = over_budget_cnt > 0 and abi_unsup_cnt == 0
        is_abi_or_blocked = abi_unsup_cnt > 0 or blocked_cnt > 0
        fail_state = UnitState.FAILED_TERMINAL if (is_oom or is_abi_or_blocked) else UnitState.FAILED_RETRYABLE
        fail_cls = (
            FailureClass.TERMINAL_OOM
            if is_oom
            else (FailureClass.TERMINAL_ABI if is_abi_or_blocked else FailureClass.RETRYABLE_TRANSIENT)
        )
        err_code = (
            "CASE_OOM_QUARANTINED"
            if is_oom
            else ("L0_ALL_CASES_BLOCKED_OR_UNQUALIFIED" if is_abi_or_blocked else "L0_ZERO_QUALIFIED_CASES")
        )
        return UnitExecutionResult(
            state=fail_state,
            failure_class=fail_cls,
            error_code=err_code,
            message=(
                f"L0 calibration for {family}/{dtype}/{mode} produced 0 qualified cases "
                f"(planned={len(plan['cases'])}, cases={len(cases)}, blocked={blocked_cnt}, "
                f"abi_unsupported={abi_unsup_cnt}, over_budget={over_budget_cnt})."
            ),
            artifacts=(manifest_art,),
            exit_code=int(rc),
            summary={
                "op_family": family,
                "dtype": dtype,
                "capture_mode": mode,
                "qualified_cases": 0,
                "blocked_cases": blocked_cnt,
                "abi_unsupported_cases": abi_unsup_cnt,
                "over_budget_cases": over_budget_cnt,
                "quarantined": True,
            },
        )

    # Write real JSONL curve data (one compact JSON line per observation) for bundle aggregation!
    jsonl_path = ctx.work_dir / f"l0_{family}_{dtype}_{mode}.jsonl"
    jsonl_text = "".join(canonical_bytes(row).decode("ascii") + "\n" for row in scrubbed_rows)
    atomic_write_text(jsonl_path, jsonl_text, mode=0o600)
    curve_art = ctx.register_artifact(
        name=f"l0_{family}_{dtype}_{mode}",
        path=jsonl_path,
        kind="l0_curve",
        schema_version="mindie-bench-observation/2",
    )
    cvs = [
        float(r["cv_pct"])
        for r in scrubbed_rows
        if _is_l0_row_qualified(r)
        and isinstance(r.get("cv_pct"), (int, float))
        and not isinstance(r.get("cv_pct"), bool)
    ]
    med_cv = round(statistics.median(cvs), 4) if cvs else None
    return UnitExecutionResult(
        state=UnitState.SUCCEEDED,
        artifacts=(curve_art, manifest_art),
        summary={
            "op_family": family,
            "dtype": dtype,
            "capture_mode": mode,
            "qualified_cases": qualified_cnt,
            "blocked_cases": blocked_cnt,
            "abi_unsupported_cases": abi_unsup_cnt,
            "over_budget_cases": over_budget_cnt,
            "median_cv_pct": med_cv,
        },
    )


def _detect_visible_npu_count() -> int:
    return _import_profiler_bridge().detect_visible_npu_count()


def _launch_single_host_hccl_probe(**options: Any) -> tuple[int, str]:
    return _import_profiler_bridge().launch_single_host_hccl_probe(**options)


def _extract_observed_rank_hosts(
    samples: Sequence[Mapping[str, Any]],
    *,
    extra_rank_hosts: Mapping[Any, Any] | None = None,
) -> tuple[dict[int, str], bool]:
    """Collect observed rank -> normalized physical host token; flag conflicting host claims."""
    rank_hosts: dict[int, str] = {}
    conflict = False

    def _record(rank_val: Any, host_val: Any) -> None:
        nonlocal conflict
        if isinstance(rank_val, bool):
            return
        try:
            rk = int(rank_val)
        except (TypeError, ValueError) as exc:
            record_degraded("rank_mapping_invalid", type(exc).__name__)
            return
        tok = _normalize_physical_host_token(host_val)
        if tok is None:
            return
        prev = rank_hosts.get(rk)
        if prev is not None and prev != tok:
            conflict = True
            return
        rank_hosts[rk] = tok

    if isinstance(extra_rank_hosts, Mapping):
        for rk, host_val in extra_rank_hosts.items():
            _record(rk, host_val)

    for row in samples:
        if not isinstance(row, Mapping):
            continue
        row_rank_hosts = row.get("rank_hosts")
        if isinstance(row_rank_hosts, Mapping):
            for rk, host_val in row_rank_hosts.items():
                _record(rk, host_val)
        rk = row.get("rank")
        if rk is not None:
            for key in ("node_id", "hostname", "node_hostname", "host_id", "host"):
                if key in row and row.get(key) is not None:
                    _record(rk, row.get(key))
                    break
    return rank_hosts, conflict


def _verify_inter_node_rank_hosts(
    samples: Sequence[Mapping[str, Any]],
    *,
    expected_ranks: Sequence[int] | None = None,
    extra_rank_hosts: Mapping[Any, Any] | None = None,
    nnodes: int | None = None,
    rdzv_endpoint: str | None = None,
) -> tuple[bool, str | None, dict[int, str], list[str]]:
    """Verify inter-node probe evidence spans >= 2 distinct non-loopback physical hosts."""
    if nnodes is not None and int(nnodes) < 2:
        return False, "inter_node_unverified", {}, []
    if rdzv_endpoint is not None and _is_loopback_endpoint(rdzv_endpoint):
        return False, "inter_node_unverified", {}, []
    if any(isinstance(row, Mapping) and row.get("physical_verification") is False for row in samples):
        return False, "inter_node_unverified", {}, []

    rank_hosts, conflict = _extract_observed_rank_hosts(samples, extra_rank_hosts=extra_rank_hosts)
    if conflict:
        return False, "inter_node_unverified", rank_hosts, sorted(set(rank_hosts.values()))

    if expected_ranks:
        target_ranks = [int(r) for r in expected_ranks]
        if any(r not in rank_hosts for r in target_ranks):
            return False, "inter_node_unverified", rank_hosts, sorted(set(rank_hosts.values()))
        active_hosts = sorted({rank_hosts[r] for r in target_ranks})
    else:
        active_hosts = sorted(set(rank_hosts.values()))

    if len(active_hosts) < 2:
        return False, "inter_node_unverified", rank_hosts, active_hosts
    return True, None, rank_hosts, active_hosts


def _execute_remote_multinode_hccl_unit(
    ctx: UnitContext,
    *,
    tier: str,
    collective: str,
    size_bucket: str,
    sizes_bytes: list[int],
    rank_groups: list[int],
    sku: str,
    distinct_hosts: tuple[str, ...],
    remote_runner: Any | None,
    lease_lifecycle: _CalibrateLeaseLifecycle | None,
    abi_portable: Any,
) -> UnitExecutionResult:
    """[Cohesive-Pipeline] Acquire gang lease, dispatch multi-node torchrun across hosts, verify distinct physical hosts."""
    nnodes = len(distinct_hosts)
    min_rg = min(rank_groups) if rank_groups else nnodes
    req_rpn = max(1, (min_rg + nnodes - 1) // nnodes)
    owned_lifecycle = lease_lifecycle is None
    eff_lifecycle = (
        lease_lifecycle
        if lease_lifecycle is not None
        else _CalibrateLeaseLifecycle(distinct_hosts[0])
    )
    try:
        try:
            gang_info = eff_lifecycle.ensure_gang_acquired(distinct_hosts, ranks_per_node=req_rpn)
            gang_nodes = list(gang_info.get("nodes") or ())
            ctx.register_pre_dispatch(
                remote_host=str(gang_info.get("master_addr") or distinct_hosts[0]),
                lease_id=str(gang_info["lease_id"]) if gang_info.get("lease_id") else None,
                fence_token=(
                    int(gang_info["fence_token"])
                    if isinstance(gang_info.get("fence_token"), int)
                    and not isinstance(gang_info.get("fence_token"), bool)
                    else None
                ),
                metadata={
                    "stage": "hccl_fabric",
                    "hosts": list(distinct_hosts),
                    "gang_lease_id": gang_info.get("lease_id"),
                    "tier": tier,
                    "collective": collective,
                },
            )
        except TimeoutError:
            raise
        except Exception as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="GANG_LEASE_ACQUIRE_FAILED",
                message=(
                    f"Cannot acquire multi-node gang lease across {list(distinct_hosts)!r} for Stage 3 "
                    f"({tier}/{collective}/{size_bucket}): {type(exc).__name__}: {exc}"
                ),
                summary={
                    "tier": tier,
                    "collective": collective,
                    "size_bucket": size_bucket,
                    "hosts": list(distinct_hosts),
                    "physical_verification": False,
                    "physical_verification_reason": "inter_node_unverified",
                },
            )

        actual_nnodes = len(gang_nodes)
        rpn = max(1, min(int(n.get("nproc_per_node", req_rpn)) for n in gang_nodes))
        world_size = actual_nnodes * rpn
        tier_ranks = [idx * rpn for idx in range(actual_nnodes)]
        rdzv_endpoint = f"{gang_info['master_addr']}:{int(gang_info['master_port'])}"
        rdzv_id = f"cal-{_safe_slug(tier)}-{_safe_slug(collective)}-{uuid.uuid4().hex[:8]}"
        probe_budget_s = max(15.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S)

        def _dispatch_node(node: Mapping[str, Any]) -> tuple[str, int, dict[str, Any] | None, str | None, str | None]:
            target_host = str(node.get("host_alias") or node.get("host") or "").strip()
            nrank = int(node["node_rank"])
            node_env = _CalibrateLeaseLifecycle.gang_node_env_overrides(node, gang_info)
            data, err_code, err_msg = _run_remote_calibrate_python(
                target_host,
                _remote_stage_script(3),
                {
                    "tier": tier,
                    "collective": collective,
                    "size_bucket": size_bucket,
                    "sizes_bytes": sizes_bytes,
                    "rank_groups": [len(tier_ranks)],
                    "tier_ranks": tier_ranks,
                    "nodes": actual_nnodes,
                    "node_rank": nrank,
                    "ranks_per_node": rpn,
                    "world_size": world_size,
                    "rdzv_endpoint": rdzv_endpoint,
                    "rdzv_id": rdzv_id,
                    "sku": sku,
                    "budget_s": probe_budget_s,
                },
                timeout_s=probe_budget_s + 20.0,
                env_overrides=node_env,
                remote_runner=remote_runner,
            )
            return target_host, nrank, data, err_code, err_msg

        node_results: list[tuple[str, int, dict[str, Any] | None, str | None, str | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max(1, actual_nnodes), 32)) as pool:
            futures = [pool.submit(_dispatch_node, node) for node in gang_nodes]
            for fut in futures:
                node_results.append(fut.result())

        node_results.sort(key=lambda item: item[1])
        raw_samples: list[dict[str, Any]] = []
        observed_rank_hosts: dict[int, str] = {}
        for target_host, nrank, node_data, err_code, err_msg in node_results:
            if node_data is None:
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code=err_code or "REMOTE_HCCL_PROBE_FAILED",
                    message=(
                        f"Remote multi-node Stage 3 ({tier}/{collective}/{size_bucket}) failed on "
                        f"node_rank={nrank} host {target_host!r}: {err_msg}"
                    ),
                    summary={
                        "tier": tier,
                        "collective": collective,
                        "size_bucket": size_bucket,
                        "hosts": list(distinct_hosts),
                        "physical_verification": False,
                        "physical_verification_reason": "inter_node_unverified",
                    },
                )
            rstatus = str(node_data.get("status") or "").strip().lower()
            if rstatus == "torch_npu_unavailable":
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_ABI,
                    error_code="TORCH_NPU_UNAVAILABLE",
                    message=(
                        f"Cannot execute multi-node HCCL probe on host {target_host!r} for "
                        f"{tier}/{collective}/{size_bucket}: {node_data.get('reason') or 'torch_npu unavailable'}"
                    ),
                    summary={"tier": tier, "collective": collective, "size_bucket": size_bucket},
                )
            if rstatus == "insufficient_devices":
                vis = int(node_data.get("visible_npus", 0))
                return UnitExecutionResult(
                    state=UnitState.SKIPPED,
                    error_code="HCCL_INSUFFICIENT_DEVICES",
                    message=(
                        f"Skipping multi-node HCCL probe on {target_host!r} for {tier}/{collective}/{size_bucket}: "
                        f"only {vis} visible NPU device(s), >= {rpn} required per node."
                    ),
                    summary={
                        "tier": tier,
                        "collective": collective,
                        "size_bucket": size_bucket,
                        "visible_npus": vis,
                        "skipped": True,
                    },
                )
            if rstatus == "inter_node_unverified":
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="INTER_NODE_UNVERIFIED",
                    message=(
                        f"Inter-node HCCL probe on {target_host!r} rejected as unverified "
                        f"({node_data.get('reason') or 'inter_node_unverified'})."
                    ),
                    summary={
                        "tier": tier,
                        "collective": collective,
                        "size_bucket": size_bucket,
                        "hosts": list(distinct_hosts),
                        "physical_verification": False,
                        "physical_verification_reason": "inter_node_unverified",
                    },
                )
            if rstatus != "ok":
                return UnitExecutionResult(
                    state=UnitState.FAILED_RETRYABLE,
                    failure_class=FailureClass.RETRYABLE_TRANSIENT,
                    error_code="HCCL_PROBE_FAILED",
                    message=(
                        f"Remote multi-node HCCL probe on {target_host!r} (node_rank={nrank}) exited "
                        f"{node_data.get('rc')} for {tier}/{collective}/{size_bucket}: "
                        f"{node_data.get('stderr_tail') or ''}"
                    ),
                    exit_code=int(node_data.get("rc", 1)),
                )
            node_hostname = _normalize_physical_host_token(node_data.get("hostname"))
            node_rank_hosts = node_data.get("rank_hosts")
            if isinstance(node_rank_hosts, Mapping):
                for rk_key, host_val in node_rank_hosts.items():
                    tok = _normalize_physical_host_token(host_val)
                    if tok is not None:
                        try:
                            observed_rank_hosts[int(rk_key)] = tok
                        except (TypeError, ValueError):
                            continue
            elif node_hostname is not None:
                for local_idx in range(rpn):
                    observed_rank_hosts[nrank * rpn + local_idx] = node_hostname

            for row in node_data.get("samples") or ():
                if not _is_qualified_hccl_sample(row):
                    continue
                sample_copy = dict(row)
                if node_hostname is not None and "hostname" not in sample_copy and "node_id" not in sample_copy:
                    sample_copy["hostname"] = node_hostname
                sample_copy.setdefault("node_rank", nrank)
                raw_samples.append(sample_copy)

        verified, verify_reason, resolved_rank_hosts, distinct_observed_hosts = _verify_inter_node_rank_hosts(
            raw_samples,
            expected_ranks=tier_ranks,
            extra_rank_hosts=observed_rank_hosts,
            nnodes=actual_nnodes,
            rdzv_endpoint=rdzv_endpoint,
        )
        if not verified:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="INTER_NODE_UNVERIFIED",
                message=(
                    f"Inter-node HCCL probe ({tier}/{collective}/{size_bucket}) failed distinct physical host "
                    f"verification ({verify_reason or 'inter_node_unverified'}): observed "
                    f"{len(distinct_observed_hosts)} distinct physical host(s) across ranks {tier_ranks}; "
                    f">= 2 distinct physical hosts required (physical_verification=False)."
                ),
                summary={
                    "tier": tier,
                    "collective": collective,
                    "size_bucket": size_bucket,
                    "hosts": list(distinct_hosts),
                    "nnodes": actual_nnodes,
                    "ranks_per_node": rpn,
                    "distinct_host_count": len(distinct_observed_hosts),
                    "physical_verification": False,
                    "physical_verification_reason": verify_reason or "inter_node_unverified",
                },
            )

        if not raw_samples:
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="HCCL_ZERO_QUALIFIED_SAMPLES",
                message=(
                    f"Multi-node HCCL probe ({tier}/{collective}/{size_bucket}) across {actual_nnodes} hosts "
                    "succeeded with 0 samples."
                ),
                summary={
                    "tier": tier,
                    "collective": collective,
                    "size_bucket": size_bucket,
                    "sample_count": 0,
                    "nnodes": actual_nnodes,
                    "physical_verification": False,
                    "physical_verification_reason": "inter_node_unverified",
                },
            )

        portable_rank_hosts = {
            str(rk): _portable_host_identity(host_tok)
            for rk, host_tok in sorted(resolved_rank_hosts.items())
        }
        distinct_host_ids = sorted(set(portable_rank_hosts.values()))
        samples: list[dict[str, Any]] = []
        for row in raw_samples:
            clean_row = dict(row)
            rk_val = clean_row.get("rank")
            raw_row_host = None
            if isinstance(rk_val, int) and not isinstance(rk_val, bool):
                raw_row_host = resolved_rank_hosts.get(rk_val)
            if raw_row_host is None:
                raw_row_host = _normalize_physical_host_token(
                    clean_row.get("hostname") or clean_row.get("node_id") or clean_row.get("host")
                )
            clean_row.pop("hostname", None)
            clean_row.pop("host", None)
            if raw_row_host is not None:
                clean_row["node_id"] = _portable_host_identity(raw_row_host)
            clean_row["rank_hosts"] = portable_rank_hosts
            clean_row["nnodes"] = actual_nnodes
            clean_row["ranks_per_node"] = rpn
            clean_row["world_size"] = world_size
            clean_row["physical_verification"] = True
            samples.append(abi_portable.portable_receipt(clean_row))

        out_path = ctx.work_dir / f"hccl_{tier}_{collective}_{size_bucket}.jsonl"
        atomic_write_text(out_path, "".join(canonical_bytes(row).decode("ascii") + "\n" for row in samples), mode=0o600)
        art = ctx.register_artifact(
            name=f"hccl_{tier}_{collective}_{size_bucket}",
            path=out_path,
            kind="hccl_samples",
            schema_version="mindie-fabric-probe-sample/3",
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "sample_count": len(samples),
                "rank_groups": [len(tier_ranks)],
                "hosts": list(distinct_hosts),
                "nnodes": actual_nnodes,
                "ranks_per_node": rpn,
                "world_size": world_size,
                "gang_lease_id": gang_info.get("lease_id"),
                "distinct_host_count": len(distinct_host_ids),
                "distinct_host_ids": distinct_host_ids,
                "physical_verification": True,
            },
        )
    finally:
        if owned_lifecycle:
            eff_lifecycle.release()


def _is_qualified_hccl_sample(row: Any) -> bool:
    if not isinstance(row, Mapping) or row.get("qualified") is not True:
        return False
    latency = _safe_finite_float(row.get("latency_us"))
    return (
        row.get("_control_record") is not True and row.get("validated") is not False
        and latency is not None and latency > 0
    )


def _default_stage3_hccl_unit(
    ctx: UnitContext,
    *,
    remote_runner: Any | None = None,
    lease_lifecycle: _CalibrateLeaseLifecycle | None = None,
) -> UnitExecutionResult:
    abi_portable = _import_profiler_bridge().load_abi_portable()
    params = ctx.unit_spec.params
    tier = str(params["tier"])
    collective = str(params["collective"])
    size_bucket = str(params["size_bucket"])
    sizes_bytes = [int(s) for s in (params.get("sizes_bytes") or (4096, 65536))]
    rank_groups = [int(r) for r in (params.get("rank_groups") or (2,))]
    sku = str(params.get("sku") or "declared")
    host = str(ctx.unit_spec.target_host or params.get("host") or "local").strip() or "local"
    multi_node_hosts = tuple(params.get("multi_node_hosts") or ())
    distinct_multi_node_hosts = tuple(
        dict.fromkeys(str(h).strip() for h in multi_node_hosts if str(h).strip())
    )
    if tier.startswith("inter_node") and not distinct_multi_node_hosts:
        return UnitExecutionResult(
            state=UnitState.SKIPPED,
            error_code="INTER_NODE_REQUIRES_MULTI_NODE_HOSTS",
            message=f"Skipping inter-node tier {tier!r} without --multi-node-hosts (loopback forbidden).",
            summary={"tier": tier, "collective": collective, "size_bucket": size_bucket, "skipped": True},
        )
    if tier.startswith("inter_node") and len(distinct_multi_node_hosts) < 2:
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="INTER_NODE_REQUIRES_DISTINCT_HOSTS",
            message=(
                f"Inter-node tier {tier!r} requires >= 2 distinct hosts in --multi-node-hosts; "
                f"got {list(distinct_multi_node_hosts)!r} (physical_verification=False)."
            ),
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "hosts": list(distinct_multi_node_hosts),
                "physical_verification": False,
                "physical_verification_reason": "inter_node_unverified",
            },
        )

    if _is_remote_host(host):
        if tier.startswith("inter_node"):
            return _execute_remote_multinode_hccl_unit(
                ctx,
                tier=tier,
                collective=collective,
                size_bucket=size_bucket,
                sizes_bytes=sizes_bytes,
                rank_groups=rank_groups,
                sku=sku,
                distinct_hosts=distinct_multi_node_hosts,
                remote_runner=remote_runner,
                lease_lifecycle=lease_lifecycle,
                abi_portable=abi_portable,
            )
        lease_env: tuple[tuple[str, str], ...] = ()
        req_cards = max(rank_groups)
        if lease_lifecycle is not None:
            try:
                lease_info = lease_lifecycle.ensure_acquired(cards=req_cards)
                lease_env = lease_lifecycle.env_overrides()
                ctx.register_pre_dispatch(
                    remote_host=host,
                    lease_id=str(lease_info["lease_id"]) if lease_info.get("lease_id") else None,
                    fence_token=(
                        int(lease_info["fence_token"])
                        if isinstance(lease_info.get("fence_token"), int)
                        and not isinstance(lease_info.get("fence_token"), bool)
                        else None
                    ),
                    metadata={"stage": "hccl_fabric", "host": host, "tier": tier, "collective": collective},
                )
            except TimeoutError:
                raise
            except Exception as exc:
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="HOST_LEASE_ACQUIRE_FAILED",
                    message=(
                        f"Cannot acquire NPU lease ({req_cards} cards) on remote host {host!r} for Stage 3 "
                        f"({tier}/{collective}/{size_bucket}): {type(exc).__name__}: {exc}"
                    ),
                )
        probe_budget_s = max(15.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S)
        remote_data, err_code, err_msg = _run_remote_calibrate_python(
            host,
            _remote_stage_script(3),
            {
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "sizes_bytes": sizes_bytes,
                "rank_groups": [req_cards],
                "nodes": 1,
                "node_rank": 0,
                "sku": sku,
                "budget_s": probe_budget_s,
            },
            timeout_s=probe_budget_s + 20.0,
            env_overrides=lease_env,
            remote_runner=remote_runner,
        )
        if remote_data is None:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=err_code or "REMOTE_HCCL_PROBE_FAILED",
                message=(
                    f"Remote Stage 3 (hccl_fabric) failed on host {host!r} for "
                    f"{tier}/{collective}/{size_bucket}: {err_msg}"
                ),
            )
        rstatus = str(remote_data.get("status") or "").strip().lower()
        if rstatus == "torch_npu_unavailable":
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_ABI,
                error_code="TORCH_NPU_UNAVAILABLE",
                message=(
                    f"Cannot execute live HCCL fabric probe on remote host {host!r} for "
                    f"{tier}/{collective}/{size_bucket}: {remote_data.get('reason') or 'torch_npu unavailable'}"
                ),
                summary={"tier": tier, "collective": collective, "size_bucket": size_bucket},
            )
        if rstatus == "insufficient_devices":
            vis = int(remote_data.get("visible_npus", 0))
            return UnitExecutionResult(
                state=UnitState.SKIPPED,
                error_code="HCCL_INSUFFICIENT_DEVICES",
                message=(
                    f"Skipping intra-node HCCL probe on {host!r} for {tier}/{collective}/{size_bucket}: "
                    f"only {vis} visible NPU device(s), >= 2 ranks required."
                ),
                summary={"tier": tier, "collective": collective, "size_bucket": size_bucket, "visible_npus": vis, "skipped": True},
            )
        if rstatus != "ok":
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="HCCL_PROBE_FAILED",
                message=(
                    f"Remote HCCL fabric probe on {host!r} exited {remote_data.get('rc')} for "
                    f"{tier}/{collective}/{size_bucket}: {remote_data.get('stderr_tail') or ''}"
                ),
                exit_code=int(remote_data.get("rc", 1)),
            )
        if remote_data.get("rank_groups") != [req_cards]:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="HCCL_RANK_COUNT_MISMATCH",
                message=f"Expected {req_cards} ranks on {host!r}, observed {remote_data.get('rank_groups')!r}.",
            )
        samples = [
            abi_portable.portable_receipt(dict(row))
            for row in (remote_data.get("samples") or ())
            if _is_qualified_hccl_sample(row)
        ]
        if not samples:
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="HCCL_ZERO_QUALIFIED_SAMPLES",
                message=(
                    f"Remote HCCL probe on {host!r} for {tier}/{collective}/{size_bucket} "
                    "exited cleanly with 0 qualified samples."
                ),
                exit_code=0,
                summary={"tier": tier, "collective": collective, "size_bucket": size_bucket, "sample_count": 0},
            )
        out_path = ctx.work_dir / f"hccl_{tier}_{collective}_{size_bucket}.jsonl"
        lines = "".join(canonical_bytes(row).decode("ascii") + "\n" for row in samples)
        atomic_write_text(out_path, lines, mode=0o600)
        art = ctx.register_artifact(
            name=f"hccl_{tier}_{collective}_{size_bucket}",
            path=out_path,
            kind="hccl_samples",
            schema_version="mindie-fabric-probe-sample/3",
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "sample_count": len(samples),
                "rank_groups": [req_cards],
                "host": host,
            },
        )

    if not _import_profiler_bridge().local_npu_runtime_available():
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_ABI,
            error_code="TORCH_NPU_UNAVAILABLE",
            message=(
                f"Cannot execute live HCCL fabric probe for {tier}/{collective}/{size_bucket}: "
                "torch_npu is not installed in this environment."
            ),
            summary={"tier": tier, "collective": collective, "size_bucket": size_bucket},
        )

    fp_mod = _import_profiler_bridge().load_fabric_probe()
    if tier.startswith("inter_node"):
        nnodes = max(2, len(multi_node_hosts))
        rpn = max(1, min(rank_groups) if rank_groups else 1)
        world_size = nnodes * rpn
        fp_plan = fp_mod.build_fabric_probe_plan(
            world_size=world_size,
            ranks_per_node=rpn,
            nodes=nnodes,
            sizes=sizes_bytes,
            ops=[collective],
            duration_s=max(15.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S),
        )
        script_path = ctx.work_dir / f"probe_{tier}_{collective}_{size_bucket}.py"
        fp_mod.emit_fabric_probe_script(fp_plan, output_path=script_path, sku=sku)
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="HCCL_MULTINODE_LAUNCHER_REQUIRED",
            message=(
                f"Inter-node HCCL probe ({tier}/{collective}/{size_bucket}) requires launching emitted "
                f"probe script {script_path} across {nnodes} hosts via torchrun --nnodes={nnodes} "
                f"--nproc_per_node={rpn} --rdzv_endpoint=<master_ip>:29500."
            ),
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "emitted_script": str(script_path),
            },
        )

    visible_npus = _detect_visible_npu_count()
    if visible_npus < 2:
        return UnitExecutionResult(
            state=UnitState.SKIPPED,
            error_code="HCCL_INSUFFICIENT_DEVICES",
            message=(
                f"Skipping intra-node HCCL probe for {tier}/{collective}/{size_bucket}: "
                f"only {visible_npus} visible NPU device(s), >= 2 ranks required."
            ),
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "visible_npus": visible_npus,
                "skipped": True,
            },
        )

    eligible_groups = [r for r in rank_groups if 2 <= r <= visible_npus]
    world_size = max(eligible_groups) if eligible_groups else min(visible_npus, 2)
    probe_budget_s = max(15.0, float(ctx.unit_spec.outer_timeout_s) - _UNIT_CLEANUP_GRACE_S)
    fp_plan = fp_mod.build_fabric_probe_plan(
        world_size=world_size,
        ranks_per_node=world_size,
        nodes=1,
        sizes=sizes_bytes,
        ops=[collective],
        topology={"tiers": [{"tier": tier, "ranks": list(range(world_size))}]},
        duration_s=probe_budget_s,
    )
    script_path = ctx.work_dir / f"probe_{tier}_{collective}_{size_bucket}.py"
    fp_mod.emit_fabric_probe_script(fp_plan, output_path=script_path, sku=sku)

    samples_prefix = ctx.work_dir / f"raw_{tier}_{collective}_{size_bucket}"
    abort_file = ctx.work_dir / f"abort_{tier}_{collective}_{size_bucket}.json"
    rc, err_tail = _launch_single_host_hccl_probe(
        script_path=script_path,
        samples_prefix=samples_prefix,
        abort_file=abort_file,
        world_size=world_size,
        budget_s=probe_budget_s,
        cancel_token=ctx.cancel_token,
    )
    if rc == 130:
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.CANCELLED,
            error_code="CANCELLED",
            message=f"HCCL fabric probe {tier}/{collective}/{size_bucket} cancelled.",
            exit_code=130,
        )

    rank_files = sorted(ctx.work_dir.glob(f"{samples_prefix.name}.rank*.jsonl"))
    parsed_samples: list[dict[str, Any]] = []
    for rf in rank_files:
        try:
            records = fp_mod.parse_fabric_probe_samples(rf.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Skipping unreadable HCCL rank file %s: %s", rf, exc)
            continue
        for rec in records:
            if _is_qualified_hccl_sample(rec):
                parsed_samples.append(abi_portable.portable_receipt(dict(rec)))

    if rc != 0 or not parsed_samples:
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="HCCL_ZERO_QUALIFIED_SAMPLES" if rc == 0 else "HCCL_PROBE_FAILED",
            message=(
                f"Single-host HCCL probe ({tier}/{collective}/{size_bucket}, world_size={world_size}) "
                f"exited rc={rc} with {len(parsed_samples)} qualified samples"
                + (f": {err_tail}" if err_tail else ".")
            ),
            exit_code=rc,
            stderr_tail=err_tail or None,
            summary={
                "tier": tier,
                "collective": collective,
                "size_bucket": size_bucket,
                "sample_count": len(parsed_samples),
                "world_size": world_size,
            },
        )

    out_path = ctx.work_dir / f"hccl_{tier}_{collective}_{size_bucket}.jsonl"
    atomic_write_text(out_path, "".join(canonical_bytes(row).decode("ascii") + "\n" for row in parsed_samples), mode=0o600)
    art = ctx.register_artifact(
        name=f"hccl_{tier}_{collective}_{size_bucket}",
        path=out_path,
        kind="hccl_samples",
        schema_version="mindie-fabric-probe-sample/3",
    )
    return UnitExecutionResult(
        state=UnitState.SUCCEEDED,
        artifacts=(art,),
        summary={
            "tier": tier,
            "collective": collective,
            "size_bucket": size_bucket,
            "sample_count": len(parsed_samples),
            "rank_groups": [world_size],
        },
    )


def _safe_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _load_campaign_units_readonly(campaign_dir: Path, campaign_id: str) -> list[dict[str, Any]]:
    """Read-only snapshot of persisted campaign units and non-quarantined artifacts."""
    db_path = campaign_dir / "campaign.sqlite3"
    conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True, sealed_snapshot=not Path(f'{db_path}-wal').exists() and not Path(f'{db_path}-shm').exists()))
    if conn is None:
        return []
    try:
        conn.row_factory = sqlite3.Row
        return _load_units_with_artifacts_from_conn(conn, campaign_id)
    finally:
        conn.close()


def _load_stage1_env_from_units(units: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    for urow in units:
        if urow.get("unit_id") != "s1_env_abi" or urow.get("state") != UnitState.SUCCEEDED.value:
            continue
        attempt_id = f"att_{urow['attempt_count']:04d}_s1_env_abi"
        for artifact in urow["artifacts"]:
            if (artifact.get("kind") != "env_abi" or artifact.get("qualified") != 1
                    or artifact.get("attempt_id") != attempt_id):
                continue
            path = Path(artifact["path"])
            try:
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != artifact.get("sha256"):
                    raise ValueError("Stage 1 receipt digest mismatch")
                loaded = json.loads(data)
                if (not isinstance(loaded, dict) or loaded.get("schema") != "mindie-calibrate-env-abi/1"
                        or not isinstance(loaded.get("env"), dict)):
                    raise ValueError("Invalid Stage 1 receipt schema")
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                raise CalibrationBundleIntegrityError(str(exc), error_code="INVALID_STAGE1_RECEIPT") from exc
            return loaded
    raise CalibrationBundleIntegrityError(
        "A qualified Stage 1 environment receipt is required", error_code="INVALID_STAGE1_RECEIPT",
    )


def _resolve_sim_stack_for_probe(framework_name: str) -> str:
    from mindie_agent.integrations.sim_adapter import (
        DEFAULT_SERVING_STACK,
        SIMULATION_SERVING_STACKS,
    )

    norm = str(framework_name or DEFAULT_SERVING_STACK).strip().lower().replace("_", "-")
    if norm in SIMULATION_SERVING_STACKS:
        return norm
    return "raw-eager"


def _resolve_archetype_model_input(archetype: str, model_spec_or_id: Any) -> Any:
    if model_spec_or_id is not None:
        return model_spec_or_id
    key = str(archetype or "dense_gqa").strip().lower()
    if key in _ONE_LAYER_ARCHETYPE_CONFIGS:
        return dict(_ONE_LAYER_ARCHETYPE_CONFIGS[key])
    return str(archetype)


def _verify_timing_free_probe_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    abi_portable = _import_profiler_bridge().load_abi_portable()
    schema = str(plan.get("schema") or "")
    if schema != ONE_LAYER_PROBE_SUMMARY_SCHEMA:
        raise ValueError(f"Expected {ONE_LAYER_PROBE_SUMMARY_SCHEMA}, got schema={schema!r}")
    _reject_calibration_predictions(plan)
    return abi_portable.portable_receipt(dict(plan))


_CALLER_BASELINE_TIMING_KEYS = frozenset({"pred_us", "baseline_us", "sim_us", "baseline_ms", "sim_ms"})


def _reject_calibration_predictions(evidence: Mapping[str, Any]) -> None:
    try:
        assert_no_blackbox_luts(evidence)
    except ValueError as exc:
        raise CalibrationBundleIntegrityError(
            str(exc), error_code="CALIBRATION_FIREWALL_BLACKBOX_REJECTED",
        ) from exc
    abi_portable = _import_profiler_bridge().load_abi_portable()
    forbidden = set(abi_portable.forbidden_prediction_keys(evidence))
    pending = [evidence]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            forbidden.update(
                str(key) for key in item if str(key).strip().lower() in _CALLER_BASELINE_TIMING_KEYS
            )
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    if forbidden:
        raise CalibrationBundleIntegrityError(
            f"Calibration evidence contains caller prediction keys: {', '.join(sorted(forbidden))}",
            error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
        )


def _normalize_capture_uri(raw_uri: Any, *, archetype: str, case_id: str) -> str:
    text = str(raw_uri or "").strip()
    if text.startswith("capture://") and ".." not in text:
        return text
    slug_arch = _safe_slug(archetype, default="arch")
    slug_case = _safe_slug(case_id, default="case")
    return f"capture://calibrate-stack/{slug_arch}/{slug_case}"


def _capture_measurement_hashes(evidence: Mapping[str, Any]) -> set[str]:
    """Identify captured data underneath a fit or observation envelope."""
    uri = evidence.get("capture_uri", "")
    uri_digest = uri.rsplit("/", 1)[-1] if isinstance(uri, str) and uri.startswith("capture://") else ""
    source_hashes = evidence.get("measurement_source_hashes", ())
    if not isinstance(source_hashes, (list, tuple)):
        raise CalibrationBundleIntegrityError("measurement_source_hashes must be an array of digests")
    digests = (
        uri_digest, evidence.get("source_sha256"), evidence.get("capture_sha256"),
        evidence.get("capture_envelope_sha256"), *source_hashes,
    )
    return {digest for digest in digests if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)}


def _require_disjoint_capture_sources(
    fit_hashes: set[str], holdout_cases: Iterable[Mapping[str, Any]],
) -> None:
    if fit_hashes and any(fit_hashes & _capture_measurement_hashes(row) for row in holdout_cases):
        raise CalibrationBundleIntegrityError(
            "Fit and holdout captures share a measurement source.",
            error_code="CALIBRATION_HOLDOUT_SOURCE_OVERLAP",
        )


def _sealed_fit_source_hashes(bundle: Mapping[str, Any]) -> set[str]:
    return set(bundle["fit_capture_hashes"]).union(
        bundle.get("fit_measurement_source_hashes", ()),
        (uri.rsplit("/", 1)[-1] for uri in bundle["fit_capture_uris"]),
    )


def _normalize_one_layer_case(
    raw_case: Mapping[str, Any],
    *,
    archetype: str,
    default_case_id: str,
    default_phase: str,
) -> dict[str, Any]:
    phase = str(raw_case.get("phase") or default_phase).strip().lower() or default_phase
    case_id = str(raw_case.get("case_id") or default_case_id).strip() or default_case_id
    busy_ms = _safe_finite_float(raw_case.get("busy_union_ms"))
    if busy_ms is None:
        busy_us = _safe_finite_float(raw_case.get("busy_union_us"))
        busy_ms = round(busy_us / 1000.0, 6) if busy_us is not None else _safe_finite_float(raw_case.get("observed_ms"))
    elapsed_ms = _safe_finite_float(raw_case.get("elapsed_span_ms"))
    if elapsed_ms is None:
        elapsed_us = _safe_finite_float(raw_case.get("elapsed_span_us"))
        elapsed_ms = round(elapsed_us / 1000.0, 6) if elapsed_us is not None else None
    observed_ms = _safe_finite_float(raw_case.get("observed_ms"))
    if observed_ms is None:
        observed_ms = elapsed_ms
    raw_kernels = raw_case.get("kernel_breakdown") or raw_case.get("kernels") or ()
    kernels: list[dict[str, Any]] = []
    total_kernel_us = 0.0
    for krow in raw_kernels:
        if not isinstance(krow, Mapping):
            continue
        dur_us = _safe_finite_float(krow.get("duration_us") or krow.get("total_us"))
        if dur_us is None:
            dur_ms = _safe_finite_float(krow.get("duration_ms"))
            dur_us = dur_ms * 1000.0 if dur_ms is not None else 0.0
        total_kernel_us += max(0.0, dur_us)
        name = str(krow.get("name") or krow.get("kernel_name") or "kernel")
        kernel_type = str(krow.get("kernel_type") or "")
        classification = classify_cann_op(name, kernel_type)
        kernels.append(
            {
                "name": name,
                "kernel_type": kernel_type,
                "family": classification.family,
                "classification_status": classification.status,
                "duration_us": round(max(0.0, dur_us), 4),
                "count": max(1, int(krow.get("count") or 1)),
                "share": _safe_finite_float(krow.get("share")),
            }
        )
    if total_kernel_us > 0.0:
        for krow in kernels:
            if krow["share"] is None:
                krow["share"] = round(float(krow["duration_us"]) / total_kernel_us, 6)

    overlap_ratio = _safe_finite_float(raw_case.get("stream_overlap_ratio"))
    if overlap_ratio is None and busy_ms is not None and busy_ms > 0.0 and total_kernel_us > 0.0:
        overlap_ratio = round((total_kernel_us / 1000.0) / busy_ms, 6)

    raw_bubble = raw_case.get("bubble_signature")
    if isinstance(raw_bubble, Mapping):
        bubble_sig = dict(raw_bubble)
    else:
        gap_ms = (
            max(0.0, elapsed_ms - busy_ms)
            if (elapsed_ms is not None and busy_ms is not None)
            else None
        )
        idle_ratio = (
            round(gap_ms / elapsed_ms, 6)
            if (gap_ms is not None and elapsed_ms is not None and elapsed_ms > 0.0)
            else None
        )
        bubble_sig = {
            "device_uncovered_ms": round(gap_ms, 6) if gap_ms is not None else None,
            "host_dispatch_gap_ms": raw_case.get("host_dispatch_gap_ms"),
            "aicpu_share": _safe_finite_float(raw_case.get("aicpu_share")),
            "idle_gap_ratio": idle_ratio,
        }

    entry: dict[str, Any] = {
        "case_id": case_id,
        "archetype": archetype,
        "phase": phase,
        "scope": raw_case.get("scope", "model"),
        **{key: raw_case[key] for key in (
            "model", "layers", "batch_size", "input_len", "output_len", "tokens", "context", "sequences",
            "tp", "dp", "pp", "ep", "quant", "rank_id", "replica_id", "step", "window",
            "measurement_basis", "collective_union_ms", "event_count", "capture_sha256", "hardware_sku",
            "source_sha256", "measurement_source_hashes",
        ) if key in raw_case},
        "busy_union_ms": round(busy_ms, 6) if busy_ms is not None else None,
        "elapsed_span_ms": round(elapsed_ms, 6) if elapsed_ms is not None else None,
        "observed_ms": round(observed_ms, 6) if observed_ms is not None else None,
        "stream_overlap_ratio": round(overlap_ratio, 6) if overlap_ratio is not None else None,
        "bubble_signature": bubble_sig,
        "kernel_breakdown": kernels[:64],
        "capture_uri": _normalize_capture_uri(raw_case.get("capture_uri"), archetype=archetype, case_id=case_id),
    }
    return entry


def _handle_stage4_payload(
    ctx: UnitContext,
    payload: Mapping[str, Any],
    *,
    archetype: str,
    sku: str,
    framework_name: str,
    capture_mode: str,
    probe_plan: Mapping[str, Any],
    plan_art: ArtifactRecord,
) -> UnitExecutionResult:
    abi_portable = _import_profiler_bridge().load_abi_portable()
    _reject_calibration_predictions(payload)
    _check_stage4_skus(payload, sku)
    raw_cases = payload.get("cases") or payload.get("phases")
    normalized_cases: list[dict[str, Any]] = []
    if isinstance(raw_cases, Sequence) and not isinstance(raw_cases, (str, bytes)):
        for idx, item in enumerate(raw_cases):
            if not isinstance(item, Mapping):
                continue
            default_phase = "prefill" if idx == 0 else "decode"
            normalized_cases.append(
                _normalize_one_layer_case(
                    item,
                    archetype=archetype,
                    default_case_id=f"1layer-{archetype}-{default_phase}-{idx}",
                    default_phase=default_phase,
                )
            )
    else:
        normalized_cases.append(
            _normalize_one_layer_case(
                payload,
                archetype=archetype,
                default_case_id=f"1layer-{archetype}-prefill",
                default_phase=str(payload.get("phase") or "prefill"),
            )
        )

    root_hashes = _capture_measurement_hashes(payload)
    for case in normalized_cases:
        if source_hashes := root_hashes | _capture_measurement_hashes(case):
            case["measurement_source_hashes"] = sorted(source_hashes)
        if source_digest := payload.get("capture_envelope_sha256", payload.get("capture_sha256")):
            case.setdefault("capture_sha256", source_digest)
        if envelope_digest := payload.get("capture_envelope_sha256"):
            case["capture_envelope_sha256"] = envelope_digest
        if evidence_sku := payload.get("hardware_sku") or payload.get("sku"):
            case.setdefault("hardware_sku", evidence_sku)

    overlaps = [
        float(c["stream_overlap_ratio"])
        for c in normalized_cases
        if isinstance(c.get("stream_overlap_ratio"), (int, float))
    ]
    busy_vals = [
        float(c["busy_union_ms"])
        for c in normalized_cases
        if isinstance(c.get("busy_union_ms"), (int, float))
    ]
    elapsed_vals = [
        float(c["elapsed_span_ms"])
        for c in normalized_cases
        if isinstance(c.get("elapsed_span_ms"), (int, float))
    ]
    total_busy = round(sum(busy_vals), 6) if busy_vals else None
    total_elapsed = round(sum(elapsed_vals), 6) if elapsed_vals else None
    bubble_ratio = (
        round(max(0.0, total_elapsed - total_busy) / total_elapsed, 6)
        if (total_busy is not None and total_elapsed is not None and total_elapsed > 0.0)
        else None
    )

    alignment_raw: dict[str, Any] = {
        "schema": ONE_LAYER_ALIGNMENT_SCHEMA,
        "archetype": archetype,
        "sku": sku,
        "framework": framework_name,
        "capture_mode": str(payload.get("capture_mode") or capture_mode),
        "probe_plan_id": str(probe_plan.get("plan_id") or ""),
        "probe_plan_schema": probe_plan["schema"],
        "timing_free_plan": bool(probe_plan.get("timing_free", True)),
        "cases": normalized_cases,
        "summary": {
            "case_count": len(normalized_cases),
            "mean_stream_overlap_ratio": round(sum(overlaps) / len(overlaps), 6) if overlaps else None,
            "total_busy_union_ms": total_busy,
            "total_elapsed_span_ms": total_elapsed,
            "bubble_ratio": bubble_ratio,
        },
    }
    scrubbed = abi_portable.portable_receipt(alignment_raw)
    slug = _safe_slug(archetype, default="arch")
    out_path = ctx.work_dir / f"one_layer_alignment_{slug}.json"
    atomic_write_text(out_path, json.dumps(scrubbed, indent=2, sort_keys=True) + "\n", mode=0o600)
    align_art = ctx.register_artifact(
        name=f"one_layer_alignment_{slug}",
        path=out_path,
        kind="one_layer_alignment",
        schema_version=ONE_LAYER_ALIGNMENT_SCHEMA,
    )
    return UnitExecutionResult(
        state=UnitState.SUCCEEDED,
        artifacts=(align_art, plan_art),
        summary={
            "archetype": archetype,
            "capture_mode": scrubbed["capture_mode"],
            "probe_plan_id": scrubbed["probe_plan_id"],
            "case_count": len(normalized_cases),
            "mean_stream_overlap_ratio": scrubbed["summary"]["mean_stream_overlap_ratio"],
            "bubble_ratio": bubble_ratio,
        },
    )


def _extract_structured_s4_json(candidate_path: Path) -> dict[str, Any] | None:
    """Load pre-extracted structured Stage 4 alignment JSON if present."""
    if not candidate_path.is_file():
        return None
    try:
        parsed = json.loads(candidate_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable Stage 4 JSON observation file {candidate_path}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Stage 4 JSON observation file must be a mapping: {candidate_path}")
    _reject_calibration_predictions(parsed)
    raw_cases = parsed.get("cases") or parsed.get("phases")
    if isinstance(raw_cases, Sequence) and not isinstance(raw_cases, (str, bytes)) and len(raw_cases) > 0:
        has_timing = any(
            isinstance(c, Mapping)
            and any(
                _safe_finite_float(c.get(k)) is not None and float(c.get(k)) > 0.0
                for k in ("busy_union_ms", "busy_union_us", "elapsed_span_ms", "elapsed_span_us", "observed_ms")
            )
            for c in raw_cases
        )
        if not has_timing:
            raise ValueError(f"Stage 4 JSON observation file {candidate_path} has no positive timing cases")
        return dict(parsed)
    if any(
        _safe_finite_float(parsed.get(k)) is not None and float(parsed.get(k)) > 0.0
        for k in ("busy_union_ms", "busy_union_us", "elapsed_span_ms", "elapsed_span_us", "observed_ms")
    ):
        return dict(parsed)
    return None


def _require_holdout_sku(observed: object, target: str, *, archived: bool = False) -> None:
    if observed is None and archived:
        raise CalibrationBundleIntegrityError("Archived holdout must declare hardware_sku")
    if observed is not None and observed != target and target != "auto":
        raise CalibrationBundleIntegrityError(
            f"Holdout capture SKU {observed!r} differs from target {target!r}",
            error_code="CALIBRATION_HOLDOUT_SKU_MISMATCH",
        )


def _check_stage4_skus(payload: Mapping[str, Any], target: str) -> None:
    for field in ("sku", "hardware_sku"):
        _require_holdout_sku(payload.get(field), target)
    cases = payload.get("cases") or payload.get("phases")
    if isinstance(cases, Sequence):
        for row in cases:
            if isinstance(row, Mapping):
                _require_holdout_sku(row.get("sku"), target)
                _require_holdout_sku(row.get("hardware_sku"), target)


def _archived_s4_geometry(trace_target: Path) -> tuple[dict[str, Any], Path]:
    directory = trace_target if trace_target.is_dir() else trace_target.parent
    metadata = directory / "capture_meta.json"
    if not metadata.is_file():
        return {}, trace_target
    receipt = json.loads(metadata.read_bytes())
    if receipt.get("status") != "ok":
        raise CalibrationBundleIntegrityError(
            f"Capture status is {receipt.get('status')!r}", error_code="CALIBRATION_HOLDOUT_CAPTURE_FAILED",
        )
    _require_holdout_sku(receipt.get("hardware_sku"), "auto", archived=True)
    model_path = directory / "config.json"
    model = json.loads(model_path.read_bytes())
    parallel = receipt["parallel_strategy"]
    profile = receipt["batch_profile"]
    sources = [sha256_file_with_size(metadata)[0], sha256_file_with_size(model_path)[0]]
    selected_csvs = {}
    for member in receipt["kernel_csvs"]:
        file = _resolve_bundle_member(directory, member["file"])
        digest, _ = sha256_file_with_size(file)
        if digest != member["sha256"]:
            raise CalibrationBundleIntegrityError(f"Capture SHA-256 mismatch for {file.name}")
        sources.append(digest)
        selected_csvs[file] = digest
    if not selected_csvs:
        raise CalibrationBundleIntegrityError(
            "Archived capture declares zero rank CSVs", error_code="CALIBRATION_HOLDOUT_CAPTURE_EMPTY",
        )
    selected = trace_target if trace_target in selected_csvs else min(selected_csvs)
    geometry = {
        "model": model, "scope": "model", "tp": parallel["tp"], "dp": parallel["dp"],
        "layers": model.get("num_hidden_layers", (model.get("text_config") or {}).get("num_hidden_layers")),
        "hardware_sku": receipt.get("hardware_sku"),
        "phase": "prefill" if profile.get("max_tokens") == 1 else "mixed",
        "capture_sha256": hashlib.sha256(canonical_bytes(sorted(sources))).hexdigest(),
        "measurement_source_hashes": [selected_csvs[selected]],
    }
    requests = receipt.get("profiled_requests") or []
    if requests:
        geometry["batch_size"] = len(requests)
    if len(requests) == 1 and (usage := requests[0].get("usage")):
        geometry.update(
            batch_size=1, input_len=usage["prompt_tokens"], output_len=usage["completion_tokens"],
        )
    return geometry, selected


def _ingest_single_s4_trace_target(
    trace_target: Path,
    *,
    archetype: str,
    phase: str,
    plan_case: Mapping[str, Any] | None,
    timeout_s: float,
) -> dict[str, Any]:
    'Analyze a local profiler trace directory/file into a normalized Stage 4 case via mindie_agent.profiler.analyze.analyze.'
    archive, selected = _archived_s4_geometry(trace_target)
    report = _import_profiler_bridge().analyze_trace_for_calibration(
        selected, timeout_s=timeout_s, selection="full_range" if archive else "auto_step",
    )

    windows = report["window_accounting"]
    if not windows:
        raise ValueError(f"Profiler trace {trace_target.name} has no selected windows")
    window = min(windows, key=lambda row: (row["rank_index"], row["window_start_ns"] or 0))
    if not archive:
        source = next(row for row in report["source_identity"]["sources"] if row["rank_id"] == window["rank_id"])
        archive_hashes = {"measurement_source_hashes": [sha256_file_with_size(Path(source["path"]))[0]]}
    else:
        archive_hashes = {}
    busy_ms = window["device_busy_union_ms"]
    elapsed_ms = window["observed_event_span_ms"]
    activity_ms = window["device_activity_sum_ms"]

    # Hotspots are aggregated over the report's selection. Their denominator matches
    # the observation only when the profiler selected exactly one rank/window.
    kernels = [
        {
            "name": item["kernel_name"], "kernel_type": item.get("kernel_type", ""),
            "duration_ms": item["measured_device_ms_total"], "count": item["call_count"],
        }
        for item in report.get("top_hotspot_kernels", ())
    ] if len(windows) == 1 else []
    case = {} if archive else plan_case or {}
    slug_arch = _safe_slug(archetype, default="arch")
    return {
        "case_id": f"{slug_arch}-{phase}",
        "phase": phase,
        "scope": "model",
        **{key: case[key] for key in ("batch_size", "input_len", "output_len") if key in case},
        "rank_id": window["rank_id"],
        "step": window["step"],
        "window": {"start_ns": window["window_start_ns"], "end_ns": window["window_end_ns"]},
        "measurement_basis": "device_elapsed" if window["step"] is not None and elapsed_ms is not None else "aggregate",
        "busy_union_ms": busy_ms,
        "elapsed_span_ms": elapsed_ms,
        "observed_ms": elapsed_ms,
        "collective_union_ms": window["block_union_ms"].get("COMM"),
        "event_count": window["event_count"],
        "stream_overlap_ratio": activity_ms / busy_ms if activity_ms is not None and busy_ms else None,
        "aicpu_share": window["aicpu_exposed_ratio"],
        "host_dispatch_gap_ms": window["host_dispatch_gap_ms"],
        "kernel_breakdown": kernels,
        **archive,
        **archive_hashes,
        "capture_uri": f"capture://calibrate-stack/{slug_arch}/{phase}",
    }


def _ingest_stage4_trace_dir(
    trace_root: Path,
    *,
    archetype: str,
    capture_mode: str,
    probe_plan: Mapping[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """Ingest an existing Stage 4 trace directory (or alignment JSON) into normalized Stage 4 payload."""
    if not trace_root.exists():
        raise FileNotFoundError(f"Stage 4 trace path does not exist: {trace_root}")

    if trace_root.is_file() and trace_root.suffix.lower() == ".json":
        structured = _extract_structured_s4_json(trace_root)
        if structured is not None:
            structured.setdefault("capture_mode", capture_mode)
            structured["capture_envelope_sha256"] = sha256_file_with_size(trace_root)[0]
            return structured

    search_root = trace_root
    if search_root.is_dir():
        arch_sub = search_root / archetype
        if arch_sub.is_dir():
            search_root = arch_sub
        else:
            arch_slug_sub = search_root / _safe_slug(archetype, default="arch")
            if arch_slug_sub.is_dir():
                search_root = arch_slug_sub
        for fname in ("one_layer_alignment.json", "one_layer_observations.json", "s4_observations.json"):
            cand = search_root / fname
            if cand.is_file():
                structured = _extract_structured_s4_json(cand)
                if structured is not None:
                    structured.setdefault("capture_mode", capture_mode)
                    structured["capture_envelope_sha256"] = sha256_file_with_size(cand)[0]
                    return structured

    plan_cases_raw = probe_plan.get("cases") if isinstance(probe_plan.get("cases"), Sequence) else ()
    plan_by_phase: dict[str, Mapping[str, Any]] = {}
    for row in plan_cases_raw:
        if isinstance(row, Mapping):
            ph = str(row.get("phase") or "").strip().lower()
            if ph and ph not in plan_by_phase:
                plan_by_phase[ph] = row

    cases: list[dict[str, Any]] = []
    if search_root.is_dir():
        phase_dirs = [
            (ph, search_root / ph)
            for ph in ("prefill", "decode")
            if (search_root / ph).is_dir()
        ]
        if phase_dirs:
            for ph, ph_dir in phase_dirs:
                cases.append(
                    _ingest_single_s4_trace_target(
                        ph_dir,
                        archetype=archetype,
                        phase=ph,
                        plan_case=plan_by_phase.get(ph),
                        timeout_s=timeout_s,
                    )
                )
            return {"capture_mode": capture_mode, "cases": cases}

    default_phase = "prefill" if "prefill" in plan_by_phase or not plan_by_phase else next(iter(plan_by_phase))
    cases.append(
        _ingest_single_s4_trace_target(
            search_root,
            archetype=archetype,
            phase=default_phase,
            plan_case=plan_by_phase.get(default_phase),
            timeout_s=timeout_s,
        )
    )
    return {"capture_mode": capture_mode, "cases": cases}


def _execute_stage4_capture_cmd(
    ctx: UnitContext,
    *,
    raw_cmd: str,
    archetype: str,
    capture_mode: str,
    plan_path: Path,
    plan_art: ArtifactRecord,
) -> tuple[Path | None, UnitExecutionResult | None]:
    """Execute a user-supplied Stage 4 capture command via `core.process.run_owned` with strict isolation."""
    slug = _safe_slug(archetype, default="arch")
    capture_dir = ctx.work_dir / f"s4_capture_{slug}"
    capture_dir.mkdir(parents=True, exist_ok=True)

    expanded = (
        str(raw_cmd)
        .replace("{output_dir}", str(capture_dir))
        .replace("{plan_path}", str(plan_path))
        .replace("{archetype}", archetype)
        .replace("{capture_mode}", capture_mode)
    )
    try:
        argv = shlex.split(expanded)
    except ValueError as exc:
        return None, UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="S4_CAPTURE_CMD_INVALID",
            message=f"Invalid --s4-capture-cmd syntax for {archetype}: {exc}",
            artifacts=(plan_art,),
            summary={"archetype": archetype, "capture_mode": capture_mode},
        )
    if not argv:
        return None, UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="S4_CAPTURE_CMD_INVALID",
            message=f"Empty --s4-capture-cmd for {archetype}.",
            artifacts=(plan_art,),
            summary={"archetype": archetype, "capture_mode": capture_mode},
        )

    env_overrides: dict[str, str] = {
        "MINDIE_S4_OUTPUT_DIR": str(capture_dir),
        "MINDIE_S4_PLAN_PATH": str(plan_path),
        "MINDIE_S4_ARCHETYPE": archetype,
        "MINDIE_S4_CAPTURE_MODE": capture_mode,
    }

    outer_s = float(ctx.unit_spec.outer_timeout_s or _STAGE4_OUTER_TIMEOUT_S)
    grace_s = float(ctx.unit_spec.cleanup_grace_s or _UNIT_CLEANUP_GRACE_S)
    inner_timeout_s = max(10.0, outer_s - grace_s)

    exec_argv = list(argv)
    uses_explicit_out = (
        "{output_dir}" in raw_cmd
        or "MINDIE_S4_OUTPUT_DIR" in raw_cmd
        or argv[0] == "msprof"
    )
    if capture_mode == "msprof" and not uses_explicit_out and shutil.which("msprof") is not None:
        pb = _import_profiler_bridge()
        cap_plan = pb.build_capture_command(
            "msprof",
            output_dir=capture_dir,
            command=argv,
            timeouts={
                "warmup_s": min(60.0, inner_timeout_s * 0.3),
                "capture_s": min(60.0, inner_timeout_s * 0.4),
                "export_s": min(60.0, inner_timeout_s * 0.25),
                "cleanup_grace_s": grace_s,
            },
        )
        exec_argv = list(cap_plan["argv"])
        env_overrides.update({str(k): str(v) for k, v in (cap_plan.get("env") or {}).items()})

    proc = run_owned(
        ProcessSpec(
            argv=tuple(exec_argv),
            deadline=Deadline.from_timeout(inner_timeout_s),
            cwd=ctx.work_dir,
            env_overrides=tuple(sorted(env_overrides.items())),
        )
    )
    if proc.timed_out or proc.exit_code != 0:
        raw_out = proc.stderr if proc.stderr else proc.stdout
        err_tail = raw_out.decode("utf-8", errors="replace").strip()[-400:]
        return None, UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_EXEC,
            error_code="S4_CAPTURE_CMD_FAILED",
            message=(
                f"Stage 4 capture command failed for {archetype} "
                f"(exit_code={proc.exit_code}, timed_out={proc.timed_out}): {err_tail}"
            ),
            artifacts=(plan_art,),
            summary={
                "archetype": archetype,
                "capture_mode": capture_mode,
                "exit_code": proc.exit_code,
                "timed_out": proc.timed_out,
            },
        )
    return capture_dir, None


def _execute_stage4_one_layer(
    ctx: UnitContext,
    *,
    stage_runner: CalibrationStageHandler | None,
    s4_capture_cmd_override: str | None = None,
    s4_trace_dir_override: str | None = None,
) -> UnitExecutionResult:
    """Execute Stage 4 (`one_layer_subgraph`): export timing-free probe plan & capture/ingest 1-layer alignment."""
    params = ctx.unit_spec.params
    if not bool(params.get("enabled", True)):
        reason = str(params.get("skip_reason") or "disabled_by_profile")
        return UnitExecutionResult(
            state=UnitState.SKIPPED,
            error_code="DISABLED_BY_PROFILE",
            message=f"Stage 4 (one_layer_subgraph) disabled by profile={params.get('profile')!r}.",
            summary={"reason": reason, "skipped": True},
        )

    supplied = s4_trace_dir_override or params.get("s4_trace_dir")
    if supplied and Path(supplied).suffix.casefold() == ".json":
        _extract_structured_s4_json(Path(supplied))
    units = _load_campaign_units_readonly(ctx.campaign_dir, ctx.campaign_id)
    env_doc = _load_stage1_env_from_units(units)["env"]
    resolved_sku = _resolve_calibration_sku(env_doc.get("sku"))
    env_fingerprint = _import_profiler_bridge().load_env_fingerprint()
    raw_framework = env_doc.get("framework_name")
    framework_name, _ = env_fingerprint.parse_framework_spec(raw_framework if isinstance(raw_framework, str) else None)
    if framework_name not in {*env_fingerprint.SUPPORTED_FRAMEWORKS, "absent"}:
        raise CalibrationBundleIntegrityError(
            "Stage 1 receipt contains an unresolved framework", error_code="INVALID_STAGE1_RECEIPT",
        )
    if not isinstance(raw_framework, str) or not raw_framework.strip():
        raise CalibrationBundleIntegrityError(
            "Stage 1 receipt is missing its framework identity", error_code="INVALID_STAGE1_RECEIPT",
        )
    mspti_available = bool(env_doc.get("mspti_available", False))
    capture_mode = "cann9_mspti_fast" if mspti_available else "msprof"
    archetype = str(params.get("archetype") or "dense_gqa").strip()
    model_input = _resolve_archetype_model_input(archetype, params.get("model_spec_or_id"))
    sim_stack = _resolve_sim_stack_for_probe(framework_name)

    try:
        sb = _require_sim_engine()
        raw_plan = sb.export_sim_one_layer_probe_plan(
            model_input,
            sku=resolved_sku,
            stack=sim_stack,
            batch_size=int(params.get("batch_size") or 1),
            input_len=int(params.get("input_len") or 2048),
            output_len=int(params.get("output_len") or 128),
        )
    except MindieCoreError as exc:
        if exc.error_code == "SIM_ENGINE_UNAVAILABLE":
            _LOGGER.info("Stage 4 skipped (mindie_sim unavailable): %s", exc)
            return UnitExecutionResult(
                state=UnitState.SKIPPED,
                error_code="PHASE_A_SIM_ABSENT",
                message=f"Stage 4 (one_layer_subgraph) skipped: mindie_sim unavailable ({exc}).",
                summary={"reason": "phase_a_sim_absent", "archetype": archetype, "skipped": True},
            )
        raise

    clean_plan = _verify_timing_free_probe_plan(raw_plan)
    slug = _safe_slug(archetype, default="arch")
    plan_path = ctx.work_dir / f"one_layer_probe_plan_{slug}.json"
    atomic_write_text(plan_path, json.dumps(clean_plan, indent=2, sort_keys=True) + "\n", mode=0o600)
    plan_art = ctx.register_artifact(
        name=f"one_layer_probe_plan_{slug}",
        path=plan_path,
        kind="one_layer_probe_plan",
        schema_version=ONE_LAYER_PROBE_SUMMARY_SCHEMA,
    )

    if stage_runner is not None:
        return _handle_stage4_payload(
            ctx,
            _dispatch_custom_stage_runner(stage_runner, ctx),
            archetype=archetype,
            sku=resolved_sku,
            framework_name=framework_name,
            capture_mode=capture_mode,
            probe_plan=clean_plan,
            plan_art=plan_art,
        )

    eff_capture_cmd = _normalize_s4_capture_cmd(
        s4_capture_cmd_override if s4_capture_cmd_override is not None else params.get("s4_capture_cmd")
    )
    eff_trace_dir = _normalize_s4_trace_dir(
        s4_trace_dir_override if s4_trace_dir_override is not None else params.get("s4_trace_dir")
    )
    outer_s = float(ctx.unit_spec.outer_timeout_s or _STAGE4_OUTER_TIMEOUT_S)
    grace_s = float(ctx.unit_spec.cleanup_grace_s or _UNIT_CLEANUP_GRACE_S)
    ingest_timeout_s = max(10.0, min(60.0, outer_s - grace_s))

    # Default real capture path when --s4-capture-cmd is supplied.
    if eff_capture_cmd is not None:
        captured_dir, err_res = _execute_stage4_capture_cmd(
            ctx,
            raw_cmd=eff_capture_cmd,
            archetype=archetype,
            capture_mode=capture_mode,
            plan_path=plan_path,
            plan_art=plan_art,
        )
        if err_res is not None:
            return err_res
        ingest_target = captured_dir
        if (
            ingest_target is not None
            and not any(ingest_target.iterdir())
            and eff_trace_dir is not None
        ):
            ingest_target = Path(eff_trace_dir)
        assert ingest_target is not None
        try:
            ingested = _ingest_stage4_trace_dir(
                ingest_target,
                archetype=archetype,
                capture_mode=capture_mode,
                probe_plan=clean_plan,
                timeout_s=ingest_timeout_s,
            )
        except TimeoutError:
            raise
        except CalibrationBundleIntegrityError:
            raise
        except (OSError, ValueError, MindieCoreError) as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="S4_TRACE_INGEST_FAILED",
                message=f"Stage 4 capture succeeded but trace ingestion failed for {archetype}: {exc}",
                artifacts=(plan_art,),
                summary={"archetype": archetype, "capture_mode": capture_mode, "probe_plan_id": clean_plan.get("plan_id")},
            )
        return _handle_stage4_payload(
            ctx,
            ingested,
            archetype=archetype,
            sku=resolved_sku,
            framework_name=framework_name,
            capture_mode=capture_mode,
            probe_plan=clean_plan,
            plan_art=plan_art,
        )

    # Default trace-ingestion path when --s4-trace-dir is supplied.
    if eff_trace_dir is not None:
        trace_path = Path(eff_trace_dir)
        if not trace_path.exists():
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="S4_TRACE_DIR_NOT_FOUND",
                message=f"Stage 4 --s4-trace-dir does not exist: {trace_path}",
                artifacts=(plan_art,),
                summary={"archetype": archetype, "capture_mode": capture_mode, "probe_plan_id": clean_plan.get("plan_id")},
            )
        try:
            ingested = _ingest_stage4_trace_dir(
                trace_path,
                archetype=archetype,
                capture_mode=capture_mode,
                probe_plan=clean_plan,
                timeout_s=ingest_timeout_s,
            )
        except TimeoutError:
            raise
        except CalibrationBundleIntegrityError:
            raise
        except (OSError, ValueError, MindieCoreError) as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="S4_TRACE_INGEST_FAILED",
                message=f"Stage 4 trace ingestion failed for {archetype} ({trace_path}): {exc}",
                artifacts=(plan_art,),
                summary={"archetype": archetype, "capture_mode": capture_mode, "probe_plan_id": clean_plan.get("plan_id")},
            )
        return _handle_stage4_payload(
            ctx,
            ingested,
            archetype=archetype,
            sku=resolved_sku,
            framework_name=framework_name,
            capture_mode=capture_mode,
            probe_plan=clean_plan,
            plan_art=plan_art,
        )

    # Stock standard/full profile without an explicit --with-1layer demand and without a workload/trace:
    # export the timing-free probe plan and cleanly degrade Stage 4 so S1-S3 + S5 complete cleanly.
    if not bool(params.get("with_1layer_explicit", False)):
        return UnitExecutionResult(
            state=UnitState.SKIPPED,
            error_code="S4_1LAYER_WORKLOAD_NOT_PROVIDED",
            message=(
                f"Stage 4 (one_layer_subgraph) degraded for {archetype}: no 1-layer capture command or trace directory "
                f"provided (timing-free probe plan exported to {plan_path}; pass --s4-capture-cmd or --s4-trace-dir)."
            ),
            artifacts=(plan_art,),
            summary={
                "archetype": archetype,
                "capture_mode": capture_mode,
                "probe_plan_id": clean_plan.get("plan_id"),
                "status": "DEGRADED",
                "degraded": True,
                "reason": "s4_1layer_workload_not_provided",
                "degraded_reason": "s4_1layer_workload_not_provided",
                "skipped": True,
            },
        )

    # Explicit --with-1layer requested with no runner/cmd/trace-dir: fail honestly (never fabricate timings!).
    if not _import_profiler_bridge().local_npu_runtime_available():
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_ABI,
            error_code="TORCH_NPU_UNAVAILABLE",
            message=(
                f"Cannot execute live 1-layer subgraph capture for {archetype}: "
                f"torch_npu is not installed in this environment (timing-free probe plan exported to {plan_path}; "
                f"pass --s4-trace-dir to ingest an existing trace)."
            ),
            artifacts=(plan_art,),
            summary={
                "archetype": archetype,
                "capture_mode": capture_mode,
                "probe_plan_id": clean_plan.get("plan_id"),
                "quarantined": True,
            },
        )

    return UnitExecutionResult(
        state=UnitState.FAILED_TERMINAL,
        failure_class=FailureClass.TERMINAL_CONFIG,
        error_code="ONE_LAYER_CAPTURE_RUNNER_REQUIRED",
        message=(
            f"Timing-free 1-layer probe plan for {archetype} exported to {plan_path}; "
            f"pass --s4-capture-cmd <cmd> or --s4-trace-dir <dir> (or supply a capture runner)."
        ),
        artifacts=(plan_art,),
        summary={
            "archetype": archetype,
            "capture_mode": capture_mode,
            "probe_plan_id": clean_plan.get("plan_id"),
        },
    )


def _format_regression_flags(raw_flags: Any) -> tuple[str, ...]:
    formatted: list[str] = []
    if not isinstance(raw_flags, Sequence) or isinstance(raw_flags, (str, bytes)):
        return ()
    for item in raw_flags:
        if isinstance(item, Mapping):
            fam = str(item.get("family") or "unknown")
            mape = _safe_finite_float(item.get("mape_pct"))
            bias = _safe_finite_float(item.get("signed_bias_pct"))
            max_diff = _safe_finite_float(item.get("max_abs_diff_us"))
            parts = [fam]
            if mape is not None:
                parts.append(f"mape={mape:.2f}%")
            if bias is not None:
                parts.append(f"bias={bias:+.2f}%")
            if max_diff is not None:
                parts.append(f"max_diff_us={max_diff:.2f}")
            formatted.append(":".join(parts))
        elif item is not None:
            text = str(item).strip()
            if text:
                formatted.append(text)
    return tuple(formatted)


def _extract_compared_families(sim_alignment: Mapping[str, Any]) -> list[str]:
    """Return ONLY families backed by actual matched baseline comparisons (sample_count > 0 & finite bias)."""
    sample_count = int(sim_alignment.get("sample_count") or 0)
    if sample_count <= 0:
        return []
    family_parity = (
        sim_alignment.get("family_parity")
        if isinstance(sim_alignment.get("family_parity"), Mapping)
        else {}
    )
    raw_covered = [str(f).strip() for f in (sim_alignment.get("covered_families") or ()) if str(f).strip()]
    if family_parity:
        compared: list[str] = []
        seen: set[str] = set()
        for fam in (*raw_covered, *sorted(str(k) for k in family_parity)):
            if fam in seen:
                continue
            st = family_parity.get(fam)
            if (
                isinstance(st, Mapping)
                and int(st.get("sample_count") or 0) > 0
                and _safe_finite_float(st.get("signed_bias_pct")) is not None
            ):
                seen.add(fam)
                compared.append(fam)
        return sorted(compared)
    # No per-family parity table: only trust covered_families if overall comparison stats are finite & non-empty.
    if _safe_finite_float(sim_alignment.get("overall_bias_pct")) is not None or _safe_finite_float(
        sim_alignment.get("overall_mape_pct")
    ) is not None:
        return sorted(dict.fromkeys(raw_covered))
    return []


def _collect_stage4_cases_from_unit(urow: Mapping[str, Any]) -> tuple[list[str], set[str], list[dict[str, Any]]]:
    archetypes: list[str] = []
    capture_modes: set[str] = set()
    cases: list[dict[str, Any]] = []
    u_sum = json.loads(str(urow.get("result_summary_json") or "{}"))
    for art in urow.get("artifacts") or ():
        if art.get("kind") != "one_layer_alignment":
            continue
        art_p = Path(str(art["path"]))
        if not art_p.is_file():
            continue
        try:
            doc = json.loads(art_p.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Skipping unreadable Stage 4 artifact %s: %s", art_p, exc)
            continue
        if not isinstance(doc, Mapping):
            continue
        arch_label = str(doc.get("archetype") or u_sum.get("archetype") or "default")
        if arch_label not in archetypes:
            archetypes.append(arch_label)
        cm = str(doc.get("capture_mode") or "").strip()
        if cm:
            capture_modes.add(cm)
        for case_row in doc.get("cases") or ():
            if isinstance(case_row, Mapping):
                cases.append(dict(case_row))
    return archetypes, capture_modes, cases


def _collect_empirical_artifacts_from_units(
    units: Sequence[Mapping[str, Any]], env: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, list[int]], list[dict[str, Any]], int]:
    l0_rows_by_family: dict[str, list[dict[str, Any]]] = {}
    all_hccl_samples: list[dict[str, Any]] = []
    tier_ranks: dict[str, list[int]] = {}
    observed_subgraphs: list[dict[str, Any]] = []
    empirical_succeeded = 0

    for urow in units:
        if str(urow.get("state")) != UnitState.SUCCEEDED.value:
            continue
        sid = str(urow.get("stage_id"))
        u_params = json.loads(str(urow.get("params_canonical_json") or "{}"))
        if sid == "l0_curves":
            empirical_succeeded += 1
            fam = str(u_params.get("op_family") or "")
            if not fam:
                continue
            for art in urow.get("artifacts") or ():
                if art.get("kind") == "l0_curve" and Path(str(art["path"])).is_file():
                    l0_rows_by_family.setdefault(fam, []).extend(_iter_calibration_rows(Path(str(art["path"]))))
        elif sid == "hccl_fabric":
            empirical_succeeded += 1
            tier = str(u_params.get("tier") or "")
            for art in urow.get("artifacts") or ():
                if art.get("kind") != "hccl_samples" or not Path(str(art["path"])).is_file():
                    continue
                for row in _iter_calibration_rows(Path(str(art["path"]))):
                    _require_acquisition_environment(env, row)
                    all_hccl_samples.append(row)
                    if isinstance(row.get("group_ranks"), list) and tier:
                        tier_ranks[tier] = [int(r) for r in row["group_ranks"]]
        elif sid == "one_layer_subgraph":
            empirical_succeeded += 1
            _, _, s4_cases = _collect_stage4_cases_from_unit(urow)
            observed_subgraphs.extend(s4_cases)
    return l0_rows_by_family, all_hccl_samples, tier_ranks, observed_subgraphs, empirical_succeeded


def _stage_live_primitive_fit(
    units: Sequence[Mapping[str, Any]], destination: Path, *,
    campaign_id: str, env: Mapping[str, Any],
) -> CalibrationBundleCustody | None:
    from mindie_agent.integrations.sim_adapter import stage_primitive_fit

    captures = []
    for unit in units:
        if unit.get("state") != UnitState.SUCCEEDED.value:
            continue
        for member in unit.get("artifacts", ()):
            if member.get("kind") != "primitive_fit_capture":
                continue
            capture, digest = _read_fit_capture(Path(member["path"]))
            if digest != member["sha256"]:
                raise CalibrationBundleIntegrityError("Live fit capture digest differs from the ledger")
            _require_acquisition_environment(env, capture["environment"])
            if capture["environment"]["sku"] != env["sku"]:
                raise CalibrationBundleIntegrityError(
                    "Primitive fit capture SKU differs from the probed environment.",
                    error_code="CALIBRATION_ENVIRONMENT_CHANGED",
                )
            capture["archive_sha256"] = member["sha256"]
            captures.append(capture)
    if not captures:
        return None
    return stage_primitive_fit(captures, destination, campaign_id=campaign_id)


def _fit_bundle_artifact(units: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return next((
        artifact for unit in units if unit["state"] == UnitState.SUCCEEDED
        for artifact in unit.get("artifacts", ())
        if artifact["kind"] == "primitive_fit_bundle" and not artifact["quarantined"]
    ), None)


def _build_staged_empirical_bundle_for_reconcile(
    work_dir: Path,
    *,
    campaign_id: str,
    units: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Materialize a self-contained empirical snapshot in work_dir for pure-CPU Stage 5 reconcile."""
    if fitted := _fit_bundle_artifact(units):
        fit_path = Path(fitted["path"])
        bundle = load_calibration_bundle(fit_path)
        observed_subgraphs = [
            row for unit in units if unit["stage_id"] == "one_layer_subgraph"
            and unit["state"] == UnitState.SUCCEEDED for row in _collect_stage4_cases_from_unit(unit)[2]
        ]
        _require_disjoint_capture_sources(
            _sealed_fit_source_hashes(json.loads(fit_path.read_bytes())), observed_subgraphs,
        )
        return {
            "bundle_json_path": fit_path, "sku": bundle.target_stack["sku"],
            "observed_subgraphs": observed_subgraphs,
            "overlay_refs": dict(bundle.sim_alignment.overlay_refs),
        }
    s1_payload = _load_stage1_env_from_units(units)
    env_doc = dict(s1_payload.get("env") or {})
    _validate_l0_acquisitions(units, env_doc)
    env_fp_mod = _import_profiler_bridge().load_env_fingerprint()
    sku = _resolve_calibration_sku(env_doc.get("sku"))
    soc_arch = str(env_doc.get("soc_arch") or env_fp_mod.infer_soc_arch(sku))
    env_fp_id = str(env_doc.get("env_fingerprint_id") or env_fp_mod.compute_env_fingerprint_id(env_doc))
    stack_fp = str(env_doc.get("stack_fingerprint") or env_fp_mod.compute_stack_fingerprint(env_doc))

    l0_rows_by_family, all_hccl_samples, tier_ranks, observed_subgraphs, empirical_succeeded = (
        _collect_empirical_artifacts_from_units(units, env_doc)
    )
    if empirical_succeeded == 0:
        return None
    _reject_calibration_predictions({"l0": l0_rows_by_family, "hccl": all_hccl_samples, "subgraphs": observed_subgraphs})

    fit_dir = work_dir / "primitive_fit"
    custody = _stage_live_primitive_fit(
        units, fit_dir, campaign_id=campaign_id, env={**env_doc, "sku": sku, "env_fingerprint_id": env_fp_id},
    )
    if custody is not None:
        fit_path = fit_dir / _FIT_BUNDLE_NAME
        manifest = load_calibration_bundle(fit_path)
        _require_disjoint_capture_sources(
            _sealed_fit_source_hashes(json.loads(fit_path.read_bytes())), observed_subgraphs,
        )
        return {
            "bundle_json_path": fit_path, "sku": sku, "observed_subgraphs": observed_subgraphs,
            "overlay_refs": dict(manifest.sim_alignment.overlay_refs),
            "fit_members": (fit_path, *(member.resolved_path for member in custody.verified_members)),
        }

    stage_root = work_dir / "reconcile_input"
    (stage_root / "curves").mkdir(parents=True, exist_ok=True)
    l0_families_meta: dict[str, dict[str, Any]] = {}
    for fam, rows in sorted(l0_rows_by_family.items()):
        rel = f"curves/l0_{fam}.jsonl"
        atomic_write_text(stage_root / rel, "".join(canonical_bytes(r).decode("ascii") + "\n" for r in rows), mode=0o600)
        l0_families_meta[fam] = {
            "artifact": rel,
            "qualified": sum(1 for r in rows if _is_l0_row_qualified(r)),
        }

    fitted_profile, hccl_summary, _ = _fit_hccl_summary_and_profile(
        samples=all_hccl_samples,
        sku=sku,
        env_fp_id=env_fp_id,
        tier_ranks=tier_ranks,
    )
    fabric_path = None
    if fitted_profile.get("usable_for_link_override") is True:
        fabric_path = "curves/hccl_profile.json"
        fitted_profile.update(driver_version=env_doc.get("driver_version"), cann_version=env_doc.get("cann_version"))
        atomic_write_text(
            stage_root / fabric_path, json.dumps(fitted_profile, indent=2, sort_keys=True) + "\n", mode=0o600,
        )
    covered_fams = sorted(l0_families_meta.keys())
    if hccl_summary and "hccl" not in covered_fams:
        covered_fams.append("hccl")
    member_paths = [entry["artifact"] for entry in l0_families_meta.values()]
    if fabric_path:
        member_paths.append(fabric_path)
    overlay_refs = {
        "primitives_overlay_dir": None,
        "fabric_profile": fabric_path,
    }
    bundle_doc = {
        "schema": CALIBRATION_BUNDLE_SCHEMA,
        "schema_version": CALIBRATION_BUNDLE_SCHEMA,
        "bundle_version": 1,
        "phase": "phase_a_empirical",
        "bundle_tier": "phase_a_empirical",
        "stack_fingerprint": stack_fp,
        "env_fingerprint_id": env_fp_id,
        "campaign_id": campaign_id,
        "target_stack": {
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": env_doc.get("driver_version"),
            "cann_version": env_doc.get("cann_version"),
        },
        "empirical_summary": {
            "l0_families": l0_families_meta,
            "hccl_summary": hccl_summary,
        },
        "sim_alignment": {
            "present": False,
            "covered_families": covered_fams,
            "overlay_refs": overlay_refs,
        },
        "artifacts": [
            {"path": path, "sha256": sha256_file_with_size(stage_root / path)[0]}
            for path in member_paths
        ],
    }
    bundle_doc["bundle_sha256"] = canonical_bundle_sha256(bundle_doc)
    bundle_json_path = stage_root / "calibration_bundle.v1.json"
    atomic_write_text(bundle_json_path, json.dumps(bundle_doc, indent=2, sort_keys=True) + "\n", mode=0o600)
    return {
        "bundle_json_path": bundle_json_path,
        "sku": sku,
        "observed_subgraphs": observed_subgraphs,
        "overlay_refs": overlay_refs,
    }


def _handle_stage5_payload(
    ctx: UnitContext,
    payload: Mapping[str, Any],
    *,
    sku: str,
    overlay_refs: Mapping[str, str | None],
    require_sim_alignment: bool = False,
) -> UnitExecutionResult:
    abi_portable = _import_profiler_bridge().load_abi_portable()
    sim_align_raw = payload.get("sim_alignment")
    if not isinstance(sim_align_raw, Mapping) or type(sim_align_raw.get("present")) is not bool:
        raise CalibrationBundleIntegrityError(
            "Stage 5 evidence lacks an explicit alignment verdict", error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
        )
    resolved_sku = _resolve_calibration_sku(payload.get("sku"))
    if resolved_sku != _resolve_calibration_sku(sku):
        raise CalibrationSkuMismatchError(resolved_sku, sku)
    formatted_flags = _format_regression_flags(sim_align_raw.get("regression_flags"))
    sample_count = sim_align_raw.get("sample_count")
    if type(sample_count) is not int or sample_count < 0:
        raise CalibrationBundleIntegrityError(
            "Stage 5 evidence lacks a valid sample count", error_code="INVALID_CALIBRATION_STAGE_EVIDENCE",
        )
    raw_present = sim_align_raw.get("present") is True
    compared_families = _extract_compared_families(sim_align_raw)
    baseline_fallback = [
        str(x) for x in (sim_align_raw.get("baseline_fallback_families") or ())
    ]
    family_parity = dict(sim_align_raw.get("family_parity") or {})
    subgraph_parity = (
        dict(sim_align_raw["subgraph_parity"])
        if isinstance(sim_align_raw.get("subgraph_parity"), Mapping)
        else None
    )

    eff_require_alignment = bool(
        require_sim_alignment or ctx.unit_spec.params.get("require_sim_alignment", False)
    )
    has_real_alignment = raw_present and sample_count > 0 and bool(compared_families)

    if not has_real_alignment:
        if eff_require_alignment:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="ZERO_MATCHED_SIM_COMPARISONS",
                message=(
                    "Stage 5 (sim_reconcile) failed (--require-sim-alignment): "
                    f"zero matched simulator baseline comparisons available (sample_count={sample_count})."
                ),
                summary={
                    "status": "FAILED",
                    "phase": "phase_a_empirical",
                    "reason": "zero_matched_sim_comparisons",
                    "sample_count": sample_count,
                    "covered_families": [],
                    "sim_aligned": False,
                },
            )
        degraded_align: dict[str, Any] = {
            "present": False,
            "phase": "phase_a_empirical",
            "baseline_id": None,
            "sample_count": 0,
            "overall_mape_pct": None,
            "overall_p90_ape_pct": None,
            "overall_bias_pct": None,
            "covered_families": [],
            "baseline_fallback_families": baseline_fallback,
            "family_parity": family_parity,
            "regression_flags": [],
            "subgraph_parity": subgraph_parity,
            "holdout_comparisons": sim_align_raw.get("holdout_comparisons", []),
            "overlay_refs": dict(overlay_refs),
        }
        reconcile_degraded = {
            "schema": str(payload.get("schema") or "mindie-sim.calibration-reconciliation/1"),
            "phase": "phase_a_empirical",
            "bundle_tier": "phase_a_empirical",
            "provenance": "user-calibrated-empirical",
            "sku": resolved_sku,
            "model_id": payload.get("model_id"),
            "degraded_reason": "zero_matched_sim_comparisons",
            "sim_alignment": degraded_align,
            "warnings": [
                *(str(w) for w in (payload.get("warnings") or ())),
                "zero_matched_sim_comparisons: staying at phase_a_empirical",
            ],
        }
        clean_reconcile = abi_portable.portable_receipt(reconcile_degraded)
        rec_path = ctx.work_dir / "sim_reconcile_result.json"
        atomic_write_text(rec_path, json.dumps(clean_reconcile, indent=2, sort_keys=True) + "\n", mode=0o600)
        rec_art = ctx.register_artifact(
            name="sim_reconcile_result",
            path=rec_path,
            kind="sim_reconcile_result",
            schema_version=clean_reconcile["schema"],
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(rec_art,),
            message=(
                "Stage 5 (sim_reconcile) degraded to phase_a_empirical: "
                "zero matched simulator baseline comparisons."
            ),
            summary={
                "phase": "phase_a_empirical",
                "status": "DEGRADED",
                "reason": "zero_matched_sim_comparisons",
                "degraded_reason": "zero_matched_sim_comparisons",
                "sample_count": 0,
                "covered_families": [],
                "sim_aligned": False,
                "regression_count": 0,
            },
        )

    normalized_align: dict[str, Any] = {
        "present": True,
        "phase": "phase_b_sim_aligned",
        "baseline_id": str(sim_align_raw.get("baseline_id") or f"sim-builtin:{resolved_sku}"),
        "sample_count": sample_count,
        "overall_mape_pct": _safe_finite_float(sim_align_raw.get("overall_mape_pct")),
        "overall_p90_ape_pct": _safe_finite_float(sim_align_raw.get("overall_p90_ape_pct")),
        "overall_bias_pct": _safe_finite_float(sim_align_raw.get("overall_bias_pct")),
        "covered_families": compared_families,
        "baseline_fallback_families": baseline_fallback,
        "family_parity": family_parity,
        "regression_flags": list(formatted_flags),
        "subgraph_parity": subgraph_parity,
        "holdout_comparisons": sim_align_raw.get("holdout_comparisons", []),
        "overlay_refs": dict(overlay_refs),
    }

    reconcile_record = {
        "schema": str(payload.get("schema") or "mindie-sim.calibration-reconciliation/1"),
        "phase": "phase_b_sim_aligned",
        "bundle_tier": "phase_b_sim_aligned",
        "provenance": "user-calibrated-sim-aligned",
        "sku": resolved_sku,
        "model_id": payload.get("model_id"),
        "sim_alignment": normalized_align,
        "warnings": [str(w) for w in (payload.get("warnings") or ())],
    }
    clean_reconcile = abi_portable.portable_receipt(reconcile_record)
    rec_path = ctx.work_dir / "sim_reconcile_result.json"
    atomic_write_text(rec_path, json.dumps(clean_reconcile, indent=2, sort_keys=True) + "\n", mode=0o600)
    rec_art = ctx.register_artifact(
        name="sim_reconcile_result",
        path=rec_path,
        kind="sim_reconcile_result",
        schema_version=clean_reconcile["schema"],
    )

    return UnitExecutionResult(
        state=UnitState.SUCCEEDED,
        artifacts=(rec_art,),
        summary={
            "phase": "phase_b_sim_aligned",
            "status": "SUCCEEDED",
            "baseline_id": normalized_align["baseline_id"],
            "sample_count": sample_count,
            "overall_mape_pct": normalized_align["overall_mape_pct"],
            "overall_p90_ape_pct": normalized_align["overall_p90_ape_pct"],
            "covered_families": normalized_align["covered_families"],
            "sim_aligned": True,
            "regression_count": len(formatted_flags),
        },
    )


def _execute_stage5_sim_reconcile(
    ctx: UnitContext,
    *,
    stage_runner: CalibrationStageHandler | None,
    require_sim_alignment_override: bool = False,
) -> UnitExecutionResult:
    """Execute pure-CPU Stage 5 (`sim_reconcile`, DEV-ZERO-CTX) via lazy sim_bridge."""
    require_alignment = (
        require_sim_alignment_override or ctx.unit_spec.params.get("require_sim_alignment") is True
    )
    units = _load_campaign_units_readonly(ctx.campaign_dir, ctx.campaign_id)
    staged = _build_staged_empirical_bundle_for_reconcile(
        ctx.work_dir, campaign_id=ctx.campaign_id, units=units,
    )
    if staged is None:
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL if require_alignment else UnitState.SKIPPED,
            failure_class=FailureClass.TERMINAL_CONFIG if require_alignment else None,
            error_code="NO_EMPIRICAL_DATA",
            message="Stage 5 (sim_reconcile) requires empirical S2/S3/S4 calibration data.",
        )

    sku = str(staged["sku"])
    if stage_runner is not None:
        reconciled = _dispatch_custom_stage_runner(stage_runner, ctx)
        _reject_calibration_predictions(reconciled)
    else:
        try:
            sb = _require_sim_engine()
        except MindieCoreError as exc:
            if exc.error_code != "SIM_ENGINE_UNAVAILABLE":
                raise
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL if require_alignment else UnitState.SKIPPED,
                failure_class=FailureClass.TERMINAL_CONFIG if require_alignment else None,
                error_code="SIM_ENGINE_UNAVAILABLE" if require_alignment else "PHASE_A_SIM_ABSENT",
                message=str(exc),
            )
        reconciled = sb.reconcile_sim_calibration_bundle(
            staged["bundle_json_path"],
            model_spec_or_id=ctx.unit_spec.params.get("model_spec_or_id"),
            sku=sku,
            observed_subgraphs=staged["observed_subgraphs"] or None,
        )

    result = _handle_stage5_payload(
        ctx, reconciled, sku=sku, overlay_refs=staged["overlay_refs"], require_sim_alignment=require_alignment,
    )
    receipts = []
    if result.state is UnitState.SUCCEEDED:
        for digest, receipt in sorted(reconciled.get("holdout_receipts", {}).items()):
            canonical = json.dumps(receipt["canonical_receipt"], sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, allow_nan=False).encode("utf-8")
            if hashlib.sha256(canonical).hexdigest() != digest:
                raise CalibrationBundleIntegrityError("Simulator holdout receipt digest mismatch")
            encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                 allow_nan=False).encode("utf-8")
            path = ctx.work_dir / f"{digest}.json"
            atomic_write_bytes(path, encoded, mode=0o600)
            receipts.append(ctx.register_artifact(path.name, path, kind="sim_origin_receipt"))
    fit_artifacts = tuple(
        ctx.register_artifact(
            path.name, path, kind="primitive_fit_bundle" if path.name == _FIT_BUNDLE_NAME else "primitive_fit_member",
            schema_version=_FIT_BUNDLE_SCHEMA if path.name == _FIT_BUNDLE_NAME else "mindie-artifact/1",
        )
        for path in staged.get("fit_members", ())
    )
    return replace(result, artifacts=(*result.artifacts, *receipts, *fit_artifacts))


def _make_calibrate_executor(
    spec: CampaignSpec,
    *,
    stage_runner: CalibrationStageRunner | None = None,
    s4_capture_cmd_override: str | None = None,
    s4_trace_dir_override: str | None = None,
    require_sim_alignment_override: bool = False,
    remote_runner: Any | None = None,
    lease_lifecycle: _CalibrateLeaseLifecycle | None = None,
) -> Callable[[UnitContext], UnitExecutionResult]:
    baseline_clock: list[float | None] = [None]
    nominal_clock: list[float | None] = [None]

    def _classify_exception(exc: Exception, stage_id: str, params: Mapping[str, Any]) -> UnitExecutionResult:
        text = str(exc)
        if isinstance(exc, PreconditionError):
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=exc.error_code,
                message=text,
            )
        low = text.lower()
        if isinstance(exc, MemoryError) or "out of memory" in low or "oom" in low:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_OOM,
                error_code="CASE_OOM_QUARANTINED",
                message=f"Isolated OOM in {stage_id}: {text}",
                summary={"op_family": params.get("op_family"), "quarantined": True, "over_budget_cases": 1},
            )
        if "abi" in low or "unmodeled" in low or "unsupported" in low:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_ABI,
                error_code="ABI_UNSUPPORTED",
                message=f"Isolated ABI incompatibility in {stage_id}: {text}",
                summary={"op_family": params.get("op_family"), "quarantined": True, "abi_unsupported_cases": 1},
            )
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code=type(exc).__name__,
            message=text,
        )

    def _handle_stage1_payload(ctx: UnitContext, payload: Mapping[str, Any]) -> UnitExecutionResult:
        abi_portable = _import_profiler_bridge().load_abi_portable()
        params = ctx.unit_spec.params
        env_raw = payload.get("env")
        if not isinstance(env_raw, Mapping) or any(
            not isinstance(env_raw.get(key), str) or not env_raw[key].strip()
            for key in ("sku", "soc_arch", "env_fingerprint_id", "stack_fingerprint")
        ):
            raise CalibrationBundleIntegrityError(
                "Stage 1 evidence lacks environment identity", error_code="INVALID_STAGE1_RECEIPT",
            )
        env_doc = dict(env_raw)
        hardware = None if env_doc["sku"] == "unknown" else _calibration_hardware(env_doc["sku"])
        if hardware is not None:
            if env_doc["soc_arch"] != hardware.arch:
                raise CalibrationBundleIntegrityError("Environment SKU and architecture disagree")
            env_doc["sku"] = hardware.sku

        mismatch = _check_declared_stack_alignment(
            env_doc,
            declared_sku=str(params.get("sku") or "auto"),
            declared_cann=str(params.get("cann") or "auto"),
            allow_declared_mismatch=bool(params.get("allow_declared_mismatch", False)),
        )
        if mismatch is not None:
            err_code, err_msg = mismatch
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=err_code,
                message=err_msg,
            )

        obs_clk = env_doc.get("observed_clock_mhz")
        nom_clk = env_doc.get("nominal_clock_mhz")
        if isinstance(obs_clk, (int, float)) and not isinstance(obs_clk, bool) and math.isfinite(float(obs_clk)):
            baseline_clock[0] = float(obs_clk)
        if isinstance(nom_clk, (int, float)) and not isinstance(nom_clk, bool) and math.isfinite(float(nom_clk)):
            nominal_clock[0] = float(nom_clk)

        record = {
            "schema": "mindie-calibrate-env-abi/1",
            "env": env_doc,
            "abi_summary": dict(payload.get("abi_summary") or {}),
            "topology": {
                "sku": hardware.sku, "soc_arch": hardware.arch, "dies_per_package": hardware.dies_per_package,
                "memory_bytes": hardware.memory_bytes, "topology_preset": hardware.topology_preset,
                "hbm_bytes_per_s": hardware.hbm_bytes_per_s, "vector_ops_per_s": hardware.vector_ops_per_s,
                "compute_peaks": dict(hardware.compute_peaks), "l2_bytes_per_die": hardware.l2_bytes_per_die,
            } if hardware is not None else {"sku": "unknown", "availability": "unresolved"},
            "declared": {
                "framework": params.get("framework"),
                "cann": params.get("cann"),
                "sku": params.get("sku"),
                "profile": params.get("profile"),
            },
        }
        scrubbed = abi_portable.portable_receipt(record)
        out_path = ctx.work_dir / "env_abi.json"
        atomic_write_text(out_path, json.dumps(scrubbed, indent=2, sort_keys=True) + "\n", mode=0o600)
        art = ctx.register_artifact(
            name="env_abi",
            path=out_path,
            kind="env_abi",
            schema_version="mindie-calibrate-env-abi/1",
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={
                "sku": scrubbed["env"].get("sku"),
                "soc_arch": scrubbed["env"].get("soc_arch"),
                "env_fingerprint_id": scrubbed["env"].get("env_fingerprint_id"),
                "stack_fingerprint": scrubbed["env"].get("stack_fingerprint"),
            },
        )

    def _handle_stage2_payload(ctx: UnitContext, payload: Mapping[str, Any]) -> UnitExecutionResult:
        env_fp_mod = _import_profiler_bridge().load_env_fingerprint()
        abi_portable = _import_profiler_bridge().load_abi_portable()
        params = ctx.unit_spec.params
        family = str(payload.get("op_family") or params["op_family"])
        dtype = str(payload.get("dtype") or params["dtype"])
        mode = str(payload.get("capture_mode") or params["capture_mode"])

        obs_clk = payload.get("observed_clock_mhz")
        nom_clk = payload.get("nominal_clock_mhz") or nominal_clock[0]
        base_clk = baseline_clock[0]
        if obs_clk is not None:
            ok, reason = env_fp_mod.validate_clock_band(
                float(obs_clk),
                nominal_clock_mhz=float(nom_clk) if nom_clk is not None else None,
                baseline_clock_mhz=float(base_clk) if base_clk is not None else None,
            )
            if not ok:
                return UnitExecutionResult(
                    state=UnitState.FAILED_RETRYABLE,
                    failure_class=FailureClass.RETRYABLE_TRANSIENT,
                    error_code="THERMAL_CLOCK_GUARD_REJECTED",
                    message=f"Thermal/clock band rejected {family}/{dtype}/{mode}: {reason}",
                    thermal_valid=False,
                    summary={"op_family": family, "dtype": dtype, "capture_mode": mode, "clock_reject": reason},
                )

        scrubbed_rows = [
            abi_portable.portable_receipt(dict(row))
            for row in payload.get("observations") or ()
            if isinstance(row, Mapping)
        ]
        _validate_l0_capture(ctx, payload, scrubbed_rows)
        qualified_cnt = sum(1 for row in scrubbed_rows if _is_l0_row_qualified(row))
        abi_unsup_cnt = int(
            payload.get(
                "abi_unsupported_cases",
                sum(1 for r in scrubbed_rows if r.get("status") in {"abi_unsupported", "abi_rejected"}),
            )
        )
        over_budget_cnt = int(
            payload.get(
                "over_budget_cases",
                sum(1 for r in scrubbed_rows if r.get("status") == "over_budget"),
            )
        )
        blocked_cnt = int(
            payload.get(
                "blocked_cases",
                sum(1 for r in scrubbed_rows if r.get("status") in {"blocked", "skipped"}),
            )
        )
        if qualified_cnt <= 0:
            is_oom = over_budget_cnt > 0 and abi_unsup_cnt == 0
            is_abi_or_blocked = abi_unsup_cnt > 0 or blocked_cnt > 0
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL if (is_oom or is_abi_or_blocked) else UnitState.FAILED_RETRYABLE,
                failure_class=(
                    FailureClass.TERMINAL_OOM
                    if is_oom
                    else (FailureClass.TERMINAL_ABI if is_abi_or_blocked else FailureClass.RETRYABLE_TRANSIENT)
                ),
                error_code=(
                    "CASE_OOM_QUARANTINED"
                    if is_oom
                    else ("L0_ALL_CASES_BLOCKED_OR_UNQUALIFIED" if is_abi_or_blocked else "L0_ZERO_QUALIFIED_CASES")
                ),
                message=(
                    f"L0 calibration for {family}/{dtype}/{mode} yielded 0 qualified cases "
                    f"(blocked={blocked_cnt}, abi_unsupported={abi_unsup_cnt}, over_budget={over_budget_cnt})."
                ),
                thermal_valid=True,
                summary={
                    "op_family": family,
                    "dtype": dtype,
                    "capture_mode": mode,
                    "qualified_cases": 0,
                    "blocked_cases": blocked_cnt,
                    "abi_unsupported_cases": abi_unsup_cnt,
                    "over_budget_cases": over_budget_cnt,
                    "quarantined": True,
                },
            )

        out_path = ctx.work_dir / f"l0_{family}_{dtype}_{mode}.jsonl"
        lines = "".join(canonical_bytes(row).decode("ascii") + "\n" for row in scrubbed_rows)
        atomic_write_text(out_path, lines, mode=0o600)
        art = ctx.register_artifact(
            name=f"l0_{family}_{dtype}_{mode}",
            path=out_path,
            kind="l0_curve",
            schema_version="mindie-bench-observation/2",
        )
        cvs = [
            float(r["cv_pct"])
            for r in scrubbed_rows
            if _is_l0_row_qualified(r)
            and isinstance(r.get("cv_pct"), (int, float))
            and not isinstance(r.get("cv_pct"), bool)
        ]
        med_cv = payload.get("median_cv_pct")
        if med_cv is None and cvs:
            med_cv = round(statistics.median(cvs), 4)

        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art, *_register_live_fit_capture(ctx, payload)),
            thermal_valid=True,
            summary={
                "op_family": family,
                "dtype": dtype,
                "capture_mode": mode,
                "qualified_cases": qualified_cnt,
                "blocked_cases": blocked_cnt,
                "abi_unsupported_cases": abi_unsup_cnt,
                "over_budget_cases": over_budget_cnt,
                "median_cv_pct": med_cv,
            },
        )

    def _handle_stage3_payload(ctx: UnitContext, payload: Mapping[str, Any]) -> UnitExecutionResult:
        abi_portable = _import_profiler_bridge().load_abi_portable()
        params = ctx.unit_spec.params
        tier = str(payload.get("tier") or params["tier"])
        collective = str(payload.get("collective") or params["collective"])
        size_bucket = str(payload.get("size_bucket") or params["size_bucket"])
        raw_rows = [
            dict(row) for row in (payload.get("samples") or ())
            if _is_qualified_hccl_sample(row)
        ]
        if not raw_rows:
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE, failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="HCCL_ZERO_QUALIFIED_SAMPLES", message="HCCL acquisition has no qualified samples",
            )
        extra_rank_hosts = payload.get("rank_hosts") if isinstance(payload.get("rank_hosts"), Mapping) else None
        is_inter = tier.startswith("inter_node")
        inter_verified = True
        inter_reason: str | None = None
        if is_inter:
            expected_ranks: list[int] | None = None
            for row in raw_rows:
                grp = row.get("group_ranks")
                if isinstance(grp, list) and grp:
                    expected_ranks = [int(r) for r in grp]
                    break
            inter_verified, inter_reason, resolved_rh, _ = _verify_inter_node_rank_hosts(
                raw_rows,
                expected_ranks=expected_ranks,
                extra_rank_hosts=extra_rank_hosts,
                nnodes=int(payload["nnodes"]) if isinstance(payload.get("nnodes"), int) else None,
            )
            portable_rh = {
                str(rk): _portable_host_identity(tok)
                for rk, tok in sorted(resolved_rh.items())
            }
            for row in raw_rows:
                raw_host = _normalize_physical_host_token(
                    row.get("hostname") or row.get("node_id") or row.get("host")
                )
                row.pop("hostname", None)
                row.pop("host", None)
                if raw_host is not None:
                    row["node_id"] = _portable_host_identity(raw_host)
                if portable_rh:
                    row["rank_hosts"] = portable_rh
                row["physical_verification"] = inter_verified
                if not inter_verified:
                    row["physical_verification_reason"] = inter_reason or "inter_node_unverified"
        samples = [abi_portable.portable_receipt(row) for row in raw_rows]
        out_path = ctx.work_dir / f"hccl_{tier}_{collective}_{size_bucket}.jsonl"
        lines = "".join(canonical_bytes(row).decode("ascii") + "\n" for row in samples)
        atomic_write_text(out_path, lines, mode=0o600)
        art = ctx.register_artifact(
            name=f"hccl_{tier}_{collective}_{size_bucket}",
            path=out_path,
            kind="hccl_samples",
            schema_version="mindie-fabric-probe-sample/3",
        )
        summary: dict[str, Any] = {
            "tier": tier,
            "collective": collective,
            "size_bucket": size_bucket,
            "sample_count": len(samples),
            "rank_groups": list(payload.get("rank_groups") or params.get("rank_groups") or ()),
        }
        if is_inter:
            summary["physical_verification"] = inter_verified
            if not inter_verified:
                summary["physical_verification_reason"] = inter_reason or "inter_node_unverified"
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art, *_register_live_fit_capture(ctx, payload)),
            summary=summary,
        )

    def _execute(ctx: UnitContext) -> UnitExecutionResult:
        stage_id = ctx.unit_spec.stage_id
        params = ctx.unit_spec.params
        try:
            if stage_id == "primitive_fit":
                return _run_primitive_fit(ctx, params["captures"])
            if stage_id == "env_abi" and spec.metadata.get("offline"):
                fit_env = spec.metadata["fit_environment"]
                return _handle_stage1_payload(ctx, {
                    "env": {
                        **fit_env,
                        "soc_arch": params["soc_arch"], "observed_clock_mhz": fit_env["calibration_clock_mhz"],
                        "stack_fingerprint": f"archive-{fit_env['env_fingerprint_id']}",
                        "framework_name": params["framework_name"],
                        "framework_version": spec.metadata["framework_version"],
                    },
                })
            handler = _select_custom_stage_runner(stage_runner, stage_id)
            if stage_id == "one_layer_subgraph":
                return _execute_stage4_one_layer(
                    ctx,
                    stage_runner=handler,
                    s4_capture_cmd_override=s4_capture_cmd_override,
                    s4_trace_dir_override=s4_trace_dir_override,
                )
            if stage_id == "sim_reconcile":
                return _execute_stage5_sim_reconcile(
                    ctx,
                    stage_runner=handler,
                    require_sim_alignment_override=require_sim_alignment_override,
                )

            if handler is not None:
                validators = {
                    "env_abi": _handle_stage1_payload,
                    "l0_curves": _handle_stage2_payload,
                    "hccl_fabric": _handle_stage3_payload,
                }
                return validators[stage_id](ctx, _dispatch_custom_stage_runner(handler, ctx))
            if stage_id == "env_abi":
                evidence = _default_stage1_env_abi(ctx, remote_runner=remote_runner)
                if isinstance(evidence, UnitExecutionResult):
                    return evidence
                return _handle_stage1_payload(ctx, evidence)
            if stage_id == "l0_curves":
                return _default_stage2_l0_unit(ctx, remote_runner=remote_runner, lease_lifecycle=lease_lifecycle)
            if stage_id == "hccl_fabric":
                return _default_stage3_hccl_unit(ctx, remote_runner=remote_runner, lease_lifecycle=lease_lifecycle)
            raise CalibrationBundleIntegrityError(f"Unsupported calibration stage {stage_id!r}")
        except CalibrationBundleIntegrityError as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=exc.error_code,
                message=str(exc),
            )
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("calibrate-stack unit %s failed (%s): %s", ctx.unit_spec.unit_id, type(exc).__name__, exc)
            return _classify_exception(exc, stage_id, params)

    return _execute


def _iter_calibration_rows(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("rb") as source:
        for raw in iter_records(source):
            row = json.loads(raw.decode("utf-8"))
            if isinstance(row, dict):
                yield row


def _render_diff_report_md(
    bundle_body: Mapping[str, Any],
    *,
    one_layer_alignment: Mapping[str, Any] | None = None,
    subgraph_parity: Mapping[str, Any] | None = None,
) -> str:
    """[Cohesive-Pipeline] Render < 64 KiB executive Markdown summary for Phase A or Phase B bundles."""
    stack = bundle_body.get("target_stack") if isinstance(bundle_body.get("target_stack"), Mapping) else {}
    fw = stack.get("framework") if isinstance(stack.get("framework"), Mapping) else {}
    cann = stack.get("cann") if isinstance(stack.get("cann"), Mapping) else {}
    stages = bundle_body.get("stages") if isinstance(bundle_body.get("stages"), Mapping) else {}
    l0_stage = stages.get("l0_curves") if isinstance(stages.get("l0_curves"), Mapping) else {}
    s4_stage = stages.get("one_layer_subgraph") if isinstance(stages.get("one_layer_subgraph"), Mapping) else {}
    emp = bundle_body.get("empirical_summary") if isinstance(bundle_body.get("empirical_summary"), Mapping) else {}
    l0_fams = emp.get("l0_families") if isinstance(emp.get("l0_families"), Mapping) else {}
    hccl_sum = emp.get("hccl_summary") if isinstance(emp.get("hccl_summary"), Mapping) else {}
    abi_sum = emp.get("abi_matrix_summary") if isinstance(emp.get("abi_matrix_summary"), Mapping) else {}
    sim_align = bundle_body.get("sim_alignment") if isinstance(bundle_body.get("sim_alignment"), Mapping) else {}

    lines = [
        f"# MindIE Stack Calibration Report (`{bundle_body.get('bundle_tier', 'phase_a_empirical')}`)",
        "",
        f"- **Stack Fingerprint**: `{bundle_body.get('stack_fingerprint', '')}`",
        f"- **Env Fingerprint ID**: `{bundle_body.get('env_fingerprint_id', '')}`",
        f"- **Campaign ID**: `{bundle_body.get('campaign_id', '')}`",
        f"- **Provenance**: `{bundle_body.get('provenance_tag', 'user-calibrated-empirical')}`",
        f"- **Target Silicon**: `{stack.get('sku', 'unknown')}` (`{stack.get('soc_arch', 'unknown')}`, "
        f"`dies_per_package={stack.get('dies_per_package', 1)}`, cluster=`{stack.get('cluster_profile', 'ascend-generic')}`)",
        f"- **Software Stack**: `{fw.get('name', 'absent')}@{fw.get('version', 'absent')}` | "
        f"CANN `{cann.get('version', 'unknown')}` (MSPTI={cann.get('mspti_available', False)})",
        f"- **ABI Summary**: supported=`{abi_sum.get('supported_builders', 0)}`, "
        f"unsupported=`{abi_sum.get('unsupported_builders', 0)}`, failed_canaries=`{abi_sum.get('failed_canaries', 0)}`",
        "",
        "## Stage 2: L0 Operator Curves",
        "",
        f"- Completed families: `{', '.join(l0_stage.get('ops_completed') or ()) or 'none'}`",
        f"- Quarantined families: `{', '.join(l0_stage.get('ops_quarantined') or ()) or 'none'}`",
        "",
        "| Operator Family | Qualified Cases | Median CV (%) | Artifact |",
        "| --- | ---: | ---: | --- |",
    ]
    for fam, info in sorted(l0_fams.items()):
        if isinstance(info, Mapping):
            cv_val = info.get("median_cv_pct")
            cv_str = f"{float(cv_val):.2f}" if isinstance(cv_val, (int, float)) else "n/a"
            lines.append(
                f"| `{fam}` | {int(info.get('qualified', 0))} | {cv_str} | `{info.get('artifact', '')}` |"
            )

    lines.extend(["", "## Stage 3: HCCL Collective Fabric Summary", ""])
    if hccl_sum:
        lines.append("| Tier | Collective | Alpha (us) | Beta (ns/B) | Bandwidth (GB/s) | R2 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for tier_name, ops_map in sorted(hccl_sum.items()):
            if not isinstance(ops_map, Mapping):
                continue
            for op_name, coef in sorted(ops_map.items()):
                if not isinstance(coef, Mapping):
                    continue
                alpha = coef.get("alpha_us")
                alpha_str = f"{float(alpha):.3f}" if isinstance(alpha, (int, float)) else "n/a"
                beta = coef.get("beta_ns_per_byte")
                beta_str = f"{float(beta):.6f}" if isinstance(beta, (int, float)) else "n/a"
                bw = coef.get("bandwidth_gbps")
                bw_str = f"{float(bw):.2f}" if isinstance(bw, (int, float)) else "n/a"
                r2 = coef.get("r2")
                r2_str = f"{float(r2):.4f}" if isinstance(r2, (int, float)) else "n/a"
                lines.append(
                    f"| `{tier_name}` | `{op_name}` | {alpha_str} | "
                    f"{beta_str} | {bw_str} | {r2_str} |"
                )
    else:
        lines.append("- No qualified HCCL fabric samples collected in this run.")

    lines.extend(["", "## Stage 4: 1-Layer Subgraph Structural Alignment", ""])
    if one_layer_alignment and isinstance(one_layer_alignment.get("cases"), Sequence):
        cases = [c for c in one_layer_alignment["cases"] if isinstance(c, Mapping)]
        lines.append(f"- Status: `{s4_stage.get('status', 'SUCCEEDED')}` | Artifact: `{s4_stage.get('artifact', 'subgraph/one_layer_alignment.json')}`")
        lines.append("")
        lines.append("| Archetype | Scope | Phase | Batch | Layers | Busy Union (ms) | Elapsed Span (ms) | Stream Overlap | Idle Gap Ratio | Capture URI |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for case in cases[:32]:
            busy = _safe_finite_float(case.get("busy_union_ms"))
            elap = _safe_finite_float(case.get("elapsed_span_ms"))
            ovl = _safe_finite_float(case.get("stream_overlap_ratio"))
            bubble = case.get("bubble_signature") if isinstance(case.get("bubble_signature"), Mapping) else {}
            idle = _safe_finite_float(bubble.get("idle_gap_ratio"))
            lines.append(
                f"| `{case.get('archetype', 'default')}` | `{case.get('scope', 'model')}` | "
                f"`{case.get('phase', 'unknown')}` | {case.get('batch_size') or 'n/a'} | {case.get('layers') or 'n/a'} | "
                f"{f'{busy:.3f}' if busy is not None else 'n/a'} | "
                f"{f'{elap:.3f}' if elap is not None else 'n/a'} | "
                f"{f'{ovl:.3f}' if ovl is not None else 'n/a'} | "
                f"{f'{idle:.3f}' if idle is not None else 'n/a'} | "
                f"`{case.get('capture_uri', '')}` |"
            )
    else:
        lines.append(
            f"- Status: `{s4_stage.get('status', 'SKIPPED')}` (reason=`{s4_stage.get('reason') or 'none'}`)"
        )

    if sim_align.get("present"):
        overall_mape = _safe_finite_float(sim_align.get("overall_mape_pct"))
        overall_p90 = _safe_finite_float(sim_align.get("overall_p90_ape_pct"))
        overlay_refs = sim_align.get("overlay_refs") if isinstance(sim_align.get("overlay_refs"), Mapping) else {}
        lines.extend(
            [
                "",
                "## Stage 5: Simulator Baseline Parity Diff (`phase_b_sim_aligned`)",
                "",
                f"- **Baseline ID**: `{sim_align.get('baseline_id', '')}`",
                f"- **Overall MAPE**: `{f'{overall_mape:.2f}%' if overall_mape is not None else 'n/a'}` | "
                f"**Overall P90 APE**: `{f'{overall_p90:.2f}%' if overall_p90 is not None else 'n/a'}`",
                f"- **Covered Families**: `{', '.join(sim_align.get('covered_families') or ()) or 'none'}`",
                f"- **Baseline Fallback Families**: `{', '.join(sim_align.get('baseline_fallback_families') or ()) or 'none'}`",
                f"- **Primitive Overlay**: `{overlay_refs.get('primitives_overlay_dir') or 'none'}` | "
                f"**Fabric Overlay**: `{overlay_refs.get('fabric_profile') or 'none'}`",
                "",
                "| Operator Family | Samples | MAPE (%) | P90 APE (%) | Signed Bias (%) | Max Diff (us) | Regression |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        fam_parity = sim_align.get("family_parity") if isinstance(sim_align.get("family_parity"), Mapping) else {}
        for fam, stats in sorted(fam_parity.items()):
            if not isinstance(stats, Mapping):
                continue
            mape_v = _safe_finite_float(stats.get("mape_pct"))
            p90_v = _safe_finite_float(stats.get("p90_ape_pct"))
            bias_v = _safe_finite_float(stats.get("signed_bias_pct"))
            diff_v = _safe_finite_float(stats.get("max_abs_diff_us"))
            reg_str = "YES" if stats.get("regression_flag") else "no"
            lines.append(
                f"| `{fam}` | {int(stats.get('sample_count') or 0)} | "
                f"{f'{mape_v:.2f}' if mape_v is not None else 'n/a'} | "
                f"{f'{p90_v:.2f}' if p90_v is not None else 'n/a'} | "
                f"{f'{bias_v:+.2f}' if bias_v is not None else 'n/a'} | "
                f"{f'{diff_v:.2f}' if diff_v is not None else 'n/a'} | {reg_str} |"
            )
        holdout_regression = False
        if isinstance(subgraph_parity, Mapping) and int(subgraph_parity.get("sample_count") or 0) > 0:
            sub_mape = _safe_finite_float(subgraph_parity.get("mape_pct"))
            sub_bias = _safe_finite_float(subgraph_parity.get("signed_bias_pct"))
            holdout_regression = subgraph_parity.get("regression_flag") is True
            lines.append(
                f"\n- **Holdout Parity**: samples=`{int(subgraph_parity['sample_count'])}`, "
                f"MAPE=`{f'{sub_mape:.2f}%' if sub_mape is not None else 'n/a'}`, "
                f"bias=`{f'{sub_bias:+.2f}%' if sub_bias is not None else 'n/a'}`, "
                f"regression=`{'YES' if holdout_regression else 'no'}`"
            )
        for comparison in sim_align.get("holdout_comparisons") or ():
            metrics = ", ".join(
                f"`{name}={value:.6g}`" for name, value in sorted(comparison["applied_metrics"].items())
            )
            lines.append(
                f"- Holdout `{comparison.get('scope', 'unspecified')}` signed residual (ms) "
                f"`{comparison['baseline_signed_residual_ms']:+.6f}` → "
                f"`{comparison['calibrated_signed_residual_ms']:+.6f}`. Applied metrics {metrics or 'none'}."
            )
        reg_flags = list(sim_align.get("regression_flags") or ())
        lines.extend(["", "### Regression Flags", ""])
        for flag in reg_flags[:16]:
            lines.append(f"- `{flag}`")
        if holdout_regression:
            lines.append("- Holdout baseline exceeds the Law 5 parity threshold.")
        if not reg_flags and not holdout_regression:
            lines.append("- None (all measured families within Law 5 parity threshold).")
        lines.append("")
    else:
        lines.extend(
            [
                "",
                "## Phase B Upgrade Path",
                "",
                "When `mindie_sim` is installed, upgrade this empirical bundle in-place on CPU without re-running Stages 1-3:",
                f"`mindie-agent workflow resume {bundle_body.get('campaign_id', '')} --from-stage sim_reconcile`",
                "",
            ]
        )
    rendered = "\n".join(lines)
    encoded = rendered.encode("utf-8")
    if len(encoded) >= SUMMARY_MAX_BYTES:
        rendered = encoded[: SUMMARY_MAX_BYTES - 128].decode("utf-8", errors="ignore") + "\n\n...(truncated)\n"
    return rendered


def _fit_hccl_summary_and_profile(
    *,
    samples: list[dict[str, Any]],
    sku: str,
    env_fp_id: str,
    tier_ranks: Mapping[str, list[int]],
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]], list[str]]:
    fit_mod = _import_profiler_bridge().load_fabric_probe_fit()
    if not samples:
        empty_profile = {
            "schema": fit_mod.PROFILE_SCHEMA,
            "sku": sku,
            "env_fingerprint_id": env_fp_id,
            "status": "no_samples",
            "tiers": [],
            "models": [],
        }
        return empty_profile, {}, []

    sizes = sorted({int(row["bytes"]) for row in samples if isinstance(row.get("bytes"), int)})
    tiers_meta: list[dict[str, Any]] = []
    seen_tiers: set[str] = set()
    for row in samples:
        tier_name = str(row.get("tier") or "")
        if not tier_name or tier_name in seen_tiers:
            continue
        seen_tiers.add(tier_name)
        ranks = sorted(
            {
                int(r)
                for r in (
                    row.get("group_ranks")
                    or tier_ranks.get(tier_name)
                    or [0, 1]
                )
            }
        )
        tiers_meta.append(
            {
                "tier": tier_name,
                "ranks": ranks,
                "hops": 0 if not tier_name.startswith("inter_node") else 1,
                "rails": 1,
                "protocol": str(row.get("protocol") or "HCCS"),
            }
        )
    max_ranks = max((len(t["ranks"]) for t in tiers_meta), default=2)
    max_rank_id = max((max(t["ranks"]) for t in tiers_meta if t["ranks"]), default=1)
    sample_world_sizes = [
        int(row["world_size"])
        for row in samples
        if isinstance(row.get("world_size"), int)
        and not isinstance(row.get("world_size"), bool)
        and int(row["world_size"]) >= 2
    ]
    world_size = max([2, max_ranks, max_rank_id + 1, *sample_world_sizes])

    has_inter_node = any(str(t["tier"]).startswith("inter_node") for t in tiers_meta)
    physical_verified = True
    verification_reason: str | None = None
    verified_rank_hosts: dict[str, str] = {}
    verified_distinct_hosts: set[str] = set()
    plan_nodes = 1
    plan_rpn = world_size

    if has_inter_node:
        for tier_entry in tiers_meta:
            t_name = str(tier_entry["tier"])
            if not t_name.startswith("inter_node"):
                continue
            tier_rows = [row for row in samples if str(row.get("tier") or "") == t_name]
            t_ok, t_reason, t_rank_hosts, t_distinct = _verify_inter_node_rank_hosts(
                tier_rows,
                expected_ranks=tier_entry["ranks"],
            )
            if not t_ok:
                physical_verified = False
                verification_reason = t_reason or "inter_node_unverified"
                break
            verified_distinct_hosts.update(t_distinct)
            for rk, host_tok in t_rank_hosts.items():
                verified_rank_hosts[str(rk)] = host_tok

        if physical_verified and len(verified_distinct_hosts) >= 2:
            plan_nodes = len(verified_distinct_hosts)
            sample_rpns = [
                int(row["ranks_per_node"])
                for row in samples
                if str(row.get("tier") or "").startswith("inter_node")
                and isinstance(row.get("ranks_per_node"), int)
                and not isinstance(row.get("ranks_per_node"), bool)
                and 1 <= int(row["ranks_per_node"]) < world_size
            ]
            plan_rpn = min(sample_rpns) if sample_rpns else max(1, world_size // plan_nodes)
            if any(
                len({int(r) // plan_rpn for r in t["ranks"]}) < 2
                for t in tiers_meta
                if str(t["tier"]).startswith("inter_node")
            ):
                physical_verified = False
                verification_reason = "inter_node_unverified"
                plan_nodes = 1
                plan_rpn = world_size
        else:
            physical_verified = False
            verification_reason = verification_reason or "inter_node_unverified"

    plan: dict[str, Any] = {
        "schema": "mindie-fabric-probe-plan/3",
        "world_size": world_size,
        "ranks_per_node": plan_rpn,
        "nodes": plan_nodes,
        "sku": sku,
        "env_fingerprint_id": env_fp_id,
        "topology_label": "calibrate_stack" if physical_verified else "unverified_rank_group",
        "topology_source": "calibrate_stack_stage3" if physical_verified else "unverified_rank_group",
        "physical_verification": physical_verified,
        "sizes_bytes": sizes or [4096, 65536],
        "tiers": tiers_meta,
    }
    if verification_reason is not None:
        plan["physical_verification_reason"] = verification_reason
    if verified_rank_hosts:
        plan["topology"] = {"tiers": tiers_meta, "rank_hosts": verified_rank_hosts}
    fitted = fit_mod.fit_calibrated_fabric_profile(plan, samples)
    fitted["physical_verification"] = bool(physical_verified and fitted.get("topology_verified") is True)
    if not fitted["physical_verification"]:
        fitted["physical_verification_reason"] = verification_reason or "inter_node_unverified"
    if fitted.get("usable_for_link_override") is not True:
        return fitted, {}, []
    hccl_summary: dict[str, dict[str, dict[str, Any]]] = {}
    tiers_fitted: list[str] = []
    fitted_tiers = fitted.get("tiers")
    if isinstance(fitted_tiers, Mapping):
        for t_key, t_val in fitted_tiers.items():
            if not isinstance(t_val, Mapping):
                continue
            t_name = str(t_val.get("tier") or t_key or "").strip()
            ops_map = t_val.get("operations")
            if not t_name or not isinstance(ops_map, Mapping):
                continue
            for op_key, op_val in ops_map.items():
                if not isinstance(op_val, Mapping):
                    continue
                op_name = str(op_key).strip()
                conds = [c for c in (op_val.get("conditions") or ()) if isinstance(c, Mapping)]
                chosen = next((c for c in conds if c.get("qualified") is True), None)
                if chosen is None:
                    continue
                if t_name not in tiers_fitted:
                    tiers_fitted.append(t_name)
                hccl_summary.setdefault(t_name, {})[op_name] = {
                    "alpha_us": chosen.get("alpha_us"),
                    "beta_ns_per_byte": chosen.get("beta_ns_per_byte"),
                    "bandwidth_gbps": chosen.get("bandwidth_gbps"),
                    "r2": chosen.get("r2_weighted"),
                }
    return fitted, hccl_summary, sorted(tiers_fitted)


def _load_units_with_artifacts_from_conn(
    conn: sqlite3.Connection,
    campaign_id: str,
) -> list[dict[str, Any]]:
    unit_rows = conn.execute(
        "SELECT * FROM work_units WHERE campaign_id = ? ORDER BY unit_order, unit_id",
        (campaign_id,),
    ).fetchall()
    units: list[dict[str, Any]] = []
    for urow in unit_rows:
        uid = str(urow["unit_id"])
        item = dict(urow)
        item["artifacts"] = [
            dict(ar)
            for ar in conn.execute(
                """
                SELECT * FROM artifacts
                WHERE campaign_id = ? AND unit_id = ? AND quarantined = 0
                ORDER BY created_at_utc, artifact_id
                """,
                (campaign_id, uid),
            ).fetchall()
        ]
        units.append(item)
    return units


def _should_publish_from_units(final_state: CampaignState, units: Sequence[Mapping[str, Any]]) -> bool:
    if final_state is CampaignState.SUCCEEDED:
        return True
    if final_state is not CampaignState.FAILED:
        return False
    if any(
        str(u.get("last_error_code") or "") in ("CALIBRATION_ENVIRONMENT_CHANGED", "CALIBRATION_FIREWALL_BLACKBOX_REJECTED")
        for u in units
    ):
        return False
    s1_ok = any(
        str(u.get("unit_id")) == "s1_env_abi" and str(u.get("state")) == UnitState.SUCCEEDED.value
        for u in units
    )
    if not s1_ok:
        return False
    return any(
        str(u.get("unit_id")) != "s1_env_abi" and str(u.get("state")) == UnitState.SUCCEEDED.value
        for u in units
    )


def _atomic_swap_staged_bundle_dir(stage_dir: Path, bundle_dir: Path) -> None:
    """Atomically swap fully staged bundle directory into target bundle_dir with rollback on failure."""
    if not bundle_dir.exists():
        os.replace(str(stage_dir), str(bundle_dir))
        return
    backup_dir = bundle_dir.parent / f".{bundle_dir.name}.prev.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    os.replace(str(bundle_dir), str(backup_dir))
    try:
        os.replace(str(stage_dir), str(bundle_dir))
    except BaseException:
        try:
            if not bundle_dir.exists() and backup_dir.exists():
                os.replace(str(backup_dir), str(bundle_dir))
        except TimeoutError:
            raise
        except OSError as rb_exc:
            _LOGGER.warning("Bundle swap rollback failed for %s: %s", bundle_dir, rb_exc)
        raise
    try:
        shutil.rmtree(backup_dir)
    except TimeoutError:
        raise
    except OSError as exc:
        _LOGGER.warning("Cleanup of superseded bundle backup %s failed: %s", backup_dir, exc)


def _aggregate_stage4_bundle_data(
    units: Sequence[Mapping[str, Any]],
    *,
    sku: str,
    stack_fp: str,
    env_fp_id: str,
    rev_prefix: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Aggregate Stage 4 1-layer alignment artifacts and compute summary block for bundle publishing."""
    s4_units = [u for u in units if str(u.get("stage_id")) == "one_layer_subgraph"]
    if not s4_units:
        return None, {
            "status": "SKIPPED",
            "reason": "phase_a_sim_absent",
            "artifact": None,
        }

    abi_portable = _import_profiler_bridge().load_abi_portable()
    s4_cases: list[dict[str, Any]] = []
    s4_archetypes: list[str] = []
    s4_capture_modes: set[str] = set()
    s4_skip_reasons: list[str] = []
    s4_degraded_reasons: list[str] = []
    s4_failed_codes: list[str] = []

    for urow in s4_units:
        u_state = str(urow.get("state"))
        u_sum = json.loads(str(urow.get("result_summary_json") or "{}"))
        if u_state == UnitState.SUCCEEDED.value:
            archs, modes, cases = _collect_stage4_cases_from_unit(urow)
            for arch_label in archs:
                if arch_label not in s4_archetypes:
                    s4_archetypes.append(arch_label)
            s4_capture_modes.update(modes)
            s4_cases.extend(cases)
        elif u_state == UnitState.SKIPPED.value:
            deg_val = str(u_sum.get("degraded_reason") or "").strip()
            if deg_val or str(u_sum.get("status") or "").upper() == "DEGRADED":
                d_reason = deg_val or str(u_sum.get("reason") or "s4_1layer_workload_not_provided")
                if d_reason not in s4_degraded_reasons:
                    s4_degraded_reasons.append(d_reason)
            else:
                r_val = str(u_sum.get("reason") or urow.get("skip_reason") or "disabled_by_profile")
                if r_val not in s4_skip_reasons:
                    s4_skip_reasons.append(r_val)
        else:
            code_val = str(urow.get("last_error_code") or "STAGE4_FAILED")
            if code_val not in s4_failed_codes:
                s4_failed_codes.append(code_val)

    if s4_cases:
        overlaps = [
            float(c["stream_overlap_ratio"])
            for c in s4_cases
            if isinstance(c.get("stream_overlap_ratio"), (int, float))
        ]
        busy_vals = [
            float(c["busy_union_ms"])
            for c in s4_cases
            if isinstance(c.get("busy_union_ms"), (int, float))
        ]
        elapsed_vals = [
            float(c["elapsed_span_ms"])
            for c in s4_cases
            if isinstance(c.get("elapsed_span_ms"), (int, float))
        ]
        total_busy = round(sum(busy_vals), 6) if busy_vals else None
        total_elapsed = round(sum(elapsed_vals), 6) if elapsed_vals else None
        bubble_ratio = (
            round(max(0.0, total_elapsed - total_busy) / total_elapsed, 6)
            if (total_busy is not None and total_elapsed is not None and total_elapsed > 0.0)
            else None
        )
        merged_raw = {
            "schema": ONE_LAYER_ALIGNMENT_SCHEMA,
            "sku": sku,
            "stack_fingerprint": stack_fp,
            "env_fingerprint_id": env_fp_id,
            "archetypes": sorted(s4_archetypes),
            "capture_modes": sorted(s4_capture_modes),
            "cases": s4_cases,
            "summary": {
                "archetype_count": len(s4_archetypes),
                "case_count": len(s4_cases),
                "mean_stream_overlap_ratio": round(sum(overlaps) / len(overlaps), 6) if overlaps else None,
                "total_busy_union_ms": total_busy,
                "total_elapsed_span_ms": total_elapsed,
                "bubble_ratio": bubble_ratio,
            },
        }
        _reject_calibration_predictions(merged_raw)
        merged_one_layer = abi_portable.portable_receipt(merged_raw)
        return merged_one_layer, {
            "status": "SUCCEEDED",
            "reason": None,
            "artifact": f"{rev_prefix}subgraph/one_layer_alignment.json",
            "archetypes": sorted(s4_archetypes),
            "case_count": len(s4_cases),
        }
    if s4_degraded_reasons:
        return None, {
            "status": "DEGRADED",
            "reason": s4_degraded_reasons[0],
            "degraded_reason": s4_degraded_reasons[0],
            "artifact": None,
        }
    if s4_skip_reasons:
        return None, {"status": "SKIPPED", "reason": s4_skip_reasons[0], "artifact": None}
    if s4_failed_codes:
        return None, {"status": "FAILED", "reason": s4_failed_codes[0], "artifact": None}
    return None, {"status": "SKIPPED", "reason": "phase_a_sim_absent", "artifact": None}


def _collect_stage5_bundle_artifacts(
    units: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    reconcile_doc: dict[str, Any] | None = None
    for urow in units:
        if str(urow.get("stage_id")) != "sim_reconcile":
            continue
        if str(urow.get("state")) != UnitState.SUCCEEDED.value:
            continue
        for art in urow.get("artifacts") or ():
            art_p = Path(str(art["path"]))
            if not art_p.is_file():
                continue
            if art.get("kind") == "sim_reconcile_result":
                parsed_rec = json.loads(art_p.read_text(encoding="utf-8"))
                if isinstance(parsed_rec, Mapping):
                    reconcile_doc = dict(parsed_rec)
    return reconcile_doc


def _publish_primitive_fit(
    units: Sequence[Mapping[str, Any]], out: Path | str | None, *,
    source: Path, recorded_sha256: str, generation: int, require_alignment: bool, campaign_dir: Path,
) -> tuple[Path, ArtifactRecord] | None:
    alignment = (_collect_stage5_bundle_artifacts(units) or {}).get("sim_alignment") or {}
    if require_alignment and not alignment.get("present"):
        return None
    if sha256_file_with_size(source)[0] != recorded_sha256:
        raise CalibrationBundleIntegrityError("The sealed fit manifest changed before publication")
    custody = verify_workflow_calibration_bundle(source)
    if out is None:
        output = resolve_calibrations_root(None) / f"fit-{custody.bundle_sha256[:16]}"
    else:
        output = Path(out).expanduser()
    manifest_name = output.name if output.suffix == ".json" else _FIT_BUNDLE_NAME
    directory = output.parent if output.suffix == ".json" else output
    _assert_safe_user_bundle_dir(directory)
    revision = f"revisions/{custody.bundle_sha256}/"
    bundle = json.loads(source.read_bytes())
    refs = bundle["sim_alignment"]["overlay_refs"]
    holdout_cases = [
        row
        for unit in units if unit["stage_id"] == "one_layer_subgraph" and unit["state"] == UnitState.SUCCEEDED
        for row in _collect_stage4_cases_from_unit(unit)[2]
    ]
    for case in holdout_cases:
        _require_holdout_sku(case.get("hardware_sku"), bundle["target_stack"]["sku"])
    _require_disjoint_capture_sources(_sealed_fit_source_hashes(bundle), holdout_cases)
    holdout = sorted({
        row.get("capture_envelope_sha256") or row.get("capture_sha256") or canonical_bundle_sha256(row)
        for row in holdout_cases
    })
    bundle["holdout_capture_hashes"] = holdout
    bundle["sim_alignment"] = {
        **{key: alignment[key] for key in (
            "present", "baseline_id", "overall_mape_pct", "overall_p90_ape_pct", "covered_families",
            "holdout_comparisons", "subgraph_parity", "regression_flags",
        ) if key in alignment},
        "overlay_refs": {key: revision + rel for key, rel in refs.items()},
    }
    bundle["artifacts"] = [
        {"path": revision + member.relative_path, "sha256": member.sha256} for member in custody.verified_members
    ]
    evidence = {}
    stage4_artifacts = []
    evidence_kinds = {"one_layer_alignment", "one_layer_probe_plan", "sim_reconcile_result", "sim_origin_receipt"}
    for unit in units:
        if unit["state"] != UnitState.SUCCEEDED:
            continue
        for artifact in unit["artifacts"]:
            if artifact["kind"] not in evidence_kinds:
                continue
            original = Path(artifact["path"])
            data = original.read_bytes()
            if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
                raise CalibrationBundleIntegrityError(f"Campaign evidence changed before publication: {original.name}")
            evidence[(original.name, artifact["sha256"])] = data
            if artifact["kind"] == "one_layer_alignment":
                stage4_artifacts.append(f"evidence/{artifact['sha256']}/{original.name}")
    stage1 = _load_stage1_env_from_units(units)
    env = stage1["env"]
    declared_name, declared_version = _import_profiler_bridge().load_env_fingerprint().parse_framework_spec(
        stage1.get("declared", {}).get("framework")
    )
    bundle["target_stack"].update(
        framework={"name": env.get("framework_name") or declared_name,
                   "version": env.get("framework_version") or declared_version or "unknown"},
        cann={"version": bundle["target_stack"]["cann_version"],
              "mspti_available": bool(env.get("mspti_available"))},
    )
    summary = _render_diff_report_md(
        {**bundle, "campaign_id": campaign_dir.name, "sim_alignment": {**alignment, **bundle["sim_alignment"]},
         "env_fingerprint_id": env["env_fingerprint_id"], "stack_fingerprint": env["stack_fingerprint"],
         "stages": {"one_layer_subgraph": {"artifact": ", ".join(stage4_artifacts)}},
         "bundle_tier": "phase_b_sim_aligned" if alignment.get("present") else "phase_a_empirical"},
        one_layer_alignment={"cases": holdout_cases} if holdout_cases else None,
        subgraph_parity=alignment.get("subgraph_parity"),
    ).encode("utf-8")
    ledger = (campaign_dir / "receipts.jsonl").read_bytes()
    directory.mkdir(parents=True, exist_ok=True)
    for member in custody.verified_members:
        path = directory / revision / member.relative_path
        if not path.is_file() or sha256_file_with_size(path)[0] != member.sha256:
            atomic_write_text(path, member.resolved_path.read_text(encoding="utf-8"), mode=0o600)
    for name, data in (("diff_report.md", summary), ("receipts.through-stage5.jsonl", ledger)):
        evidence[(name, hashlib.sha256(data).hexdigest())] = data
    for (name, digest), data in sorted(evidence.items()):
        relative = f"evidence/{digest}/{name}"
        atomic_write_bytes(_resolve_bundle_member(directory, relative), data, mode=0o600)
        bundle["artifacts"].append({"path": relative, "sha256": digest})
    bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
    text = json.dumps(bundle, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".json", delete=False) as stage:
        stage.write(text.encode("utf-8"))
        temp_manifest = Path(stage.name)
    try:
        verify_workflow_calibration_bundle(temp_manifest)
        immutable = directory / f"calibration_bundle.{bundle['bundle_sha256']}.json"
        atomic_write_text(immutable, text, mode=0o600)
        atomic_write_text(directory / manifest_name, text, mode=0o600)
    finally:
        temp_manifest.unlink()
    digest, size = sha256_file_with_size(immutable)
    return immutable, ArtifactRecord(
        artifact_id=f"fit_bundle_{uuid.uuid4().hex}",
        name=manifest_name, path=str(immutable), kind="calibration_bundle", schema_version=_FIT_BUNDLE_SCHEMA,
        sha256=digest, size_bytes=size, generation=generation,
    )


def _publish_calibration_bundle_from_conn(
    *,
    conn: sqlite3.Connection,
    campaign_dir: Path,
    campaign_id: str,
    spec: CampaignSpec,
    out_dir: Path | str | None,
    final_state: CampaignState,
    require_sim_alignment: bool = False,
) -> tuple[Path, ArtifactRecord] | None:
    """[Cohesive-Pipeline] Stage and atomically publish Phase A/B `mindie-calibration-bundle/1` inside campaign.lock."""
    units = _load_units_with_artifacts_from_conn(conn, campaign_id)
    require_alignment = require_sim_alignment or spec.metadata.get("require_sim_alignment") is True
    if fit := _fit_bundle_artifact(units):
        if final_state is not CampaignState.SUCCEEDED:
            return None
        return _publish_primitive_fit(
            units, out_dir, source=Path(fit["path"]), recorded_sha256=fit["sha256"], generation=fit["generation"],
            require_alignment=require_alignment, campaign_dir=campaign_dir,
        )
    if spec.metadata.get("offline"):
        return None
    if not _should_publish_from_units(final_state, units):
        return None
    units_by_id = {str(u["unit_id"]): u for u in units}
    s1_unit = units_by_id.get("s1_env_abi")
    if s1_unit is None or str(s1_unit.get("state")) != UnitState.SUCCEEDED.value:
        return None

    env_abi_payload = _load_stage1_env_from_units(units)
    env_doc = env_abi_payload["env"]
    _validate_l0_acquisitions(units, env_doc)
    abi_sum = dict(env_abi_payload.get("abi_summary") or {})
    topo_doc = dict(env_abi_payload.get("topology") or {})

    env_fp_mod = _import_profiler_bridge().load_env_fingerprint()
    abi_portable = _import_profiler_bridge().load_abi_portable()

    sku = str(env_doc.get("sku") or spec.metadata.get("sku") or "unknown")
    soc_arch = str(env_doc.get("soc_arch") or env_fp_mod.infer_soc_arch(sku))
    env_fp_id = str(env_doc.get("env_fingerprint_id") or env_fp_mod.compute_env_fingerprint_id(env_doc))
    stack_fp = str(env_doc.get("stack_fingerprint") or env_fp_mod.compute_stack_fingerprint(env_doc))

    s5_reconcile_doc = _collect_stage5_bundle_artifacts(units)
    raw_align = s5_reconcile_doc.get("sim_alignment") if s5_reconcile_doc else None
    raw_align = raw_align if isinstance(raw_align, Mapping) else {}
    raw_sample_count = int(raw_align.get("sample_count") or 0)
    compared_covered = _extract_compared_families(raw_align)
    s5_has_alignment = (
        raw_align.get("present") is True and raw_sample_count > 0 and bool(compared_covered)
    )
    if (require_sim_alignment or spec.metadata.get("require_sim_alignment") is True) and not s5_has_alignment:
        return None

    with tempfile.TemporaryDirectory(prefix="mindie-primitive-fit-") as stage:
        fit_dir = Path(stage) / "fit"
        custody = _stage_live_primitive_fit(
            units, fit_dir, campaign_id=campaign_id, env={**env_doc, "sku": sku, "env_fingerprint_id": env_fp_id},
        )
        if custody is not None:
            source = fit_dir / _FIT_BUNDLE_NAME
            generation = conn.execute(
                "SELECT active_generation FROM campaigns WHERE campaign_id = ?", (campaign_id,),
            ).fetchone()[0]
            return _publish_primitive_fit(
                units, out_dir, source=source, recorded_sha256=sha256_file_with_size(source)[0],
                generation=generation, require_alignment=require_alignment, campaign_dir=campaign_dir,
            )

    custom_json_target = False
    if out_dir is not None:
        raw_out = Path(out_dir).expanduser()
        if raw_out.suffix.lower() == ".json":
            bundle_dir = raw_out.parent
            bundle_json_name = raw_out.name
            custom_json_target = True
        else:
            bundle_dir = raw_out
            bundle_json_name = "calibration_bundle.v1.json"
    else:
        bundle_dir = resolve_calibrations_root(None) / stack_fp
        bundle_json_name = "calibration_bundle.v1.json"

    bundle_json_path = bundle_dir / bundle_json_name
    _assert_safe_user_bundle_dir(bundle_dir)

    # Use atomic sibling staging directory for dedicated bundle dirs;
    # use immutable versioned revision subdir + atomic manifest swap when targeting a custom .json inside a shared dir.
    use_revision_subdir = custom_json_target and bundle_dir.exists()
    rev_prefix = f"revisions/rev_{uuid.uuid4().hex[:12]}/" if use_revision_subdir else ""
    if use_revision_subdir:
        stage_root = bundle_dir
        stage_dir: Path | None = None
    else:
        bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = bundle_dir.parent / f".{bundle_dir.name}.stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "curves").mkdir(parents=True, exist_ok=True)
        stage_root = stage_dir

    now_utc = _utc_now_iso()
    manifest_files: dict[str, dict[str, Any]] = {}
    bundle_artifacts: list[ArtifactRecord] = []

    def _write_bundle_file(
        rel_posix: str, content: str, *, name: str, kind: str, schema_ver: str, qualified: bool = True,
    ) -> tuple[str, int]:
        eff_rel = f"{rev_prefix}{rel_posix}"
        dest = stage_root / eff_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(dest, content, mode=0o600)
        digest, size_b = sha256_file_with_size(dest)
        manifest_files[eff_rel] = {"sha256": digest, "size_bytes": size_b, "kind": kind}
        bundle_artifacts.append(
            ArtifactRecord(
                artifact_id=f"bundle_{name}_{digest[:12]}",
                name=name,
                path=eff_rel,
                kind=kind,
                schema_version=schema_ver,
                location_type="local",
                sha256=digest,
                size_bytes=size_b,
                generation=1,
                qualified=qualified,
                created_at_utc=now_utc,
            )
        )
        return digest, size_b

    try:
        # 1. Write env_abi.json into staging root
        clean_env_abi = abi_portable.portable_receipt(env_abi_payload)
        env_abi_sha, _ = _write_bundle_file(
            "env_abi.json",
            json.dumps(clean_env_abi, indent=2, sort_keys=True) + "\n",
            name="env_abi",
            kind="env_abi",
            schema_ver="mindie-calibrate-env-abi/1",
        )

        # 2. Aggregate Stage 2 L0 curves per op_family
        l0_rows_by_family: dict[str, list[dict[str, Any]]] = {}
        l0_cv_by_family: dict[str, list[float]] = {}
        ops_completed: set[str] = set()
        ops_quarantined: set[str] = set()
        total_qualified = 0
        total_abi_unsup = 0
        total_over_budget = 0

        for urow in units:
            if str(urow.get("stage_id")) != "l0_curves":
                continue
            u_params = json.loads(str(urow.get("params_canonical_json") or "{}"))
            u_sum = json.loads(str(urow.get("result_summary_json") or "{}"))
            fam = str(u_params.get("op_family") or u_sum.get("op_family") or "")
            u_state = str(urow.get("state"))
            if not fam:
                continue
            if u_state == UnitState.SUCCEEDED.value:
                ops_completed.add(fam)
                total_qualified += int(u_sum.get("qualified_cases") or 0)
                total_abi_unsup += int(u_sum.get("abi_unsupported_cases") or 0)
                total_over_budget += int(u_sum.get("over_budget_cases") or 0)
                cv_v = u_sum.get("median_cv_pct")
                if isinstance(cv_v, (int, float)) and not isinstance(cv_v, bool):
                    l0_cv_by_family.setdefault(fam, []).append(float(cv_v))
                for art in urow.get("artifacts") or ():
                    if art.get("kind") == "l0_curve":
                        art_p = Path(str(art["path"]))
                        if art_p.is_file():
                            l0_rows_by_family.setdefault(fam, []).extend(_iter_calibration_rows(art_p))
            else:
                ops_quarantined.add(fam)
                total_abi_unsup += int(u_sum.get("abi_unsupported_cases") or 0)
                total_over_budget += int(u_sum.get("over_budget_cases") or 0)

        truly_quarantined = sorted(ops_quarantined - ops_completed)
        sorted_completed = sorted(ops_completed)
        l0_families_summary: dict[str, dict[str, Any]] = {}
        for fam in sorted_completed:
            rows = l0_rows_by_family.get(fam, [])
            rel_curve = f"curves/l0_{fam}.jsonl"
            text = "".join(canonical_bytes(r).decode("ascii") + "\n" for r in rows)
            _write_bundle_file(
                rel_curve,
                text,
                name=f"l0_{fam}",
                kind="l0_curve",
                schema_ver="mindie-bench-observation/2",
            )
            cvs = l0_cv_by_family.get(fam, [])
            l0_families_summary[fam] = {
                "artifact": f"{rev_prefix}{rel_curve}",
                "qualified": sum(1 for r in rows if _is_l0_row_qualified(r)),
                "median_cv_pct": round(statistics.median(cvs), 4) if cvs else None,
            }

        # 3. Aggregate Stage 3 HCCL samples & fit calibrated profile
        all_hccl_samples: list[dict[str, Any]] = []
        rank_groups_seen: set[int] = set()
        tier_ranks: dict[str, list[int]] = {}
        hccl_succeeded_cnt = 0
        hccl_total_cnt = 0

        for urow in units:
            if str(urow.get("stage_id")) != "hccl_fabric":
                continue
            hccl_total_cnt += 1
            u_params = json.loads(str(urow.get("params_canonical_json") or "{}"))
            u_sum = json.loads(str(urow.get("result_summary_json") or "{}"))
            tier = str(u_params.get("tier") or "")
            for rg in u_sum.get("rank_groups") or u_params.get("rank_groups") or ():
                rank_groups_seen.add(int(rg))
            if str(urow.get("state")) == UnitState.SUCCEEDED.value:
                hccl_succeeded_cnt += 1
                for art in urow.get("artifacts") or ():
                    if art.get("kind") == "hccl_samples":
                        art_p = Path(str(art["path"]))
                        if art_p.is_file():
                            for row in _iter_calibration_rows(art_p):
                                _require_acquisition_environment(env_doc, row)
                                all_hccl_samples.append(row)
                                grp = row.get("group_ranks")
                                if isinstance(grp, list) and tier:
                                    tier_ranks[tier] = [int(r) for r in grp]

        hccl_samples_text = "".join(canonical_bytes(r).decode("ascii") + "\n" for r in all_hccl_samples)
        _write_bundle_file(
            "curves/hccl_samples.jsonl",
            hccl_samples_text,
            name="hccl_samples",
            kind="hccl_samples",
            schema_ver="mindie-fabric-probe-sample/3",
            qualified=bool(all_hccl_samples),
        )
        fitted_profile, hccl_summary, tiers_fitted = _fit_hccl_summary_and_profile(
            samples=all_hccl_samples,
            sku=sku,
            env_fp_id=env_fp_id,
            tier_ranks=tier_ranks,
        )
        fabric_ref = None
        if fitted_profile.get("usable_for_link_override") is True:
            fitted_profile.update(driver_version=env_doc.get("driver_version"), cann_version=env_doc.get("cann_version"))
            clean_hccl_profile = abi_portable.portable_receipt(fitted_profile)
            _write_bundle_file(
                "curves/hccl_profile.json", json.dumps(clean_hccl_profile, indent=2, sort_keys=True) + "\n",
                name="hccl_profile", kind="hccl_profile", schema_ver=clean_hccl_profile["schema"],
            )
            fabric_ref = f"{rev_prefix}curves/hccl_profile.json"

        primitive_ref = None

        # 4. Aggregate Stage 4 (optional 1-layer subgraph alignment)
        merged_one_layer, s4_stage_summary = _aggregate_stage4_bundle_data(
            units,
            sku=sku,
            stack_fp=stack_fp,
            env_fp_id=env_fp_id,
            rev_prefix=rev_prefix,
        )
        if merged_one_layer is not None:
            _write_bundle_file(
                "subgraph/one_layer_alignment.json",
                json.dumps(merged_one_layer, indent=2, sort_keys=True) + "\n",
                name="one_layer_alignment",
                kind="one_layer_alignment",
                schema_ver=ONE_LAYER_ALIGNMENT_SCHEMA,
            )

        # 6. Assemble CalibrationBundleManifest (Seam W2 — Phase A or Phase B)
        declared_ops = list(spec.metadata.get("op_families") or ())
        fallback_families = sorted((set(declared_ops) - set(sorted_completed)) | set(truly_quarantined))
        cluster_profile = _CLUSTER_PROFILE_BY_ARCH.get(soc_arch, "ascend-generic")
        target_stack: dict[str, Any] = {
            "sku": sku,
            "soc_arch": soc_arch,
            "dies_per_package": int(topo_doc.get("dies_per_package") or env_doc.get("dies_per_package") or 1),
            "cluster_profile": cluster_profile,
            "framework": {
                "name": str(env_doc.get("framework_name") or spec.metadata.get("framework_name") or "absent"),
                "version": str(env_doc.get("framework_version") or spec.metadata.get("framework_version") or "absent"),
                "commit": str(env_doc.get("framework_commit") or "absent"),
            },
            "cann": {
                "version": str(env_doc.get("cann_version") or "unknown"),
                "innerversion": str(env_doc.get("cann_innerversion") or "unknown"),
                "mspti_available": bool(env_doc.get("mspti_available", False)),
            },
            "driver_version": str(env_doc.get("driver_version") or "unknown"),
            "torch_version": str(env_doc.get("torch_version") or "absent"),
            "torch_npu_version": str(env_doc.get("torch_npu_version") or "absent"),
            "observed_clock_mhz": env_doc.get("observed_clock_mhz"),
            "nominal_clock_mhz": env_doc.get("nominal_clock_mhz"),
            "clock_source": str(env_doc.get("clock_source") or "unavailable"),
        }
        l0_status = (
            "SUCCEEDED"
            if sorted_completed and not truly_quarantined
            else ("PARTIAL_QUARANTINED" if sorted_completed else "FAILED")
        )
        hccl_status = (
            "SUCCEEDED"
            if hccl_succeeded_cnt == hccl_total_cnt and hccl_total_cnt > 0
            else ("PARTIAL" if hccl_succeeded_cnt > 0 else "SKIPPED")
        )

        subgraph_parity: dict[str, Any] | None = None
        if isinstance(raw_align.get("subgraph_parity"), Mapping):
            subgraph_parity = dict(raw_align["subgraph_parity"])

        if s5_has_alignment:
            baseline_id = str(raw_align.get("baseline_id") or f"sim-builtin:{sku}")
            covered_b = tuple(compared_covered)
            fallback_b = tuple(str(x) for x in (raw_align.get("baseline_fallback_families") or fallback_families))
            bundle_phase = "phase_b_sim_aligned"
            provenance_tag = "user-calibrated-sim-aligned"
            s5_stage_summary: dict[str, Any] = {
                "status": "SUCCEEDED",
                "baseline_id": baseline_id,
                "baseline_sim_version": baseline_id,
                "sample_count": raw_sample_count,
                "artifact": None,
            }
            sim_alignment = CalibrationSimAlignment(
                present=True,
                baseline_id=baseline_id,
                overall_mape_pct=_safe_finite_float(raw_align.get("overall_mape_pct")),
                overall_p90_ape_pct=_safe_finite_float(raw_align.get("overall_p90_ape_pct")),
                covered_families=covered_b,
                baseline_fallback_families=fallback_b,
                family_parity=dict(raw_align.get("family_parity") or {}),
                regression_flags=_format_regression_flags(raw_align.get("regression_flags")),
                overlay_refs={
                    "primitives_overlay_dir": primitive_ref,
                    "fabric_profile": fabric_ref,
                },
            )
        else:
            bundle_phase = "phase_a_empirical"
            provenance_tag = "user-calibrated-empirical"
            s5_units_failed = [
                u
                for u in units
                if str(u.get("stage_id")) == "sim_reconcile"
                and str(u.get("state")) not in (UnitState.SUCCEEDED.value, UnitState.SKIPPED.value)
            ]
            if s5_reconcile_doc is not None:
                deg_reason = str(
                    s5_reconcile_doc.get("degraded_reason") or "zero_matched_sim_comparisons"
                )
                s5_stage_summary = {
                    "status": "DEGRADED",
                    "reason": deg_reason,
                    "degraded_reason": deg_reason,
                    "sample_count": raw_sample_count,
                    "baseline_sim_version": None,
                    "artifact": None,
                }
                fallback_a = tuple(
                    str(x) for x in (raw_align.get("baseline_fallback_families") or fallback_families)
                )
                sim_alignment = CalibrationSimAlignment(
                    present=False,
                    baseline_id=None,
                    overall_mape_pct=None,
                    overall_p90_ape_pct=None,
                    covered_families=(),
                    baseline_fallback_families=fallback_a,
                    family_parity=dict(raw_align.get("family_parity") or {}),
                    regression_flags=(),
                    overlay_refs={
                                        "primitives_overlay_dir": primitive_ref,
                        "fabric_profile": fabric_ref,
                    },
                )
            elif s5_units_failed:
                fail_code = str(s5_units_failed[-1].get("last_error_code") or "STAGE5_FAILED")
                s5_stage_summary = {
                    "status": "FAILED",
                    "reason": fail_code,
                    "baseline_sim_version": None,
                    "artifact": None,
                }
                sim_alignment = CalibrationSimAlignment(
                    present=False,
                    baseline_id=None,
                    overall_mape_pct=None,
                    overall_p90_ape_pct=None,
                    covered_families=(),
                    baseline_fallback_families=tuple(fallback_families),
                    family_parity={},
                    regression_flags=(),
                    overlay_refs={
                                        "primitives_overlay_dir": primitive_ref,
                        "fabric_profile": fabric_ref,
                    },
                )
            else:
                s5_stage_summary = {
                    "status": "PHASE_A_SEALED",
                    "baseline_sim_version": None,
                    "artifact": None,
                }
                sim_alignment = CalibrationSimAlignment(
                    present=False,
                    baseline_id=None,
                    overall_mape_pct=None,
                    overall_p90_ape_pct=None,
                    covered_families=tuple(sorted_completed),
                    baseline_fallback_families=tuple(fallback_families),
                    family_parity={},
                    regression_flags=(),
                    overlay_refs={
                                        "primitives_overlay_dir": primitive_ref,
                        "fabric_profile": fabric_ref,
                    },
                )

        stages_summary: dict[str, Any] = {
            "env_abi": {"status": "SUCCEEDED", "artifact": f"{rev_prefix}env_abi.json", "sha256": env_abi_sha},
            "l0_curves": {
                "status": l0_status,
                "profile": str(spec.metadata.get("profile") or "quick"),
                "ops_completed": sorted_completed,
                "ops_quarantined": truly_quarantined,
                "total_qualified_cases": total_qualified,
                "total_abi_unsupported": total_abi_unsup,
                "total_over_budget": total_over_budget,
            },
            "hccl_fabric": {
                "status": hccl_status,
                "artifact": fabric_ref,
                "tiers_fitted": tiers_fitted,
                "rank_groups": sorted(rank_groups_seen),
            },
            "one_layer_subgraph": s4_stage_summary,
            "sim_reconcile": s5_stage_summary,
        }
        empirical_summary: dict[str, Any] = {
            "timing_protocol_id": str(
                env_doc.get("timing_protocol_id") or spec.metadata.get("timing_protocol_id") or ""
            ),
            "l0_families": l0_families_summary,
            "hccl_summary": hccl_summary,
            "abi_matrix_summary": {
                "supported_builders": int(abi_sum.get("supported_builders") or 0),
                "unsupported_builders": int(abi_sum.get("unsupported_builders") or 0),
                "failed_canaries": int(abi_sum.get("failed_canaries") or 0),
            },
        }
        if merged_one_layer is not None:
            empirical_summary["one_layer_summary"] = dict(merged_one_layer.get("summary") or {})

        # 7. Write diff_report.md (< 64 KiB)
        preview_body = {
            "bundle_tier": bundle_phase,
            "provenance_tag": provenance_tag,
            "stack_fingerprint": stack_fp,
            "env_fingerprint_id": env_fp_id,
            "campaign_id": campaign_id,
            "target_stack": target_stack,
            "stages": stages_summary,
            "empirical_summary": empirical_summary,
            "sim_alignment": sim_alignment.to_dict(),
        }
        _write_bundle_file(
            "diff_report.md",
            _render_diff_report_md(
                preview_body,
                one_layer_alignment=merged_one_layer,
                subgraph_parity=subgraph_parity,
            ),
            name="diff_report",
            kind="diff_report",
            schema_ver="mindie-calibration-report/1",
        )

        # 8. Build, privacy-verify, and seal calibration_bundle.v1.json inside staging root
        unsealed_manifest = CalibrationBundleManifest(
            schema_version="mindie-calibration-bundle/1",
            phase="phase_b_sim_aligned" if bundle_phase == "phase_b_sim_aligned" else "phase_a_empirical",
            target_stack=target_stack,
            env_fingerprint_id=env_fp_id,
            artifacts=tuple(bundle_artifacts),
            sim_alignment=sim_alignment,
            stack_fingerprint=stack_fp,
            campaign_id=campaign_id,
            created_utc=now_utc,
            provenance_tag=provenance_tag,
            privacy_verified=True,
            stages=stages_summary,
            empirical_summary=empirical_summary,
            bundle_sha256="",
        )
        raw_dict = unsealed_manifest.to_dict()
        raw_dict.pop("bundle_sha256", None)
        for artifact in raw_dict["artifacts"]:
            artifact["acquisition_status"] = "succeeded" if artifact["qualified"] else "unmeasured"
        clean_dict = abi_portable.portable_receipt(raw_dict)
        violations = abi_portable.portable_violations(clean_dict)
        if violations:
            raise CalibrationBundleIntegrityError(
                f"Calibration bundle failed portable privacy verification: {', '.join(violations)}",
                error_code="CALIBRATION_BUNDLE_PRIVACY_VIOLATION",
            )
        bundle_digest = canonical_bundle_sha256(clean_dict)
        clean_dict["bundle_sha256"] = bundle_digest
        staged_bundle_json = stage_root / bundle_json_name
        atomic_write_text(
            staged_bundle_json,
            json.dumps(clean_dict, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
        verify_workflow_calibration_bundle(staged_bundle_json)
        bundle_file_sha, bundle_file_size = sha256_file_with_size(staged_bundle_json)

        # 9. Write sealed manifest.json inside staging root
        manifest_payload = abi_portable.portable_receipt(
            {
                "schema": CALIBRATION_MANIFEST_SCHEMA,
                "bundle_file": bundle_json_name,
                "bundle_sha256": bundle_digest,
                "bundle_file_sha256": bundle_file_sha,
                "stack_fingerprint": stack_fp,
                "env_fingerprint_id": env_fp_id,
                "created_utc": now_utc,
                "privacy_verified": True,
                "files": manifest_files,
            }
        )
        atomic_write_text(
            stage_root / "manifest.json",
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )

        # 10. Atomically swap staged bundle directory into place (inside campaign.lock!)
        if stage_dir is not None:
            _atomic_swap_staged_bundle_dir(stage_dir, bundle_dir)
    finally:
        if stage_dir is not None and stage_dir.exists():
            try:
                shutil.rmtree(stage_dir)
            except TimeoutError:
                raise
            except OSError as exc:
                _LOGGER.warning("Cleanup of leftover calibration staging dir %s failed: %s", stage_dir, exc)

    # 11. Link bundle from campaign artifacts directory atomically (Seam W2)
    campaign_link = {
        "schema": "mindie-calibration-bundle-ref/1",
        "campaign_id": campaign_id,
        "stack_fingerprint": stack_fp,
        "env_fingerprint_id": env_fp_id,
        "bundle_path": str(bundle_json_path),
        "bundle_sha256": bundle_digest,
        "bundle_file_sha256": bundle_file_sha,
        "created_utc": now_utc,
    }
    atomic_write_text(
        campaign_dir / "artifacts" / "calibration_bundle_ref.json",
        json.dumps(campaign_link, indent=2, sort_keys=True) + "\n",
        mode=0o600,
    )

    bundle_art = ArtifactRecord(
        artifact_id=f"art_calibration_bundle_{bundle_file_sha[:12]}",
        name="calibration_bundle",
        path=str(bundle_json_path),
        kind="calibration_bundle",
        schema_version=CALIBRATION_BUNDLE_SCHEMA,
        location_type="local",
        sha256=bundle_file_sha,
        size_bytes=bundle_file_size,
        generation=1,
        qualified=True,
        created_at_utc=now_utc,
    )
    return bundle_json_path, bundle_art


def _normalize_run_options(
    options: WorkflowRunOptions | None,
    *,
    bundle_out_dir: Path | str | None = None,
) -> WorkflowRunOptions:
    opts = options if options is not None else WorkflowRunOptions()
    norm_stage = _normalize_from_stage(opts.from_stage)
    resolved_summary_out = opts.out_path
    if resolved_summary_out is not None and bundle_out_dir is not None:
        bundle_p = Path(bundle_out_dir).expanduser()
        sum_p = Path(resolved_summary_out).expanduser()
        if sum_p == bundle_p:
            resolved_summary_out = (
                bundle_p.parent / "summary.json"
                if bundle_p.suffix.lower() == ".json"
                else bundle_p / "summary.json"
            )
    if norm_stage == opts.from_stage and resolved_summary_out == opts.out_path:
        return opts
    return WorkflowRunOptions(
        state_dir=opts.state_dir,
        campaign_id=opts.campaign_id,
        resume=opts.resume,
        max_failures=opts.max_failures,
        dry_run=opts.dry_run,
        allow_cross_sku_overlay=opts.allow_cross_sku_overlay,
        retry_failed=opts.retry_failed,
        reconcile_confirmed=opts.reconcile_confirmed,
        from_stage=norm_stage,
        concurrency=opts.concurrency,
        include_terminal=opts.include_terminal,
        out_path=resolved_summary_out,
    )


def run_calibrate_stack(
    *,
    framework: str | None = None,
    cann: str = "auto",
    sku: str = "auto",
    host: str = "local",
    profile: str = "quick",
    out_dir: Path | str | None = None,
    allow_cross_sku_overlay: bool = False,
    with_1layer: bool | None = None,
    enable_phase_b: bool | None = None,
    archetypes: Sequence[str] | str | None = None,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    s4_capture_cmd: str | Sequence[str] | None = None,
    s4_trace_dir: Path | str | None = None,
    require_sim_alignment: bool = False,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    stage_runner: CalibrationStageRunner | None = None,
    remote_runner: Any | None = None,
    lease_manager: Any | None = None,
    **kwargs: Any,
) -> CampaignSummary:
    """Execute resumable stack calibration (S1-S5) and atomically publish portable bundle/1."""
    effective_out = out_dir if out_dir is not None else kwargs.get("out")
    opts = _normalize_run_options(options, bundle_out_dir=effective_out)
    eff_kernel = kernel if kernel is not None else CampaignKernel(state_dir=opts.state_dir)

    # Support explicit `--resume <campaign_id>` routed through run_calibrate_stack
    if opts.resume and opts.campaign_id:
        return resume_calibrate_stack(
            opts.campaign_id,
            options=opts,
            kernel=eff_kernel,
            stage_runner=stage_runner,
            remote_runner=remote_runner,
            lease_manager=lease_manager,
            out_dir=effective_out,
            with_1layer=with_1layer,
            enable_phase_b=enable_phase_b,
            archetypes=archetypes,
            model_spec_or_id=model_spec_or_id,
            s4_capture_cmd=s4_capture_cmd,
            s4_trace_dir=s4_trace_dir,
            require_sim_alignment=require_sim_alignment,
            **kwargs,
        )

    eff_phase_b = enable_phase_b
    if eff_phase_b is None and opts.from_stage in _PHASE_B_STAGE_IDS:
        eff_phase_b = True
    eff_with_1layer = with_1layer
    if eff_with_1layer is None and opts.from_stage == "one_layer_subgraph":
        eff_with_1layer = True

    spec = build_calibrate_stack_campaign_spec(
        framework=framework,
        cann=cann,
        sku=sku,
        host=host,
        profile=profile,
        out_dir=effective_out,
        allow_cross_sku_overlay=allow_cross_sku_overlay or opts.allow_cross_sku_overlay,
        with_1layer=eff_with_1layer,
        enable_phase_b=eff_phase_b,
        archetypes=archetypes,
        model_spec_or_id=model_spec_or_id,
        s4_capture_cmd=s4_capture_cmd,
        s4_trace_dir=s4_trace_dir,
        require_sim_alignment=require_sim_alignment,
        campaign_id=opts.campaign_id,
        **kwargs,
    )
    lease_lifecycle = (
        _CalibrateLeaseLifecycle(str(spec.metadata.get("host") or host), lease_manager=lease_manager)
        if _is_remote_host(spec.metadata.get("host") or host)
        else None
    )
    executor = _make_calibrate_executor(
        spec,
        stage_runner=stage_runner,
        remote_runner=remote_runner,
        lease_lifecycle=lease_lifecycle,
    )

    def _before_finalize(
        conn: sqlite3.Connection,
        cdir: Path,
        final_state: CampaignState,
        _counts: Mapping[str, int],
    ) -> tuple[ArtifactRecord, ...]:
        published = _publish_calibration_bundle_from_conn(
            conn=conn,
            campaign_dir=cdir,
            campaign_id=cdir.name,
            spec=spec,
            out_dir=effective_out,
            final_state=final_state,
        )
        if published is None:
            return ()
        return (published[1],)

    try:
        return eff_kernel.run(
            spec,
            executor,
            options=opts,
            before_finalize_hook=_before_finalize,
        )
    finally:
        if lease_lifecycle is not None:
            lease_lifecycle.release()


def _reconstruct_spec_from_inspected(inspected: Mapping[str, Any]) -> CampaignSpec:
    camp = inspected["campaign"]
    wf_type = WorkflowType(str(camp["workflow_type"]))
    if wf_type is not WORKFLOW_TYPE:
        raise CampaignSpecMismatchError(
            str(camp["campaign_id"]),
            f"existing campaign has workflow_type={wf_type.value!r}, expected {WORKFLOW_TYPE.value!r}",
            error_code="CAMPAIGN_WORKFLOW_MISMATCH",
        )
    spec_doc = json.loads(str(camp["spec_canonical_json"]))
    stages = tuple(
        StageSpec(
            stage_id=str(s["stage_id"]),
            stage_order=int(s["stage_order"]),
            depends_on=tuple(json.loads(str(s.get("depends_on_json") or "[]"))),
        )
        for s in (inspected.get("stages") or ())
    )
    units: list[WorkUnitSpec] = []
    for urow in inspected.get("units") or ():
        raw_dom = json.loads(urow["dominance_key_json"]) if urow.get("dominance_key_json") else None
        dom_key = (
            (str(raw_dom[0]), int(raw_dom[1]), int(raw_dom[2]))
            if isinstance(raw_dom, list) and len(raw_dom) == 3
            else None
        )
        units.append(
            WorkUnitSpec(
                unit_id=str(urow["unit_id"]),
                stage_id=str(urow["stage_id"]),
                unit_order=int(urow["unit_order"]),
                params=json.loads(str(urow.get("params_canonical_json") or "{}")),
                upstream_unit_ids=tuple(json.loads(str(urow.get("depends_on_units_json") or "[]"))),
                oom_dominance_key=dom_key,
                max_retries=max(0, int(urow.get("max_attempts", 3)) - 1),
                target_host=str(urow["target_host"]) if urow.get("target_host") is not None else None,
            )
        )
    return CampaignSpec(
        workflow_type=WORKFLOW_TYPE,
        units=tuple(units),
        schema_version=str(spec_doc.get("schema_version") or camp.get("schema_version") or "mindie-calibrate-stack-spec/1"),
        campaign_id=str(camp["campaign_id"]),
        env_fingerprint_id=str(spec_doc.get("env_fingerprint_id") or "env-default"),
        stages=stages,
        metadata=dict(spec_doc.get("metadata") or {}),
        exp_id=str(camp["exp_id"]) if camp.get("exp_id") is not None else None,
        max_failures=max(1, int(camp.get("max_failures", 3))),
        concurrency=max(1, int(camp.get("concurrency", 1))),
        oom_prune_enabled=bool(camp.get("oom_prune_enabled", 1)),
    )


def _upgrade_phase_a_campaign_for_phase_b(
    *,
    campaign_dir: Path,
    campaign_id: str,
    spec: CampaignSpec,
    from_stage: str | None,
    with_1layer: bool | None,
    archetypes: Sequence[str] | str | None,
    model_spec_or_id: Any,
    s4_capture_cmd: str | None = None,
    s4_trace_dir: str | None = None,
    require_sim_alignment: bool = False,
) -> CampaignSpec:
    """[Cohesive-Pipeline] Transactionally append Phase B Stages 4-5 onto a Phase A campaign without touching S1-S3."""
    existing_stage_ids = {s.stage_id for s in spec.resolved_stages()}
    existing_unit_ids = {u.unit_id for u in spec.units}
    has_s4_input = bool(s4_capture_cmd) or (s4_trace_dir is not None)
    wants_active_s4 = (
        with_1layer is True
        or has_s4_input
        or (with_1layer is None and from_stage == "one_layer_subgraph")
    )
    need_stage4_units = (
        "one_layer_subgraph" not in existing_stage_ids
        or (wants_active_s4 and "s4_one_layer_disabled" in existing_unit_ids)
    )
    need_stage5 = "sim_reconcile" not in existing_stage_ids
    if not need_stage4_units and not need_stage5:
        return spec

    meta = dict(spec.metadata)
    profile = str(meta.get("profile") or "quick")
    sku = str(meta.get("sku") or "auto")
    soc_arch = str(meta.get("soc_arch") or "unknown")
    from mindie_agent.integrations.sim_adapter import DEFAULT_SERVING_STACK

    fw_name = str(meta.get("framework_name") or DEFAULT_SERVING_STACK)
    host = str(meta.get("host") or "local")
    eff_stage4_enabled = (
        bool(with_1layer)
        if with_1layer is not None
        else (has_s4_input or from_stage == "one_layer_subgraph")
    )
    eff_archetypes = (
        _normalize_str_sequence(archetypes)
        or _normalize_str_sequence(meta.get("archetypes"))
        or (("dense_gqa",) if profile == "quick" else _DEFAULT_ONE_LAYER_ARCHETYPES)
    )
    eff_model = model_spec_or_id if model_spec_or_id is not None else meta.get("model_spec_or_id")

    # Preserve all S1-S3 stages/units intact; replace placeholder s4_one_layer_disabled only when enabling Stage 4.
    kept_units = [
        u
        for u in spec.units
        if not (need_stage4_units and u.unit_id == "s4_one_layer_disabled")
    ]
    next_order = max((u.unit_order for u in kept_units), default=0) + 1
    phase_b_stages, phase_b_units = _build_phase_b_stages_and_units(
        start_order_idx=next_order,
        profile=profile,
        sku=sku,
        soc_arch=soc_arch,
        framework_name=fw_name,
        host=host,
        stage4_enabled=eff_stage4_enabled,
        archetypes=eff_archetypes,
        model_spec_or_id=eff_model,
        with_1layer_explicit=bool(with_1layer is True),
        s4_capture_cmd=s4_capture_cmd,
        s4_trace_dir=s4_trace_dir,
        require_sim_alignment=require_sim_alignment,
    )

    new_stages = [s for s in phase_b_stages if s.stage_id not in existing_stage_ids]
    kept_unit_ids = {u.unit_id for u in kept_units}
    new_units = [u for u in phase_b_units if u.unit_id not in kept_unit_ids]

    merged_stages = tuple(sorted((*spec.resolved_stages(), *new_stages), key=lambda s: (s.stage_order, s.stage_id)))
    merged_units = tuple(sorted((*kept_units, *new_units), key=lambda u: (u.unit_order, u.unit_id)))
    meta["enable_phase_b"] = True
    if require_sim_alignment:
        meta["require_sim_alignment"] = True
    meta["with_1layer"] = eff_stage4_enabled
    meta["archetypes"] = list(eff_archetypes)
    if eff_model is not None:
        meta["model_spec_or_id"] = _serialize_model_spec_param(eff_model)

    upgraded_spec = CampaignSpec(
        workflow_type=spec.workflow_type,
        units=merged_units,
        schema_version=spec.schema_version,
        campaign_id=spec.campaign_id,
        env_fingerprint_id=spec.env_fingerprint_id,
        stages=merged_stages,
        metadata=meta,
        exp_id=spec.exp_id,
        max_failures=max(spec.max_failures, len(merged_units)),
        concurrency=spec.concurrency,
        oom_prune_enabled=spec.oom_prune_enabled,
    )

    lock = FileLock(campaign_dir / "campaign.lock", shared=False, deadline=Deadline.from_timeout(0.0))
    try:
        with lock:
            db_path = campaign_dir / "campaign.sqlite3"
            conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=False, busy_timeout_ms=5000))
            if conn is None:
                raise CampaignNotFoundError(campaign_id, campaign_dir)
            try:
                conn.row_factory = sqlite3.Row
                camp_row = conn.execute(
                    "SELECT spec_canonical_json FROM campaigns WHERE campaign_id = ?",
                    (campaign_id,),
                ).fetchone()
                if camp_row is None:
                    raise CampaignNotFoundError(campaign_id, campaign_dir)
                existing_spec_obj = json.loads(str(camp_row["spec_canonical_json"]))
                if not isinstance(existing_spec_obj, dict):
                    raise CampaignSpecMismatchError(campaign_id, "persisted spec_canonical_json is not a mapping")

                # Preserve exact persisted S1-S3 unit records in spec_canonical_json so identity matches 100%.
                unit_entries = [
                    entry
                    for entry in (existing_spec_obj.get("units") or ())
                    if isinstance(entry, Mapping)
                    and not (need_stage4_units and entry.get("unit_id") == "s4_one_layer_disabled")
                ]
                for u in new_units:
                    unit_entries.append(
                        {
                            "unit_id": u.unit_id,
                            "stage_id": u.stage_id,
                            "unit_order": u.unit_order,
                            "params": json.loads(canonical_bytes(dict(u.params)).decode("ascii")),
                            "upstream_unit_ids": list(u.upstream_unit_ids),
                            "oom_dominance_key": list(u.oom_dominance_key) if u.oom_dominance_key else None,
                        }
                    )
                unit_entries.sort(key=lambda e: (int(e["unit_order"]), str(e["unit_id"])))
                updated_spec_obj = {
                    "schema_version": upgraded_spec.schema_version,
                    "workflow_type": upgraded_spec.workflow_type.value,
                    "env_fingerprint_id": upgraded_spec.env_fingerprint_id,
                    "metadata": meta,
                    "units": unit_entries,
                }
                spec_json = canonical_bytes(updated_spec_obj).decode("ascii")
                spec_sha = hashlib.sha256(spec_json.encode("ascii")).hexdigest()
                now = _utc_now_iso()

                with transaction(conn, mode="IMMEDIATE"):
                    if need_stage4_units and "s4_one_layer_disabled" in existing_unit_ids:
                        conn.execute(
                            "DELETE FROM work_units WHERE campaign_id = ? AND unit_id = 's4_one_layer_disabled'",
                            (campaign_id,),
                        )
                    for st in new_stages:
                        init_stage_state = (
                            UnitState.SKIPPED.value
                            if (st.stage_id == "one_layer_subgraph" and not eff_stage4_enabled)
                            else UnitState.PENDING.value
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO stages (
                                campaign_id, stage_id, stage_order, depends_on_json, state
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                campaign_id,
                                st.stage_id,
                                st.stage_order,
                                canonical_bytes(list(st.depends_on)).decode("ascii"),
                                init_stage_state,
                            ),
                        )
                    for u in new_units:
                        base_key = compute_idempotency_key(
                            upgraded_spec.workflow_type,
                            upgraded_spec.schema_version,
                            u.stage_id,
                            upgraded_spec.env_fingerprint_id,
                            u.params,
                        )
                        is_disabled_s4 = u.stage_id == "one_layer_subgraph" and not eff_stage4_enabled
                        init_u_state = UnitState.SKIPPED.value if is_disabled_s4 else UnitState.PENDING.value
                        skip_reason = "disabled_by_profile" if is_disabled_s4 else None
                        init_summary = (
                            canonical_bytes({"reason": "disabled_by_profile", "skipped": True}).decode("ascii")
                            if is_disabled_s4
                            else None
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO work_units (
                                campaign_id, unit_id, stage_id, unit_order, idempotency_key,
                                env_fingerprint_id, target_host, params_canonical_json,
                                depends_on_units_json, dominance_key_json, state, max_attempts,
                                skip_reason, result_summary_json, created_at_utc, updated_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                campaign_id,
                                u.unit_id,
                                u.stage_id,
                                u.unit_order,
                                base_key,
                                upgraded_spec.env_fingerprint_id,
                                u.target_host,
                                canonical_bytes(dict(u.params)).decode("ascii"),
                                canonical_bytes(list(u.upstream_unit_ids)).decode("ascii"),
                                init_u_state,
                                u.max_retries + 1,
                                skip_reason,
                                init_summary,
                                now,
                                now,
                            ),
                        )
                    conn.execute(
                        """
                        UPDATE campaigns
                        SET spec_sha256 = ?, spec_canonical_json = ?, max_failures = ?, updated_at_utc = ?
                        WHERE campaign_id = ?
                        """,
                        (spec_sha, spec_json, upgraded_spec.max_failures, now, campaign_id),
                    )
                try:
                    atomic_write_text(campaign_dir / "spec.canonical.json", spec_json + "\n", mode=0o600)
                except TimeoutError:
                    raise
                except OSError as exc:
                    _LOGGER.warning("Unable to update spec.canonical.json on Phase B upgrade: %s", exc)
            finally:
                conn.close()
    except LockContentionError as exc:
        raise CampaignLockedError(exc.lock_path, str(exc), holder_pid=exc.holder_pid) from exc

    return upgraded_spec


def resume_calibrate_stack(
    campaign_id: str,
    *,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    stage_runner: CalibrationStageRunner | None = None,
    remote_runner: Any | None = None,
    lease_manager: Any | None = None,
    with_1layer: bool | None = None,
    enable_phase_b: bool | None = None,
    archetypes: Sequence[str] | str | None = None,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    s4_capture_cmd: str | Sequence[str] | None = None,
    s4_trace_dir: Path | str | None = None,
    require_sim_alignment: bool = False,
    **kwargs: Any,
) -> CampaignSummary:
    """Resume an existing ``calibrate-stack`` campaign skipping identical ``SUCCEEDED`` units."""
    base_opts = _normalize_run_options(options)
    eff_kernel = kernel if kernel is not None else CampaignKernel(state_dir=base_opts.state_dir)
    inspected = eff_kernel.inspect(campaign_id, include_attempts=False)
    if inspected is None:
        raise CampaignNotFoundError(campaign_id, eff_kernel.campaign_dir(campaign_id))

    spec = _reconstruct_spec_from_inspected(inspected)
    if spec.metadata.get("offline"):
        if kwargs.get("fit_captures"):
            sources, _ = _offline_capture_sources(kwargs["fit_captures"])
            if sources != spec.metadata["fit_captures"]:
                raise CampaignSpecMismatchError(campaign_id, "fit captures differ from sealed campaign")
        if s4_capture_cmd is not None:
            raise CalibrationBundleIntegrityError("--offline requires archived observations for Stage 4")
    elif kwargs.get("offline") or kwargs.get("fit_captures"):
        raise CampaignSpecMismatchError(campaign_id, "offline capture requires a new campaign")

    out_dir = kwargs.get("out_dir") if kwargs.get("out_dir") is not None else spec.metadata.get("out_dir")
    sanitized_opts = _normalize_run_options(base_opts, bundle_out_dir=out_dir)

    eff_s4_cmd = _normalize_s4_capture_cmd(s4_capture_cmd)
    eff_s4_trace_dir = _normalize_s4_trace_dir(s4_trace_dir)
    eff_require_alignment = require_sim_alignment or spec.metadata.get("require_sim_alignment") is True
    if eff_require_alignment and enable_phase_b is False:
        raise CalibrationBundleIntegrityError(
            "Required Sim alignment needs the Phase B reconciliation stage",
            error_code="INVALID_CALIBRATION_ALIGNMENT_REQUEST",
        )
    force_alignment_stage = (
        require_sim_alignment and spec.metadata.get("require_sim_alignment") is not True
        and sanitized_opts.from_stage is None
    )
    if force_alignment_stage:
        sanitized_opts = replace(sanitized_opts, from_stage="sim_reconcile")

    wants_phase_b_upgrade = (
        sanitized_opts.from_stage in _PHASE_B_STAGE_IDS
        or enable_phase_b is True
        or with_1layer is True
        or bool(eff_s4_cmd)
        or (eff_s4_trace_dir is not None)
    )
    if wants_phase_b_upgrade and not sanitized_opts.dry_run:
        spec = _upgrade_phase_a_campaign_for_phase_b(
            campaign_dir=eff_kernel.campaign_dir(campaign_id),
            campaign_id=campaign_id,
            spec=spec,
            from_stage=sanitized_opts.from_stage,
            with_1layer=with_1layer,
            archetypes=archetypes,
            model_spec_or_id=model_spec_or_id,
            s4_capture_cmd=eff_s4_cmd,
            s4_trace_dir=eff_s4_trace_dir,
            require_sim_alignment=eff_require_alignment,
        )

    resume_opts = WorkflowRunOptions(
        state_dir=sanitized_opts.state_dir,
        campaign_id=campaign_id,
        resume=True,
        max_failures=sanitized_opts.max_failures,
        dry_run=sanitized_opts.dry_run,
        allow_cross_sku_overlay=sanitized_opts.allow_cross_sku_overlay,
        retry_failed=sanitized_opts.retry_failed,
        reconcile_confirmed=sanitized_opts.reconcile_confirmed,
        from_stage=sanitized_opts.from_stage,
        concurrency=sanitized_opts.concurrency,
        include_terminal=sanitized_opts.include_terminal,
        out_path=sanitized_opts.out_path,
    )
    res_host = str(spec.metadata.get("host") or "local")
    lease_lifecycle = (
        _CalibrateLeaseLifecycle(res_host, lease_manager=lease_manager)
        if _is_remote_host(res_host)
        else None
    )
    executor = _make_calibrate_executor(
        spec,
        stage_runner=stage_runner,
        s4_capture_cmd_override=eff_s4_cmd,
        s4_trace_dir_override=eff_s4_trace_dir,
        require_sim_alignment_override=eff_require_alignment,
        remote_runner=remote_runner,
        lease_lifecycle=lease_lifecycle,
    )

    def _before_finalize(
        conn: sqlite3.Connection,
        cdir: Path,
        final_state: CampaignState,
        _counts: Mapping[str, int],
    ) -> tuple[ArtifactRecord, ...]:
        published = _publish_calibration_bundle_from_conn(
            conn=conn,
            campaign_dir=cdir,
            campaign_id=cdir.name,
            spec=spec,
            out_dir=out_dir,
            final_state=final_state,
            require_sim_alignment=eff_require_alignment,
        )
        if published is None:
            return ()
        return (published[1],)

    try:
        return eff_kernel.run(
            spec,
            executor,
            options=resume_opts,
            before_finalize_hook=_before_finalize,
        )
    finally:
        if lease_lifecycle is not None:
            lease_lifecycle.release()


def _resolve_bundle_member(bundle_dir: Path, raw_path: str) -> Path:
    text = str(raw_path or "").strip()
    if not text:
        raise CalibrationBundleIntegrityError("Empty artifact path in calibration bundle")
    candidate = Path(text)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        if ".." in Path(text).parts:
            raise CalibrationBundleIntegrityError(
                f"Path traversal rejected in calibration bundle artifact: {raw_path!r}"
            )
        resolved = (bundle_dir / candidate).resolve()
    if not is_subpath(resolved, bundle_dir.resolve()):
        raise CalibrationBundleIntegrityError(
            f"Artifact path escapes calibration bundle root: {raw_path!r}"
        )
    return resolved


def _load_v2_calibration_bundle(
    bundle_file: Path, payload: Mapping[str, Any], *, target_sku: str | None, allow_cross_sku_overlay: bool,
) -> CalibrationBundleManifest:
    custody = verify_workflow_calibration_bundle(bundle_file)
    mismatch = target_sku is not None and _resolve_calibration_sku(target_sku) != custody.sku_id
    if mismatch and not allow_cross_sku_overlay:
        raise CalibrationSkuMismatchError(custody.sku_id, target_sku)
    evidence = payload.get("sim_alignment") or {}
    aligned = evidence.get("present") is True
    alignment = CalibrationSimAlignment(
        present=aligned, baseline_id=evidence.get("baseline_id"),
        overall_mape_pct=evidence.get("overall_mape_pct"),
        overall_p90_ape_pct=evidence.get("overall_p90_ape_pct"),
        covered_families=tuple(evidence.get("covered_families") or ()),
        overlay_refs=evidence["overlay_refs"],
    )
    return CalibrationBundleManifest(
        schema_version="mindie-calibration-bundle/2",
        phase="phase_b_sim_aligned" if aligned else "phase_a_empirical",
        target_stack=dict(payload["target_stack"]),
        env_fingerprint_id=custody.env_fingerprint_id,
        stack_fingerprint=custody.stack_fingerprint,
        artifacts=tuple(
            ArtifactRecord(
                name=member.relative_path, path=member.relative_path, kind=member.role,
                sha256=member.sha256, size_bytes=member.size_bytes,
            ) for member in custody.verified_members
        ),
        sim_alignment=alignment,
        privacy_verified=payload.get("privacy_verified") is True,
        provenance_tag="user-calibrated-bundle-cross-sku-warning" if mismatch else "user-calibrated-empirical",
        bundle_sha256=custody.bundle_sha256,
    )


def load_calibration_bundle(
    bundle_path: Path | str,
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> CalibrationBundleManifest:
    """[Cohesive-Pipeline] Load and verify a portable Phase A or Phase B ``mindie-calibration-bundle/1``.

    Validates bundle schema, canonical ``bundle_sha256``, streaming SHA-256 of
    all referenced local artifacts (including `sim_overlay/*` & `subgraph/*`)
    and ``manifest.json`` entries, and enforces fail-closed SKU matching
    (raising ``CalibrationSkuMismatchError``, exit 2) unless
    ``allow_cross_sku_overlay=True``.
    """
    payload, bundle_file = read_calibration_manifest(bundle_path, failure=_bundle_read_failure)
    bundle_dir = bundle_file.parent
    try:
        assert_no_blackbox_luts(payload)
    except ValueError as exc:
        raise CalibrationBundleIntegrityError(str(exc), error_code="CALIBRATION_FIREWALL_BLACKBOX_REJECTED") from exc
    if payload.get("schema_version") == "mindie-calibration-bundle/2":
        return _load_v2_calibration_bundle(
            bundle_file, payload, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )

    if not isinstance(payload, Mapping):
        raise CalibrationBundleIntegrityError("Calibration bundle root must be a JSON object")

    schema_val = str(payload.get("schema_version") or payload.get("schema") or "")
    if schema_val != CALIBRATION_BUNDLE_SCHEMA:
        raise CalibrationBundleIntegrityError(
            f"Unsupported calibration bundle schema {schema_val!r}, expected {CALIBRATION_BUNDLE_SCHEMA!r}"
        )

    raw_target_stack = payload.get("target_stack")
    if not isinstance(raw_target_stack, Mapping):
        raise CalibrationBundleIntegrityError("Calibration bundle requires a target stack")
    bundle_sku = _resolve_calibration_sku(raw_target_stack.get("sku"))
    phase_val = str(payload.get("phase") or payload.get("bundle_tier") or "")
    tier_val = str(payload.get("bundle_tier") or phase_val)
    if phase_val not in ("phase_a_empirical", "phase_b_sim_aligned"):
        raise CalibrationBundleIntegrityError(
            f"Unsupported calibration bundle phase/tier: {phase_val!r}"
        )
    if tier_val != phase_val:
        raise CalibrationBundleIntegrityError(
            f"Conflicting calibration bundle phase={phase_val!r} and bundle_tier={tier_val!r}"
        )

    custody = verify_workflow_calibration_bundle(bundle_file)
    recorded_bundle_sha = custody.bundle_sha256
    if canonical_bundle_sha256(payload) != recorded_bundle_sha:
        raise CalibrationBundleIntegrityError("Calibration bundle changed while loading")
    if payload.get("privacy_verified") is not True:
        raise CalibrationBundleIntegrityError(
            "Calibration bundle requires an affirmative privacy attestation",
            error_code="CALIBRATION_BUNDLE_PRIVACY_UNVERIFIED",
        )
    violations = _import_profiler_bridge().load_abi_portable().portable_violations(payload)
    if violations:
        raise CalibrationBundleIntegrityError(
            f"Calibration bundle failed portable privacy verification: {', '.join(violations)}",
            error_code="CALIBRATION_BUNDLE_PRIVACY_VIOLATION",
        )

    # Verify all referenced local artifacts' SHA-256 digests (including sim_overlay/* & subgraph/*)
    verified_artifacts: list[ArtifactRecord] = []
    verified_paths: set[str] = set()
    overlay_members = {
        member.relative_path for member in custody.verified_members if member.role != "artifact"
    }
    for raw_art in payload.get("artifacts") or ():
        if not isinstance(raw_art, Mapping):
            raise CalibrationBundleIntegrityError("Malformed artifact entry in calibration bundle")
        art_path_str = raw_art.get("path")
        if not isinstance(art_path_str, str) or not art_path_str.strip():
            raise CalibrationBundleIntegrityError("Bundle artifact requires a nonempty path")
        qualification = raw_art.get("qualified")
        quarantined = raw_art.get("quarantined", False)
        successful = ("ok", "succeeded", "SUCCEEDED", "completed")
        contradicted = any(key in raw_art and raw_art[key] not in successful for key in ("acquisition_status", "status"))
        if (type(qualification) is not bool or type(quarantined) is not bool
                or (qualification and (quarantined or contradicted))
                or (art_path_str in overlay_members and qualification is not True)):
            raise CalibrationBundleIntegrityError(
                f"Invalid qualification for bundle artifact {raw_art.get('path')!r}",
                error_code="CALIBRATION_ARTIFACT_QUALIFICATION_INVALID",
            )
        loc_type = "remote_ref" if raw_art.get("location_type") == "remote_ref" else "local"
        declared_sha = str(raw_art.get("sha256") or "") or None
        if loc_type == "local":
            if declared_sha is None or len(declared_sha) != 64:
                raise CalibrationBundleIntegrityError(
                    f"Local bundle artifact {art_path_str!r} missing valid 64-hex sha256"
                )
            resolved_member = _resolve_bundle_member(bundle_dir, art_path_str)
            if not resolved_member.is_file():
                raise CalibrationBundleIntegrityError(
                    f"Referenced calibration bundle artifact missing: {art_path_str!r}"
                )
            actual_sha, actual_size = sha256_file_with_size(resolved_member)
            if actual_sha != declared_sha:
                raise CalibrationBundleIntegrityError(
                    f"Artifact SHA-256 mismatch for {art_path_str!r}: "
                    f"declared={declared_sha} actual={actual_sha}"
                )
            verified_paths.add(art_path_str)
            size_b = actual_size
        else:
            size_b = int(raw_art.get("size_bytes") or 0)

        verified_artifacts.append(
            ArtifactRecord(
                artifact_id=str(raw_art.get("artifact_id") or ""),
                name=str(raw_art.get("name") or Path(art_path_str).name or "artifact"),
                path=art_path_str,
                kind=str(raw_art.get("kind") or "artifact"),
                schema_version=str(raw_art.get("schema_version") or "mindie-artifact/1"),
                location_type=loc_type,
                host_alias=str(raw_art["host_alias"]) if raw_art.get("host_alias") is not None else None,
                sha256=declared_sha,
                size_bytes=size_b,
                generation=max(1, int(raw_art.get("generation") or 1)),
                quarantined=quarantined,
                qualified=qualification,
                unit_id=str(raw_art["unit_id"]) if raw_art.get("unit_id") is not None else None,
                attempt_id=str(raw_art["attempt_id"]) if raw_art.get("attempt_id") is not None else None,
                created_at_utc=str(raw_art.get("created_at_utc") or ""),
            )
        )

    # Verify sibling manifest.json digests if present
    manifest_file = bundle_dir / "manifest.json"
    if manifest_file.is_file():
        try:
            manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            raise CalibrationBundleIntegrityError(
                f"Cannot parse sibling manifest.json: {exc}"
            ) from exc
        if isinstance(manifest_doc, Mapping):
            decl_man_bundle_sha = str(manifest_doc.get("bundle_sha256") or "")
            if decl_man_bundle_sha and decl_man_bundle_sha != recorded_bundle_sha:
                raise CalibrationBundleIntegrityError(
                    f"Manifest bundle_sha256 mismatch: manifest={decl_man_bundle_sha} bundle={recorded_bundle_sha}"
                )
            if isinstance(manifest_doc.get("files"), Mapping):
                for rel_key, meta in manifest_doc["files"].items():
                    if not isinstance(meta, Mapping):
                        continue
                    decl_m_sha = str(meta.get("sha256") or "")
                    resolved_m = _resolve_bundle_member(bundle_dir, str(rel_key))
                    if not resolved_m.is_file():
                        raise CalibrationBundleIntegrityError(
                            f"Manifest entry missing on disk: {rel_key!r}"
                        )
                    actual_m_sha, _ = sha256_file_with_size(resolved_m)
                    if decl_m_sha and actual_m_sha != decl_m_sha:
                        raise CalibrationBundleIntegrityError(
                            f"Manifest SHA-256 mismatch for {rel_key!r}: "
                            f"declared={decl_m_sha} actual={actual_m_sha}"
                        )
                    verified_paths.add(str(rel_key))

    raw_align = payload.get("sim_alignment")
    align_map = raw_align if isinstance(raw_align, Mapping) else {}
    raw_overlays = align_map.get("overlay_refs")
    overlay_refs = (
        {str(k): (str(v) if v is not None else None) for k, v in raw_overlays.items()}
        if isinstance(raw_overlays, Mapping)
        else {}
    )
    # Verify declared Phase B overlay/subgraph refs stay inside bundle_dir and exist on disk.
    for ref_key in ("fabric_profile",):
        ref_rel = overlay_refs.get(ref_key)
        if ref_rel:
            resolved_ref = _resolve_bundle_member(bundle_dir, ref_rel)
            if not resolved_ref.is_file():
                raise CalibrationBundleIntegrityError(
                    f"Declared overlay_refs[{ref_key!r}] missing on disk: {ref_rel!r}"
                )
    raw_stages = payload.get("stages") if isinstance(payload.get("stages"), Mapping) else {}
    s4_meta = raw_stages.get("one_layer_subgraph") if isinstance(raw_stages.get("one_layer_subgraph"), Mapping) else {}
    s4_art_rel = s4_meta.get("artifact")
    if isinstance(s4_art_rel, str) and s4_art_rel.strip():
        resolved_s4 = _resolve_bundle_member(bundle_dir, s4_art_rel)
        if not resolved_s4.is_file():
            raise CalibrationBundleIntegrityError(
                f"Declared Stage 4 subgraph artifact missing on disk: {s4_art_rel!r}"
            )

    # Seam W10: Fail-closed SKU compatibility check
    target_stack = {**raw_target_stack, "sku": bundle_sku}
    provenance_tag = str(
        payload.get("provenance_tag")
        or ("user-calibrated-sim-aligned" if phase_val == "phase_b_sim_aligned" else "user-calibrated-empirical")
    )
    if target_sku is not None:
        req_sku = _resolve_calibration_sku(target_sku)
        if bundle_sku != req_sku:
            if not allow_cross_sku_overlay:
                raise CalibrationSkuMismatchError(bundle_sku, req_sku)
            provenance_tag = "user-calibrated-bundle-cross-sku-warning"

    sim_alignment = CalibrationSimAlignment(
        present=bool(align_map.get("present", phase_val == "phase_b_sim_aligned")),
        baseline_id=str(align_map["baseline_id"]) if align_map.get("baseline_id") is not None else None,
        overall_mape_pct=(
            float(align_map["overall_mape_pct"])
            if align_map.get("overall_mape_pct") is not None
            else None
        ),
        overall_p90_ape_pct=(
            float(align_map["overall_p90_ape_pct"])
            if align_map.get("overall_p90_ape_pct") is not None
            else None
        ),
        covered_families=tuple(str(x) for x in (align_map.get("covered_families") or ())),
        baseline_fallback_families=tuple(
            str(x) for x in (align_map.get("baseline_fallback_families") or ())
        ),
        family_parity=dict(align_map.get("family_parity") or {}),
        regression_flags=_format_regression_flags(align_map.get("regression_flags")),
        overlay_refs=overlay_refs,
    )

    return CalibrationBundleManifest(
        schema_version="mindie-calibration-bundle/1",
        phase="phase_b_sim_aligned" if phase_val == "phase_b_sim_aligned" else "phase_a_empirical",
        target_stack=target_stack,
        env_fingerprint_id=str(payload.get("env_fingerprint_id") or ""),
        artifacts=tuple(verified_artifacts),
        sim_alignment=sim_alignment,
        stack_fingerprint=str(payload.get("stack_fingerprint") or ""),
        campaign_id=str(payload.get("campaign_id") or ""),
        created_utc=str(payload.get("created_utc") or ""),
        provenance_tag=provenance_tag,
        privacy_verified=True,
        stages=dict(raw_stages),
        empirical_summary=dict(payload.get("empirical_summary") or {}),
        bundle_sha256=recorded_bundle_sha,
    )


def _bundle_read_failure(message: str, *, error_code: str = "CALIBRATION_BUNDLE_INVALID",
                         remediation: str | None = None) -> CalibrationBundleIntegrityError:
    return CalibrationBundleIntegrityError(message, error_code=error_code)


def _calibration_hardware(sku: str):
    try:
        return _import_profiler_bridge().calibration_chip_topology(sku)
    except RuntimeError as exc:
        raise CalibrationBundleIntegrityError(
            f"Invalid hardware preset for SKU {sku!r}: {exc}", error_code="CALIBRATION_HARDWARE_SCHEMA_INVALID",
        ) from exc
    except ValueError as exc:
        raise CalibrationBundleIntegrityError(
            f"Cannot resolve calibration SKU {sku!r}: {exc}", error_code="CALIBRATION_SKU_UNSUPPORTED",
        ) from exc


def _resolve_calibration_sku(raw: Any) -> str:
    return _calibration_hardware(raw).sku


def admit_calibration_bundle(
    bundle: Path | str | Mapping[str, Any], *, target_sku: str, allow_cross_sku_overlay: bool,
) -> dict[str, Any]:
    """Admit a sealed bundle and project its coverage without loading Sim."""
    path: Path | None = None
    if isinstance(bundle, Mapping):
        # Inline bundles can prove custody only for self-contained documents.
        try:
            wire = canonical_bytes(dict(bundle))
        except (TypeError, ValueError) as exc:
            raise CalibrationBundleIntegrityError("Invalid inline calibration bundle") from exc
        with tempfile.TemporaryDirectory(prefix="mindie-calibration-") as directory:
            inline = Path(directory) / "calibration_bundle.v1.json"
            inline.write_bytes(wire)
            manifest = load_calibration_bundle(inline)
    else:
        _, path = read_calibration_manifest(bundle, failure=_bundle_read_failure)
        manifest = load_calibration_bundle(path)

    source = manifest.target_stack["sku"]
    target = _resolve_calibration_sku(target_sku)
    cross_sku = source != target
    if cross_sku and not allow_cross_sku_overlay:
        raise CalibrationSkuMismatchError(source, target)

    covered = list(manifest.sim_alignment.covered_families)
    if not covered:
        families = manifest.empirical_summary.get("l0_families")
        if isinstance(families, Mapping):
            covered = sorted(families)
        if (
            manifest.empirical_summary.get("hccl_summary") or manifest.sim_alignment.overlay_refs.get("fabric_profile")
        ) and "hccl" not in covered:
            covered.append("hccl")
    standard_families = ("matmul", "gmm", "mla", "fia", "moe", "norm", "quant", "recurrent", "dma", "hccl")
    fallback = list(manifest.sim_alignment.baseline_fallback_families) or [
        family for family in standard_families if family not in covered
    ]
    return {
        "applied": False,
        "admitted": True,
        "bundle_path": str(path) if path is not None else None,
        "bundle_sha256": manifest.bundle_sha256,
        "bundle_sku": source,
        "target_sku": target,
        "phase": manifest.phase,
        "stack_fingerprint": manifest.stack_fingerprint,
        "cross_sku_overlay": cross_sku,
        "covered_families": covered,
        "baseline_fallback_families": fallback,
        "warnings": [f"cross_sku_calibration_overlay:{source}->{target}"] if cross_sku else [],
    }


def _normalize_sku_token(raw_sku: str) -> str:
    cleaned = str(raw_sku or "").strip()
    if not cleaned:
        return ""
    return (_import_profiler_bridge().resolve_hardware_sku(cleaned) or cleaned).lower()


def _parse_bundle_timestamp_epoch(doc: Mapping[str, Any], fallback_mtime: float) -> float:
    """Parse ISO-8601 bundle timestamp to UTC epoch seconds, falling back to file mtime."""
    for key in ("generated_at_utc", "created_utc", "updated_at_utc", "timestamp_utc"):
        raw = doc.get(key)
        if isinstance(raw, str) and raw.strip():
            epoch = parse_iso_epoch_or_warn(raw.strip(), component=key, naive_timezone=UTC)
            if epoch is not None:
                return epoch
    return fallback_mtime


def _bundle_overlay_refs_valid(doc: Mapping[str, Any], bundle_dir: Path) -> bool:
    """Verify any declared `sim_alignment.overlay_refs` files exist safely inside `bundle_dir`."""
    sim_align = doc.get("sim_alignment")
    if sim_align is None:
        return True
    if not isinstance(sim_align, Mapping):
        return False
    overlay_refs = sim_align.get("overlay_refs")
    if overlay_refs is None:
        return True
    if not isinstance(overlay_refs, Mapping):
        return False
    try:
        root_resolved = bundle_dir.resolve()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("calibration_root_resolve_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return False
    for ref_key, raw_rel in overlay_refs.items():
        if raw_rel is None:
            continue
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            return False
        rel_path = Path(raw_rel.strip())
        if rel_path.is_absolute() or ".." in rel_path.parts:
            return False
        candidate = bundle_dir / rel_path
        try:
            resolved = candidate.resolve()
            member = candidate / "manifest.json" if ref_key == "primitives_overlay_dir" else candidate
            if not resolved.is_relative_to(root_resolved) or not member.is_file():
                return False
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("calibration_member_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return False
    return True


def _extract_bundle_sku_tokens(doc: Mapping[str, Any]) -> set[str]:
    """Extract normalized SKU tokens from `target_stack`, `target`, or top-level `sku`/`skus`."""
    tokens: set[str] = set()
    blocks: list[Mapping[str, Any]] = [doc]
    for key in ("target_stack", "target"):
        val = doc.get(key)
        if isinstance(val, Mapping):
            blocks.append(val)
    for blk in blocks:
        single = blk.get("sku")
        if isinstance(single, str) and single.strip():
            norm = _normalize_sku_token(single)
            if norm:
                tokens.add(norm)
        multi = blk.get("skus")
        if isinstance(multi, Sequence) and not isinstance(multi, (str, bytes)):
            for item in multi:
                if isinstance(item, str) and item.strip():
                    norm = _normalize_sku_token(item)
                    if norm:
                        tokens.add(norm)
    return tokens


def _collect_calibration_json_candidates(cal_root: Path, *, max_depth: int = 6, max_files: int = 2000) -> list[Path]:
    """Recursively scan `cal_root` for `*.json` files without following symlinks or creating files."""
    candidates: list[Path] = []
    root_parts = len(cal_root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(cal_root, followlinks=False):
            cur_dir = Path(dirpath)
            dirnames.sort()
            if len(cur_dir.parts) - root_parts >= max_depth:
                dirnames[:] = []
            for fname in sorted(filenames):
                if not fname.lower().endswith(".json"):
                    continue
                candidates.append(cur_dir / fname)
                if len(candidates) >= max_files:
                    return candidates
    except TimeoutError:
        raise
    except OSError:
        return candidates
    return candidates


def discover_calibration_bundle(
    sku: str,
    *,
    cann_version: str | None = None,
    framework: str | None = None,
    data_home: Path | str | None = None,
) -> Path | None:
    """Auto-discover the freshest valid `(sku, cann_version, framework)` calibration bundle (read-only).

    Scans `$MINDIE_DATA_HOME/calibrations/*.json` and subdirectories without any disk writes.
    Validates `mindie-calibration-bundle/1` schema & target SKU match, preferring `phase_b_sim_aligned`,
    exact `(sku, cann, framework)` matches, and freshest valid bundle deterministically.
    """
    target_sku_norm = _normalize_sku_token(sku)
    if not target_sku_norm or target_sku_norm in ("auto", "unknown"):
        return None
    cal_root = (Path(data_home).expanduser() / "calibrations") if data_home is not None else resolve_calibrations_root()
    try:
        if not cal_root.is_dir():
            return None
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("calibration_root_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None

    req_cann = str(cann_version or "").strip().lower()
    if req_cann in ("", "auto", "unknown"):
        req_cann = ""
    req_fw = str(framework or "").strip().lower().split("@", 1)[0].replace("_", "-")
    if req_fw in ("", "auto", "unknown"):
        req_fw = ""

    candidate_files = _collect_calibration_json_candidates(cal_root)
    scored: list[tuple[tuple[int, int, int, float, float, str], Path, dict[str, Any]]] = []

    for bfile in candidate_files:
        try:
            st = bfile.stat()
            if st.st_size > 16 * 1024 * 1024:
                continue
            doc = json.loads(bfile.read_text(encoding="utf-8"))
            mtime = float(st.st_mtime)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            record_degraded("calibration_bundle_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
        if not isinstance(doc, dict):
            continue
        schema_val = str(doc.get("schema_version") or doc.get("schema") or "")
        if schema_val not in CALIBRATION_BUNDLE_SCHEMAS:
            continue
        if "target_stack" in doc and doc["target_stack"] is not None and not isinstance(doc["target_stack"], Mapping):
            continue
        if "target" in doc and doc["target"] is not None and not isinstance(doc["target"], Mapping):
            continue
        if not _bundle_overlay_refs_valid(doc, bfile.parent):
            continue

        bundle_skus = _extract_bundle_sku_tokens(doc)
        if target_sku_norm not in bundle_skus:
            continue

        tstack = doc.get("target_stack") if isinstance(doc.get("target_stack"), Mapping) else (
            doc.get("target") if isinstance(doc.get("target"), Mapping) else {}
        )
        try:
            verify_workflow_calibration_bundle(bfile)
        except CalibrationBundleIntegrityError:
            continue
        raw_cann = tstack.get("cann")
        if isinstance(raw_cann, Mapping):
            bundle_cann = str(raw_cann.get("version") or "").strip().lower()
        elif isinstance(raw_cann, str):
            bundle_cann = raw_cann.strip().lower()
        else:
            bundle_cann = str(tstack.get("cann_version") or doc.get("cann_version") or "").strip().lower()

        raw_fw = tstack.get("framework")
        if isinstance(raw_fw, Mapping):
            bundle_fw = str(raw_fw.get("name") or "").strip().lower().split("@", 1)[0].replace("_", "-")
        elif isinstance(raw_fw, str):
            bundle_fw = raw_fw.strip().lower().split("@", 1)[0].replace("_", "-")
        else:
            bundle_fw = str(doc.get("framework") or "").strip().lower().split("@", 1)[0].replace("_", "-")

        cann_match = 0
        if req_cann:
            if _matches_cann_selector(bundle_cann, req_cann):
                cann_match = 2
            elif bundle_cann in ("", "unknown", "auto"):
                cann_match = 1
            else:
                continue

        fw_match = 0
        if req_fw:
            if bundle_fw == req_fw:
                fw_match = 2
            elif bundle_fw in ("", "absent", "unknown", "auto"):
                fw_match = 1
            else:
                continue

        phase_val = str(doc.get("phase") or doc.get("bundle_tier") or "")
        phase_score = 2 if phase_val == "phase_b_sim_aligned" else 1
        effective_ts = _parse_bundle_timestamp_epoch(doc, mtime)
        scored.append(((phase_score, cann_match, fw_match, effective_ts, mtime, str(bfile)), bfile, doc))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    _, best_path, _best_doc = scored[0]
    _LOGGER.info(
        "Auto-discovered calibration bundle for sku=%s (framework=%s, cann=%s): %s",
        sku,
        framework or "any",
        cann_version or "any",
        best_path,
    )
    return best_path


def _registry_runner(options: WorkflowRunOptions, params: Mapping[str, Any]) -> CampaignSummary:
    if options.resume and options.campaign_id:
        return resume_calibrate_stack(options.campaign_id, options=options, **dict(params))
    return run_calibrate_stack(options=options, **dict(params))


DEFAULT_WORKFLOW_REGISTRY.register(WORKFLOW_TYPE, _registry_runner)
