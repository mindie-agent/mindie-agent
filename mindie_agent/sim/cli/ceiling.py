# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stateless ``mindie sim ceiling`` subcommand for multi-SKU, PD-vs-colocated Pareto & 4D efficiency.

[Role] Converge multi-SKU deployment ceiling exploration, colocated vs
  PD-disaggregated Pareto frontiers, 4D roofline attribution, and bounded
  ``agent_brief`` digests directly on ``sim.solve.solve_deployment_typed`` without
  SQLite workflow state machines.
[Invariants] Strictly pure-CPU and Layer-7 Sim-only (`contracts`, `core`, `sim`);
  explicit `--deployment-mode` validation (`'auto'` forbidden, ExitCode 2);
  fail-closed on mismatched calibration bundles unless `--allow-cross-sku-overlay`;
  every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Bounded by optional `--budget-s`; zero locks or daemons.
[Side-Effect Policy] Read-only unless `--out` or `--agent-brief-out` is set and
  not `--stdout-only`.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC
from enum import StrEnum
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from typing import Final, Literal, TypeVar

from mindie_agent.contracts.calibration_custody import (
    CALIBRATION_BUNDLE_SCHEMAS,
    CalibrationBundleCustody,
    verify_calibration_bundle,
)
from mindie_agent.contracts.ir.spine import Mode, Presence
from mindie_agent.contracts.sim_outcome import DomainOutcome, SimDomainError
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.platform import resolve_data_home
from mindie_agent.core.timestamps import parse_iso_epoch_or_warn
from mindie_agent.sim.backends.ascend import resolve_ascend_sku
from mindie_agent.sim.catalog.loading import has_builtin_model
from mindie_agent.sim.explain import ONE_SCREEN_MAX_LINES, RenderFormat
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.primitives import PrimitiveTable, load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    parse_json,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario_contracts import DeploymentMode
from mindie_agent.sim.solve import (
    PoolCapacity,
    RooflineReport,
    SolvedDeploymentReport,
    SolveMode,
    solve_deployment_typed,
)
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError, invalid_value_error
from mindie_agent.sim.spec.validation import AdmissionTier

from .inputs import (
    _DEFAULT_CLI_SKU,
    build_spec_and_receipt,
    load_cli_json,
    parse_csv_tokens,
    parse_int_grid,
)
from .parser import CliAdmissionTier, OutputFormat, SimCliArgs
from .render import PlainJsonObject, format_json_document

CEILING_SCHEMA: Final[str] = "mindie-sim.ceiling/2"
CEILING_BRIEF_SCHEMA: Final[str] = "mindie-sim.ceiling-brief/2"


class _CeilingSelection(StrEnum):
    COMPARE = "compare_colocated_vs_pd"
    AUTO = "auto"


class _CalibrationPhase(StrEnum):
    EMPIRICAL = "phase_a_empirical"
    SIM_ALIGNED = "phase_b_sim_aligned"


class _CoverageStatus(StrEnum):
    COMPLETE = "complete"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    RSS_CAPPED = "rss_capped"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PARTIAL_BUDGET_EXCEEDED = "partial_budget_exceeded"
    PARTIAL_COVERAGE = "partial_coverage"


class _OutcomeStatus(StrEnum):
    BUDGET_INCOMPLETE = "budget_incomplete"


class _CellStatus(StrEnum):
    FEASIBLE = "feasible"
    PARTIAL = "partial"
    INFEASIBLE = "infeasible"
    BUDGET_EXHAUSTED = "budget_exhausted"
    MODELING_ERROR = "modeling_error"


class _RecommendationStatus(StrEnum):
    RESOLVED = "resolved"
    PARTIAL_UNCONVERGED = "partial_unconverged"
    NO_FEASIBLE = "no_feasible"


_MODELING_ERROR_PREFIX: Final[str] = "modeling_error:"
_SKU_ISOLATABLE_DIAGNOSTIC_CODES: Final[frozenset[str]] = frozenset({
    "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED",
    "SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED",
    "SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED",
    "SIM_RESOLVE_STACK_ARCH_UNSUPPORTED",
    "SIM_RESOLVE_HCCL_MODE_UNSUPPORTED",
})


CEILING_VALID_MODES: Final[tuple[str, ...]] = (*tuple(mode.value for mode in Mode), _CeilingSelection.COMPARE.value)
_DOMINANCE_EPS: Final[float] = 1e-6
_KV_HEADROOM_MIN_RATIO: Final[float] = 1.05
_AGENT_BRIEF_LIMIT_BYTES: Final[int] = 8_192
_MD_SUMMARY_MAX_BYTES: Final[int] = 64 * 1024
_DEFAULT_PROMPT_TOKENS: Final[int] = 1024
_DEFAULT_OUTPUT_TOKENS: Final[int] = 128
_DEFAULT_NUM_DEVICES: Final[int] = 8
_DEFAULT_TPOT_SLO_MS: Final[float] = 50.0
_DEFAULT_PREFILL_TTFT_SLO_MS: Final[float] = 2000.0
_MAX_DISCOVERY_BUNDLE_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_DISCOVERY_DEPTH: Final[int] = 6
_MAX_DISCOVERY_FILES: Final[int] = 2000
_HIGHLIGHT_LIMIT: Final[int] = 4
_RATIO_DIGITS: Final[int] = 4


_Provenance = Literal[
    "sim-builtin-baseline", "user-calibrated-bundle", "user-calibrated-bundle-cross-sku-warning",
]
_RequestedMode = DeploymentMode | Literal["compare_colocated_vs_pd"]


@dataclass(frozen=True, slots=True)
class _Scenario:
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: Slot[float]
    tpot_slo_ms: Slot[float]

    def sort_key(self) -> tuple[int, int, float, float]:
        return self.prompt_tokens, self.output_tokens, self.ttft_slo_ms.value_or(-1.0), self.tpot_slo_ms.value_or(-1.0)

    def to_wire(self) -> PlainJsonObject:
        return {
            "context": {"prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens},
            "sla": {"ttft_sla_ms": _nullable(self.ttft_slo_ms), "tpot_sla_ms": _nullable(self.tpot_slo_ms)},
        }


@dataclass(frozen=True, slots=True)
class _CeilingCell:
    sku: str
    num_devices: int
    deployment_mode: DeploymentMode
    scenario: _Scenario


@dataclass(frozen=True, slots=True)
class CeilingEvaluationOutcome:
    """Internal result bundle from executing ``mindie sim ceiling``."""

    payload: PlainJsonObject
    rendered: str
    exit_code: int = 0
    domain_error_code: str | None = None


_T = TypeVar("_T")


def _optional(value: _T | None) -> Slot[_T]:
    return EMPTY_SLOT if value is None else Slot.of(value)


def _nullable(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def _measured(metric: Metric[_T]) -> _T | None:
    return metric.value if metric.status == Presence.PRESENT.value else None


def _fmt_num(value: Metric[float], digits: int = 2) -> str:
    return f"{value.value:.{digits}f}" if value.status == Presence.PRESENT.value else "-"


def _parse_float_grid(raw: str | None, *, flag: str) -> list[float]:
    tokens = parse_csv_tokens(raw)
    if not tokens:
        return []
    out: list[float] = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise invalid_value_error(
                flag, tok, reason=f"Expected finite positive float in --{flag}.",
                suggested_fix=f"Pass positive numbers in --{flag} (e.g. '25,50').",
                code="SIM_CLI_INVALID_SLA",
            ) from exc
        if not isfinite(val) or val <= 0.0:
            raise invalid_value_error(
                flag, tok, reason=f"SLA value in --{flag} must be finite and > 0.",
                suggested_fix=f"Use positive values in --{flag}.",
                code="SIM_CLI_INVALID_SLA",
            )
        out.append(val)
    return out


def _parse_contexts(raw: str | None, *, prompt_fallback: int, output_fallback: int) -> list[tuple[int, int]]:
    if raw is None or not raw.strip():
        return [(prompt_fallback, output_fallback)]
    pairs: list[tuple[int, int]] = []
    for tok in parse_csv_tokens(raw):
        if ":" not in tok:
            raise invalid_value_error(
                "contexts", tok, reason="Context pair must have PROMPT:OUTPUT format.",
                suggested_fix="Pass comma-separated 'PROMPT:OUTPUT' pairs (e.g. '4096:1024,32768:2048').",
                code="SIM_CLI_INVALID_CONTEXTS",
            )
        p_raw, o_raw = tok.split(":", 1)
        try:
            p_val = int(p_raw.strip())
            o_val = int(o_raw.strip())
        except ValueError as exc:
            raise invalid_value_error(
                "contexts", tok, reason="Context token counts must be integers.",
                suggested_fix="Use integer counts such as '4096:1024'.",
                code="SIM_CLI_INVALID_CONTEXTS",
            ) from exc
        if p_val <= 0 or o_val <= 0:
            raise invalid_value_error(
                "contexts", tok, reason="Prompt and output token counts must both be > 0.",
                suggested_fix="Supply positive integers for PROMPT:OUTPUT.",
                code="SIM_CLI_INVALID_CONTEXTS",
            )
        pairs.append((p_val, o_val))
    return pairs or [(prompt_fallback, output_fallback)]


def _validate_deployment_mode(raw: str | None) -> tuple[_RequestedMode, tuple[DeploymentMode, ...]]:
    norm = (raw if raw is not None else Mode.COLOCATED.value).strip().lower()
    if norm == _CeilingSelection.AUTO:
        raise invalid_value_error(
            "deployment_mode", norm,
            reason="Explicit --deployment-mode is required; 'auto' is forbidden for ceiling.",
            suggested_fix="Pass one of: colocated, pd_disaggregated, pd_prefill, pd_decode, compare_colocated_vs_pd.",
            code="SIM_CLI_INVALID_DEPLOYMENT_MODE",
        )
    if norm == _CeilingSelection.COMPARE:
        return _CeilingSelection.COMPARE.value, (Mode.COLOCATED.value, Mode.PD.value)
    try:
        mode: DeploymentMode = Mode(norm).value
    except ValueError as exc:
        raise invalid_value_error(
            "deployment_mode", norm,
            reason=f"Unsupported --deployment-mode {norm!r}.",
            suggested_fix="Choose one of: colocated, pd_disaggregated, pd_prefill, pd_decode, compare_colocated_vs_pd.",
            code="SIM_CLI_INVALID_DEPLOYMENT_MODE",
        ) from exc
    return mode, (mode,)


@dataclass(frozen=True, slots=True)
class _ModelInput:
    label: str
    reference: str


@dataclass(frozen=True, slots=True)
class _ModelManifest:
    model_id: Slot[str]
    references: tuple[Path, ...]


def _manifest_schema(doc: Mapping[str, JsonTree]) -> Slot[str]:
    """The two public schema spellings must agree when both are declared."""
    versions = tuple(doc[key] for key in ("schema", "schema_version") if key in doc)
    if not versions:
        return EMPTY_SLOT
    schema = versions[0]
    if not isinstance(schema, str) or not schema.strip() or any(value != schema for value in versions):
        raise ValueError("invalid_or_conflicting_manifest_schema")
    return Slot.of(schema)


def _decode_model_manifest(path: Path) -> Slot[_ModelManifest]:
    raw = wire_mapping(load_cli_json(path), "model_config_root_must_be_mapping")
    schema = _manifest_schema(raw)
    if not schema.text_or().startswith(("mindie-model-blueprint/", "mindie-checkpoint-preflight/")):
        return EMPTY_SLOT
    model_id: Slot[str] = EMPTY_SLOT
    match raw:
        case {"model_id": str(label)} if label.strip():
            model_id = Slot.of(label.strip())
        case {"model_id": _}:
            raise ValueError("invalid_blueprint_model_id")
    references = []
    for key in ("model_dir", "model_path", "config_path"):
        if key not in raw:
            continue
        ref = raw[key]
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"invalid_blueprint_reference:{key}")
        references.append(Path(ref).expanduser())
    return Slot.of(_ModelManifest(model_id, tuple(references)))


def _resolve_model_input(model_arg: str) -> _ModelInput:
    candidate = Path(model_arg).expanduser()
    directory = candidate.is_dir()
    config = candidate / "config.json" if directory else candidate
    if not config.is_file():
        if not directory:
            return _ModelInput(model_arg.strip(), model_arg.strip())
        raise invalid_value_error(
            "model", model_arg, reason=f"Checkpoint directory does not contain config.json: {candidate}",
            suggested_fix="Point --model at a HF directory with config.json, a config.json file, or a catalog ID.",
            code="SIM_CLI_MODEL_NOT_FOUND",
        )
    try:
        decoded = _decode_model_manifest(config)
    except ValueError as exc:
        raise invalid_value_error(
            "model", model_arg, reason=f"Invalid model configuration ({exc}).",
            suggested_fix="Provide a valid HF config.json or model_blueprint.v1.json.",
            code="SIM_CLI_INVALID_MODEL_CONFIG",
        ) from exc
    if not decoded.present:
        label = config.parent.name if directory or candidate.name == "config.json" else candidate.stem
        return _ModelInput(label, str(candidate))
    manifest = decoded.value
    label = manifest.model_id.value_or(config.stem)
    local = [path for path in manifest.references if (path / "config.json").is_file() or path.is_file()]
    targets = {(path / "config.json" if path.is_dir() else path).resolve() for path in local}
    if len(targets) > 1:
        raise invalid_value_error(
            "model", model_arg, reason="Blueprint paths identify different checkpoints.",
            suggested_fix="Provide a single checkpoint reference.", code="SIM_CLI_INVALID_MODEL_CONFIG",
        )
    if local:
        return _ModelInput(label, str(local[0]))
    sibling = config.parent / "config.json"
    if sibling.is_file() and sibling != config:
        return _ModelInput(label, str(sibling))
    if manifest.model_id.present and has_builtin_model(manifest.model_id.value):
        return _ModelInput(label, label)
    raise invalid_value_error(
        "model", model_arg, reason="Blueprint/preflight JSON lacks a local config.json path or registered model_id.",
        suggested_fix="Pass the checkpoint directory or HuggingFace config.json directly.",
        code="SIM_CLI_INVALID_MODEL_CONFIG",
    )


def _resolve_admission_mode(tier: AdmissionTier) -> SimulationAdmissionMode:
    if tier == CliAdmissionTier.CERTIFIED.value:
        return SimulationAdmissionMode.CERTIFIED_SHIPPING
    return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _canonical_sku_key(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return ""
    try:
        canonical, _ = resolve_ascend_sku(cleaned)
        return canonical.lower()
    except ValueError:
        return cleaned.lower()


def _collect_calibration_json_candidates(cal_root: Path) -> list[Path]:
    """Recursively scan ``cal_root`` for ``*.json`` files without following symlinks."""
    candidates: list[Path] = []
    root_parts = len(cal_root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(cal_root, followlinks=False):
            cur_dir = Path(dirpath)
            dirnames.sort()
            if len(cur_dir.parts) - root_parts >= _MAX_DISCOVERY_DEPTH:
                dirnames[:] = []
            for fname in sorted(filenames):
                if not fname.lower().endswith(".json"):
                    continue
                candidates.append(cur_dir / fname)
                if len(candidates) >= _MAX_DISCOVERY_FILES:
                    return candidates
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("calibration_root_walk_failed", type(exc).__name__)
        return candidates
    return candidates


@dataclass(frozen=True, slots=True)
class _CalibrationManifest:
    path: Path
    custody: CalibrationBundleCustody
    aligned: bool
    timestamp: float
    mtime: float

    @property
    def priority(self) -> tuple[bool, float, float, str]:
        return self.aligned, self.timestamp, self.mtime, str(self.path)


@dataclass(frozen=True, slots=True)
class _CalibrationOverlay:
    target_sku: str
    manifest: Slot[_CalibrationManifest] = EMPTY_SLOT
    auto_discovered: bool = False

    @property
    def cross_sku(self) -> bool:
        return self.manifest.present and _canonical_sku_key(self.manifest.value.custody.sku_id) != _canonical_sku_key(self.target_sku)

    @property
    def provenance(self) -> _Provenance:
        if not self.manifest.present:
            return "sim-builtin-baseline"
        return "user-calibrated-bundle-cross-sku-warning" if self.cross_sku else "user-calibrated-bundle"

    def to_wire(self) -> PlainJsonObject:
        overlay: PlainJsonObject = {
            "applied": self.manifest.present, "auto_discovered": self.auto_discovered, "cross_sku_overlay": self.cross_sku,
        }
        if self.manifest.present:
            manifest = self.manifest.value
            overlay.update(
                bundle_sku=manifest.custody.sku_id, target_sku=self.target_sku,
                bundle_sha256=manifest.custody.bundle_sha256, bundle_path=str(manifest.path),
                warnings=[f"auto_calibration_bundle_loaded:{manifest.path}"] if self.auto_discovered else [],
            )
        return overlay


@dataclass(frozen=True, slots=True)
class _Calibration:
    overlay: _CalibrationOverlay
    table: Slot[PrimitiveTable] = EMPTY_SLOT


def _decode_calibration_manifest(path: Path, *, discovery: bool) -> Slot[_CalibrationManifest]:
    """Read selection metadata here and admit only a verified manifest of the same digest."""
    stat = path.stat()
    if discovery and stat.st_size > _MAX_DISCOVERY_BUNDLE_BYTES:
        return EMPTY_SLOT
    value = parse_json(path.read_bytes())
    try:
        raw = wire_mapping(value, "calibration_bundle_schema_invalid")
    except ModelingError:
        if discovery:
            return EMPTY_SLOT
        raise
    if _manifest_schema(raw).text_or() not in CALIBRATION_BUNDLE_SCHEMAS:
        if discovery:
            return EMPTY_SLOT
        raise ValueError("calibration_bundle_schema_invalid")
    if "artifacts" not in raw or not isinstance(artifacts := raw["artifacts"], list):
        raise ValueError("calibration_bundle_artifacts_invalid")
    for item in artifacts:
        wire_mapping(item, "calibration_bundle_artifacts_invalid")
    if "sim_alignment" in raw:
        wire_mapping(raw["sim_alignment"], "calibration_bundle_sim_alignment_invalid")
    phases = tuple(raw[key] for key in ("phase", "bundle_tier") if key in raw)
    if phases and (
        phases[0] not in tuple(_CalibrationPhase) or any(value != phases[0] for value in phases)
    ):
        raise ValueError("calibration_bundle_phase_invalid")
    timestamp: Slot[float] = EMPTY_SLOT
    for key in ("generated_at_utc", "created_utc", "updated_at_utc", "timestamp_utc"):
        if key not in raw:
            continue
        text = raw[key]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"calibration_timestamp_invalid:{key}")
        epoch = parse_iso_epoch_or_warn(text.strip(), component=key, naive_timezone=UTC)
        if epoch is None:
            raise ValueError(f"calibration_timestamp_invalid:{key}")
        # Generation time has priority, but every advertised timestamp must be valid.
        if not timestamp.present:
            timestamp = Slot.of(epoch)
    custody = verify_calibration_bundle(path)
    after = path.stat()
    if (custody.bundle_sha256 != raw["bundle_sha256"] or stat.st_ino != after.st_ino
            or stat.st_mtime_ns != after.st_mtime_ns or stat.st_size != after.st_size):
        raise ValueError("calibration_manifest_changed_during_verification")
    return Slot.of(_CalibrationManifest(
        path, custody, bool(phases) and phases[0] == _CalibrationPhase.SIM_ALIGNED, timestamp.value_or(stat.st_mtime), stat.st_mtime,
    ))


def _discover_calibrations(skus: Sequence[str]) -> dict[str, _CalibrationManifest]:
    """Scan the directory once and retain the best verified manifest per requested SKU."""
    targets = {_canonical_sku_key(sku) for sku in skus} - {"", "auto", "unknown"}
    best: dict[str, _CalibrationManifest] = {}
    if not targets:
        return best
    cal_root = resolve_data_home() / "calibrations"
    try:
        if not cal_root.is_dir():
            return best
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("calibration_root_probe_failed", type(exc).__name__)
        return best

    for path in _collect_calibration_json_candidates(cal_root):
        try:
            candidate = _decode_calibration_manifest(path, discovery=True)
        except TimeoutError:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            record_degraded("calibration_bundle_verify_skipped", type(exc).__name__)
            continue
        if candidate.present:
            key = _canonical_sku_key(candidate.value.custody.sku_id)
            if key in targets and (key not in best or candidate.value.priority > best[key].priority):
                best[key] = candidate.value
    return best


def _explicit_manifest(bundle_arg: str) -> _CalibrationManifest:
    path = Path(bundle_arg).expanduser()
    try:
        if path.is_dir():
            v2 = path / "calibration_bundle.v2.json"
            path = v2 if v2.is_file() else path / "calibration_bundle.v1.json"
        return _decode_calibration_manifest(path, discovery=False).value
    except TimeoutError:
        raise
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise invalid_value_error(
            "calibration_bundle", bundle_arg, reason=f"Invalid calibration bundle ({path}): {exc}",
            suggested_fix="Pass a valid SHA-256-sealed calibration bundle or directory.",
            code="CALIBRATION_BUNDLE_INVALID",
        ) from exc


def _resolve_calibrations(
    bundle_arg: str | None, *, skus: Sequence[str], allow_cross_sku: bool, auto_calibration: bool,
) -> dict[str, _Calibration]:
    """Resolve a single snapshot for the grid, loading each verified primitive table once."""
    if bundle_arg is not None:
        explicit = _explicit_manifest(bundle_arg)
        manifests = {_canonical_sku_key(sku): explicit for sku in skus}
    else:
        manifests = _discover_calibrations(skus) if auto_calibration else {}
    tables: dict[Path, PrimitiveTable] = {}
    resolved: dict[str, _Calibration] = {}
    for sku in skus:
        key = _canonical_sku_key(sku)
        if key not in manifests:
            resolved[sku] = _Calibration(_CalibrationOverlay(sku))
            continue
        manifest = manifests[key]
        overlay = _CalibrationOverlay(sku, Slot.of(manifest), auto_discovered=bundle_arg is None)
        if overlay.cross_sku and not allow_cross_sku:
            raise invalid_value_error(
                "calibration_bundle", str(manifest.path),
                reason=f"Calibration bundle SKU {manifest.custody.sku_id!r} mismatches target SKU {sku!r}.",
                suggested_fix="Pass a matching-SKU bundle or set --allow-cross-sku-overlay.",
                code="CALIBRATION_SKU_MISMATCH",
            )
        directory = manifest.custody.primitives_overlay_dir
        if directory is None:
            resolved[sku] = _Calibration(overlay)
            continue
        if manifest.path not in tables:
            if not directory.is_dir():
                raise ModelingError("calibration_verified_primitives_directory_missing")
            tables[manifest.path] = load_primitives(manifest.custody.sku_id, primitives_dir=Slot.of(directory))
        resolved[sku] = _Calibration(overlay, Slot.of(tables[manifest.path]))
    return resolved


def _load_calibration_for_sku(
    bundle_arg: str | None, *, sku: str, allow_cross_sku: bool, auto_calibration: bool = True,
) -> tuple[PrimitiveTable | None, str, PlainJsonObject]:
    """Expose the existing calibration custody projection to workflow callers."""
    calibration = _resolve_calibrations(
        bundle_arg, skus=(sku,), allow_cross_sku=allow_cross_sku, auto_calibration=auto_calibration,
    )[sku]
    return _nullable(calibration.table), calibration.overlay.provenance, calibration.overlay.to_wire()


def _ratio(numerator: Metric[float], denominator: Metric[float]) -> Metric[float]:
    if numerator.status != Presence.PRESENT.value or denominator.status != Presence.PRESENT.value:
        return Metric.unobserved()
    if denominator.value <= 0.0:
        return Metric.not_applicable()
    return Metric.present(round(numerator.value / denominator.value, _RATIO_DIGITS))


@dataclass(frozen=True, slots=True)
class _Metrics:
    ttft_ms: Metric[float]
    tpot_ms: Metric[float]
    goodput_output_tps_per_die: Metric[float]
    goodput_cluster_tps: Metric[float]
    goodput_prefill_tps_per_die: Metric[float]
    prefill_input_tps: Metric[float]
    max_batch_feasible: Metric[int]

    def to_wire(self) -> PlainJsonObject:
        return {
            "ttft_ms": _measured(self.ttft_ms), "tpot_ms": _measured(self.tpot_ms),
            "goodput_output_tps_per_die": _measured(self.goodput_output_tps_per_die),
            "goodput_cluster_tps": _measured(self.goodput_cluster_tps),
            "goodput_prefill_tps_per_die": _measured(self.goodput_prefill_tps_per_die),
            "prefill_input_tps": _measured(self.prefill_input_tps),
            "max_batch_feasible": _measured(self.max_batch_feasible),
        }


@dataclass(frozen=True, slots=True)
class _Parallel:
    prefill: Slot[ParallelSpec] = EMPTY_SLOT
    decode: Slot[ParallelSpec] = EMPTY_SLOT

    def to_wire(self) -> PlainJsonObject:
        # The v2 fields describe a measured split. A placement's instance ratio
        # alone does not establish those measurements.
        return {
            "prefill": plain_json_object(self.prefill.value.to_dict()) if self.prefill.present else {},
            "decode": plain_json_object(self.decode.value.to_dict()) if self.decode.present else {},
            "p_to_d_ratio": None, "p_dies": None, "d_dies": None,
        }


@dataclass(frozen=True, slots=True)
class _CellMemory:
    representative: Slot[PoolCapacity]
    fits_hbm: bool

    def to_wire(self) -> PlainJsonObject:
        ledger = self.representative
        return {
            "hbm_capacity_gib": _nullable(ledger.map(lambda pool: pool.hbm_capacity_gib)),
            "weights_gib": _nullable(ledger.map(lambda pool: pool.weights_gib)),
            "kv_per_seq_gib": _nullable(ledger.map(lambda pool: pool.kv_per_seq_gib)),
            "free_hbm_headroom_gib": _nullable(ledger.map(lambda pool: pool.free_hbm_headroom_gib)),
            "max_seqs_per_dp_vram": _nullable(ledger.map(lambda pool: pool.max_seqs_per_dp_vram)),
            "fits_hbm": self.fits_hbm,
        }


@dataclass(frozen=True, slots=True)
class _Efficiency:
    roof: Slot[RooflineReport]

    @property
    def cube_mfu(self) -> Metric[float]:
        return Metric.present(self.roof.value.cube_mfu) if self.roof.present else Metric.unobserved()

    @property
    def mbu(self) -> Metric[float]:
        return Metric.present(self.roof.value.mbu) if self.roof.present else Metric.unobserved()

    def highlight_wire(self) -> PlainJsonObject:
        return {
            "cube_mfu": _measured(self.cube_mfu), "vec_mfu": _nullable(self.roof.map(lambda item: item.vec_mfu)),
            "mbu": _measured(self.mbu), "link_util": _nullable(self.roof.map(lambda item: item.link_util)),
            "roofline_efficiency": _measured(self.roof.value.roofline_efficiency) if self.roof.present else None,
        }

    def to_wire(self) -> PlainJsonObject:
        roof = _nullable(self.roof)
        return {
            "geometry": plain_json_value(project_json(roof.geometry.to_wire())) if roof else None,
            "step_ms": roof.step_ms if roof else None, **self.highlight_wire(),
            "top_families": [plain_json_value(project_json(item.to_wire())) for item in roof.top_families] if roof else [],
        }


@dataclass(frozen=True, slots=True)
class _PdComparison:
    cell: _CeilingCell
    colocated: Metric[float]
    disaggregated: Metric[float]
    ratio: Metric[float]
    recommended: bool
    headroom: Metric[float]
    transfer_bound: bool

    def to_wire(self) -> PlainJsonObject:
        return {
            "sku": self.cell.sku, "num_devices": self.cell.num_devices, **self.cell.scenario.to_wire(),
            "colocated_tps_per_die": _measured(self.colocated), "pd_tps_per_die": _measured(self.disaggregated),
            "pd_vs_colocated_goodput_ratio": _measured(self.ratio), "kv_transfer_headroom_ratio": _measured(self.headroom),
            "kv_transfer_bound": self.transfer_bound, "pd_recommended": self.recommended,
        }


@dataclass(frozen=True, slots=True)
class _PdAnalysis:
    ttft_limit: Slot[float]
    transfer_ms: Metric[float] = Metric.unobserved()
    required_bw_gbps: Metric[float] = Metric.unobserved()
    available_bw_gbps: Metric[float] = Metric.unobserved()
    comparison: Slot[_PdComparison] = EMPTY_SLOT

    @property
    def headroom(self) -> Metric[float]:
        return _ratio(self.available_bw_gbps, self.required_bw_gbps)

    @property
    def transfer_bound(self) -> bool:
        hr = self.headroom
        return (hr.status == Presence.PRESENT.value and hr.value < _KV_HEADROOM_MIN_RATIO) or (
            self.transfer_ms.status == Presence.PRESENT.value and self.ttft_limit.present and self.transfer_ms.value > self.ttft_limit.value
        )

    def to_wire(self) -> PlainJsonObject:
        result: PlainJsonObject = {
            "kv_transfer_ms_per_request": _measured(self.transfer_ms),
            "kv_transfer_required_bw_gbps": _measured(self.required_bw_gbps),
            "kv_transfer_available_bw_gbps": _measured(self.available_bw_gbps),
            "kv_transfer_headroom_ratio": _measured(self.headroom), "kv_transfer_bound": self.transfer_bound,
        }
        if self.comparison.present:
            comparison = self.comparison.value
            result.update(
                colocated_baseline_tps_per_die=_measured(comparison.colocated),
                pd_vs_colocated_goodput_ratio=_measured(comparison.ratio), pd_recommended=comparison.recommended,
            )
        return result


@dataclass(frozen=True, slots=True)
class _CeilingPoint:
    cell: _CeilingCell
    winner_mode: DeploymentMode
    feasible: bool
    infeasible_reason: Slot[str]
    overlay: _CalibrationOverlay
    parallel: _Parallel
    metrics: _Metrics
    memory: _CellMemory
    efficiency: _Efficiency
    pd_analysis: Slot[_PdAnalysis]
    repro_cmd: str
    is_pareto_optimal: bool = False
    budget_exhausted: bool = False
    partial: bool = False
    error_code: Slot[str] = EMPTY_SLOT
    coverage_status: str = _CoverageStatus.COMPLETE.value
    pending_winner_materialization: int = 0

    @property
    def is_partial(self) -> bool:
        return self.partial or self.budget_exhausted

    @property
    def cell_status(self) -> _CellStatus:
        if self.feasible:
            return _CellStatus.PARTIAL if self.is_partial else _CellStatus.FEASIBLE
        if self.is_partial or (
            self.infeasible_reason.present and self.infeasible_reason.value == SimDomainError.BUDGET_EXHAUSTED.value
        ):
            return _CellStatus.BUDGET_EXHAUSTED
        if self.infeasible_reason.present and self.infeasible_reason.value.startswith(_MODELING_ERROR_PREFIX):
            return _CellStatus.MODELING_ERROR
        return _CellStatus.INFEASIBLE

    @property
    def resolved_domain_outcome(self) -> str:
        status = self.cell_status
        if status in {_CellStatus.PARTIAL, _CellStatus.BUDGET_EXHAUSTED}:
            return DomainOutcome.PARTIAL.value
        if status is _CellStatus.FEASIBLE:
            return DomainOutcome.OK.value
        if status is _CellStatus.MODELING_ERROR:
            return _CellStatus.MODELING_ERROR.value
        return DomainOutcome.INFEASIBLE.value

    @property
    def partial_reason(self) -> str:
        if self.pending_winner_materialization and self.coverage_status == _CoverageStatus.COMPLETE.value:
            return "pending_winner_materialization"
        return self.coverage_status

    @property
    def goodput(self) -> Metric[float]:
        if self.cell.deployment_mode == Mode.PREFILL.value:
            return self.metrics.goodput_prefill_tps_per_die
        return self.metrics.goodput_output_tps_per_die

    def sort_key(self) -> float:
        score = self.goodput
        return -score.value if score.status == Presence.PRESENT.value else float("inf")

    def identity_wire(self) -> PlainJsonObject:
        return {"sku": self.cell.sku, "num_devices": self.cell.num_devices, "deployment_mode": self.cell.deployment_mode}

    def to_wire(self) -> PlainJsonObject:
        return {
            **self.identity_wire(), "winner_mode": self.winner_mode, **self.cell.scenario.to_wire(),
            "status": self.cell_status.value, "feasible": self.feasible,
            "partial": self.is_partial, "domain_outcome": self.resolved_domain_outcome,
            "error_code": _nullable(self.error_code), "coverage_status": self.coverage_status,
            "pending_winner_materialization": self.pending_winner_materialization,
            "budget_exhausted": self.budget_exhausted, "infeasible_reason": _nullable(self.infeasible_reason),
            "provenance": self.overlay.provenance, "calibration_overlay": self.overlay.to_wire(),
            "parallel": self.parallel.to_wire(), "metrics": self.metrics.to_wire(),
            "memory": self.memory.to_wire(), "efficiency_4d": self.efficiency.to_wire(),
            "pd_analysis": self.pd_analysis.value.to_wire() if self.pd_analysis.present else {},
            "repro_cmd": self.repro_cmd, "is_pareto_optimal": self.is_pareto_optimal,
        }

    def frontier_wire(self, index: int) -> PlainJsonObject:
        metrics = self.metrics
        return {
            "point_index": index, **self.identity_wire(),
            "goodput_output_tps_per_die": _measured(metrics.goodput_output_tps_per_die),
            "goodput_prefill_tps_per_die": _measured(metrics.goodput_prefill_tps_per_die),
            "prefill_input_tps": _measured(metrics.prefill_input_tps),
            "tpot_ms": _measured(metrics.tpot_ms), "ttft_ms": _measured(metrics.ttft_ms),
            "provenance": self.overlay.provenance,
        }


def _project_cell_point(
    cell: _CeilingCell, calibration: _Calibration, solved: SolvedDeploymentReport,
) -> _CeilingPoint:
    """Retain the small comparison surface only. Release the full search after each cell."""
    selected = solved.best_configuration
    recommendation = solved.recommended_deployment
    outcome = solved.deployment_outcome
    parallel = _Parallel()
    ttft = outcome.value.verified_ttft_ms if outcome.present else Metric.unobserved()
    tpot = outcome.value.verified_tpot_ms if outcome.present else Metric.unobserved()
    output_tps: Metric[float] = Metric.unobserved()
    cluster: Metric[float] = Metric.unobserved()
    prefill_tps: Metric[float] = Metric.unobserved()
    input_tps: Metric[float] = Metric.unobserved()
    batch: Metric[int] = Metric.unobserved()
    if selected.present:
        best = selected.value
        parallel = _Parallel(best.prefill_parallel, Slot.of(best.parallel))
        output_tps = best.serving_output_tps_per_die
        input_tps = best.input_tps
        if input_tps.status == Presence.PRESENT.value:
            prefill_tps = Metric.present(round(input_tps.value / best.used_dies, _RATIO_DIGITS))
        cluster = best.goodput_cluster_tps
        batch = Metric.present(best.b_feasible)
    roof = solved.bottleneck_roofline.map(lambda item: replace(item, top_families=item.top_families[:_HIGHLIGHT_LIMIT]))
    # Link capacity is a placement constraint. It is distinct from measured KV transfer demand.
    pd = Slot.of(_PdAnalysis(cell.scenario.ttft_slo_ms)) if cell.deployment_mode != Mode.COLOCATED.value else EMPTY_SLOT
    coverage_status = solved.coverage_receipt.status
    cell_partial = (
        solved.domain_outcome == DomainOutcome.PARTIAL.value
        or (outcome.present and outcome.value.status == _OutcomeStatus.BUDGET_INCOMPLETE.value)
        or (not solved.feasible and recommendation.limiting_constraint == SimDomainError.BUDGET_EXHAUSTED.value)
    )
    cell_budget_exhausted = (
        coverage_status in {
            _CoverageStatus.DEADLINE_EXCEEDED.value,
            _CoverageStatus.BUDGET_EXHAUSTED.value,
        }
        or (outcome.present and outcome.value.status == _OutcomeStatus.BUDGET_INCOMPLETE.value)
        or (not solved.feasible and recommendation.limiting_constraint == SimDomainError.BUDGET_EXHAUSTED.value)
        or (solved.publication_status.present and solved.publication_status.value == _CoverageStatus.DEADLINE_EXCEEDED.value)
    )
    infeasible_reason: Slot[str] = (
        EMPTY_SLOT
        if solved.feasible
        else Slot.of(
            SimDomainError.BUDGET_EXHAUSTED.value if cell_partial else recommendation.limiting_constraint
        )
    )
    cell_error_code = (
        solved.error_code
        if solved.error_code.present
        else (Slot.of(SimDomainError.BUDGET_EXHAUSTED.value) if cell_partial else EMPTY_SLOT)
    )
    return _CeilingPoint(
        cell, recommendation.winner_mode.value_or(cell.deployment_mode), solved.feasible,
        infeasible_reason,
        calibration.overlay, parallel, _Metrics(ttft, tpot, output_tps, cluster, prefill_tps, input_tps, batch),
        _CellMemory(solved.capacity_ledger.representative, solved.capacity_ledger.feasible), _Efficiency(roof),
        pd, solved.repro_cmd, budget_exhausted=cell_budget_exhausted, partial=cell_partial,
        error_code=cell_error_code, coverage_status=coverage_status,
        pending_winner_materialization=solved.pending_winner_materialization,
    )


def _modeling_error_cell_point(
    cell: _CeilingCell, calibration: _Calibration, exc: ModelingError,
) -> _CeilingPoint:
    """Record a single-cell ``ModelingError`` without dropping sibling grid cells."""
    unobserved_f: Metric[float] = Metric.unobserved()
    unobserved_i: Metric[int] = Metric.unobserved()
    metrics = _Metrics(
        unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_i,
    )
    pd = Slot.of(_PdAnalysis(cell.scenario.ttft_slo_ms)) if cell.deployment_mode != Mode.COLOCATED.value else EMPTY_SLOT
    return _CeilingPoint(
        cell, cell.deployment_mode, False, Slot.of(f"{_MODELING_ERROR_PREFIX}{exc}"),
        calibration.overlay, _Parallel(), metrics, _CellMemory(EMPTY_SLOT, False),
        _Efficiency(EMPTY_SLOT), pd, "",
    )


def _diagnostic_error_cell_point(
    cell: _CeilingCell, calibration: _Calibration, exc: SimDiagnosticError,
) -> _CeilingPoint:
    """Record a SKU-specific ``SimDiagnosticError`` on one cell without dropping sibling SKUs."""
    unobserved_f: Metric[float] = Metric.unobserved()
    unobserved_i: Metric[int] = Metric.unobserved()
    metrics = _Metrics(
        unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_f, unobserved_i,
    )
    pd = Slot.of(_PdAnalysis(cell.scenario.ttft_slo_ms)) if cell.deployment_mode != Mode.COLOCATED.value else EMPTY_SLOT
    return _CeilingPoint(
        cell, cell.deployment_mode, False, Slot.of(f"{_MODELING_ERROR_PREFIX}{exc.code}:{exc.reason}"),
        calibration.overlay, _Parallel(), metrics, _CellMemory(EMPTY_SLOT, False),
        _Efficiency(EMPTY_SLOT), pd, "", error_code=Slot.of(exc.code),
    )


def _dominates(a: _CeilingPoint, b: _CeilingPoint) -> bool:
    """Compare only like roles and jointly observed latency dimensions."""
    roles = {a.cell.deployment_mode, b.cell.deployment_mode}
    if roles & {"pd_prefill", "pd_decode"} and len(roles) != 1:
        return False
    left, right = a.goodput, b.goodput
    if left.status != right.status:
        return False
    strictly_better = False
    if left.status == Presence.PRESENT.value:
        if left.value < right.value - _DOMINANCE_EPS:
            return False
        strictly_better = left.value > right.value + _DOMINANCE_EPS
    for la, lb in ((a.metrics.tpot_ms, b.metrics.tpot_ms), (a.metrics.ttft_ms, b.metrics.ttft_ms)):
        if la.status != Presence.PRESENT.value or lb.status != Presence.PRESENT.value:
            continue
        if la.value > lb.value + _DOMINANCE_EPS:
            return False
        if la.value < lb.value - _DOMINANCE_EPS:
            strictly_better = True
    return strictly_better


def enrich_pd_vs_colocated_analysis(
    points: Sequence[_CeilingPoint],
) -> tuple[tuple[_CeilingPoint, ...], tuple[_PdComparison, ...]]:
    """Pair identical SKU, fleet, context and SLA cells while preserving grid order."""
    colocated = {pt.cell: pt for pt in points if pt.cell.deployment_mode == Mode.COLOCATED.value}
    enriched = list(points)
    highlights: list[_PdComparison] = []
    for index, point in enumerate(points):
        if point.cell.deployment_mode != Mode.PD.value:
            continue
        key = replace(point.cell, deployment_mode="colocated")
        if key not in colocated:
            continue
        base = colocated[key]
        pd = point.pd_analysis.value
        baseline = base.metrics.goodput_output_tps_per_die
        paired = point.metrics.goodput_output_tps_per_die
        ratio = _ratio(paired, baseline) if point.feasible and base.feasible else Metric.not_applicable()
        base_status = base.cell_status
        pd_status = point.cell_status
        if pd_status is not _CellStatus.FEASIBLE:
            # Unresolved or infeasible PD candidate (partial, budget_exhausted, modeling_error, infeasible):
            # never emit a definitive PD recommendation.
            recommended = False
        elif base_status is _CellStatus.INFEASIBLE:
            recommended = True
        elif base_status is _CellStatus.FEASIBLE:
            recommended = (
                paired.status == baseline.status == Presence.PRESENT.value
                and paired.value > baseline.value
            )
        else:
            # Unresolved baseline (modeling_error, budget_exhausted, or partial): never recommend PD.
            recommended = False
        highlight = _PdComparison(point.cell, baseline, paired, ratio, recommended, pd.headroom, pd.transfer_bound)
        highlights.append(highlight)
        enriched[index] = replace(point, pd_analysis=Slot.of(replace(pd, comparison=Slot.of(highlight))))
    return tuple(enriched), tuple(highlights)


@dataclass(frozen=True, slots=True)
class _FrontierGroup:
    scenario: _Scenario
    indices: tuple[int, ...]

    def to_wire(self, points: Sequence[_CeilingPoint]) -> PlainJsonObject:
        return {
            **self.scenario.to_wire(), "point_indices": list(self.indices),
            "points": [points[index].frontier_wire(index) for index in self.indices],
        }


def compute_pareto_frontier(
    points: Sequence[_CeilingPoint],
) -> tuple[tuple[_CeilingPoint, ...], tuple[_FrontierGroup, ...]]:
    """Select non-dominated points per context and SLA, preserving tied peers."""
    buckets: dict[_Scenario, list[int]] = {}
    for index, point in enumerate(points):
        if point.feasible:
            buckets.setdefault(point.cell.scenario, []).append(index)
    marked = [replace(point, is_pareto_optimal=False) if point.is_pareto_optimal else point for point in points]
    groups = []

    def point_score(index: int) -> float:
        return points[index].sort_key()

    for scenario in sorted(buckets, key=_Scenario.sort_key):
        indices = buckets[scenario]
        frontier = [
            i for i in indices if not any(_dominates(points[j], points[i]) for j in indices if j != i)
        ]
        frontier.sort(key=point_score)
        for index in frontier:
            marked[index] = replace(points[index], is_pareto_optimal=True)
        groups.append(_FrontierGroup(scenario, tuple(frontier)))
    return tuple(marked), tuple(groups)


@dataclass(frozen=True, slots=True)
class _SkuComparison:
    baseline: _CeilingCell
    target_sku: str
    goodput_ratio: Metric[float]
    tpot_speedup: Metric[float]
    ttft_speedup: Metric[float]

    def to_wire(self) -> PlainJsonObject:
        return {
            "baseline_sku": self.baseline.sku, "target_sku": self.target_sku,
            "num_devices": self.baseline.num_devices, "deployment_mode": self.baseline.deployment_mode,
            **self.baseline.scenario.to_wire(),
            "goodput_metric": (
                "input_tokens_per_second_per_die" if self.baseline.deployment_mode == Mode.PREFILL.value
                else "output_tokens_per_second_per_die"
            ),
            "goodput_tps_per_die_ratio": _measured(self.goodput_ratio),
            "tpot_speedup_ratio": _measured(self.tpot_speedup), "ttft_speedup_ratio": _measured(self.ttft_speedup),
        }


def compute_sku_comparison_matrix(points: Sequence[_CeilingPoint]) -> tuple[_SkuComparison, ...]:
    """Compare like deployments at matching fleet size, context and SLA."""
    groups: dict[tuple[int, DeploymentMode, _Scenario], list[_CeilingPoint]] = {}
    for point in points:
        if point.feasible:
            cell = point.cell
            groups.setdefault((cell.num_devices, cell.deployment_mode, cell.scenario), []).append(point)
    matrix = []

    def order(item: tuple[int, DeploymentMode, _Scenario]) -> tuple[int, DeploymentMode, int]:
        devices, mode, scenario = item
        return devices, mode, scenario.prompt_tokens

    def sku(point: _CeilingPoint) -> str:
        return point.cell.sku

    for key in sorted(groups, key=order):
        ordered = sorted(groups[key], key=sku)
        for base, target in combinations(ordered, 2):
            if base.cell.sku == target.cell.sku:
                continue
            matrix.append(_SkuComparison(
                base.cell, target.cell.sku, _ratio(target.goodput, base.goodput),
                _ratio(base.metrics.tpot_ms, target.metrics.tpot_ms),
                _ratio(base.metrics.ttft_ms, target.metrics.ttft_ms),
            ))
    return tuple(matrix)


def _point_recommendation_wire(point: _CeilingPoint) -> PlainJsonObject:
    return {
        **point.identity_wire(), "parallel": point.parallel.to_wire(),
        "ttft_ms": _measured(point.metrics.ttft_ms), "tpot_ms": _measured(point.metrics.tpot_ms),
        "goodput_output_tps_per_die": _measured(point.metrics.goodput_output_tps_per_die),
        "repro_cmd": point.repro_cmd,
    }


@dataclass(frozen=True, slots=True)
class _AgentBrief:
    model: str
    provenance: _Provenance
    feasible_cells: int
    total_cells: int
    best: Slot[_CeilingPoint]
    frontier_count: int
    partial_incumbent: Slot[_CeilingPoint] = EMPTY_SLOT
    completed_cells: int = 0
    partial_cells: int = 0
    is_partial: bool = False
    coverage_status: str = _CoverageStatus.COMPLETE.value
    error_code: Slot[str] = EMPTY_SLOT

    def to_wire(self, pd_rows: list[PlainJsonValue], sku_rows: list[PlainJsonValue]) -> PlainJsonObject:
        recommendation: PlainJsonValue = None
        incumbent_wire: PlainJsonValue = None
        efficiency: PlainJsonValue = None
        if self.best.present:
            top = self.best.value
            recommendation = _point_recommendation_wire(top)
            efficiency = top.efficiency.highlight_wire()
            rec_status = _RecommendationStatus.RESOLVED.value
        elif self.partial_incumbent.present:
            inc = self.partial_incumbent.value
            incumbent_wire = {
                **_point_recommendation_wire(inc),
                "status": inc.cell_status.value,
                "partial": inc.is_partial,
                "domain_outcome": inc.resolved_domain_outcome,
                "coverage_status": inc.coverage_status,
                "partial_reason": inc.partial_reason,
                "pending_winner_materialization": inc.pending_winner_materialization,
                "error_code": _nullable(inc.error_code),
            }
            efficiency = inc.efficiency.highlight_wire()
            rec_status = _RecommendationStatus.PARTIAL_UNCONVERGED.value
        else:
            rec_status = (
                _RecommendationStatus.PARTIAL_UNCONVERGED.value
                if self.is_partial
                else _RecommendationStatus.NO_FEASIBLE.value
            )
        pd_items = pd_rows[:_HIGHLIGHT_LIMIT]
        sku_items = sku_rows[:_HIGHLIGHT_LIMIT]
        brief: PlainJsonObject = {
            "schema": CEILING_BRIEF_SCHEMA, "model": self.model, "provenance": self.provenance,
            "domain_outcome": DomainOutcome.PARTIAL.value if self.is_partial else DomainOutcome.OK.value,
            "partial": self.is_partial,
            "recommendation_status": rec_status,
            "coverage_status": self.coverage_status,
            "error_code": _nullable(self.error_code),
            "feasible_cells": self.feasible_cells, "completed_cells": self.completed_cells,
            "partial_cells": self.partial_cells, "total_cells": self.total_cells,
            "best_recommendation": recommendation, "partial_incumbent": incumbent_wire,
            "efficiency_4d": efficiency,
            "pareto_frontier_count": self.frontier_count,
            "pd_vs_colocated_highlights": pd_items, "sku_comparison_highlights": sku_items,
        }
        while len(json.dumps(brief, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")) >= _AGENT_BRIEF_LIMIT_BYTES:
            if len(pd_items) > len(sku_items):
                pd_items.pop()
            elif sku_items:
                sku_items.pop()
            elif efficiency is not None:
                efficiency = None
                brief["efficiency_4d"] = None
            else:
                raise ModelingError("ceiling_brief_mandatory_fields_exceed_byte_limit")
        return brief


@dataclass(frozen=True, slots=True)
class _CeilingCoverageReceipt:
    """Coverage of the requested grid when search coverage is partial or time-bounded."""

    total_cells: int
    completed_cells: int
    budget_s: Slot[float]
    elapsed_s: float
    status: str = _CoverageStatus.PARTIAL_BUDGET_EXCEEDED.value
    budget_exceeded: bool = True

    def to_wire(self) -> PlainJsonObject:
        return {
            "status": self.status,
            "budget_exceeded": self.budget_exceeded, "budget_s": _nullable(self.budget_s), "elapsed_s": self.elapsed_s,
            "total_cells": self.total_cells, "completed_cells": self.completed_cells,
        }


@dataclass(frozen=True, slots=True)
class _CeilingReport:
    model: str
    deployment_mode: _RequestedMode
    solve_mode: SolveMode
    skus: tuple[str, ...]
    overlay: _CalibrationOverlay
    total_cells: int
    points: tuple[_CeilingPoint, ...]
    frontier: tuple[_FrontierGroup, ...]
    pd_comparisons: tuple[_PdComparison, ...]
    sku_comparisons: tuple[_SkuComparison, ...]
    brief: _AgentBrief
    partial_coverage: Slot[_CeilingCoverageReceipt]
    stdout_only: bool

    @property
    def partial_cells(self) -> int:
        return sum(1 for point in self.points if point.cell_status is _CellStatus.PARTIAL)

    @property
    def has_partial_cells(self) -> bool:
        return any(point.is_partial for point in self.points)

    @property
    def infeasible_cells(self) -> int:
        return sum(1 for point in self.points if point.cell_status is _CellStatus.INFEASIBLE)

    @property
    def errored_cells(self) -> int:
        return sum(1 for point in self.points if point.cell_status is _CellStatus.MODELING_ERROR)

    @property
    def budget_exhausted_cells(self) -> int:
        return sum(1 for point in self.points if point.cell_status is _CellStatus.BUDGET_EXHAUSTED)

    def to_wire(self) -> PlainJsonObject:
        pd_rows: list[PlainJsonValue] = [row.to_wire() for row in self.pd_comparisons]
        sku_rows: list[PlainJsonValue] = [row.to_wire() for row in self.sku_comparisons]
        payload: PlainJsonObject = {
            "schema": CEILING_SCHEMA, "model": self.model, "deployment_mode": self.deployment_mode,
            "solve_mode": self.solve_mode, "skus": list(self.skus), "provenance": self.brief.provenance,
            "calibration_overlay": self.overlay.to_wire(), "total_cells": self.total_cells,
            "completed_cells": len(self.points), "feasible_cells": self.brief.feasible_cells,
            "partial_cells": self.partial_cells,
            "infeasible_cells": self.infeasible_cells, "errored_cells": self.errored_cells,
            "budget_exhausted_cells": self.budget_exhausted_cells,
            "points": [point.to_wire() for point in self.points],
            "pareto_frontier": [group.to_wire(self.points) for group in self.frontier],
            "pd_vs_colocated": pd_rows, "sku_comparison_matrix": sku_rows,
            "agent_brief": self.brief.to_wire(pd_rows, sku_rows),
        }
        if self.partial_coverage.present:
            cov = self.partial_coverage.value
            payload.update(
                budget_exceeded=cov.budget_exceeded, domain_outcome=DomainOutcome.PARTIAL.value,
                error_code=SimDomainError.BUDGET_EXHAUSTED.value,
                coverage_receipt=cov.to_wire(),
            )
        elif self.has_partial_cells:
            payload.update(
                budget_exceeded=any(point.budget_exhausted for point in self.points),
                domain_outcome=DomainOutcome.PARTIAL.value,
                error_code=SimDomainError.BUDGET_EXHAUSTED.value,
            )
        if self.stdout_only:
            payload["artifact_availability"] = "not_published_stdout_only"
        return payload


def _summarize(
    *, model: str, requested_mode: _RequestedMode, solve_mode: SolveMode, skus: Sequence[str],
    calibrations: Sequence[_Calibration], total_cells: int, points: Sequence[_CeilingPoint],
    partial_coverage: Slot[_CeilingCoverageReceipt], stdout_only: bool,
) -> _CeilingReport:
    enriched, pd = enrich_pd_vs_colocated_analysis(points)
    marked, frontier = compute_pareto_frontier(enriched)
    matrix = compute_sku_comparison_matrix(marked)
    overlays = tuple(item.overlay for item in calibrations if item.overlay.manifest.present)
    overlay = next((item for item in overlays if item.cross_sku), overlays[0] if overlays else _CalibrationOverlay(""))
    provenance: _Provenance = "sim-builtin-baseline"
    if any(pt.overlay.cross_sku for pt in marked):
        provenance = "user-calibrated-bundle-cross-sku-warning"
    elif any(pt.overlay.manifest.present for pt in marked):
        provenance = "user-calibrated-bundle"
    feasible = [point for point in marked if point.feasible]
    top = min(feasible, key=_CeilingPoint.sort_key, default=None)
    partial_cells = sum(1 for point in marked if point.cell_status is _CellStatus.PARTIAL)
    has_partial_cells = any(point.is_partial for point in marked)
    grid_is_partial = partial_coverage.present or has_partial_cells
    if top is None:
        resolved_best: Slot[_CeilingPoint] = EMPTY_SLOT
        partial_incumbent: Slot[_CeilingPoint] = EMPTY_SLOT
    elif grid_is_partial or top.is_partial:
        resolved_best = EMPTY_SLOT
        partial_incumbent = Slot.of(top)
    else:
        resolved_best = Slot.of(top)
        partial_incumbent = EMPTY_SLOT
    if partial_coverage.present and partial_coverage.value.budget_exceeded:
        brief_coverage_status = partial_coverage.value.status
    elif top is not None and top.is_partial:
        brief_coverage_status = top.partial_reason
    elif partial_coverage.present:
        brief_coverage_status = partial_coverage.value.status
    elif has_partial_cells:
        brief_coverage_status = next(point.partial_reason for point in marked if point.is_partial)
    else:
        brief_coverage_status = _CoverageStatus.COMPLETE.value
    brief_error_code: Slot[str] = (
        (
            top.error_code
            if top is not None and top.error_code.present
            else Slot.of(SimDomainError.BUDGET_EXHAUSTED.value)
        )
        if grid_is_partial
        else EMPTY_SLOT
    )
    brief = _AgentBrief(
        model, provenance, len(feasible), total_cells, resolved_best, sum(len(group.indices) for group in frontier),
        partial_incumbent=partial_incumbent, completed_cells=len(marked), partial_cells=partial_cells,
        is_partial=grid_is_partial, coverage_status=brief_coverage_status, error_code=brief_error_code,
    )
    return _CeilingReport(
        model, requested_mode, solve_mode, tuple(skus), overlay, total_cells, marked, frontier, pd, matrix, brief,
        partial_coverage, stdout_only,
    )


def _render_md_cell_status(point: _CeilingPoint) -> str:
    status = point.cell_status
    if status is _CellStatus.FEASIBLE:
        return "YES"
    if status is _CellStatus.PARTIAL:
        return f"PARTIAL ({point.partial_reason})"
    if status is _CellStatus.BUDGET_EXHAUSTED:
        return SimDomainError.BUDGET_EXHAUSTED.value
    if status is _CellStatus.MODELING_ERROR:
        return f"ERROR ({point.infeasible_reason.value})"
    return f"INFEASIBLE ({point.infeasible_reason.value})"


def _render_ceiling_output(report: _CeilingReport, *, fmt: RenderFormat) -> str:
    prov = report.brief.provenance
    badge_parts = [f"SKU:{','.join(report.skus)}", prov, f"feasible={report.brief.feasible_cells}/{len(report.points)}"]
    if report.partial_cells:
        badge_parts.append(f"partial={report.partial_cells}")
    if report.infeasible_cells:
        badge_parts.append(f"infeasible={report.infeasible_cells}")
    if report.errored_cells:
        badge_parts.append(f"errored={report.errored_cells}")
    if report.budget_exhausted_cells:
        badge_parts.append(f"budget_exhausted={report.budget_exhausted_cells}")
    badge = f"[{' | '.join(badge_parts)}]"
    lines = [badge]
    if report.partial_coverage.present:
        coverage = report.partial_coverage.value
        lines.append(f"{SimDomainError.BUDGET_EXHAUSTED.value} | completed {coverage.completed_cells}/{coverage.total_cells}")
    elif report.has_partial_cells:
        lines.append(f"{SimDomainError.BUDGET_EXHAUSTED.value} | completed {len(report.points)}/{report.total_cells}")
    if fmt == OutputFormat.MARKDOWN.value:
        lines.extend([
            "",
            f"# Ceiling Report — {report.model}",
            f"- **Deployment Mode**: `{report.deployment_mode}` (`{report.solve_mode}`)",
            f"- **Provenance**: `{prov}`",
            "",
            "| SKU | Dies | Mode | Ctx | Feasible | TTFT (ms) | TPOT (ms) | Out tok/s/die | Cube MFU | MBU | Pareto |",
            "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for point in report.points:
            cell, metrics, efficiency = point.cell, point.metrics, point.efficiency
            lines.append(
                f"| {cell.sku} | {cell.num_devices} | {cell.deployment_mode} | "
                f"{cell.scenario.prompt_tokens}:{cell.scenario.output_tokens} | "
                f"{_render_md_cell_status(point)} | "
                f"{_fmt_num(metrics.ttft_ms)} | {_fmt_num(metrics.tpot_ms)} | "
                f"{_fmt_num(metrics.goodput_output_tps_per_die)} | "
                f"{_fmt_num(efficiency.cube_mfu, 3)} | {_fmt_num(efficiency.mbu, 3)} | "
                f"{'*' if point.is_pareto_optimal else ''} |"
            )
        if report.pd_comparisons:
            lines.extend([
                "",
                "## PD vs Colocated",
                "| SKU | Dies | Ratio | KV Headroom | KV Bound | PD Recommended |",
                "| --- | ---: | ---: | ---: | --- | --- |",
            ])
            for pd in report.pd_comparisons:
                lines.append(
                    f"| {pd.cell.sku} | {pd.cell.num_devices} | "
                    f"{_fmt_num(pd.ratio, 3)}x | {_fmt_num(pd.headroom)}x | "
                    f"{'YES' if pd.transfer_bound else 'no'} | {'YES' if pd.recommended else 'no'} |"
                )
        if report.sku_comparisons:
            lines.extend([
                "",
                "## Multi-SKU Comparison",
                "| Baseline | Target | Dies | Mode | Goodput Ratio | TPOT Speedup | TTFT Speedup |",
                "| --- | --- | ---: | --- | ---: | ---: | ---: |",
            ])
            for row in report.sku_comparisons:
                lines.append(
                    f"| {row.baseline.sku} | {row.target_sku} | {row.baseline.num_devices} | "
                    f"{row.baseline.deployment_mode} | {_fmt_num(row.goodput_ratio, 3)}x | "
                    f"{_fmt_num(row.tpot_speedup, 3)}x | {_fmt_num(row.ttft_speedup, 3)}x |"
                )
        text = "\n".join(lines)
        if len(text.encode("utf-8")) >= _MD_SUMMARY_MAX_BYTES:
            suffix = "\n... (truncated)\n"
            remaining = _MD_SUMMARY_MAX_BYTES - len(suffix.encode()) - 1
            kept: list[str] = []
            for line in lines:
                width = len(line.encode()) + int(bool(kept))
                if width > remaining:
                    break
                kept.append(line)
                remaining -= width
            return "\n".join(kept) + suffix
        return text

    for point in report.points:
        cell, metrics, efficiency = point.cell, point.metrics, point.efficiency
        prefix = (
            f"{cell.sku} x{cell.num_devices} {cell.deployment_mode} "
            f"ctx={cell.scenario.prompt_tokens}:{cell.scenario.output_tokens}"
        )
        star = " [PARETO]" if point.is_pareto_optimal else ""
        status = point.cell_status
        if status is _CellStatus.FEASIBLE:
            lines.append(
                f"{prefix} ttft={_fmt_num(metrics.ttft_ms)}ms tpot={_fmt_num(metrics.tpot_ms)}ms "
                f"out={_fmt_num(metrics.goodput_output_tps_per_die)}tok/s/die "
                f"mfu={_fmt_num(efficiency.cube_mfu, 3)} mbu={_fmt_num(efficiency.mbu, 3)}{star}"
            )
        elif status is _CellStatus.PARTIAL:
            lines.append(
                f"{prefix} PARTIAL ({point.partial_reason}) "
                f"ttft={_fmt_num(metrics.ttft_ms)}ms tpot={_fmt_num(metrics.tpot_ms)}ms "
                f"out={_fmt_num(metrics.goodput_output_tps_per_die)}tok/s/die "
                f"mfu={_fmt_num(efficiency.cube_mfu, 3)} mbu={_fmt_num(efficiency.mbu, 3)}{star}"
            )
        elif status is _CellStatus.BUDGET_EXHAUSTED:
            lines.append(f"{prefix} {SimDomainError.BUDGET_EXHAUSTED.value} (search budget expired before convergence)")
        elif status is _CellStatus.MODELING_ERROR:
            lines.append(f"{prefix} MODELING_ERROR ({point.infeasible_reason.value})")
        else:
            lines.append(f"{prefix} INFEASIBLE ({point.infeasible_reason.value})")
    if len(lines) > ONE_SCREEN_MAX_LINES:
        omitted = len(lines) - (ONE_SCREEN_MAX_LINES - 1)
        lines = [*lines[: ONE_SCREEN_MAX_LINES - 1], f"... ({omitted} more line(s) truncated)"]
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _CeilingRequest:
    model: _ModelInput
    skus: tuple[str, ...]
    cells: tuple[_CeilingCell, ...]
    requested_mode: _RequestedMode
    solve_mode: SolveMode
    tier: AdmissionTier
    quant: Slot[str]
    kv_dtype: Slot[str]
    indexer_kv_dtype: Slot[str]
    stack: Slot[str]
    layers: Slot[int]
    max_sequences: Slot[int]
    ranks: Slot[int]
    topology: Slot[str]


def _resolve_request(args: SimCliArgs) -> _CeilingRequest:
    requested_mode, expanded_modes = _validate_deployment_mode(args.deployment_mode)
    solve_mode: SolveMode = args.solve_mode.value
    if args.budget_s is not None and (not isfinite(args.budget_s) or args.budget_s <= 0.0):
        raise invalid_value_error(
            "budget_s", args.budget_s, reason="budget_s must be positive.",
            suggested_fix="Provide a positive --budget-s value.", code="SIM_CLI_INVALID_BUDGET",
        )

    spec_quant: str | None = args.quant
    spec_kv_dtype: str | None = args.kv_cache_dtype
    spec_idx_kv: str | None = args.indexer_kv_dtype
    spec_stack: str | None = args.stack
    spec_layers: int | None = args.layers
    spec_max_seqs: int | None = args.max_num_seqs
    spec_ranks: int | None = args.ranks_per_node
    spec_topo: str | None = args.topology_preset
    default_hw = args.hardware or _DEFAULT_CLI_SKU
    default_num_dev = args.num_devices if args.num_devices is not None else _DEFAULT_NUM_DEVICES
    prompt_fb = args.prompt_tokens if args.prompt_tokens is not None else _DEFAULT_PROMPT_TOKENS
    output_fb = args.output_tokens if args.output_tokens is not None else _DEFAULT_OUTPUT_TOKENS
    default_tier = CliAdmissionTier.HYPOTHESIS if args.layers is not None else CliAdmissionTier.STRUCTURAL
    tier: AdmissionTier = (args.admission_tier or default_tier).value

    if args.from_script is not None:
        spec, _ = build_spec_and_receipt(args)
        model = _ModelInput(spec.model, spec.model)
        default_hw = args.hardware or (spec.hardware.sku if isinstance(spec.hardware.sku, str) else _DEFAULT_CLI_SKU)
        if args.num_devices is None and isinstance(spec.hardware.num_devices, int):
            default_num_dev = spec.hardware.num_devices
        if spec_quant is None and isinstance(spec.opt.quant, str):
            spec_quant = spec.opt.quant
        if spec_kv_dtype is None and isinstance(spec.opt.kv_cache_dtype, str):
            spec_kv_dtype = spec.opt.kv_cache_dtype
        if spec_stack is None and isinstance(spec.env.stack, str):
            spec_stack = spec.env.stack
        if args.prompt_tokens is None and isinstance(spec.workload.prompt_tokens, int):
            prompt_fb = spec.workload.prompt_tokens
        if args.output_tokens is None and isinstance(spec.workload.output_tokens, int):
            output_fb = spec.workload.output_tokens
        if spec_max_seqs is None and isinstance(spec.workload.max_num_seqs, int):
            spec_max_seqs = spec.workload.max_num_seqs
    elif args.model and args.model.strip():
        model = _resolve_model_input(args.model.strip())
    else:
        raise invalid_value_error(
            "model", None, reason="Missing --model (or --from-script) for `mindie sim ceiling`.",
            suggested_fix="Pass --model <catalog_id|checkpoint_dir|config.json> or --from-script <path>.",
            code="SIM_CLI_MISSING_MODEL",
        )

    raw_skus = parse_csv_tokens(args.skus) if args.skus else [default_hw]
    canonical_skus: list[str] = []
    for raw_sku in raw_skus:
        canonical, _ = resolve_ascend_sku(raw_sku)
        if canonical not in canonical_skus:
            canonical_skus.append(canonical)

    device_counts = list(parse_int_grid(args.devices_grid, "devices_grid")) if args.devices_grid else [default_num_dev]
    contexts = _parse_contexts(args.contexts, prompt_fallback=prompt_fb, output_fallback=output_fb)
    ttft_vals: list[float | None] = (
        [float(x) for x in _parse_float_grid(args.ttft_grid, flag="ttft-grid")]
        if args.ttft_grid
        else ([args.ttft_slo_ms] if args.ttft_slo_ms is not None else [None])
    )
    tpot_vals: list[float | None] = (
        [float(x) for x in _parse_float_grid(args.tpot_grid, flag="tpot-grid")]
        if args.tpot_grid
        else ([args.tpot_slo_ms] if args.tpot_slo_ms is not None else [_DEFAULT_TPOT_SLO_MS])
    )
    ttft_prefill_vals: list[float | None] = (
        [_DEFAULT_PREFILL_TTFT_SLO_MS] if ttft_vals == [None] else ttft_vals
    )

    cells: list[_CeilingCell] = []
    for sku, nd, deployment in product(canonical_skus, device_counts, expanded_modes):
        ttfts: list[float | None] = (
            [None]
            if deployment == Mode.DECODE.value
            else ttft_prefill_vals
            if deployment == Mode.PREFILL.value
            else ttft_vals
        )
        tpots: list[float | None] = [None] if deployment == Mode.PREFILL.value else tpot_vals
        for (prompt, output), ttft, tpot in product(contexts, ttfts, tpots):
            scenario = _Scenario(prompt, output, _optional(ttft), _optional(tpot))
            cells.append(_CeilingCell(sku, nd, deployment, scenario))
    return _CeilingRequest(
        model, tuple(canonical_skus), tuple(cells), requested_mode, solve_mode, tier, _optional(spec_quant),
        _optional(spec_kv_dtype), _optional(spec_idx_kv), _optional(spec_stack), _optional(spec_layers),
        _optional(spec_max_seqs), _optional(spec_ranks), _optional(spec_topo),
    )


def _evaluate_cell(
    request: _CeilingRequest, cell: _CeilingCell, calibration: _Calibration, remaining: float | None,
) -> tuple[_CeilingPoint, bool]:
    scenario = cell.scenario
    solved = solve_deployment_typed(
        request.model.reference, cell.sku, num_devices=cell.num_devices,
        prompt_tokens=scenario.prompt_tokens, output_tokens=scenario.output_tokens,
        ttft_slo_ms=_nullable(scenario.ttft_slo_ms), tpot_slo_ms=_nullable(scenario.tpot_slo_ms),
        deployment_mode=cell.deployment_mode, quant=_nullable(request.quant),
        kv_cache_dtype=_nullable(request.kv_dtype), indexer_kv_dtype=_nullable(request.indexer_kv_dtype),
        topology_preset=_nullable(request.topology), ranks_per_node=_nullable(request.ranks),
        layers=_nullable(request.layers), runtime_stack=_nullable(request.stack),
        max_sequences_per_dp=_nullable(request.max_sequences), mode=request.solve_mode, budget_s=remaining,
        primitive_table=_nullable(calibration.table), admission_mode=_resolve_admission_mode(request.tier),
    )
    point = _project_cell_point(cell, calibration, solved)
    return point, point.budget_exhausted


def _finalize_ceiling_outcome(report: _CeilingReport, *, fmt: RenderFormat) -> CeilingEvaluationOutcome:
    payload = report.to_wire()
    rendered = format_json_document(payload) if fmt == OutputFormat.JSON.value else _render_ceiling_output(report, fmt=fmt)
    if report.partial_coverage.present or report.has_partial_cells:
        return CeilingEvaluationOutcome(
            payload=payload, rendered=rendered, exit_code=ExitCode.DOMAIN_GATE_3,
            domain_error_code=SimDomainError.BUDGET_EXHAUSTED.value,
        )
    return CeilingEvaluationOutcome(payload=payload, rendered=rendered)


def run_ceiling_command(args: SimCliArgs) -> CeilingEvaluationOutcome:
    """Evaluate the typed grid and project the public CLI response exactly once."""
    fmt: RenderFormat = "md" if args.output_format == OutputFormat.MARKDOWN else ("json" if args.output_format == OutputFormat.JSON else "text")
    request = _resolve_request(args)
    cal_by_sku = _resolve_calibrations(
        args.calibration_bundle, skus=request.skus, allow_cross_sku=args.allow_cross_sku_overlay,
        auto_calibration=not args.no_auto_calibration,
    )
    started = time.monotonic()
    budget_exceeded = False
    points: list[_CeilingPoint] = []
    cell_errors: list[tuple[_CeilingCell, ModelingError | SimDiagnosticError]] = []
    multi_cell = len(request.cells) > 1
    multi_sku = len(request.skus) > 1
    for cell in request.cells:
        remaining = None
        if args.budget_s is not None:
            remaining = args.budget_s - (time.monotonic() - started)
            if remaining <= 0.0:
                budget_exceeded = True
                break
        try:
            point, expired = _evaluate_cell(request, cell, cal_by_sku[cell.sku], remaining)
        except TimeoutError:
            if args.budget_s is None and os.getenv("MINDIE_SIM_BUDGET_S") is None:
                raise
            budget_exceeded = True
            break
        except SimDiagnosticError as exc:
            if exc.code not in _SKU_ISOLATABLE_DIAGNOSTIC_CODES or not multi_sku:
                raise
            cell_errors.append((cell, exc))
            points.append(_diagnostic_error_cell_point(cell, cal_by_sku[cell.sku], exc))
            continue
        except ModelingError as exc:
            if not multi_cell:
                raise invalid_value_error(
                    "model", request.model.label, reason=f"Ceiling solve failed for {cell.sku}/{cell.deployment_mode}: {exc}",
                    suggested_fix="Verify model ID/config, SKU, and options.", code="SIM_CEILING_SOLVE_FAILED",
                ) from exc
            cell_errors.append((cell, exc))
            points.append(_modeling_error_cell_point(cell, cal_by_sku[cell.sku], exc))
            continue
        points.append(point)
        if expired:
            budget_exceeded = True
            break
    if cell_errors and len(cell_errors) == len(request.cells):
        first_cell, first_exc = cell_errors[0]
        if isinstance(first_exc, SimDiagnosticError):
            raise first_exc
        raise invalid_value_error(
            "model", request.model.label,
            reason=(
                f"Ceiling solve failed for all {len(request.cells)} cells "
                f"(first: {first_cell.sku}/{first_cell.deployment_mode}: {first_exc})"
            ),
            suggested_fix="Verify model ID/config, SKU, and options.", code="SIM_CEILING_SOLVE_FAILED",
        ) from first_exc

    any_partial = budget_exceeded or any(point.is_partial for point in points)
    partial_coverage: Slot[_CeilingCoverageReceipt] = EMPTY_SLOT
    if any_partial:
        partial_status = (
            _CoverageStatus.PARTIAL_BUDGET_EXCEEDED.value
            if budget_exceeded
            else _CoverageStatus.PARTIAL_COVERAGE.value
        )
        partial_coverage = Slot.of(_CeilingCoverageReceipt(
            len(request.cells), len(points), _optional(args.budget_s), time.monotonic() - started,
            status=partial_status, budget_exceeded=budget_exceeded,
        ))
    report = _summarize(
        model=request.model.label, requested_mode=request.requested_mode, solve_mode=request.solve_mode,
        skus=request.skus, calibrations=tuple(cal_by_sku.values()), total_cells=len(request.cells),
        points=points, partial_coverage=partial_coverage, stdout_only=args.stdout_only,
    )
    outcome = _finalize_ceiling_outcome(report, fmt=fmt)
    if args.agent_brief_out is not None and not args.stdout_only:
        atomic_write_text(
            Path(args.agent_brief_out).expanduser(),
            json.dumps(outcome.payload["agent_brief"], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        )
    return outcome


__all__ = [
    "CEILING_BRIEF_SCHEMA",
    "CEILING_SCHEMA",
    "CEILING_VALID_MODES",
    "CeilingEvaluationOutcome",
    "compute_pareto_frontier",
    "compute_sku_comparison_matrix",
    "enrich_pd_vs_colocated_analysis",
    "run_ceiling_command",
]
