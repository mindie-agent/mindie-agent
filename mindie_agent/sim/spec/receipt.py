# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Auditable composition receipts covering all four mandatory audit tables.

[Role] Record every resolved field source, every normalization/downgrade,
  every unconsumed launch flag, SKU primitive calibration status, and dual
  primitive table SHA-256 digests (``table_sha256`` / ``effective_table_sha256``).
[Invariants] Frozen L0 contracts; never silently discard flags or downgrades.
[Timeouts & Locks] Pure frozen value manipulation; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, TypeVar

from mindie_agent.sim.ir.bindings import (
    ModelingError,
    OccurrenceKey,
    ResourceKey,
    parse_dtype_code,
)
from mindie_agent.sim.ir.ceiling_ir import DualBoundCertificate, FarkasCertificate
from mindie_agent.sim.ir.comparison import (
    COUNTERFACTUAL_ADMISSION_TIER,
    ArmStatus,
    ComparedStep,
    ComparedTrial,
    CounterfactualArmRecord,
    Hotspot,
    IncrementalGainBreakdown,
    IncrementalMatrixEntry,
    InterventionLayer,
    LocalChange,
    LocalIntervention,
    MatchedIncrement,
    MinimalNpuExperiment,
    ModelingComparison,
    PruningAuditEntry,
    PruningKind,
    ResidentEdge,
    ResidentReplay,
    WorkClass,
)
from mindie_agent.sim.ir.decision_contracts import (
    CandidateDecision,
    CapacityCut,
    DecisionLimit,
    FixedEnvironmentProof,
    LocalSensitivity,
    RateSensitivity,
    RetainedWorkProof,
)
from mindie_agent.sim.ir.leaf_linkage import STORAGE_FORMATS, CaptureMode, StorageFormat
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, GapBreakdown
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .diagnostics import SimDiagnosticError, invalid_value_error, validate_allowed_keys
from .overrides import is_set
from .types import AdmissionTier
from .validation import (
    as_str_map,
    is_absent,
    narrow_literal,
    opt_int_tuple,
    req_bool,
    req_float,
    req_int,
    req_map,
    req_seq,
    req_str,
)

_H = TypeVar("_H", bound=Hashable)
_V = TypeVar("_V")


def _dedup_tuple(items: Sequence[_H]) -> tuple[_H, ...]:
    seen: set[_H] = set()
    out: list[_H] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)

FieldSourceKind = Literal[
    "explicit_caller",
    "launch_cli",
    "launch_env",
    "launch_json",
    "stack_rule",
    "stack_solver",
    "hardware_profile",
    "model_catalog",
    "default",
]
UnconsumedSourceKind = Literal["cli", "env", "json", "shell"]
UnconsumedCategory = Literal["operational", "routing", "unknown", "unsupported"]
CalibrationBadge = Literal[
    "calibrated",
    "partially_calibrated",
    "transferred",
    "uncalibrated",
    "not_bound",
]


@dataclass(frozen=True, slots=True)
class ResolvedFieldEntry:
    """Table 1 entry: provenance for one resolved configuration field."""

    field_path: str
    value: str
    source: FieldSourceKind
    source_ref: str = ""
    raw_value: str = ""

    def to_dict(self) -> JsonObject:
        return {
            "field_path": self.field_path,
            "raw_value": self.raw_value,
            "source": self.source,
            "source_ref": self.source_ref,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class NormalizationEntry:
    """Table 2 entry: explicit record of a value normalization, clamp, or downgrade."""

    field_path: str
    requested_value: str
    effective_value: str
    reason: str
    rule_id: str = ""
    source_ref: str = ""

    def to_dict(self) -> JsonObject:
        return {
            "effective_value": self.effective_value,
            "field_path": self.field_path,
            "reason": self.reason,
            "requested_value": self.requested_value,
            "rule_id": self.rule_id,
            "source_ref": self.source_ref,
        }


@dataclass(frozen=True, slots=True)
class UnconsumedFlagEntry:
    """Table 3 entry: launch flag, env var, or JSON key not consumed into physics state."""

    flag: str
    raw_value: str = ""
    source_kind: UnconsumedSourceKind = "cli"
    category: UnconsumedCategory = "unknown"
    reason: str = ""

    def to_dict(self) -> JsonObject:
        return {
            "category": self.category,
            "flag": self.flag,
            "raw_value": self.raw_value,
            "reason": self.reason,
            "source_kind": self.source_kind,
        }


@dataclass(frozen=True, slots=True)
class CalibrationStatus:
    """Table 4 record: hardware primitive calibration status and provenance badge."""

    sku: str = ""
    badge: CalibrationBadge = "not_bound"
    calibrated: bool = False
    calibrated_primitives: int = 0
    total_primitives: int = 0
    cann_version: str = ""
    capture_uri: str = ""
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> JsonObject:
        return {
            "badge": self.badge,
            "calibrated": self.calibrated,
            "calibrated_primitives": self.calibrated_primitives,
            "cann_version": self.cann_version,
            "capture_uri": self.capture_uri,
            "sku": self.sku,
            "total_primitives": self.total_primitives,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class CompositionReceipt:
    """Auditable composition receipt carrying all four mandatory tables and dual SHAs."""

    resolved_fields: tuple[ResolvedFieldEntry, ...] = ()
    normalizations: tuple[NormalizationEntry, ...] = ()
    unconsumed_flags: tuple[UnconsumedFlagEntry, ...] = ()
    calibration_status: CalibrationStatus = field(default_factory=CalibrationStatus)
    table_sha256: str = ""
    effective_table_sha256: str = ""
    spec_digest: str = ""
    resolved_digest: str = ""
    admission_tier: AdmissionTier = "certified_shipping"
    warnings: tuple[str, ...] = ()

    @property
    def has_unconsumed_unknowns(self) -> bool:
        """Return True when any unconsumed flag was unrecognized or unsupported."""
        return any(item.category in {"unknown", "unsupported"} for item in self.unconsumed_flags)

    @property
    def has_normalizations(self) -> bool:
        """Return True when any field was normalized, clamped, or conditionally downgraded."""
        return bool(self.normalizations)

    def merge_with(
        self,
        *,
        resolved_fields: Sequence[ResolvedFieldEntry] = (),
        normalizations: Sequence[NormalizationEntry] = (),
        unconsumed_flags: Sequence[UnconsumedFlagEntry] = (),
        calibration_status: CalibrationStatus | None = None,
        table_sha256: str | None = None,
        effective_table_sha256: str | None = None,
        spec_digest: str | None = None,
        resolved_digest: str | None = None,
        admission_tier: AdmissionTier | None = None,
        warnings: Sequence[str] = (),
    ) -> CompositionReceipt:
        """Return a new frozen receipt combining existing audit tables with new resolution entries."""
        merged_fields = _dedup_tuple((*self.resolved_fields, *resolved_fields))
        merged_norms = _dedup_tuple((*self.normalizations, *normalizations))
        merged_flags = _dedup_tuple((*self.unconsumed_flags, *unconsumed_flags))
        merged_warnings = _dedup_tuple((*self.warnings, *warnings))
        return CompositionReceipt(
            resolved_fields=merged_fields,
            normalizations=merged_norms,
            unconsumed_flags=merged_flags,
            calibration_status=(
                calibration_status if calibration_status is not None else self.calibration_status
            ),
            table_sha256=table_sha256 if table_sha256 is not None else self.table_sha256,
            effective_table_sha256=(
                effective_table_sha256
                if effective_table_sha256 is not None
                else self.effective_table_sha256
            ),
            spec_digest=spec_digest if spec_digest is not None else self.spec_digest,
            resolved_digest=resolved_digest if resolved_digest is not None else self.resolved_digest,
            admission_tier=admission_tier if admission_tier is not None else self.admission_tier,
            warnings=merged_warnings,
        )

    def to_dict(self) -> JsonObject:
        """Serialize the four audit tables and dual primitive SHAs to JSON wire format."""
        return {
            "admission_tier": self.admission_tier,
            "calibration_status": self.calibration_status.to_dict(),
            "effective_table_sha256": self.effective_table_sha256,
            "normalizations": [item.to_dict() for item in self.normalizations],
            "resolved_digest": self.resolved_digest,
            "resolved_fields": [item.to_dict() for item in self.resolved_fields],
            "spec_digest": self.spec_digest,
            "table_sha256": self.table_sha256,
            "unconsumed_flags": [item.to_dict() for item in self.unconsumed_flags],
            "warnings": list(self.warnings),
        }


RECEIPT_SCHEMA_VERSION: Final[Literal["sim.receipt/1"]] = "sim.receipt/1"
_RECEIPT_TOP_KEYS: Final[frozenset[str]] = frozenset({
    "schema", "admission_tier", "calibration_status", "effective_table_sha256",
    "normalizations", "resolved_digest", "resolved_fields", "spec_digest",
    "table_sha256", "unconsumed_flags", "warnings",
})
_FIELD_SOURCE_MAP: Final[dict[str, FieldSourceKind]] = {
    "explicit_caller": "explicit_caller", "launch_cli": "launch_cli", "launch_env": "launch_env",
    "launch_json": "launch_json", "stack_rule": "stack_rule", "stack_solver": "stack_solver",
    "hardware_profile": "hardware_profile", "model_catalog": "model_catalog", "default": "default",
}
_UNCONSUMED_SOURCE_MAP: Final[dict[str, UnconsumedSourceKind]] = {
    "cli": "cli", "env": "env", "json": "json", "shell": "shell",
}
_UNCONSUMED_CATEGORY_MAP: Final[dict[str, UnconsumedCategory]] = {
    "operational": "operational", "routing": "routing", "unknown": "unknown", "unsupported": "unsupported",
}
_CALIBRATION_BADGE_MAP: Final[dict[str, CalibrationBadge]] = {
    "calibrated": "calibrated", "partially_calibrated": "partially_calibrated",
    "transferred": "transferred", "uncalibrated": "uncalibrated", "not_bound": "not_bound",
}
_ADMISSION_TIER_MAP: Final[dict[str, AdmissionTier]] = {
    "certified_shipping": "certified_shipping",
    "structural_probe": "structural_probe",
    "counterfactual_hypothesis": "counterfactual_hypothesis",
}


def receipt_to_dict(receipt: CompositionReceipt) -> JsonObject:
    """Serialize ``CompositionReceipt`` to auditable ``sim.receipt/1`` mapping."""
    return {"schema": RECEIPT_SCHEMA_VERSION, **receipt.to_dict()}


def receipt_from_dict(data: Mapping[str, _V]) -> CompositionReceipt:
    """Reconstruct ``CompositionReceipt`` from ``sim.receipt/1`` mapping."""
    if data.get("schema") != RECEIPT_SCHEMA_VERSION:
        raise SimDiagnosticError(
            code="SIM_CODEC_SCHEMA_MISMATCH" if "schema" in data else "SIM_CODEC_SCHEMA_MISSING",
            field_path="schema", offending_value=data.get("schema"),
            reason=f"Expected schema {RECEIPT_SCHEMA_VERSION!r}.",
            suggested_fix=f"Set 'schema': {RECEIPT_SCHEMA_VERSION!r}.",
        )
    validate_allowed_keys(data, _RECEIPT_TOP_KEYS)
    r_fields = tuple(
        ResolvedFieldEntry(
            field_path=req_str(m, "field_path", f"resolved_fields[{i}].field_path"),
            value=req_str(m, "value", f"resolved_fields[{i}].value"),
            source=narrow_literal(m, "source", _FIELD_SOURCE_MAP, f"resolved_fields[{i}].source"),
            source_ref=req_str(m, "source_ref", f"resolved_fields[{i}].source_ref") if "source_ref" in m else "",
            raw_value=req_str(m, "raw_value", f"resolved_fields[{i}].raw_value") if "raw_value" in m else "",
        )
        for i, item in enumerate(req_seq(data, "resolved_fields", "resolved_fields"))
        for m in (as_str_map(item, f"resolved_fields[{i}]"),)
    )
    norms = tuple(
        NormalizationEntry(
            field_path=req_str(m, "field_path", f"normalizations[{i}].field_path"),
            requested_value=req_str(m, "requested_value", f"normalizations[{i}].requested_value"),
            effective_value=req_str(m, "effective_value", f"normalizations[{i}].effective_value"),
            reason=req_str(m, "reason", f"normalizations[{i}].reason"),
            rule_id=req_str(m, "rule_id", f"normalizations[{i}].rule_id") if "rule_id" in m else "",
            source_ref=req_str(m, "source_ref", f"normalizations[{i}].source_ref") if "source_ref" in m else "",
        )
        for i, item in enumerate(req_seq(data, "normalizations", "normalizations"))
        for m in (as_str_map(item, f"normalizations[{i}]"),)
    )
    flags = tuple(
        UnconsumedFlagEntry(
            flag=req_str(m, "flag", f"unconsumed_flags[{i}].flag"),
            raw_value=req_str(m, "raw_value", f"unconsumed_flags[{i}].raw_value") if "raw_value" in m else "",
            source_kind=narrow_literal(m, "source_kind", _UNCONSUMED_SOURCE_MAP, f"unconsumed_flags[{i}].source_kind"),
            category=narrow_literal(m, "category", _UNCONSUMED_CATEGORY_MAP, f"unconsumed_flags[{i}].category"),
            reason=req_str(m, "reason", f"unconsumed_flags[{i}].reason") if "reason" in m else "",
        )
        for i, item in enumerate(req_seq(data, "unconsumed_flags", "unconsumed_flags"))
        for m in (as_str_map(item, f"unconsumed_flags[{i}]"),)
    )
    cal_m = req_map(data, "calibration_status", "calibration_status")
    cal_warns = tuple(req_str({"w": w}, "w", "calibration_status.warnings") for w in req_seq(cal_m, "warnings", "calibration_status.warnings"))
    cal = CalibrationStatus(
        sku=req_str(cal_m, "sku", "calibration_status.sku"),
        badge=narrow_literal(cal_m, "badge", _CALIBRATION_BADGE_MAP, "calibration_status.badge"),
        calibrated=req_bool(cal_m, "calibrated", "calibration_status.calibrated"),
        calibrated_primitives=req_int(cal_m, "calibrated_primitives", "calibration_status.calibrated_primitives"),
        total_primitives=req_int(cal_m, "total_primitives", "calibration_status.total_primitives"),
        cann_version=req_str(cal_m, "cann_version", "calibration_status.cann_version"),
        capture_uri=req_str(cal_m, "capture_uri", "calibration_status.capture_uri"),
        warnings=cal_warns,
    )
    warns = tuple(req_str({"w": w}, "w", "warnings") for w in req_seq(data, "warnings", "warnings"))
    return CompositionReceipt(
        resolved_fields=r_fields, normalizations=norms, unconsumed_flags=flags,
        calibration_status=cal,
        table_sha256=req_str(data, "table_sha256", "table_sha256"),
        effective_table_sha256=req_str(data, "effective_table_sha256", "effective_table_sha256"),
        spec_digest=req_str(data, "spec_digest", "spec_digest"),
        resolved_digest=req_str(data, "resolved_digest", "resolved_digest"),
        admission_tier=narrow_literal(data, "admission_tier", _ADMISSION_TIER_MAP, "admission_tier"),
        warnings=warns,
    )


COMPARISON_SCHEMA_VERSION: Final[Literal["sim.comparison/1"]] = "sim.comparison/1"
_COMPARISON_TOP_KEYS: Final[frozenset[str]] = frozenset({
    "schema", "baseline", "target_ns", "screens", "trials",
    "counterfactual_arms", "pruning_audit", "incremental_matrix",
    "recommended_npu_experiments", "table_sha256", "effective_table_sha256",
})
_STORAGE_FORMAT_MAP: Final[dict[str, StorageFormat]] = {fmt: fmt for fmt in STORAGE_FORMATS}
_CAPTURE_MODE_MAP: Final[dict[str, CaptureMode]] = {
    "eager": "eager", "aclgraph_full": "aclgraph_full", "aclgraph_piecewise": "aclgraph_piecewise",
}
_ARM_STATUS_MAP: Final[dict[str, ArmStatus]] = {
    "evaluated": "evaluated", "hard_pruned": "hard_pruned",
    "conditionally_pruned": "conditionally_pruned", "deduplicated": "deduplicated",
    "failed": "failed", "infeasible_memory": "infeasible_memory",
}
_PRUNING_KIND_MAP: Final[dict[str, PruningKind]] = {
    "none": "none", "hard_physical_bound": "hard_physical_bound",
    "conditional_schedule_bound": "conditional_schedule_bound",
}
_INTERVENTION_LAYER_MAP: Final[dict[str, InterventionLayer]] = {
    "config": "config", "logical_graph": "logical_graph",
    "physical_plan": "physical_plan", "combined": "combined",
}
_LOCAL_INTERVENTION_MAP: Final[dict[str, LocalIntervention]] = {
    "retile_mn": "retile_mn", "hccl_aiv": "hccl_aiv", "hccl_ccu_ms": "hccl_ccu_ms",
    "share_cast": "share_cast", "share_copy": "share_copy",
}


def _slot_val(slot: Slot[int] | Slot[float] | Slot[str]) -> JsonValue:
    return slot.value if slot.present else JsonNull.NULL


def _slot_int(raw: Mapping[str, _V], key: str, path: str) -> Slot[int]:
    return EMPTY_SLOT if is_absent(raw, key) else Slot.of(req_int(raw, key, path))


def _slot_float(raw: Mapping[str, _V], key: str, path: str) -> Slot[float]:
    return EMPTY_SLOT if is_absent(raw, key) else Slot.of(req_float(raw, key, path))


def _slot_str(raw: Mapping[str, _V], key: str, path: str) -> Slot[str]:
    return EMPTY_SLOT if is_absent(raw, key) else Slot.of(req_str(raw, key, path))


def _dec_occ(raw: JsonValue, path: str) -> OccurrenceKey:
    if not isinstance(raw, list) or len(raw) != 4:
        raise invalid_value_error(path, raw, reason="Expected 4-element occurrence key.", suggested_fix="Use [int, int, int, str].")
    a, b, c, d = raw[0], raw[1], raw[2], raw[3]
    if type(a) is not int or type(b) is not int or type(c) is not int or not isinstance(d, str):
        raise invalid_value_error(path, raw, reason="Invalid occurrence key element types.", suggested_fix="Use [int, int, int, str].")
    return (a, b, c, d)


def _dec_bn_pairs(raw: Sequence[JsonValue], path: str) -> tuple[tuple[Bottleneck, int], ...]:
    out: list[tuple[Bottleneck, int]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str) or type(item[1]) is not int:
            raise invalid_value_error(f"{path}[{idx}]", item, reason="Expected [bottleneck, int].", suggested_fix="Provide [str, int].")
        try:
            bn = Bottleneck(item[0])
        except ValueError as exc:
            raise invalid_value_error(f"{path}[{idx}][0]", item[0], reason=str(exc), suggested_fix="Use valid Bottleneck.") from exc
        out.append((bn, item[1]))
    return tuple(out)


def _dec_int_pairs(raw: Sequence[JsonValue], path: str) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int or type(item[1]) is not int:
            raise invalid_value_error(f"{path}[{idx}]", item, reason="Expected [int, int].", suggested_fix="Provide [int, int].")
        out.append((item[0], item[1]))
    return tuple(out)


def _enc_step(step: ComparedStep) -> JsonObject:
    res_doc: JsonValue = JsonNull.NULL
    if step.resident.present:
        rr = step.resident.value
        res_doc = {
            "after_ns": rr.after_ns, "before_ns": rr.before_ns, "dram_delta_bytes": rr.dram_delta_bytes,
            "l1_peak_bytes": rr.l1_peak_bytes, "private_bytes": rr.private_bytes, "ub_peak_bytes": rr.ub_peak_bytes,
            "pairs": [{
                "consumer_id": e.consumer_id, "dtype": e.dtype.value.value if e.dtype.present else JsonNull.NULL,
                "l1_units": list(e.l1_units), "layout": e.layout,
                "logical_shape": list(e.logical_shape.value) if e.logical_shape.present else JsonNull.NULL,
                "port": e.port, "producer_id": e.producer_id, "resident_bytes": e.resident_bytes,
                "route": e.route, "units": list(e.units),
            } for e in rr.pairs],
        }
    return {
        "by_resource_ns": [[bn.value, ns] for bn, ns in step.by_resource_ns],
        "calibrated": step.calibrated, "captures": [[cm, cnt] for cm, cnt in step.captures],
        "changed_occurrences": step.changed_occurrences, "critical_path_ns": step.critical_path_ns,
        "effective_table_sha256": step.effective_table_sha256, "fixed_work_lower_ns": step.fixed_work_lower_ns,
        "gaps": {"capacity_ns": step.gaps.capacity_ns, "contention_ns": step.gaps.contention_ns, "dependency_ns": step.gaps.dependency_ns, "wait_ns": step.gaps.wait_ns},
        "hotspots": [{
            "by_resource_ns": [[bn.value, ns] for bn, ns in hs.by_resource_ns],
            "critical_ns": hs.critical_ns, "dram_read_bytes": hs.dram_read_bytes, "dram_write_bytes": hs.dram_write_bytes,
            "family": hs.family, "hccl_bytes": hs.hccl_bytes, "issued_flops": hs.issued_flops,
            "occurrences": hs.occurrences, "region": hs.region, "symbol": hs.symbol,
            "vector_ops": hs.vector_ops, "work_class": hs.work_class.value,
        } for hs in step.hotspots],
        "mc2_modes": [[m, c] for m, c in step.mc2_modes], "name": step.name,
        "origin_receipt_sha256": step.origin_receipt_sha256, "physical_plan_sha256": step.physical_plan_sha256,
        "practical_lower_ns": step.practical_lower_ns, "primitives": step.primitives, "resident": res_doc,
        "span_ns": step.span_ns, "streams": [[s, c] for s, c in step.streams],
        "table_sha256": step.table_sha256, "table_sku": step.table_sku, "unattributed_ns": step.unattributed_ns,
    }


def _dec_step(raw: Mapping[str, _V], path: str) -> ComparedStep:
    gm = req_map(raw, "gaps", f"{path}.gaps")
    gaps = GapBreakdown(
        req_int(gm, "capacity_ns", f"{path}.gaps.capacity_ns"),
        req_int(gm, "dependency_ns", f"{path}.gaps.dependency_ns"),
        req_int(gm, "contention_ns", f"{path}.gaps.contention_ns"),
        req_int(gm, "wait_ns", f"{path}.gaps.wait_ns"),
    )
    hotspots: list[Hotspot] = []
    for idx, item in enumerate(req_seq(raw, "hotspots", f"{path}.hotspots")):
        hp = f"{path}.hotspots[{idx}]"
        hm = as_str_map(item, hp)
        try:
            wc, fam = WorkClass(req_str(hm, "work_class", f"{hp}.work_class")), parse_kernel_family(req_str(hm, "family", f"{hp}.family"))
        except (ValueError, ModelingError) as exc:
            raise invalid_value_error(hp, hm, reason=str(exc), suggested_fix="Use valid WorkClass and KernelFamily.") from exc
        hotspots.append(Hotspot(
            req_str(hm, "region", f"{hp}.region"), wc, fam, req_str(hm, "symbol", f"{hp}.symbol"),
            req_int(hm, "occurrences", f"{hp}.occurrences"), req_int(hm, "critical_ns", f"{hp}.critical_ns"),
            req_int(hm, "dram_read_bytes", f"{hp}.dram_read_bytes"), req_int(hm, "dram_write_bytes", f"{hp}.dram_write_bytes"),
            req_int(hm, "issued_flops", f"{hp}.issued_flops"), req_int(hm, "vector_ops", f"{hp}.vector_ops"),
            req_int(hm, "hccl_bytes", f"{hp}.hccl_bytes"), _dec_bn_pairs(req_seq(hm, "by_resource_ns", f"{hp}.by_resource_ns"), f"{hp}.by_resource_ns"),
        ))
    caps: list[tuple[CaptureMode, int]] = []
    for idx, item in enumerate(req_seq(raw, "captures", f"{path}.captures")):
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[0], str) or type(item[1]) is not int:
            raise invalid_value_error(f"{path}.captures[{idx}]", item, reason="Expected [capture_mode, int].", suggested_fix="Provide [str, int].")
        cm = _CAPTURE_MODE_MAP.get(item[0])
        if cm is None:
            raise invalid_value_error(f"{path}.captures[{idx}][0]", item[0], reason="Invalid CaptureMode.", suggested_fix="Use eager, aclgraph_full, or aclgraph_piecewise.")
        caps.append((cm, item[1]))
    resident: Slot[ResidentReplay] = EMPTY_SLOT
    if not is_absent(raw, "resident"):
        rm = req_map(raw, "resident", f"{path}.resident")
        edges: list[ResidentEdge] = []
        for idx, eitem in enumerate(req_seq(rm, "pairs", f"{path}.resident.pairs")):
            ep = f"{path}.resident.pairs[{idx}]"
            em = as_str_map(eitem, ep)
            layout = narrow_literal(em, "layout", _STORAGE_FORMAT_MAP, f"{ep}.layout")
            u_v, l1_v, lshape = opt_int_tuple(em, "units", f"{ep}.units"), opt_int_tuple(em, "l1_units", f"{ep}.l1_units"), opt_int_tuple(em, "logical_shape", f"{ep}.logical_shape")
            edges.append(ResidentEdge(
                req_str(em, "producer_id", f"{ep}.producer_id"), req_str(em, "consumer_id", f"{ep}.consumer_id"),
                req_str(em, "port", f"{ep}.port"), req_str(em, "route", f"{ep}.route"), layout,
                req_int(em, "resident_bytes", f"{ep}.resident_bytes"),
                units=u_v if is_set(u_v) else (), l1_units=l1_v if is_set(l1_v) else (),
                dtype=EMPTY_SLOT if is_absent(em, "dtype") else Slot.of(parse_dtype_code(req_str(em, "dtype", f"{ep}.dtype"))),
                logical_shape=Slot.of(lshape) if is_set(lshape) else EMPTY_SLOT,
            ))
        resident = Slot.of(ResidentReplay(
            req_int(rm, "before_ns", f"{path}.resident.before_ns"), req_int(rm, "after_ns", f"{path}.resident.after_ns"),
            tuple(edges), req_int(rm, "dram_delta_bytes", f"{path}.resident.dram_delta_bytes"),
            req_int(rm, "private_bytes", f"{path}.resident.private_bytes"),
            req_int(rm, "ub_peak_bytes", f"{path}.resident.ub_peak_bytes"), req_int(rm, "l1_peak_bytes", f"{path}.resident.l1_peak_bytes"),
        ))
    return ComparedStep(
        req_str(raw, "name", f"{path}.name"), req_str(raw, "physical_plan_sha256", f"{path}.physical_plan_sha256"),
        req_str(raw, "origin_receipt_sha256", f"{path}.origin_receipt_sha256"),
        req_str(raw, "table_sha256", f"{path}.table_sha256"), req_str(raw, "effective_table_sha256", f"{path}.effective_table_sha256"),
        req_str(raw, "table_sku", f"{path}.table_sku"), req_int(raw, "calibrated", f"{path}.calibrated"),
        req_int(raw, "primitives", f"{path}.primitives"), req_int(raw, "span_ns", f"{path}.span_ns"),
        req_int(raw, "fixed_work_lower_ns", f"{path}.fixed_work_lower_ns"), req_int(raw, "practical_lower_ns", f"{path}.practical_lower_ns"),
        req_int(raw, "critical_path_ns", f"{path}.critical_path_ns"), gaps,
        _dec_bn_pairs(req_seq(raw, "by_resource_ns", f"{path}.by_resource_ns"), f"{path}.by_resource_ns"),
        tuple(hotspots), req_int(raw, "unattributed_ns", f"{path}.unattributed_ns"), tuple(caps),
        _dec_int_pairs(req_seq(raw, "streams", f"{path}.streams"), f"{path}.streams"),
        _dec_int_pairs(req_seq(raw, "mc2_modes", f"{path}.mc2_modes"), f"{path}.mc2_modes"),
        req_int(raw, "changed_occurrences", f"{path}.changed_occurrences"), resident=resident,
    )


def _enc_decision(dec: CandidateDecision) -> JsonObject:
    hard_doc: JsonValue = JsonNull.NULL
    if dec.hard_evidence.present:
        hp = dec.hard_evidence.value
        hard_doc = {
            "baseline_sha256": hp.baseline_sha256,
            "certificate": {
                "farkas": {"lambda_num": list(hp.certificate.farkas.lambda_num), "lower_bound_ns": hp.certificate.farkas.lower_bound_ns, "mu_num": list(hp.certificate.farkas.mu_num), "scale_d": hp.certificate.farkas.scale_d},
                "l_star_lean_ns": hp.certificate.l_star_lean_ns, "path_edges": list(hp.certificate.path_edges), "sink_node_id": hp.certificate.sink_node_id,
            },
            "cuts": [{"die": c.die, "lower_ns": c.lower_ns, "resource": c.resource.value, "units_per_s": c.units_per_s, "upper_evidence_ref": c.upper_evidence_ref, "work": c.work} for c in hp.cuts],
            "path": [[k[0], k[1], k[2], k[3]] for k in hp.path], "path_ns": hp.path_ns,
            "retained_count": hp.retained_count, "trial_sha256": _slot_val(hp.trial_sha256),
        }
    fixed_doc: JsonValue = JsonNull.NULL
    if dec.fixed_environment_evidence.present:
        fp = dec.fixed_environment_evidence.value
        fixed_doc = {
            "baseline_origin_sha256": fp.baseline_origin_sha256, "lower_ns": fp.lower_ns,
            "node_ns": list(fp.node_ns), "path": [[k[0], k[1], k[2], k[3]] for k in fp.path],
            "primitive_table_sha256": fp.primitive_table_sha256, "retained_count": fp.retained_count,
            "trial_origin_sha256": _slot_val(fp.trial_origin_sha256),
        }
    return {
        "added_cost_ns": dec.added_cost_ns, "affected_critical_ns": dec.affected_critical_ns,
        "affected_service_ns": dec.affected_service_ns, "baseline_ns": dec.baseline_ns,
        "break_even_ns": _slot_val(dec.break_even_ns), "conditionally_prunable": dec.conditionally_prunable,
        "empirical": [{
            "at_p05_ns": _slot_val(r.at_p05_ns), "at_p50_ns": _slot_val(r.at_p50_ns),
            "at_p95_ns": _slot_val(r.at_p95_ns), "at_p99_ns": _slot_val(r.at_p99_ns),
            "die": r.die, "n_samples": r.n_samples, "observation_ref": r.observation_ref,
            "resource": r.resource.value, "work": r.work,
        } for r in dec.empirical],
        "fixed_environment_evidence": fixed_doc,
        "fixed_environment_gain_upper_ns": _slot_val(dec.fixed_environment_gain_upper_ns),
        "fixed_environment_lower_ns": _slot_val(dec.fixed_environment_lower_ns),
        "gain_upper_ns": _slot_val(dec.gain_upper_ns), "hard_evidence": hard_doc,
        "hard_lower_ns": _slot_val(dec.hard_lower_ns), "limitations": [lim.value for lim in dec.limitations],
        "name": dec.name, "net_gain_ns": _slot_val(dec.net_gain_ns), "prunable": dec.prunable,
        "replay_ns": _slot_val(dec.replay_ns), "required_efficiency": _slot_val(dec.required_efficiency),
        "required_reduction_ns": dec.required_reduction_ns,
        "required_region_reduction": _slot_val(dec.required_region_reduction),
        "screen_only": dec.screen_only,
        "sensitivity": [{"net_gain_ns": s.net_gain_ns, "reduction": s.reduction, "saved_service_ns": s.saved_service_ns, "target_margin_ns": s.target_margin_ns} for s in dec.sensitivity],
        "target_margin_ns": _slot_val(dec.target_margin_ns), "target_ns": dec.target_ns, "unattributed_ns": dec.unattributed_ns,
    }


def _dec_decision(raw: Mapping[str, _V], path: str) -> CandidateDecision:
    hard_ev: Slot[RetainedWorkProof] = EMPTY_SLOT
    if not is_absent(raw, "hard_evidence"):
        hm = req_map(raw, "hard_evidence", f"{path}.hard_evidence")
        cert_m = req_map(hm, "certificate", f"{path}.cert")
        fk_m = req_map(cert_m, "farkas", f"{path}.farkas")
        lam, mu, pe = opt_int_tuple(fk_m, "lambda_num", f"{path}.lam"), opt_int_tuple(fk_m, "mu_num", f"{path}.mu"), opt_int_tuple(cert_m, "path_edges", f"{path}.pe")
        cuts = tuple(
            CapacityCut(req_int(cm, "die", f"{path}.c.die"), ResourceKey(req_str(cm, "resource", f"{path}.c.res")), req_int(cm, "work", f"{path}.c.w"), req_float(cm, "units_per_s", f"{path}.c.u"), req_str(cm, "upper_evidence_ref", f"{path}.c.ref"), req_int(cm, "lower_ns", f"{path}.c.lo"))
            for i, citem in enumerate(req_seq(hm, "cuts", f"{path}.cuts")) for cm in (as_str_map(citem, f"{path}.cuts[{i}]"),)
        )
        hard_ev = Slot.of(RetainedWorkProof(
            req_str(hm, "baseline_sha256", f"{path}.h.base"), _slot_str(hm, "trial_sha256", f"{path}.h.trial"),
            req_int(hm, "retained_count", f"{path}.h.cnt"), cuts,
            tuple(_dec_occ(k, f"{path}.h.path[{i}]") for i, k in enumerate(req_seq(hm, "path", f"{path}.h.path"))),
            req_int(hm, "path_ns", f"{path}.h.pns"),
            DualBoundCertificate(
                FarkasCertificate(req_int(fk_m, "scale_d", f"{path}.fk.d"), lam if is_set(lam) else (), mu if is_set(mu) else (), req_int(fk_m, "lower_bound_ns", f"{path}.fk.lo")),
                pe if is_set(pe) else (), req_int(cert_m, "sink_node_id", f"{path}.cert.sink"), req_int(cert_m, "l_star_lean_ns", f"{path}.cert.ls"),
            ),
        ))
    fixed_ev: Slot[FixedEnvironmentProof] = EMPTY_SLOT
    if not is_absent(raw, "fixed_environment_evidence"):
        fm = req_map(raw, "fixed_environment_evidence", f"{path}.fixed")
        nns = opt_int_tuple(fm, "node_ns", f"{path}.fixed.node_ns")
        fixed_ev = Slot.of(FixedEnvironmentProof(
            req_str(fm, "baseline_origin_sha256", f"{path}.f.base"), _slot_str(fm, "trial_origin_sha256", f"{path}.f.trial"),
            req_str(fm, "primitive_table_sha256", f"{path}.f.tbl"), req_int(fm, "retained_count", f"{path}.f.cnt"),
            tuple(_dec_occ(k, f"{path}.f.path[{i}]") for i, k in enumerate(req_seq(fm, "path", f"{path}.f.path"))),
            nns if is_set(nns) else (), req_int(fm, "lower_ns", f"{path}.f.lo"),
        ))
    sens = tuple(
        LocalSensitivity(req_float(sm, "reduction", f"{path}.s.r"), req_int(sm, "saved_service_ns", f"{path}.s.sv"), req_int(sm, "net_gain_ns", f"{path}.s.ng"), req_int(sm, "target_margin_ns", f"{path}.s.tm"))
        for i, si in enumerate(req_seq(raw, "sensitivity", f"{path}.sensitivity")) for sm in (as_str_map(si, f"{path}.sensitivity[{i}]"),)
    )
    emp = tuple(
        RateSensitivity(req_int(em, "die", f"{path}.e.d"), ResourceKey(req_str(em, "resource", f"{path}.e.r")), req_str(em, "observation_ref", f"{path}.e.ref"), req_int(em, "n_samples", f"{path}.e.n"), req_int(em, "work", f"{path}.e.w"), _slot_int(em, "at_p05_ns", f"{path}.e.05"), _slot_int(em, "at_p50_ns", f"{path}.e.50"), _slot_int(em, "at_p95_ns", f"{path}.e.95"), _slot_int(em, "at_p99_ns", f"{path}.e.99"))
        for i, ei in enumerate(req_seq(raw, "empirical", f"{path}.empirical")) for em in (as_str_map(ei, f"{path}.empirical[{i}]"),)
    )
    lims: list[DecisionLimit] = []
    for i, item in enumerate(req_seq(raw, "limitations", f"{path}.limitations")):
        tok = req_str({"v": item}, "v", f"{path}.limitations[{i}]")
        try:
            lims.append(DecisionLimit(tok))
        except ValueError as exc:
            raise invalid_value_error(f"{path}.limitations[{i}]", tok, reason=str(exc), suggested_fix="Use valid DecisionLimit.") from exc
    return CandidateDecision(
        req_str(raw, "name", f"{path}.name"), req_bool(raw, "screen_only", f"{path}.screen_only"),
        req_int(raw, "baseline_ns", f"{path}.baseline_ns"), req_int(raw, "target_ns", f"{path}.target_ns"),
        req_int(raw, "affected_service_ns", f"{path}.affected_service_ns"), req_int(raw, "affected_critical_ns", f"{path}.affected_critical_ns"),
        req_int(raw, "unattributed_ns", f"{path}.unattributed_ns"), req_int(raw, "required_reduction_ns", f"{path}.required_reduction_ns"),
        _slot_float(raw, "required_region_reduction", f"{path}.required_region_reduction"),
        _slot_int(raw, "hard_lower_ns", f"{path}.hard_lower_ns"), _slot_int(raw, "gain_upper_ns", f"{path}.gain_upper_ns"),
        _slot_float(raw, "required_efficiency", f"{path}.required_efficiency"), req_bool(raw, "prunable", f"{path}.prunable"),
        _slot_int(raw, "fixed_environment_lower_ns", f"{path}.fixed_environment_lower_ns"),
        _slot_int(raw, "fixed_environment_gain_upper_ns", f"{path}.fixed_environment_gain_upper_ns"),
        req_bool(raw, "conditionally_prunable", f"{path}.conditionally_prunable"), fixed_ev,
        req_int(raw, "added_cost_ns", f"{path}.added_cost_ns"), _slot_int(raw, "replay_ns", f"{path}.replay_ns"),
        _slot_int(raw, "break_even_ns", f"{path}.break_even_ns"), _slot_int(raw, "net_gain_ns", f"{path}.net_gain_ns"),
        _slot_int(raw, "target_margin_ns", f"{path}.target_margin_ns"), sens, hard_ev, emp, tuple(lims),
    )


def _enc_gain(g: IncrementalGainBreakdown) -> JsonObject:
    return {
        "arm_ns": g.arm_ns if g.arm_ns is not None else JsonNull.NULL, "base_arm_id": g.base_arm_id,
        "baseline_ns": g.baseline_ns,
        "combined_delta_ns": g.combined_delta_ns if g.combined_delta_ns is not None else JsonNull.NULL,
        "conditional_incremental_delta_ns": g.conditional_incremental_delta_ns if g.conditional_incremental_delta_ns is not None else JsonNull.NULL,
        "extra_comm_work": g.extra_comm_work, "extra_compute_work": g.extra_compute_work,
        "extra_traffic_work": g.extra_traffic_work,
        "independent_delta_ns": g.independent_delta_ns if g.independent_delta_ns is not None else JsonNull.NULL,
    }


def _dec_gain(raw: Mapping[str, _V], path: str) -> IncrementalGainBreakdown:
    return IncrementalGainBreakdown(
        baseline_ns=req_int(raw, "baseline_ns", f"{path}.baseline_ns"),
        arm_ns=None if is_absent(raw, "arm_ns") else req_int(raw, "arm_ns", f"{path}.arm_ns"),
        independent_delta_ns=None if is_absent(raw, "independent_delta_ns") else req_int(raw, "independent_delta_ns", f"{path}.independent_delta_ns"),
        combined_delta_ns=None if is_absent(raw, "combined_delta_ns") else req_int(raw, "combined_delta_ns", f"{path}.combined_delta_ns"),
        conditional_incremental_delta_ns=None if is_absent(raw, "conditional_incremental_delta_ns") else req_int(raw, "conditional_incremental_delta_ns", f"{path}.conditional_incremental_delta_ns"),
        extra_compute_work=req_float(raw, "extra_compute_work", f"{path}.extra_compute_work"),
        extra_comm_work=req_float(raw, "extra_comm_work", f"{path}.extra_comm_work"),
        extra_traffic_work=req_float(raw, "extra_traffic_work", f"{path}.extra_traffic_work"),
        base_arm_id=req_str(raw, "base_arm_id", f"{path}.base_arm_id"),
    )


def _enc_exp(exp: MinimalNpuExperiment) -> JsonObject:
    return {
        "arm_id": exp.arm_id, "command_hint": exp.command_hint, "expected_metric_delta": exp.expected_metric_delta,
        "objective": exp.objective, "required_devices": exp.required_devices,
        "unverified_assumptions": list(exp.unverified_assumptions),
    }


def _dec_exp(raw: Mapping[str, _V], path: str) -> MinimalNpuExperiment:
    assump = tuple(req_str({"a": a}, "a", f"{path}.unverified_assumptions") for a in req_seq(raw, "unverified_assumptions", f"{path}.unverified_assumptions"))
    return MinimalNpuExperiment(
        req_str(raw, "arm_id", f"{path}.arm_id"), req_str(raw, "objective", f"{path}.objective"),
        req_str(raw, "command_hint", f"{path}.command_hint"), req_int(raw, "required_devices", f"{path}.required_devices"),
        assump, req_str(raw, "expected_metric_delta", f"{path}.expected_metric_delta"),
    )


def comparison_to_dict(comparison: ModelingComparison) -> JsonObject:
    """Serialize ``ModelingComparison`` to clean auditable ``sim.comparison/1`` JSON mapping."""
    trials_doc: list[JsonValue] = []
    for tr in comparison.trials:
        loc_doc: JsonValue = JsonNull.NULL if not tr.local.present else {
            "changed_kernels": tr.local.value.changed_kernels, "intervention": tr.local.value.intervention,
            "parent": tr.local.value.parent, "substitution_sha256": tr.local.value.substitution_sha256,
        }
        inc_doc: JsonValue = JsonNull.NULL if not tr.incremental_after_local.present else {
            "control": tr.incremental_after_local.value.control, "gain_ns": tr.incremental_after_local.value.gain_ns,
            "gain_with_residency_ns": _slot_val(tr.incremental_after_local.value.gain_with_residency_ns),
        }
        trials_doc.append({
            "decision": _enc_decision(tr.decision), "incremental_after_local": inc_doc,
            "incremental_after_residency_ns": _slot_val(tr.incremental_after_residency_ns),
            "local": loc_doc, "step": _enc_step(tr.step),
        })
    return {
        "baseline": _enc_step(comparison.baseline),
        "counterfactual_arms": [{
            "admission_tier": arm.admission_tier, "arm_id": arm.arm_id,
            "conditional_lower_bound_ns": arm.conditional_lower_bound_ns if arm.conditional_lower_bound_ns is not None else JsonNull.NULL,
            "constituent_arm_ids": list(arm.constituent_arm_ids),
            "equivalent_to_arm_id": arm.equivalent_to_arm_id if arm.equivalent_to_arm_id is not None else JsonNull.NULL,
            "failure_reason": arm.failure_reason, "gain": _enc_gain(arm.gain) if arm.gain is not None else JsonNull.NULL,
            "hard_lower_bound_ns": arm.hard_lower_bound_ns if arm.hard_lower_bound_ns is not None else JsonNull.NULL,
            "layer": arm.layer,
            "minimal_npu_experiment": _enc_exp(arm.minimal_npu_experiment) if arm.minimal_npu_experiment is not None else JsonNull.NULL,
            "preconditions": list(arm.preconditions), "pruning_kind": arm.pruning_kind, "pruning_reason": arm.pruning_reason,
            "realized_execution_sha256": arm.realized_execution_sha256, "resolved_digest": arm.resolved_digest,
            "spec_digest": arm.spec_digest, "status": arm.status, "unverified_assumptions": list(arm.unverified_assumptions),
        } for arm in comparison.counterfactual_arms],
        "effective_table_sha256": comparison.effective_table_sha256,
        "incremental_matrix": [{
            "added_arm_id": row.added_arm_id,
            "added_independent_delta_ns": row.added_independent_delta_ns if row.added_independent_delta_ns is not None else JsonNull.NULL,
            "base_arm_id": row.base_arm_id, "breakdown": _enc_gain(row.breakdown), "combined_arm_id": row.combined_arm_id,
            "synergy_delta_ns": row.synergy_delta_ns if row.synergy_delta_ns is not None else JsonNull.NULL,
        } for row in comparison.incremental_matrix],
        "pruning_audit": [{
            "arm_id": p.arm_id, "evidence_ref": p.evidence_ref,
            "lower_bound_ns": p.lower_bound_ns if p.lower_bound_ns is not None else JsonNull.NULL,
            "pruning_kind": p.pruning_kind, "reason": p.reason, "target_ns": p.target_ns,
        } for p in comparison.pruning_audit],
        "recommended_npu_experiments": [_enc_exp(e) for e in comparison.recommended_npu_experiments],
        "schema": COMPARISON_SCHEMA_VERSION, "screens": [_enc_decision(s) for s in comparison.screens],
        "table_sha256": comparison.table_sha256, "target_ns": comparison.target_ns, "trials": trials_doc,
    }


def comparison_from_dict(data: Mapping[str, _V]) -> ModelingComparison:
    """Reconstruct ``ModelingComparison`` from ``sim.comparison/1`` verifying conservation invariants."""
    if data.get("schema") != COMPARISON_SCHEMA_VERSION:
        raise SimDiagnosticError(
            code="SIM_CODEC_SCHEMA_MISMATCH" if "schema" in data else "SIM_CODEC_SCHEMA_MISSING",
            field_path="schema", offending_value=data.get("schema"),
            reason=f"Expected schema {COMPARISON_SCHEMA_VERSION!r}.",
            suggested_fix=f"Set 'schema': {COMPARISON_SCHEMA_VERSION!r}.",
        )
    validate_allowed_keys(data, _COMPARISON_TOP_KEYS)
    try:
        baseline = _dec_step(req_map(data, "baseline", "baseline"), "baseline")
        screens = tuple(_dec_decision(as_str_map(item, f"screens[{i}]"), f"screens[{i}]") for i, item in enumerate(req_seq(data, "screens", "screens")))
        trials: list[ComparedTrial] = []
        for i, item in enumerate(req_seq(data, "trials", "trials")):
            tp = f"trials[{i}]"
            tm = as_str_map(item, tp)
            loc = EMPTY_SLOT if is_absent(tm, "local") else Slot.of(LocalChange(
                req_str(req_map(tm, "local", f"{tp}.local"), "parent", f"{tp}.local.parent"),
                narrow_literal(req_map(tm, "local", f"{tp}.local"), "intervention", _LOCAL_INTERVENTION_MAP, f"{tp}.local.intervention"),
                req_int(req_map(tm, "local", f"{tp}.local"), "changed_kernels", f"{tp}.local.changed_kernels"),
                req_str(req_map(tm, "local", f"{tp}.local"), "substitution_sha256", f"{tp}.local.substitution_sha256"),
            ))
            inc = EMPTY_SLOT if is_absent(tm, "incremental_after_local") else Slot.of(MatchedIncrement(
                req_str(req_map(tm, "incremental_after_local", f"{tp}.inc"), "control", f"{tp}.inc.control"),
                req_int(req_map(tm, "incremental_after_local", f"{tp}.inc"), "gain_ns", f"{tp}.inc.gain_ns"),
                _slot_int(req_map(tm, "incremental_after_local", f"{tp}.inc"), "gain_with_residency_ns", f"{tp}.inc.gwr"),
            ))
            trials.append(ComparedTrial(
                _dec_step(req_map(tm, "step", f"{tp}.step"), f"{tp}.step"),
                _dec_decision(req_map(tm, "decision", f"{tp}.decision"), f"{tp}.decision"),
                _slot_int(tm, "incremental_after_residency_ns", f"{tp}.incremental_after_residency_ns"), loc, inc,
            ))
        arms: list[CounterfactualArmRecord] = []
        for i, item in enumerate(req_seq(data, "counterfactual_arms", "counterfactual_arms")):
            ap = f"counterfactual_arms[{i}]"
            am = as_str_map(item, ap)
            if req_str(am, "admission_tier", f"{ap}.admission_tier") != COUNTERFACTUAL_ADMISSION_TIER:
                raise invalid_value_error(f"{ap}.admission_tier", am.get("admission_tier"), reason="Must use counterfactual_hypothesis.", suggested_fix="Use 'counterfactual_hypothesis'.")
            arms.append(CounterfactualArmRecord(
                arm_id=req_str(am, "arm_id", f"{ap}.arm_id"),
                layer=narrow_literal(am, "layer", _INTERVENTION_LAYER_MAP, f"{ap}.layer"),
                status=narrow_literal(am, "status", _ARM_STATUS_MAP, f"{ap}.status"),
                pruning_kind=narrow_literal(am, "pruning_kind", _PRUNING_KIND_MAP, f"{ap}.pruning_kind"),
                pruning_reason=req_str(am, "pruning_reason", f"{ap}.pruning_reason"),
                hard_lower_bound_ns=None if is_absent(am, "hard_lower_bound_ns") else req_int(am, "hard_lower_bound_ns", f"{ap}.hard_lower_bound_ns"),
                conditional_lower_bound_ns=None if is_absent(am, "conditional_lower_bound_ns") else req_int(am, "conditional_lower_bound_ns", f"{ap}.conditional_lower_bound_ns"),
                equivalent_to_arm_id=None if is_absent(am, "equivalent_to_arm_id") else req_str(am, "equivalent_to_arm_id", f"{ap}.equivalent_to_arm_id"),
                failure_reason=req_str(am, "failure_reason", f"{ap}.failure_reason"),
                gain=None if is_absent(am, "gain") else _dec_gain(req_map(am, "gain", f"{ap}.gain"), f"{ap}.gain"),
                spec_digest=req_str(am, "spec_digest", f"{ap}.spec_digest"),
                resolved_digest=req_str(am, "resolved_digest", f"{ap}.resolved_digest"),
                realized_execution_sha256=req_str(am, "realized_execution_sha256", f"{ap}.realized_execution_sha256"),
                constituent_arm_ids=tuple(req_str({"v": x}, "v", f"{ap}.constituent_arm_ids") for x in req_seq(am, "constituent_arm_ids", f"{ap}.constituent_arm_ids")),
                preconditions=tuple(req_str({"v": x}, "v", f"{ap}.preconditions") for x in req_seq(am, "preconditions", f"{ap}.preconditions")),
                unverified_assumptions=tuple(req_str({"v": x}, "v", f"{ap}.unverified_assumptions") for x in req_seq(am, "unverified_assumptions", f"{ap}.unverified_assumptions")),
                minimal_npu_experiment=None if is_absent(am, "minimal_npu_experiment") else _dec_exp(req_map(am, "minimal_npu_experiment", f"{ap}.exp"), f"{ap}.exp"),
                admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
            ))
        pruning = tuple(
            PruningAuditEntry(
                req_str(pm, "arm_id", f"pruning_audit[{i}].arm_id"),
                narrow_literal(pm, "pruning_kind", _PRUNING_KIND_MAP, f"pruning_audit[{i}].pruning_kind"),
                req_int(pm, "target_ns", f"pruning_audit[{i}].target_ns"),
                None if is_absent(pm, "lower_bound_ns") else req_int(pm, "lower_bound_ns", f"pruning_audit[{i}].lower_bound_ns"),
                req_str(pm, "evidence_ref", f"pruning_audit[{i}].evidence_ref"), req_str(pm, "reason", f"pruning_audit[{i}].reason"),
            )
            for i, item in enumerate(req_seq(data, "pruning_audit", "pruning_audit")) for pm in (as_str_map(item, f"pruning_audit[{i}]"),)
        )
        matrix = tuple(
            IncrementalMatrixEntry(
                req_str(mm, "base_arm_id", f"incremental_matrix[{i}].base"),
                req_str(mm, "added_arm_id", f"incremental_matrix[{i}].added"),
                req_str(mm, "combined_arm_id", f"incremental_matrix[{i}].comb"),
                _dec_gain(req_map(mm, "breakdown", f"incremental_matrix[{i}].bd"), f"incremental_matrix[{i}].bd"),
                None if is_absent(mm, "added_independent_delta_ns") else req_int(mm, "added_independent_delta_ns", f"incremental_matrix[{i}].ai"),
                None if is_absent(mm, "synergy_delta_ns") else req_int(mm, "synergy_delta_ns", f"incremental_matrix[{i}].syn"),
            )
            for i, item in enumerate(req_seq(data, "incremental_matrix", "incremental_matrix")) for mm in (as_str_map(item, f"incremental_matrix[{i}]"),)
        )
        exps = tuple(_dec_exp(as_str_map(item, f"exp[{i}]"), f"exp[{i}]") for i, item in enumerate(req_seq(data, "recommended_npu_experiments", "recommended_npu_experiments")))
        return ModelingComparison(
            baseline, req_int(data, "target_ns", "target_ns"), screens, tuple(trials), tuple(arms),
            pruning, matrix, exps, req_str(data, "table_sha256", "table_sha256"), req_str(data, "effective_table_sha256", "effective_table_sha256"),
        )
    except ModelingError as exc:
        raise SimDiagnosticError(
            code="SIM_CODEC_INVARIANT_VIOLATION", field_path="comparison", offending_value=str(exc),
            reason=f"Comparison conservation invariant failed: {exc}",
            suggested_fix="Ensure conserved span/gain/digest fields.",
        ) from exc


__all__ = [
    "COMPARISON_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "CalibrationBadge",
    "CalibrationStatus",
    "CompositionReceipt",
    "FieldSourceKind",
    "NormalizationEntry",
    "ResolvedFieldEntry",
    "UnconsumedCategory",
    "UnconsumedFlagEntry",
    "UnconsumedSourceKind",
    "comparison_from_dict",
    "comparison_to_dict",
    "receipt_from_dict",
    "receipt_to_dict",
]
