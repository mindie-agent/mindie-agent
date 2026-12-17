# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Three-layer counterfactual intervention declaration and composition DSL.

[Role] Provide typed, immutable declarations for counterfactual hypotheses at
  three orthogonal layers — ``config``, ``logical_graph``, and ``physical_plan``
  — plus deterministic composition via ``combine(name, arms)``.
[Invariants]
  * Every intervention declares its ``layer``, ``target_scope``,
    ``preconditions``, ``preserves_workload``, ``extra_cost``, and
    ``verified_status``.
  * Counterfactual hypotheses are hard-locked to
    ``admission_tier="counterfactual_hypothesis"``; any attempt to declare
    ``"certified_shipping"`` raises ``CounterfactualAdmissionError`` (subclass
    of ``ValueError``).
[Timeouts & Locks] Pure in-memory immutable dataclasses; no I/O or locks.
[Side-Effect Policy] Pure functional builders; zero global state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.comparison import (
    COUNTERFACTUAL_ADMISSION_TIER,
    CounterfactualAdmissionTier,
    InterventionLayer,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.json_wire import is_json_record
from mindie_agent.sim.spec.overrides import UnsetType

InterventionValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | UnsetType
    | JsonNull
    | Sequence["InterventionValue"]
    | Mapping[str, "InterventionValue"]
)

VerifiedStatus = Literal[
    "unverified_hypothesis",
    "structurally_checked",
    "replay_verified",
    "npu_verified",
]


class _Layer(StrEnum):
    CONFIG = "config"
    LOGICAL = "logical_graph"
    PHYSICAL = "physical_plan"
    COMBINED = "combined"


class _Verification(StrEnum):
    UNVERIFIED = "unverified_hypothesis"
    STRUCTURAL = "structurally_checked"
    REPLAY = "replay_verified"
    NPU = "npu_verified"


class _PlanField(StrEnum):
    WORK = "work_scale"
    HBM = "hbm_scale"
    COMPUTE = "compute_scale"
    COMM = "comm_scale"
    FLOOR = "floor_scale"
    STREAM = "stream_id"
    CAPTURE = "capture_mode"
    FUSION = "fusion"
    FUSE_HBM = "fuse_hbm_traffic"


_VALID_LAYERS: Final = frozenset(_Layer)
_VALID_VERIFIED_STATUSES: Final = frozenset(_Verification)
_MIN_COMBINED_ARMS: Final[int] = 2


class CounterfactualAdmissionError(ValueError):
    """Raised when a counterfactual intervention or result attempts to claim production certification."""


def enforce_counterfactual_tier(tier: str) -> CounterfactualAdmissionTier:
    """Reject any non-counterfactual admission tier (especially ``certified_shipping``)."""
    if tier != COUNTERFACTUAL_ADMISSION_TIER:
        raise CounterfactualAdmissionError(
            f"counterfactual_admission_tier_forbidden:{tier!r}; "
            f"required {COUNTERFACTUAL_ADMISSION_TIER!r}"
        )
    return COUNTERFACTUAL_ADMISSION_TIER


def _valid_finite(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _dedup_ordered(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        item = raw.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ExtraCostEstimate:
    """Explicit extra compute, communication, traffic, and serial cost declared on an intervention."""

    extra_compute_work: float = 0.0
    extra_comm_work: float = 0.0
    extra_traffic_work: float = 0.0
    added_serial_ns: int = 0
    description: str = ""

    def __post_init__(self) -> None:
        if not (
            _valid_finite(self.extra_compute_work)
            and _valid_finite(self.extra_comm_work)
            and _valid_finite(self.extra_traffic_work)
        ):
            raise ValueError("intervention_invalid_extra_work")
        if type(self.added_serial_ns) is not int or self.added_serial_ns < 0:
            raise ValueError(f"intervention_invalid_added_serial_ns:{self.added_serial_ns}")


@dataclass(frozen=True, slots=True)
class InterventionSpec:
    """Immutable counterfactual intervention declaration across config, graph, physical, or combined layers."""

    arm_id: str
    layer: InterventionLayer
    target_scope: tuple[str, ...]
    changes: tuple[tuple[str, InterventionValue], ...]
    preconditions: tuple[str, ...]
    preserves_workload: bool
    extra_cost: ExtraCostEstimate = field(default_factory=ExtraCostEstimate)
    verified_status: VerifiedStatus = "unverified_hypothesis"
    unverified_assumptions: tuple[str, ...] = ()
    constituents: tuple[InterventionSpec, ...] = ()
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER
    description: str = ""

    def __post_init__(self) -> None:
        enforce_counterfactual_tier(self.admission_tier)
        if not self.arm_id.strip():
            raise ValueError("intervention_arm_id_required")
        if self.layer not in _VALID_LAYERS:
            raise ValueError(f"intervention_invalid_layer:{self.layer}")
        if self.verified_status not in _VALID_VERIFIED_STATUSES:
            raise ValueError(f"intervention_invalid_verified_status:{self.verified_status}")
        if type(self.preserves_workload) is not bool:
            raise ValueError("intervention_preserves_workload_must_be_bool")
        if self.layer == _Layer.COMBINED.value:
            if len(self.constituents) < _MIN_COMBINED_ARMS:
                raise ValueError("intervention_combine_requires_at_least_two_arms")
            ids = [arm.arm_id for arm in self.constituents]
            if len(set(ids)) != len(ids):
                raise ValueError("intervention_combine_duplicate_constituent_arm_id")
            for arm in self.constituents:
                enforce_counterfactual_tier(arm.admission_tier)
        else:
            if self.constituents:
                raise ValueError("intervention_non_combined_cannot_have_constituents")
            if not self.target_scope:
                raise ValueError(f"intervention_target_scope_required:{self.arm_id}")

    def changes_dict(self) -> dict[str, InterventionValue]:
        return dict(self.changes)

    def canonical_digest(self) -> str:
        payload = (
            self.arm_id,
            self.layer,
            self.target_scope,
            tuple((key, repr(val)) for key, val in self.changes),
            self.preconditions,
            self.preserves_workload,
            tuple(arm.canonical_digest() for arm in self.constituents),
        )
        return canonical_sha256(payload)


ConfigValue: TypeAlias = bool | int | float | str | UnsetType
PhysicalCaptureMode: TypeAlias = Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
_CAPTURE_MODES: Final[MappingProxyType[str, PhysicalCaptureMode]] = MappingProxyType({
    "eager": "eager", "none": "eager",
    "aclgraph_piecewise": "aclgraph_piecewise", "piecewise": "aclgraph_piecewise",
    "aclgraph_full": "aclgraph_full", "full": "aclgraph_full",
})


@dataclass(frozen=True, slots=True)
class ConfigChange:
    field: str
    value: ConfigValue


def decode_config_changes(
    changes: tuple[tuple[str, InterventionValue], ...], names: Mapping[str, str],
) -> tuple[ConfigChange, ...]:
    """Bind grouped, dotted and short names before mutating a candidate spec."""
    bound: dict[str, ConfigValue] = {}

    def bind(name: str, raw: InterventionValue) -> None:
        if name not in names:
            raise ModelingError(f"unsupported_config_intervention_field:{name}")
        field_name = names[name]
        if not isinstance(raw, (str, int, float, UnsetType)) or isinstance(raw, float) and not isfinite(raw):
            raise ModelingError(f"invalid_config_intervention_value:{name}")
        if field_name in bound and (type(raw) is not type(bound[field_name]) or raw != bound[field_name]):
            raise ModelingError(f"conflicting_config_intervention:{field_name}")
        bound[field_name] = raw

    for key, value in changes:
        if isinstance(value, (UnsetType, Sequence)) or not is_json_record(value):
            bind(key, value)
            continue
        if not value:
            raise ModelingError(f"empty_config_intervention_section:{key}")
        for subkey, item in value.items():
            bind(f"{key}.{subkey}", item)
    return tuple(ConfigChange(key, value) for key, value in bound.items())


@dataclass(frozen=True, slots=True)
class PlanIntervention:
    arm_id: str
    layer: Literal["logical_graph", "physical_plan"]
    target_scope: tuple[str, ...]
    hbm_scale: float
    compute_scale: float
    comm_scale: float
    floor_scale: float
    stream_id: Slot[int]
    capture_mode: Slot[PhysicalCaptureMode]


def _scale(raw: InterventionValue, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw < 0:
        raise ModelingError(f"counterfactual_invalid_scale:{name}:{raw!r}")
    try:
        scale = float(raw)
    except OverflowError as exc:
        raise ModelingError(f"counterfactual_invalid_scale:{name}") from exc
    if not isfinite(scale):
        raise ModelingError(f"counterfactual_invalid_scale:{name}:{raw!r}")
    return scale


def decode_plan_intervention(arm: InterventionSpec) -> PlanIntervention:
    """Seal built-in engine options while letting custom evaluators define their own arms."""
    layer: Literal["logical_graph", "physical_plan"]
    if arm.layer == _Layer.LOGICAL.value:
        layer = "logical_graph"
    elif arm.layer == _Layer.PHYSICAL.value:
        layer = "physical_plan"
    else:
        raise ModelingError(f"counterfactual_invalid_plan_layer:{arm.layer}")
    work: Slot[float] = EMPTY_SLOT
    hbm: Slot[float] = EMPTY_SLOT
    compute: Slot[float] = EMPTY_SLOT
    comm: Slot[float] = EMPTY_SLOT
    floor: Slot[float] = EMPTY_SLOT
    stream: Slot[int] = EMPTY_SLOT
    capture: Slot[PhysicalCaptureMode] = EMPTY_SLOT
    fuse: Slot[bool] = EMPTY_SLOT
    seen: set[_PlanField] = set()
    for name, raw in arm.changes:
        try:
            key = _PlanField(name)
        except ValueError as exc:
            raise ModelingError(f"unsupported_plan_intervention_field:{name}") from exc
        if key in seen:
            raise ModelingError(f"counterfactual_duplicate_change:{key}")
        seen.add(key)
        match key:
            case _PlanField.WORK:
                work = Slot.of(_scale(raw, key))
            case _PlanField.HBM:
                hbm = Slot.of(_scale(raw, key))
            case _PlanField.COMPUTE:
                compute = Slot.of(_scale(raw, key))
            case _PlanField.COMM:
                comm = Slot.of(_scale(raw, key))
            case _PlanField.FLOOR:
                floor = Slot.of(_scale(raw, key))
            case _PlanField.STREAM:
                if type(raw) is not int or raw < 0:
                    raise ModelingError(f"counterfactual_invalid_stream_id:{raw!r}")
                stream = Slot.of(raw)
            case _PlanField.CAPTURE:
                if not isinstance(raw, str) or raw not in _CAPTURE_MODES:
                    raise ModelingError(f"counterfactual_invalid_capture_mode:{raw!r}")
                capture = Slot.of(_CAPTURE_MODES[raw])
            case _PlanField.FUSION | _PlanField.FUSE_HBM:
                if key is _PlanField.FUSION and isinstance(raw, str) and raw.strip():
                    enabled = True
                elif type(raw) is bool:
                    enabled = raw
                else:
                    raise ModelingError(f"counterfactual_invalid_fusion:{key}")
                if fuse.present and enabled != fuse.value:
                    raise ModelingError("counterfactual_conflicting_fusion")
                fuse = Slot.of(enabled)
    work_scale = work.value_or(1.0)
    hbm_scale = hbm.value_or(work_scale)
    compute_scale = compute.value_or(work_scale)
    comm_scale = comm.value_or(work_scale)
    # Fusion changes traffic only. It does not implicitly lower the latency floor.
    floor_scale = floor.value_or(min(hbm_scale, compute_scale, comm_scale))
    if fuse.value_or(False) and not hbm.present and not work.present:
        hbm_scale = 0.5
    return PlanIntervention(
        arm.arm_id, layer, arm.target_scope, hbm_scale, compute_scale, comm_scale,
        floor_scale, stream, capture,
    )


def _change_pair_key(pair: tuple[str, InterventionValue]) -> str:
    return pair[0]


def _normalize_changes(changes: Mapping[str, InterventionValue]) -> tuple[tuple[str, InterventionValue], ...]:
    return tuple(sorted(changes.items(), key=_change_pair_key))


def config(
    arm_id: str,
    changes: Mapping[str, InterventionValue],
    *,
    scope: Sequence[str] | None = None,
    preconditions: Sequence[str] = (),
    preserves_workload: bool = True,
    extra_cost: ExtraCostEstimate | None = None,
    verified_status: VerifiedStatus = "unverified_hypothesis",
    unverified_assumptions: Sequence[str] = (),
    description: str = "",
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER,
) -> InterventionSpec:
    """Declare a Level-1 configuration / Spec-field counterfactual intervention."""
    enforce_counterfactual_tier(admission_tier)
    norm_changes = _normalize_changes(changes)
    resolved_scope = (
        _dedup_ordered(scope)
        if scope is not None
        else _dedup_ordered([key for key, _ in norm_changes])
    )
    return InterventionSpec(
        arm_id=arm_id,
        layer="config",
        target_scope=resolved_scope,
        changes=norm_changes,
        preconditions=_dedup_ordered(preconditions),
        preserves_workload=preserves_workload,
        extra_cost=extra_cost if extra_cost is not None else ExtraCostEstimate(),
        verified_status=verified_status,
        unverified_assumptions=_dedup_ordered(unverified_assumptions),
        constituents=(),
        admission_tier=admission_tier,
        description=description,
    )


def graph(
    arm_id: str,
    *,
    scope: Sequence[str],
    changes: Mapping[str, InterventionValue],
    preconditions: Sequence[str] = (),
    preserves_workload: bool = True,
    extra_cost: ExtraCostEstimate | None = None,
    verified_status: VerifiedStatus = "unverified_hypothesis",
    unverified_assumptions: Sequence[str] = (),
    description: str = "",
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER,
) -> InterventionSpec:
    """Declare a Level-2 logical-graph counterfactual intervention (fusion, sharding, rewrite)."""
    enforce_counterfactual_tier(admission_tier)
    return InterventionSpec(
        arm_id=arm_id,
        layer="logical_graph",
        target_scope=_dedup_ordered(scope),
        changes=_normalize_changes(changes),
        preconditions=_dedup_ordered(preconditions),
        preserves_workload=preserves_workload,
        extra_cost=extra_cost if extra_cost is not None else ExtraCostEstimate(),
        verified_status=verified_status,
        unverified_assumptions=_dedup_ordered(unverified_assumptions),
        constituents=(),
        admission_tier=admission_tier,
        description=description,
    )


def physical(
    arm_id: str,
    *,
    scope: Sequence[str],
    changes: Mapping[str, InterventionValue],
    preconditions: Sequence[str] = (),
    preserves_workload: bool = True,
    extra_cost: ExtraCostEstimate | None = None,
    verified_status: VerifiedStatus = "unverified_hypothesis",
    unverified_assumptions: Sequence[str] = (),
    description: str = "",
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER,
) -> InterventionSpec:
    """Declare a Level-3 physical-plan counterfactual intervention (tiling, provider, stream)."""
    enforce_counterfactual_tier(admission_tier)
    return InterventionSpec(
        arm_id=arm_id,
        layer="physical_plan",
        target_scope=_dedup_ordered(scope),
        changes=_normalize_changes(changes),
        preconditions=_dedup_ordered(preconditions),
        preserves_workload=preserves_workload,
        extra_cost=extra_cost if extra_cost is not None else ExtraCostEstimate(),
        verified_status=verified_status,
        unverified_assumptions=_dedup_ordered(unverified_assumptions),
        constituents=(),
        admission_tier=admission_tier,
        description=description,
    )


def combine(
    name: str,
    arms: Sequence[InterventionSpec],
    *,
    preconditions: Sequence[str] = (),
    extra_cost: ExtraCostEstimate | None = None,
    verified_status: VerifiedStatus = "unverified_hypothesis",
    unverified_assumptions: Sequence[str] = (),
    description: str = "",
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER,
) -> InterventionSpec:
    """Compose two or more counterfactual interventions into an ordered combined hypothesis."""
    enforce_counterfactual_tier(admission_tier)
    constituents = tuple(arms)
    if len(constituents) < _MIN_COMBINED_ARMS:
        raise ValueError("intervention_combine_requires_at_least_two_arms")
    merged_scope = _dedup_ordered([item for arm in constituents for item in arm.target_scope])
    merged_preconds = _dedup_ordered(
        [*[item for arm in constituents for item in arm.preconditions], *preconditions]
    )
    merged_assumptions = _dedup_ordered(
        [
            *[item for arm in constituents for item in arm.unverified_assumptions],
            *unverified_assumptions,
        ]
    )
    merged_changes: dict[str, InterventionValue] = {}
    for arm in constituents:
        for key, val in arm.changes:
            merged_changes[f"{arm.arm_id}:{key}"] = val
    if extra_cost is None:
        merged_extra = ExtraCostEstimate(
            extra_compute_work=sum(arm.extra_cost.extra_compute_work for arm in constituents),
            extra_comm_work=sum(arm.extra_cost.extra_comm_work for arm in constituents),
            extra_traffic_work=sum(arm.extra_cost.extra_traffic_work for arm in constituents),
            added_serial_ns=sum(arm.extra_cost.added_serial_ns for arm in constituents),
            description="+".join(arm.arm_id for arm in constituents),
        )
    else:
        merged_extra = extra_cost
    return InterventionSpec(
        arm_id=name,
        layer="combined",
        target_scope=merged_scope,
        changes=_normalize_changes(merged_changes),
        preconditions=merged_preconds,
        preserves_workload=all(arm.preserves_workload for arm in constituents),
        extra_cost=merged_extra,
        verified_status=verified_status,
        unverified_assumptions=merged_assumptions,
        constituents=constituents,
        admission_tier=admission_tier,
        description=description or f"combined({', '.join(arm.arm_id for arm in constituents)})",
    )
