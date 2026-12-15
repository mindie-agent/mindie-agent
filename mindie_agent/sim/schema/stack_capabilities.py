# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stack capability specifications, manifest bindings, and lowering plan contracts.

[Role] Define ``StackCapabilitySpec``, ``ResolvedStackOptions``, capability predicate
  evaluation, ``ManifestBinding``, ``StackTrackSpec``, ``RecipeLoweringBinding``,
  and ``StackLoweringPlan``.
[Invariants] Pure L0 contracts with deterministic hashing and strict closed enums.
[Timeouts & Locks] Pure AST predicate evaluation and hashing; no I/O or locks.
[Side-Effect Policy] Strictly immutable records.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from typing import TypeAlias

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .common import ModelingError
from .datapath import SourceRef
from .json_wire import WireEncoder, normalize_json, project_json, slot_wire_value
from .operators import KERNEL_READINESS_VALUES, KernelReadiness
from .speculative import SpeculativeSpec
from .stack_admission import (
    CAPTURE_MODES,
    FRAMEWORK_REWRITE_KINDS,
    MANIFEST_BINDING_STATES,
    REWRITE_TRACKS,
    STACK_ADAPTER_PROTOCOL_VERSION,
    STACK_OPTIMIZATION_MODES,
    STACK_TRACKS,
    SYNTHESIS_READINESS_CLASSES,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    CaptureMode,
    FrameworkRewriteKind,
    ManifestBindingState,
    RewriteTrack,
    StackOptimizationMode,
    StackPairs,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from .stack_admission import (
    freeze_pairs as _freeze_pairs,
)
from .stack_admission import (
    int_tuple as _int_tuple,
)
from .stack_admission import (
    req_str as _req_str,
)
from .stack_admission import (
    sha256_payload as _sha256_payload,
)
from .stack_execution import (
    CaptureBucketRule,
    StreamOverlapPolicy,
)
from .stack_scheduling import SchedulingContract

_ALL_MANIFEST_PHASES: tuple[()] = ()

@dataclass(frozen=True, slots=True)
class _StackCapabilitySpecFields:
    stack_id: str
    manifest_revision: str
    supported_domains: tuple[WorkloadDomain, ...]
    supported_work_units: tuple[WorkUnitKind, ...]
    supported_hardware_backends: tuple[str, ...]
    supported_phases: tuple[str, ...]
    supported_checkpoint_formats: tuple[str, ...]
    supported_tracks: tuple[StackTrack, ...]
    supported_recipe_ids: frozenset[str]
    has_launch_codec: bool
    protocol_version: str = STACK_ADAPTER_PROTOCOL_VERSION


@dataclass(frozen=True, slots=True, init=False)
class StackCapabilitySpec(_StackCapabilitySpecFields):
    """Declared domain, work-unit, hardware, checkpoint, and recipe capabilities of one plugin."""

    def __init__(
        self,
        stack_id: str,
        manifest_revision: str,
        supported_domains: tuple[WorkloadDomain, ...],
        supported_work_units: tuple[WorkUnitKind, ...],
        supported_hardware_backends: tuple[str, ...],
        supported_phases: tuple[str, ...],
        supported_checkpoint_formats: tuple[str, ...],
        supported_tracks: tuple[StackTrack, ...],
        supported_recipe_ids: frozenset[str],
        has_launch_codec: bool,
        protocol_version: str = STACK_ADAPTER_PROTOCOL_VERSION,
    ) -> None:
        stack_id = _req_str(stack_id, "stack_capability_id_required")
        manifest_revision = _req_str(manifest_revision, "stack_capability_revision_required")
        domains = tuple(supported_domains)
        if not domains or any(d not in WORKLOAD_DOMAINS for d in domains):
            raise ModelingError(f"stack_capability_domains_invalid:{domains!r}")
        work_units = tuple(supported_work_units)
        if not work_units or any(w not in WORK_UNIT_KINDS for w in work_units):
            raise ModelingError(f"stack_capability_work_units_invalid:{work_units!r}")
        tracks = tuple(supported_tracks)
        if not tracks or any(t not in STACK_TRACKS for t in tracks):
            raise ModelingError(f"stack_capability_tracks_invalid:{tracks!r}")
        supported_domains = domains
        supported_work_units = work_units
        supported_hardware_backends = tuple(str(x).lower() for x in supported_hardware_backends)
        supported_phases = tuple(str(x) for x in supported_phases)
        supported_checkpoint_formats = tuple(str(x) for x in supported_checkpoint_formats)
        supported_tracks = tracks
        supported_recipe_ids = frozenset(str(x) for x in supported_recipe_ids)
        _StackCapabilitySpecFields.__init__(
            self,
            stack_id=stack_id, manifest_revision=manifest_revision, supported_domains=supported_domains,
            supported_work_units=supported_work_units,
            supported_hardware_backends=supported_hardware_backends, supported_phases=supported_phases,
            supported_checkpoint_formats=supported_checkpoint_formats, supported_tracks=supported_tracks,
            supported_recipe_ids=supported_recipe_ids, has_launch_codec=has_launch_codec,
            protocol_version=protocol_version,
        )

    def supports_domain(self, domain: WorkloadDomain) -> bool:
        return domain in self.supported_domains

    def supports_work_unit(self, work_unit: WorkUnitKind) -> bool:
        return work_unit in self.supported_work_units


@dataclass(frozen=True, slots=True)
class _ResolvedStackOptionsFields:
    stack_id: str
    track: StackTrack
    requested_mechanisms: StackPairs = ()
    effective_mechanisms: StackPairs = ()
    dispositions: tuple[tuple[str, str, str], ...] = ()
    capture_rule: Slot[CaptureBucketRule] = EMPTY_SLOT
    graph_capture_mode: CaptureMode = "none"
    graph_capture_keys: tuple[int, ...] = ()
    piecewise_capture_keys: tuple[int, ...] = ()
    splitting_ops: tuple[str, ...] = ()
    speculative: Slot[SpeculativeSpec] = EMPTY_SLOT
    stream_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT
    collective_policy: StackPairs = ()
    expected_options_digest: InitVar[str] = ""
    options_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class ResolvedStackOptions(_ResolvedStackOptionsFields):
    """Separates user-requested options from stack-effective canonical mechanisms with reasons."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        requested_mechanisms: StackPairs = (),
        effective_mechanisms: StackPairs = (),
        dispositions: tuple[tuple[str, str, str], ...] = (),
        capture_rule: Slot[CaptureBucketRule] = EMPTY_SLOT,
        graph_capture_mode: CaptureMode = "none",
        graph_capture_keys: tuple[int, ...] = (),
        piecewise_capture_keys: tuple[int, ...] = (),
        splitting_ops: tuple[str, ...] = (),
        speculative: Slot[SpeculativeSpec] = EMPTY_SLOT,
        stream_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT,
        collective_policy: StackPairs = (),
        expected_options_digest: str = "",
        *,
        options_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "resolved_options_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"resolved_options_track_invalid:{track!r}")
        if graph_capture_mode not in CAPTURE_MODES:
            raise ModelingError(f"resolved_options_capture_mode_invalid:{graph_capture_mode!r}")
        requested_mechanisms = _freeze_pairs(requested_mechanisms, "resolved_options_req_invalid")
        effective_mechanisms = _freeze_pairs(effective_mechanisms, "resolved_options_eff_invalid")
        collective_policy = _freeze_pairs(collective_policy, "resolved_options_coll_invalid")
        dispositions = tuple((str(k), str(status), str(reason)) for k, status, reason in dispositions)
        graph_capture_keys = _int_tuple(graph_capture_keys, "resolved_options_full_keys_invalid", minimum=1)
        piecewise_capture_keys = _int_tuple(piecewise_capture_keys, "resolved_options_pw_keys_invalid", minimum=1)
        splitting_ops = tuple(str(op) for op in splitting_ops)
        digest = _sha256_payload({
            "stack_id": stack_id,
            "track": track,
            "effective_mechanisms": project_json(effective_mechanisms),
            "graph_capture_mode": graph_capture_mode,
            "graph_capture_keys": project_json(graph_capture_keys),
            "piecewise_capture_keys": project_json(piecewise_capture_keys),
            "splitting_ops": project_json(splitting_ops),
            "collective_policy": project_json(collective_policy),
            "capture_rule": project_json(capture_rule),
            "speculative": (
                {
                    "draft_len": speculative.value.draft_len,
                    "acceptance": project_json(speculative.value.acceptance),
                    "acceptance_mode": speculative.value.acceptance_mode,
                    "accepted_distribution": project_json(speculative.value.accepted_distribution),
                    "source": speculative.value.source,
                    "label": speculative.value.label,
                }
                if speculative.present else JsonNull.NULL
            ),
            "stream_policy": project_json(stream_policy),
        })
        if expected_options_digest and expected_options_digest != digest:
            raise ModelingError("resolved_options_digest_mismatch")
        options_digest = digest
        _ResolvedStackOptionsFields.__init__(
            self,
            stack_id=stack_id, track=track, requested_mechanisms=requested_mechanisms,
            effective_mechanisms=effective_mechanisms, dispositions=dispositions,
            capture_rule=capture_rule, graph_capture_mode=graph_capture_mode,
            graph_capture_keys=graph_capture_keys, piecewise_capture_keys=piecewise_capture_keys,
            splitting_ops=splitting_ops, speculative=speculative, stream_policy=stream_policy,
            collective_policy=collective_policy, options_digest=options_digest,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "requested_mechanisms": encode(self.requested_mechanisms),
            "effective_mechanisms": encode(self.effective_mechanisms),
            "dispositions": encode(self.dispositions),
            "capture_rule": encode(self.capture_rule),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "piecewise_capture_keys": encode(self.piecewise_capture_keys),
            "splitting_ops": encode(self.splitting_ops),
            "speculative": encode(self.speculative),
            "stream_policy": encode(self.stream_policy),
            "collective_policy": encode(self.collective_policy),
            "options_digest": encode(self.options_digest),
        }


PredicateValue: TypeAlias = "JsonNull | bool | int | float | str | tuple[PredicateValue, ...]"


def _predicate_value(value: JsonValue) -> PredicateValue:
    if isinstance(value, list):
        return tuple(_predicate_value(entry) for entry in value)
    if isinstance(value, dict):
        raise TypeError(f"incompatible predicate operand: {type(value).__name__}")
    return value


def _predicate_less(left: PredicateValue, right: PredicateValue) -> bool:
    if isinstance(left, tuple) and isinstance(right, tuple):
        shared_length = min(len(left), len(right))
        for a, b in zip(left[:shared_length], right[:shared_length], strict=True):
            if a != b:
                return _predicate_less(a, b)
        return len(left) < len(right)
    match (left, right):
        case (int() | float() as lhs, int() | float() as rhs):
            return lhs < rhs
        case (str() as lhs, str() as rhs):
            return lhs < rhs
        case _:
            raise TypeError(f"incompatible comparison operands: {type(left).__name__}, {type(right).__name__}")


def _predicate_truth(value: PredicateValue) -> bool:
    return value is not JsonNull.NULL and bool(value)


def _eval_predicate_membership(
    op: ast.In | ast.NotIn, left: PredicateValue, right: PredicateValue
) -> bool:
    match right:
        case tuple() as items:
            if any(type(left) is not type(item) for item in items):
                raise TypeError(f"incompatible membership operands: {type(left).__name__}, {type(right).__name__}")
            included = left in items
        case str() as text:
            if not isinstance(left, str):
                raise TypeError(f"incompatible membership operands: {type(left).__name__}, {type(right).__name__}")
            included = left in text
        case _:
            raise TypeError(f"incompatible membership operands: {type(left).__name__}, {type(right).__name__}")
    return included if isinstance(op, ast.In) else not included


def _eval_predicate_compare(op: ast.cmpop, left: PredicateValue, right: PredicateValue) -> bool:
    match op:
        case ast.In() | ast.NotIn():
            return _eval_predicate_membership(op, left, right)
        case _:
            if type(left) is not type(right):
                raise TypeError(f"incompatible comparison operands: {type(left).__name__}, {type(right).__name__}")
    match op:
        case ast.Eq():
            return left == right
        case ast.NotEq():
            return left != right
        case ast.Lt():
            return _predicate_less(left, right)
        case ast.LtE():
            return left == right or _predicate_less(left, right)
        case ast.Gt():
            return _predicate_less(right, left)
        case ast.GtE():
            return left == right or _predicate_less(right, left)
        case _:
            raise ModelingError("manifest_binding_predicate_unsupported_syntax")


def _eval_pred_node(node: ast.AST, capabilities: Mapping[str, JsonValue]) -> PredicateValue:
    match node:
        case ast.Constant():
            return _predicate_value(normalize_json(node.value))
        case ast.Name():
            if node.id not in capabilities:
                raise KeyError(node.id)
            return _predicate_value(capabilities[node.id])
        case ast.Tuple() | ast.List() | ast.Set():
            return tuple(_eval_pred_node(elt, capabilities) for elt in node.elts)
        case ast.UnaryOp(op=ast.Not()):
            return not _predicate_truth(_eval_pred_node(node.operand, capabilities))
        case ast.BoolOp(op=ast.And()):
            return all(tuple(_predicate_truth(_eval_pred_node(child, capabilities)) for child in node.values))
        case ast.BoolOp(op=ast.Or()):
            return any(tuple(_predicate_truth(_eval_pred_node(child, capabilities)) for child in node.values))
        case ast.Compare():
            left = _eval_pred_node(node.left, capabilities)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = _eval_pred_node(comp, capabilities)
                if not _eval_predicate_compare(op, left, right):
                    return False
                left = right
            return True
        case _:
            raise ModelingError("manifest_binding_predicate_unsupported_syntax")


def _parse_capability_predicate(predicate: str) -> ast.Expression:
    allowed = (
        ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Tuple, ast.List, ast.Set,
        ast.Not, ast.UnaryOp, ast.BoolOp, ast.And, ast.Or, ast.Compare,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    )
    try:
        expr = ast.parse(predicate, mode="eval")
    except SyntaxError as exc:
        raise ModelingError(f"manifest_binding_predicate_invalid:{predicate}:{exc.msg}") from exc
    if any(not isinstance(node, allowed) for node in ast.walk(expr)):
        raise ModelingError(f"manifest_binding_predicate_unsupported_syntax:{predicate}")
    return expr


def _eval_capability_predicate(predicate: str, capabilities: Mapping[str, JsonValue]) -> bool:
    expr = _parse_capability_predicate(predicate)
    missing = {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)} - capabilities.keys()
    if missing:
        return False
    try:
        return _predicate_truth(_eval_pred_node(expr.body, capabilities))
    except TypeError as exc:
        raise ModelingError(f"manifest_binding_predicate_invalid_operands:{predicate}:{exc}") from exc


_EMPTY_MANIFEST_SOURCE = SourceRef("", "", "", "")


@dataclass(frozen=True, slots=True)
class _ManifestBindingFields:
    mechanism_id: str
    state: ManifestBindingState
    ref: str
    lowering_pass_id: str = ""
    provenance: SourceRef = field(default_factory=lambda: SourceRef("", "", "", ""))
    archs: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    options: StackPairs = ()
    capability_predicates: tuple[str, ...] = ()
    phase_scope: tuple[str, ...] = _ALL_MANIFEST_PHASES
    notes: str = ""


@dataclass(frozen=True, slots=True, init=False)
class ManifestBinding(_ManifestBindingFields):
    """One verified stack manifest entry binding a mechanism to an executable lowering pass."""

    def __init__(
        self,
        mechanism_id: str,
        state: ManifestBindingState,
        ref: str,
        lowering_pass_id: str = "",
        provenance: SourceRef = _EMPTY_MANIFEST_SOURCE,
        archs: tuple[str, ...] = (),
        models: tuple[str, ...] = (),
        options: StackPairs = (),
        capability_predicates: tuple[str, ...] = (),
        phase_scope: tuple[str, ...] = _ALL_MANIFEST_PHASES,
        notes: str = "",
    ) -> None:
        mechanism_id = _req_str(mechanism_id, "manifest_binding_mechanism_id_required")
        if state not in MANIFEST_BINDING_STATES:
            raise ModelingError(f"manifest_binding_state_invalid:{state!r}")
        ref = _req_str(ref, "manifest_binding_ref_required")
        if not isinstance(lowering_pass_id, str):
            raise ModelingError("manifest_binding_lowering_pass_id_invalid")
        lowering_pass_id = lowering_pass_id.strip()
        if not isinstance(provenance, SourceRef):
            raise ModelingError("manifest_binding_provenance_must_be_source_ref")
        archs = tuple(str(a).strip().lower() for a in archs if str(a).strip())
        models = tuple(str(m).strip() for m in models if str(m).strip())
        options = _freeze_pairs(options, "manifest_binding_options_invalid")
        capability_predicates = tuple(_req_str(p, "manifest_binding_predicate_invalid") for p in capability_predicates)
        phase_scope = tuple(str(p).strip().lower() for p in phase_scope if str(p).strip())
        for predicate in capability_predicates:
            _parse_capability_predicate(predicate)
        if not isinstance(notes, str):
            raise ModelingError("manifest_binding_notes_invalid")
        _ManifestBindingFields.__init__(
            self,
            mechanism_id=mechanism_id, state=state, ref=ref, lowering_pass_id=lowering_pass_id,
            provenance=provenance, archs=archs, models=models, options=options,
            capability_predicates=capability_predicates, phase_scope=phase_scope, notes=notes,
        )

    @property
    def phases(self) -> tuple[str, ...]:
        """Alias for ``phase_scope`` used by manifest-binding consumers."""
        return self.phase_scope

    def matches(
        self,
        canonical_model: str,
        arch: str,
        phase: Slot[str] = EMPTY_SLOT,
        *,
        capabilities: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    ) -> bool:
        """Return whether this binding applies to ``(canonical_model, arch, phase, capabilities)``."""
        if self.models and canonical_model not in self.models:
            return False
        if self.archs and arch.strip().lower() not in self.archs:
            return False
        if phase.present and phase.value and self.phase_scope and phase.value.strip().lower() not in self.phase_scope:
            return False
        if self.capability_predicates:
            if not capabilities.present:
                raise ModelingError(f"manifest_binding_predicate_capabilities_required:{self.mechanism_id}")
            return all(tuple(_eval_capability_predicate(pred, capabilities.value) for pred in self.capability_predicates))
        return True

    def matches_arch_and_phase(self, arch: str, phase: str) -> bool:
        """Return whether this binding applies to the requested architecture and phase."""
        arch_ok = not self.archs or arch.strip().lower() in self.archs
        phase_ok = not self.phase_scope or phase.strip().lower() in self.phase_scope
        return arch_ok and phase_ok

    def to_dict(self) -> JsonObject:
        return {
            "mechanism_id": self.mechanism_id,
            "state": self.state,
            "ref": self.ref,
            "lowering_pass_id": self.lowering_pass_id,
            "provenance": {
                "repository": self.provenance.repository,
                "revision": self.provenance.revision,
                "relative_path": self.provenance.relative_path,
                "source_sha256": self.provenance.source_sha256,
            },
            "archs": list(self.archs),
            "models": list(self.models),
            "options": [[key, project_json(value)] for key, value in self.options],
            "capability_predicates": list(self.capability_predicates),
            "phase_scope": list(self.phase_scope),
            "notes": self.notes,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mechanism_id": encode(self.mechanism_id),
            "state": encode(self.state),
            "ref": encode(self.ref),
            "lowering_pass_id": encode(self.lowering_pass_id),
            "provenance": encode(self.provenance),
            "archs": encode(self.archs),
            "models": encode(self.models),
            "options": encode(self.options),
            "capability_predicates": encode(self.capability_predicates),
            "phase_scope": encode(self.phase_scope),
            "notes": encode(self.notes),
        }


@dataclass(frozen=True, slots=True)
class _StackTrackSpecFields:
    stack_id: str
    track: StackTrack
    optimization_mode: StackOptimizationMode
    active_bindings: tuple[ManifestBinding, ...] = ()
    allowed_readiness: frozenset[KernelReadiness] = frozenset({"shipping"})
    allows_target_synthesis: bool = False
    spec_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class StackTrackSpec(_StackTrackSpecFields):
    """Resolved 4-track stack capability contract coupling active manifest bindings to readiness."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        optimization_mode: StackOptimizationMode,
        active_bindings: tuple[ManifestBinding, ...] = (),
        allowed_readiness: frozenset[KernelReadiness] = frozenset({"shipping"}),
        allows_target_synthesis: bool = False,
        *,
        spec_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "stack_track_spec_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_spec_track_invalid:{track!r}")
        if optimization_mode not in STACK_OPTIMIZATION_MODES:
            raise ModelingError(f"stack_track_spec_optimization_mode_invalid:{optimization_mode!r}")
        bindings = tuple(active_bindings)
        if not all(isinstance(item, ManifestBinding) for item in bindings):
            raise ModelingError("stack_track_spec_active_bindings_invalid")
        if len({(item.mechanism_id, item.state) for item in bindings}) != len(bindings):
            raise ModelingError("stack_track_spec_duplicate_mechanism_id")
        readiness = frozenset(allowed_readiness)
        if not readiness or any(item not in KERNEL_READINESS_VALUES for item in readiness):
            raise ModelingError(f"stack_track_spec_readiness_invalid:{sorted(readiness)!r}")
        if not isinstance(allows_target_synthesis, bool):
            raise ModelingError("stack_track_spec_allows_target_synthesis_invalid")
        if track != "target":
            if allows_target_synthesis:
                raise ModelingError(f"stack_track_spec_target_synthesis_requires_target_track:{track}")
            if readiness & SYNTHESIS_READINESS_CLASSES:
                raise ModelingError(f"stack_track_spec_non_target_forbids_synthesis_readiness:{sorted(readiness)}")
        if allows_target_synthesis and optimization_mode != "modeling":
            raise ModelingError("stack_track_spec_target_synthesis_requires_modeling_mode")
        if optimization_mode == "simulation" and (readiness & SYNTHESIS_READINESS_CLASSES):
            raise ModelingError(f"stack_track_spec_simulation_forbids_synthesis_readiness:{sorted(readiness)}")
        if track == "shipping" and any(item.state != "merged" for item in bindings):
            raise ModelingError("stack_track_spec_shipping_requires_merged_bindings_only")
        if track == "eager" and bindings:
            raise ModelingError("stack_track_spec_eager_forbids_active_bindings")
        active_bindings = bindings
        allowed_readiness = readiness
        digest = _sha256_payload({
            "stack_id": stack_id,
            "track": track,
            "optimization_mode": optimization_mode,
            "active_bindings": [item.to_dict() for item in bindings],
            "allowed_readiness": [item for item in sorted(readiness)],
            "allows_target_synthesis": allows_target_synthesis,
        })
        spec_digest = digest
        _StackTrackSpecFields.__init__(
            self,
            stack_id=stack_id, track=track, optimization_mode=optimization_mode,
            active_bindings=active_bindings, allowed_readiness=allowed_readiness,
            allows_target_synthesis=allows_target_synthesis, spec_digest=spec_digest,
        )

    def to_dict(self) -> JsonObject:
        return {
            "stack_id": self.stack_id,
            "track": self.track,
            "optimization_mode": self.optimization_mode,
            "active_bindings": [item.to_dict() for item in self.active_bindings],
            "allowed_readiness": [item for item in sorted(self.allowed_readiness)],
            "allows_target_synthesis": self.allows_target_synthesis,
            "spec_digest": self.spec_digest,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "optimization_mode": encode(self.optimization_mode),
            "active_bindings": encode(self.active_bindings),
            "allowed_readiness": encode(self.allowed_readiness),
            "allows_target_synthesis": encode(self.allows_target_synthesis),
            "spec_digest": encode(self.spec_digest),
        }


@dataclass(frozen=True, slots=True)
class _RecipeLoweringBindingFields:
    selector: str
    recipe_id: str
    options: StackPairs = ()
    phase: Slot[str] = EMPTY_SLOT
    min_query_tokens: Slot[int] = EMPTY_SLOT
    max_query_tokens: Slot[int] = EMPTY_SLOT
    collective_policy: StackPairs = ()


@dataclass(frozen=True, slots=True, init=False)
class RecipeLoweringBinding(_RecipeLoweringBindingFields):
    """Typed single lowering binding carrying selector, recipe, phase/token domain, and collective policy."""

    def __init__(
        self,
        selector: str,
        recipe_id: str,
        options: StackPairs = (),
        phase: Slot[str] = EMPTY_SLOT,
        min_query_tokens: Slot[int] = EMPTY_SLOT,
        max_query_tokens: Slot[int] = EMPTY_SLOT,
        collective_policy: StackPairs = (),
    ) -> None:
        selector = _req_str(selector, "lowering_binding_selector_required")
        recipe_id = _req_str(recipe_id, "lowering_binding_recipe_id_required")
        options = _freeze_pairs(options, "lowering_binding_options_invalid")
        if phase.present:
            ph = phase.value.strip().lower()
            if not ph:
                raise ModelingError("lowering_binding_phase_empty")
            phase = Slot.of(ph)
        if min_query_tokens.present and (
            isinstance(min_query_tokens.value, bool)
            or not isinstance(min_query_tokens.value, int)
            or min_query_tokens.value < 1
        ):
            raise ModelingError(f"lowering_binding_min_query_tokens_invalid:{min_query_tokens.value!r}")
        if max_query_tokens.present and (
            isinstance(max_query_tokens.value, bool)
            or not isinstance(max_query_tokens.value, int)
            or max_query_tokens.value < 1
        ):
            raise ModelingError(f"lowering_binding_max_query_tokens_invalid:{max_query_tokens.value!r}")
        if (
            min_query_tokens.present
            and max_query_tokens.present
            and min_query_tokens.value > max_query_tokens.value
        ):
            raise ModelingError(
                f"lowering_binding_query_token_bounds_inverted:{min_query_tokens.value}>{max_query_tokens.value}"
            )
        collective_policy = _freeze_pairs(collective_policy, "lowering_binding_collective_policy_invalid")
        _RecipeLoweringBindingFields.__init__(
            self,
            selector=selector, recipe_id=recipe_id, options=options, phase=phase,
            min_query_tokens=min_query_tokens, max_query_tokens=max_query_tokens,
            collective_policy=collective_policy,
        )

    def has_domain_predicate(self) -> bool:
        return (
            self.phase.present
            or self.min_query_tokens.present
            or self.max_query_tokens.present
        )

    def to_dict(self) -> JsonObject:
        return {
            "selector": self.selector,
            "recipe_id": self.recipe_id,
            "options": [[k, project_json(v)] for k, v in self.options],
            "phase": slot_wire_value(self.phase),
            "min_query_tokens": slot_wire_value(self.min_query_tokens),
            "max_query_tokens": slot_wire_value(self.max_query_tokens),
            "collective_policy": [[k, project_json(v)] for k, v in self.collective_policy],
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


def compile_selector_lowering_policy(
    entries: Sequence[tuple[RecipeLoweringBinding, Mapping[str, JsonValue]]],
) -> str | JsonObject:
    """Compile typed ``RecipeLoweringBinding`` entries for one selector into a lowering policy."""
    def _leaf(recipe_id: str, opts: Mapping[str, JsonValue]) -> str | JsonObject:
        return {"implementation": recipe_id, "options": dict(opts)} if opts else recipe_id

    if len(entries) == 1 and not entries[0][0].has_domain_predicate():
        binding, valid_opts = entries[0]
        return _leaf(binding.recipe_id, valid_opts)
    cases: list[JsonValue] = []
    for binding, valid_opts in entries:
        domain: JsonObject = {}
        if binding.phase.present:
            domain["phases"] = [binding.phase.value]
        if binding.min_query_tokens.present:
            domain["min_query_tokens"] = {"min": binding.min_query_tokens.value}
        if binding.max_query_tokens.present:
            domain["max_query_tokens"] = {"max": binding.max_query_tokens.value}
        cases.append({"domain": domain, "binding": _leaf(binding.recipe_id, valid_opts)})
    return {"cases": cases, "otherwise": "analytical"}


@dataclass(frozen=True, slots=True)
class _StackLoweringPlanFields:
    stack_id: str
    track: StackTrack
    recipe_bindings: tuple[RecipeLoweringBinding, ...] = ()
    lowering_passes: tuple[str, ...] = ()
    allowed_rewrite_classes: frozenset[KernelReadiness] = frozenset({"shipping"})
    allowed_rewrite_tracks: tuple[RewriteTrack, ...] = ("config",)
    allowed_framework_rewrites: tuple[FrameworkRewriteKind, ...] = ()
    scheduling: SchedulingContract = field(default_factory=SchedulingContract)
    tensor_layouts: tuple[tuple[str, str, str], ...] = ()
    binding_origins: tuple[tuple[str, str], ...] = ()
    collective_policy: StackPairs = ()
    plan_digest: str = ""
    track_spec: Slot[StackTrackSpec] = EMPTY_SLOT


_DEFAULT_SCHEDULING = SchedulingContract()


@dataclass(frozen=True, slots=True, init=False)
class StackLoweringPlan(_StackLoweringPlanFields):
    """Frozen effective lowering and scheduling directives injected into Core PredictionSpine."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        recipe_bindings: tuple[RecipeLoweringBinding, ...] = (),
        lowering_passes: tuple[str, ...] = (),
        allowed_rewrite_classes: frozenset[KernelReadiness] = frozenset({"shipping"}),
        allowed_rewrite_tracks: tuple[RewriteTrack, ...] = ("config",),
        allowed_framework_rewrites: tuple[FrameworkRewriteKind, ...] = (),
        scheduling: SchedulingContract = _DEFAULT_SCHEDULING,
        tensor_layouts: tuple[tuple[str, str, str], ...] = (),
        binding_origins: tuple[tuple[str, str], ...] = (),
        collective_policy: StackPairs = (),
        plan_digest: str = "",
        track_spec: Slot[StackTrackSpec] = EMPTY_SLOT,
    ) -> None:
        stack_id = _req_str(stack_id, "lowering_plan_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"lowering_plan_track_invalid:{track!r}")
        readiness = frozenset(allowed_rewrite_classes)
        if not readiness or any(item not in KERNEL_READINESS_VALUES for item in readiness):
            raise ModelingError(f"lowering_plan_rewrite_classes_invalid:{sorted(readiness)!r}")
        tracks = tuple(allowed_rewrite_tracks)
        if any(item not in REWRITE_TRACKS for item in tracks):
            raise ModelingError(f"lowering_plan_rewrite_tracks_invalid:{tracks!r}")
        fw_rewrites = tuple(allowed_framework_rewrites)
        if any(item not in FRAMEWORK_REWRITE_KINDS for item in fw_rewrites):
            raise ModelingError(f"lowering_plan_framework_rewrites_invalid:{fw_rewrites!r}")
        if "kernel_new" in tracks and "synthesized_target" not in readiness:
            raise ModelingError("lowering_plan_kernel_new_requires_synthesized_target_readiness")
        if "kernel_tune" in tracks and "tiler_extension" not in readiness:
            raise ModelingError("lowering_plan_kernel_tune_requires_tiler_extension_readiness")
        if not isinstance(scheduling, SchedulingContract):
            raise ModelingError("lowering_plan_scheduling_invalid")
        if track_spec.present:
            if not isinstance(track_spec.value, StackTrackSpec):
                raise ModelingError("lowering_plan_track_spec_invalid")
            if track_spec.value.stack_id != stack_id:
                raise ModelingError("lowering_plan_track_spec_stack_id_mismatch")
            if track_spec.value.track != track:
                raise ModelingError("lowering_plan_track_spec_track_mismatch")
            if not readiness.issubset(track_spec.value.allowed_readiness):
                raise ModelingError("lowering_plan_readiness_exceeds_track_spec")
            if not track_spec.value.allows_target_synthesis and (set(tracks) & {"kernel_new", "kernel_tune"}):
                raise ModelingError("lowering_plan_synthesis_track_forbidden_by_track_spec")
        bindings_list: list[RecipeLoweringBinding] = []
        for entry in recipe_bindings:
            if not isinstance(entry, RecipeLoweringBinding):
                raise ModelingError(f"lowering_plan_recipe_binding_type_invalid:{type(entry).__name__}")
            bindings_list.append(entry)
        bindings = tuple(bindings_list)
        coll_policy = _freeze_pairs(collective_policy, "lowering_plan_collective_policy_invalid")
        recipe_bindings = bindings
        lowering_passes = tuple(str(p) for p in lowering_passes)
        allowed_rewrite_classes = readiness
        allowed_rewrite_tracks = tracks
        allowed_framework_rewrites = fw_rewrites
        tensor_layouts = tuple((str(a), str(b), str(c)) for a, b, c in tensor_layouts)
        binding_origins = tuple((str(k), str(v)) for k, v in binding_origins)
        collective_policy = coll_policy
        payload: JsonObject = {
            "stack_id": stack_id,
            "track": track,
            "recipe_bindings": [b.to_dict() for b in bindings],
            "lowering_passes": list(lowering_passes),
            "allowed_rewrite_classes": [item for item in sorted(readiness)],
            "allowed_rewrite_tracks": list(tracks),
            "allowed_framework_rewrites": list(fw_rewrites),
            "scheduling": project_json(scheduling),
            "tensor_layouts": [list(x) for x in tensor_layouts],
            "binding_origins": [list(x) for x in binding_origins],
            "collective_policy": [[k, project_json(v)] for k, v in coll_policy],
        }
        if track_spec.present:
            payload["track_spec_digest"] = track_spec.value.spec_digest
        plan_digest = _sha256_payload(payload)
        _StackLoweringPlanFields.__init__(
            self,
            stack_id=stack_id, track=track, recipe_bindings=recipe_bindings,
            lowering_passes=lowering_passes, allowed_rewrite_classes=allowed_rewrite_classes,
            allowed_rewrite_tracks=allowed_rewrite_tracks,
            allowed_framework_rewrites=allowed_framework_rewrites, scheduling=scheduling,
            tensor_layouts=tensor_layouts, binding_origins=binding_origins,
            collective_policy=collective_policy, plan_digest=plan_digest, track_spec=track_spec,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "recipe_bindings": encode(self.recipe_bindings),
            "lowering_passes": encode(self.lowering_passes),
            "allowed_rewrite_classes": encode(self.allowed_rewrite_classes),
            "allowed_rewrite_tracks": encode(self.allowed_rewrite_tracks),
            "allowed_framework_rewrites": encode(self.allowed_framework_rewrites),
            "scheduling": encode(self.scheduling),
            "tensor_layouts": encode(self.tensor_layouts),
            "binding_origins": encode(self.binding_origins),
            "collective_policy": encode(self.collective_policy),
            "plan_digest": encode(self.plan_digest),
            "track_spec": encode(self.track_spec),
        }


eval_capability_predicate = _eval_capability_predicate
