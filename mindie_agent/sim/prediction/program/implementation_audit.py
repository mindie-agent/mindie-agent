# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capture partitioning and structural implementation audit records.

[Role] Describe capture, fusion and value boundaries, ports and provenance.
[Invariants] Audit records retain occurrence identity as structural annotations.
  Capture, fusion and overlap are independent dimensions.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Read typed operator contracts and project wire audit records.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TypeAlias

from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import FusionBoundaryDeclaration
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import FieldDisposition, OpSpec
from mindie_agent.sim.schema.structure_native import WireValue

_AuditValue: TypeAlias = "WireValue | CaptureSegmentKey | None | Sequence[_AuditValue] | Mapping[str, _AuditValue]"


CAPTURE_SEGMENT_FIELD = "capture_segment_key"
LEGACY_CAPTURE_ORDINAL = "graph_segment"


def capture_segment_key(op: OpSpec) -> CaptureSegmentKey | None:
    """Read a capture assignment, adapting legacy ordinals at the boundary."""
    if op.capture.present:
        capture = op.capture_replay
        if capture.segment.present:
            return capture.segment.value
        segment_ordinal = capture.segment_ordinal
        if type(segment_ordinal) is int and segment_ordinal != 0:
            return CaptureSegmentKey("body", "body", segment_ordinal)
        if isinstance(segment_ordinal, str) and segment_ordinal:
            return (CaptureSegmentKey("body", "body", int(segment_ordinal)) if segment_ordinal.isdecimal()
                    else CaptureSegmentKey("body", segment_ordinal, 0))
        return None
    return None


def capture_partition(
    ops: Iterable[OpSpec],
    runtime: Software,
    replay_scope: str | None = None,
) -> dict[str, tuple[bool, CaptureSegmentKey]] | None:
    """Predict the capture split before transforms run.

    ``GraphPolicy.apply`` normally runs after generic fusion.  The transforms
    need the same split rule now so a split (eager) family is not folded into
    a captured neighbour and then relabelled as a fused captured node.
    """
    if replay_scope == "none":
        return None
    if replay_scope == "full":
        return None
    mode = str(runtime.graph_mode).lower()
    if mode in {"none", "off", "eager", "disabled"}:
        return None
    phases = {op.phase for op in ops if op.phase}
    if replay_scope is None:
        full = (str(runtime.graph_capture_mode) == "full"
                and not bool(runtime.invalid_full_modes)
                and phases <= {"decode"})
        if full:
            return None
        if not (phases <= {"decode"}
                or str(runtime.mixed_mode) not in {"none", "off"}):
            return None
        if not tuple(runtime.piecewise_capture_keys):
            return None
    splitting_ops = runtime.splitting_ops
    split = set(splitting_ops.value) if splitting_ops.present else {
        "attention", "attention_qk", "attention_pv", "attention_softmax",
        "attention_merge",
    }
    state, segment, last_stage, last_captured = {}, 0, None, False
    for op in ops:
        captured = bool(replay_scope == "full"
                        or (op.family not in split and op.recipe not in split))
        if op.stage != last_stage or captured != last_captured:
            segment += 1
        state[op.op_id] = (captured, CaptureSegmentKey("body", "body", segment))
        last_stage, last_captured = op.stage, captured
    return state


def capture_fusion_overlap(
    ops: Sequence[OpSpec],
    *,
    kind: str,
) -> dict[str, dict[str, _AuditValue]]:
    """Keep capture, fusion and overlap as separate declared dimensions."""
    captured = tuple(op.capture_replay.graph_captured for op in ops)
    common_captured: str | bool | None = "mixed"
    if captured and all(value == captured[0] for value in captured):
        common_captured = captured[0].value if captured[0].present else None

    streams = sorted({op.stream or "main" for op in ops})
    keys = tuple(capture_segment_key(op) for op in ops)
    segment = keys[0] if keys and all(key == keys[0] for key in keys) else "mixed"
    # The existing fusion report carries an ordinal alongside the typed key.
    ordinal = segment.local_segment_ordinal if isinstance(segment, CaptureSegmentKey) else segment
    return {
        "capture": {
            "graph_captured": common_captured,
            "capture_segment_key": segment,
            "graph_segment": ordinal,
            "declared": any(value.present for value in captured),
        },
        "fusion": {"kind": kind, "members": len(ops),
                   "member_occurrences": tuple(op.op_id for op in ops)},
        "overlap": {
            "streams": tuple(streams),
            "cross_stream": len(streams) > 1,
            "declared_concurrency": "not_implied_by_fusion",
        },
    }


def _boundary(op: OpSpec) -> FusionBoundaryDeclaration | None:
    fusion = op.execution.fusion
    boundary = fusion.transform_boundary if fusion.transform_boundary.present else fusion.fusion_boundary
    return boundary.value if boundary.present else None


def input_ports(op: OpSpec) -> tuple[dict[str, str], ...]:
    """Project positional producer ports for the submission boundary."""
    return tuple({"op": binding.producer.value, "output": binding.port.value}
                 for binding in op.ports.input_bindings.value_or(()))


def _audit_outputs(op: OpSpec) -> tuple[tuple[Mapping[str, WireValue], bool], ...]:
    """Project the typed retained ports of a contracted occurrence."""
    return tuple((
        {
            "output": port.port_id.value, "value_id": port.value_id.value,
            "dtype": port.dtype.value, "shape": port.shape, "layout": port.layout,
            "public": port.public,
            **({"declared_bytes": port.storage_bytes.value} if port.storage_bytes.present else {}),
        },
        False,
    ) for port in op.ports.retained_ports.value_or(()))


def append_audit(
    wire_fields: dict[str, _AuditValue],
    *,
    kind: str,
    op_id: str,
    boundary: Mapping[str, _AuditValue] | None = None,
    ports: Iterable[Mapping[str, str]] = (),
    layer: int | None = None,
    stage: int | None = None,
    block: _AuditValue = None,
    role: _AuditValue = None,
) -> None:
    """Append/replace one audit record without adding a physical axis."""
    previous = wire_fields.get("fused_origin_scopes")
    origins: list[_AuditValue] = []
    if isinstance(previous, (list, tuple)):
        for item in previous:
            if not isinstance(item, Mapping):
                raise ModelingError("operator_audit_expected_record")
            if (item.get("kind"), item.get("op_id")) != (kind, op_id):
                origins.append(item)
    elif previous:
        raise ModelingError("operator_audit_expected_sequence")
    record: JsonObject = {
        "op_id": op_id, "kind": kind, "layer": project_json(layer),
        "stage": project_json(stage), "block": project_json(block), "role": project_json(role),
    }
    if boundary is not None:
        record["boundary"] = project_json(boundary)
    port_entries = [project_json(port) for port in ports]
    if port_entries:
        record["ports"] = port_entries
    origins.append(record)
    wire_fields["fused_origin_scopes"] = origins


def field_disposition(field: str, action: str, source: str = "", detail: str = "") -> JsonObject:
    """Validate and freeze one preserve/rewrite/consume decision."""
    return FieldDisposition(field, action, source, detail).to_dict()


def replaced_occurrences(*ops: OpSpec) -> tuple[str, ...]:
    """Flatten nested contractions into an ordered set of source occurrences."""
    members: dict[str, None] = {}
    for op in ops:
        for occurrence in op.contraction_source_ids or (op.op_id,):
            members[occurrence] = None
    return tuple(members)


def nested_boundary(op: OpSpec) -> dict[str, _AuditValue]:
    boundary = _boundary(op)
    if boundary is None:
        return {}
    return {
        "replaced_occurrences": boundary.replaced_occurrences,
        "external_outputs": boundary.external_outputs,
        **({"implementation": boundary.implementation.value} if boundary.implementation.present else {}),
        **({"native": boundary.native.value.value} if boundary.native.present else {}),
    }


def member_contracts(ops: Iterable[OpSpec]) -> tuple[JsonObject, ...]:
    """Project each replaced member's typed execution contract."""
    return tuple(op.semantic_projection() for op in ops)


def add_input_ports(op: OpSpec, entries: Iterable[Mapping[str, str]]) -> OpSpec:
    """Attach named output ports to the consumer's positional bindings."""
    existing = op.ports.input_bindings.value_or(())
    merged: dict[PortBindingRecord, None] = {binding: None for binding in existing}
    for entry in entries:
        if entry:
            merged[PortBindingRecord(NodeId(entry["op"]), PortName(entry["output"]))] = None
    bindings = tuple(merged)
    if bindings == existing:
        return op
    return op.with_ports(replace(op.ports, input_bindings=Slot.of(bindings)))
