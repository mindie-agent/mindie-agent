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
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import FusionBoundaryDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.structure_native import WireValue

_AuditValue: TypeAlias = "WireValue | CaptureSegmentKey | None | Sequence[_AuditValue] | Mapping[str, _AuditValue]"
_ProgramOp: TypeAlias = LogicalOpNode | PhysicalKernelOp

CAPTURE_SEGMENT_FIELD = "capture_segment_key"


def _capture_split_tokens(op: _ProgramOp) -> tuple[str, ...]:
    """Return strong-typed split-matching identifiers with zero ``.recipe`` reads."""
    if isinstance(op, PhysicalKernelOp):
        abi = op.abi_binding
        return tuple(tok for tok in (op.family, abi.implementation_id, abi.abi_id, abi.aclnn_symbol) if tok)
    lowering = op.execution.lowering
    family = lowering.semantic_family.value.value if lowering.semantic_family.present else op.semantic_kind
    raw = (
        family,
        lowering.implementation.value_or(""),
        lowering.kernel.value.value if lowering.kernel.present else "",
        lowering.native_kind.value.value if lowering.native_kind.present else "",
        lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else "",
        lowering.caller.value_or(""),
        lowering.native_call.value.caller.value_or("") if lowering.native_call.present else "",
        op.capture.value.capture_split_source.value.family.value
        if (op.capture.present and op.capture.value.capture_split_source.present) else "",
    )
    return tuple(tok for tok in raw if tok)


def capture_segment_key(op: _ProgramOp) -> CaptureSegmentKey | None:
    """Read a capture assignment directly from typed ``PhysicalCaptureDeclaration``."""
    if isinstance(op, PhysicalKernelOp) or not op.capture.present:
        return None
    capture = op.capture.value
    if capture.segment.present:
        return capture.segment.value
    seg = capture.segment_ordinal
    if type(seg) is int and seg != 0:
        return CaptureSegmentKey("body", "body", seg)
    if isinstance(seg, str) and seg:
        return (
            CaptureSegmentKey("body", "body", int(seg)) if seg.isdecimal()
            else CaptureSegmentKey("body", seg, 0)
        )
    return None


def _op_phase(op: _ProgramOp) -> str:
    return op.role if isinstance(op, LogicalOpNode) else ""


def capture_partition(
    ops: Iterable[_ProgramOp],
    runtime: Software,
    replay_scope: str | None = None,
) -> dict[str, tuple[bool, CaptureSegmentKey]] | None:
    """Predict the capture split before transforms run."""
    if replay_scope in {"none", "full"} or str(runtime.graph_mode).lower() in {"none", "off", "eager", "disabled"}:
        return None
    items = tuple(ops)
    phases = {p for op in items if (p := _op_phase(op))}
    if replay_scope is None:
        if (str(runtime.graph_capture_mode) == "full"
                and not bool(runtime.invalid_full_modes) and phases <= {"decode"}):
            return None
        if not (phases <= {"decode"} or str(runtime.mixed_mode) not in {"none", "off"}):
            return None
        if not tuple(runtime.piecewise_capture_keys):
            return None
    split = set(runtime.splitting_ops.value) if runtime.splitting_ops.present else {
        "attention", "attention_qk", "attention_pv", "attention_softmax", "attention_merge",
    }
    state: dict[str, tuple[bool, CaptureSegmentKey]] = {}
    segment, last_stage, last_captured = 0, None, False
    for op in items:
        stage, op_id = (op.occurrence_key[1], op.occurrence_key[3]) if isinstance(op, PhysicalKernelOp) else (op.stage, op.op_id)
        captured = bool(replay_scope == "full" or split.isdisjoint(_capture_split_tokens(op)))
        if stage != last_stage or captured != last_captured:
            segment += 1
        state[op_id] = (captured, CaptureSegmentKey("body", "body", segment))
        last_stage, last_captured = stage, captured
    return state


def _boundary(op: LogicalOpNode) -> FusionBoundaryDeclaration | None:
    fusion = op.execution.fusion
    boundary = fusion.transform_boundary if fusion.transform_boundary.present else fusion.fusion_boundary
    return boundary.value if boundary.present else None


def input_ports(op: _ProgramOp) -> tuple[dict[str, str], ...]:
    """Project positional producer ports for the submission boundary."""
    if isinstance(op, PhysicalKernelOp):
        return tuple(
            {"op": port.producer_op_id, "output": port.producer_port_name}
            for port in op.input_ports
            if port.producer_op_id and port.producer_port_name
        )
    if op.ports.input_bindings.present:
        return tuple(
            {"op": binding.producer.value, "output": binding.port.value}
            for binding in op.ports.input_bindings.value
        )
    if op.input_producers:
        return tuple({"op": prod, "output": port} for _, prod, port in op.input_producers)
    return ()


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


def nested_boundary(op: _ProgramOp) -> dict[str, _AuditValue]:
    if isinstance(op, PhysicalKernelOp):
        return {"replaced_occurrences": op.source_logical_ids} if len(op.source_logical_ids) > 1 else {}
    boundary = _boundary(op)
    if boundary is None:
        return {}
    return {
        "replaced_occurrences": boundary.replaced_occurrences,
        "external_outputs": boundary.external_outputs,
        **({"implementation": boundary.implementation.value} if boundary.implementation.present else {}),
        **({"native": boundary.native.value.value} if boundary.native.present else {}),
    }


def add_input_ports(op: LogicalOpNode, entries: Iterable[Mapping[str, str]]) -> LogicalOpNode:
    """Attach named output ports to the consumer's positional bindings."""
    existing = op.ports.input_bindings.value_or(())
    merged: dict[PortBindingRecord, None] = {binding: None for binding in existing}
    for entry in entries:
        if entry:
            merged[PortBindingRecord(NodeId(entry["op"]), PortName(entry["output"]))] = None
    bindings = tuple(merged)
    if bindings == existing:
        return op
    return replace(op, ports=replace(op.ports, input_bindings=Slot.of(bindings)))
