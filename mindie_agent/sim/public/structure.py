# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile one step for the typed SDK and profiler structure projections."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, TypeGuard, Unpack, get_args

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_graph import build_structure_graph
from mindie_agent.sim.prediction.structure_scan import scan_structure
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json
from mindie_agent.sim.schema.json_wire import PlainJsonValue, project_json
from mindie_agent.sim.schema.step import (
    CaseInput,
    Phase,
    Scope,
    StepRequest,
    StructureRequest,
)

from .api_support import compile_origin_step, model_structure_inputs

if TYPE_CHECKING:
    from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.prediction.structure_graph import _LegacyRecord, _LegacyValue
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.structure.physical import _IndexValue

    from .api_support import _StructureInputs


class _GeometryOptions(TypedDict, total=False):
    admission_mode: SimulationAdmissionMode
    context: int
    sequences: int | tuple[int, ...]
    scope: Scope
    source: Mapping[str, PlainJsonValue] | None
    expand_calls: bool
    apply_body_defaults: bool
    replicas: Sequence[int] | None
    draft_prepare: bool
    media_tokens_per_sequence: int | None


class _StructureGeometry(_GeometryOptions):
    phase: Phase
    tokens: int


class _StructureArgs(argparse.Namespace):
    admission_mode: SimulationAdmissionMode
    case: Path
    phase: Phase
    tokens: int
    context: int
    sequences: int
    scope: Scope
    media_tokens_per_sequence: int | None
    replicas: list[int] | None
    draft_prepare: bool
    apply_body_defaults: bool
    expand_calls: bool
    output: Path | None

MAX_CASE_BYTES = 50 * 1024 * 1024


def _compile_structure_step(case: Case, step: StepRequest) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    _, _, logical, plan = compile_origin_step(case, step)
    return logical, plan


def export_structure(
    case: CaseInput, *, phase: Phase, tokens: int, context: int = 0, sequences: int | tuple[int, ...] = 1,
    scope: Scope = "model", source: Mapping[str, PlainJsonValue] | None = None,
    expand_calls: bool = True, apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    native_evidence: bool = False, draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _LegacyRecord:
    """Export the first independent DP cohort as the mindie-model-structure/1 wire.

    The typed SDK projects mindie-sim.canonical-structure/1 from the same untimed compilation.
    ``case`` is the same complete declared case accepted by ``target_graphs_logical``.
    The optional source carries caller provenance and the compiler admission decision.
    It does not change ``graph_id``.
    Nodes describe declared work; a profiler must separately bind observed events.
    ``replicas`` projects serialization only, after the complete cohort frontend
    has bound peer traffic. It never changes the case or the cost-model workload.
    """
    graphs, options = _compile_structure_inputs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        source=source, expand_calls=expand_calls, apply_body_defaults=apply_body_defaults,
        replicas=replicas, draft_prepare=draft_prepare, media_tokens_per_sequence=media_tokens_per_sequence,
        admission_mode=admission_mode,
    )
    return build_structure_graph(graphs, native_evidence=native_evidence, **options)


def _compile_structure_inputs(
    case: CaseInput, *, phase: Phase, tokens: int, context: int = 0, sequences: int | tuple[int, ...] = 1,
    scope: Scope = "model", source: Mapping[str, PlainJsonValue] | None = None,
    expand_calls: bool = True, apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _StructureInputs:
    if not apply_body_defaults and scope == "body":
        raise ModelingError("canonical_structure_body_default_override_unavailable")
    if not isinstance(draft_prepare, bool):
        raise ValueError("structure_draft_prepare_must_be_bool")
    step = StepRequest(phase, tokens, context, sequences, scope, draft_prepare=draft_prepare, admission_mode=admission_mode,
                       media_tokens_per_sequence=EMPTY_SLOT if media_tokens_per_sequence is None else Slot.of(media_tokens_per_sequence))
    spine, _, _, plan = compile_origin_step(parse_case(case), step)
    source_record: Slot[FrozenJsonMapping] = EMPTY_SLOT
    if source is not None:
        envelope = plan.execution_envelope.value
        frozen_source = freeze_json(project_json({
            **source, "admission_mode": envelope.admission_mode.value,
            "provenance_tier": envelope.provenance_tier.value,
        }))
        if not isinstance(frozen_source, FrozenJsonMapping):
            raise ModelingError("structure_source_must_be_mapping")
        source_record = Slot.of(frozen_source)
    request = StructureRequest(
        step, Slot.of(tuple(replicas)) if replicas is not None else EMPTY_SLOT, expand_calls,
        source=source_record,
    )
    return model_structure_inputs(spine.case, plan, request)


def structure_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Share one CLI contract between execution and schema discovery."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Export shared model and operator structure without executing a cost model.",
    )
    parser.add_argument(
        "--admission-mode", type=SimulationAdmissionMode,
        choices=(SimulationAdmissionMode.CERTIFIED_SHIPPING, SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE),
        default=SimulationAdmissionMode.CERTIFIED_SHIPPING,
        help="require sealed shipping evidence or explicitly request an uncertified structural probe",
    )
    parser.add_argument("case", type=Path)
    phase_choices: tuple[Phase, ...] = get_args(Phase)
    parser.add_argument("--phase", required=True, choices=phase_choices)
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--sequences", type=int, default=1)
    parser.add_argument("--scope", choices=("body", "model"), default="model")
    parser.add_argument("--media-tokens-per-sequence", type=int, default=None)
    parser.add_argument("--replicas", type=int, nargs="+",
                        help="Serialize these DP replicas after full-cohort traffic binding")
    parser.add_argument("--draft-prepare", action="store_true",
                        help="Include declared draft cache preparation after model prefill")
    parser.add_argument("--no-body-defaults", dest="apply_body_defaults", action="store_false")
    parser.add_argument("--no-expand-calls", dest="expand_calls", action="store_false")
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = structure_parser()
    args = _StructureArgs()
    parser.parse_args(argv, namespace=args)
    with args.case.open("rb") as handle:
        content = handle.read(MAX_CASE_BYTES + 1)
    if len(content) > MAX_CASE_BYTES:
        parser.error("case metadata exceeds 50 MiB")
    case: CaseInput = json.loads(content)
    result = export_structure(
        case, phase=args.phase, tokens=args.tokens,
        context=args.context, sequences=args.sequences, scope=args.scope,
        media_tokens_per_sequence=args.media_tokens_per_sequence,
        expand_calls=args.expand_calls, apply_body_defaults=args.apply_body_defaults,
        replicas=args.replicas, draft_prepare=args.draft_prepare,
        admission_mode=args.admission_mode,
        source={"kind": "case_file", "sha256": sha256(content).hexdigest()},
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def export_structure_index(case: CaseInput, **geometry: Unpack[_StructureGeometry]) -> dict[str, _IndexValue]:
    from mindie_agent.sim.structure.physical import project_structure_index

    graphs, options = _compile_structure_inputs(case, **geometry)

    def scan(consume: Callable[[str, Mapping[str, PlainJsonValue]], None]) -> dict[str, PlainJsonValue]:
        def consume_wire_row(key: str, row: Mapping[str, _LegacyValue]) -> None:
            # The scanner serializes each structure row before passing it to the sink.
            # Structure rows are built as plain JSON dictionaries.
            if not _is_wire_record(row):
                raise ModelingError("structure_index_record_must_be_plain_json")
            consume(key, row)

        return scan_structure(graphs, options, consume_wire_row)

    return project_structure_index(scan)


def _is_wire_record(row: Mapping[str, _LegacyValue]) -> TypeGuard[Mapping[str, PlainJsonValue]]:
    return all(_is_wire_value(value) for value in row.values())


def _is_wire_value(value: _LegacyValue) -> TypeGuard[PlainJsonValue]:
    match value:
        case dict():
            fields: Mapping[str, _LegacyValue] = value
            return _is_wire_record(fields)
        case list():
            items: Sequence[_LegacyValue] = value
            return all(_is_wire_value(item) for item in items)
        case None | bool() | int() | float() | str():
            return True
        case _:
            return False
