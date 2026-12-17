# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project admitted Sim occurrences into Profiler structure and replay checked cohorts."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode

from .case_bridge import StructureManifest

if TYPE_CHECKING:
    from mindie_agent.contracts.reconciliation import OccurrenceKey
    from mindie_agent.sim.frontend import FrontendCompiledStep
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.schema.json_wire import PlainJsonValue
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import StructureRequest

    from .case_bridge import CaseDocument, CohortIngress


_Seal: TypeAlias = Callable[[dict[str, "PlainJsonValue"]], str]


def _operator(node: LogicalOpNode) -> dict[str, PlainJsonValue]:
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.structure_graph import (
        _logical_node_structure_wire,
        _native_tensor_contract_logical,
    )
    from mindie_agent.sim.schema.json_wire import (
        plain_json_value,
        plain_structure_wire,
        project_json,
    )
    from mindie_agent.sim.schema.structure_contracts import comparison_scope, predicted_contract
    from mindie_agent.sim.schema.structure_native import StructureOperator
    from mindie_agent.sim.structure.export import project_structure

    raw = _logical_node_structure_wire(node)
    operator = StructureOperator.from_wire(raw)
    native = _native_tensor_contract_logical(node, raw)
    matched = predicted_contract(operator, native_tensor_contract=Slot.of(native) if native is not None else EMPTY_SLOT)
    return {
        "operator": project_structure(raw), "layer": node.layer_idx, "phase": node.role,
        "contract": plain_json_value(project_json(plain_structure_wire(matched.value))) if matched.present else None,
        "contract_scope": plain_json_value(project_json(plain_structure_wire(comparison_scope(operator)))),
    }


def _structure(case: Case, options: StructureRequest, seal: _Seal) -> StructureManifest:
    from mindie_agent.sim.frontend import build_logical_graph, compile_logical_step
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.structure_physical import node_physical
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    from .case_bridge import resolve_profiler_step

    request = options.step
    resolved = resolve_profiler_step(case, request)
    # Logical structure validation does not require an executable kernel ABI.
    compiled: Slot[FrontendCompiledStep] = (
        Slot.of(compile_logical_step(resolved, scope=request.scope)) if options.expand_calls else EMPTY_SLOT
    )
    graph = compiled.value.build_result if compiled.present else build_logical_graph(resolved, scope=request.scope)
    targets: dict[str, dict[str, PlainJsonValue]] = {}
    occurrences: dict[str, OccurrenceKey] = {}
    logical = {(r, op.op_id): op for r, ops in graph.nodes_by_rank for op in ops}
    if compiled.present:
        for rank, kernels in compiled.value.physical_plan.kernels_by_rank:
            for kernel in kernels:
                replica, stage, die, op_id = kernel.occurrence_key
                key = f"rank:{rank}/{op_id}"
                if key in targets:
                    raise ValueError(f"duplicate_structure_occurrence:{key}")
                # Expanded/fused launches cannot inherit a parent's whole-call tensor contract.
                node = None
                if kernel.source_logical_ids == (op_id,) and (replica, op_id) in logical:
                    node = logical[(replica, op_id)]
                targets[key] = {
                    "node_id": key, "op_id": op_id, "family": kernel.family, "replica": replica,
                    "stage": stage, "die": die, "stream_id": kernel.stream_id,
                    "symbol": kernel.abi_binding.aclnn_symbol or kernel.abi_binding.implementation_id,
                    "deps": [f"rank:{rank}/{dep}" for dep in dict.fromkeys((*kernel.data_deps, *kernel.control_deps), True)],
                    "source_logical_ids": list(kernel.source_logical_ids), "boundary": "kernel",
                    **node_physical(kernel),
                    **(_operator(node) if node is not None else {"event_matchable": False, "phase": request.phase}),
                }
                occurrences[key] = kernel.occurrence_key
    else:
        for (replica, op_id), node in logical.items():
            key = f"rank:{replica}/{op_id}"
            targets[key] = {
                "node_id": key, "op_id": op_id, "family": node.semantic_kind, "replica": replica,
                "stage": node.stage, "boundary": "semantic", "symbol": node.semantic_kind,
                "deps": [f"rank:{replica}/{dep}" for dep in dict.fromkeys((*node.data_deps, *node.control_deps), True)],
                **_operator(node),
            }
    replicas = tuple(sorted({r for r, _ in logical}))
    if options.replicas.present and options.replicas.value != replicas:
        raise ValueError("structure_replica_declaration_mismatch")
    execution: dict[str, PlainJsonValue] = {
        "phase": request.phase, "tokens": request.tokens, "context": request.context,
        "sequences": request.sequences if isinstance(request.sequences, int) else list(request.sequences),
        "scope": request.scope, "draft_prepare": request.draft_prepare, "expand_calls": compiled.present,
        "admission_mode": request.admission_mode.value, "replica_axis": "data_parallel",
        "replicas": list(replicas),
    }
    if request.media_tokens_per_sequence.present:
        execution["media_tokens_per_sequence"] = request.media_tokens_per_sequence.value
    payload: dict[str, PlainJsonValue] = {
        "schema_version": "mindie-model-structure/1", "model": case.model.name, "sku": case.machine.sku,
        "nodes": list(targets.values()), "execution": execution, "subgraphs": [],
        "spec_digest": resolved.spec_digest,
    }
    if compiled.present:
        payload["realized_execution_sha256"] = compiled.value.realized_execution_sha256
    source = plain_json_object(normalize_json_object(options.source.value)) if options.source.present else {}
    tier = (ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE if request.admission_mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
            else ProvenanceTier.SEALED_SIMULATION)
    source.update(admission_mode=request.admission_mode.value, provenance_tier=tier.value)
    graph_id = seal(payload)
    document = {**payload, "graph_id": graph_id, "source": source}
    return StructureManifest(graph_id, execution, document, compiled, targets, occurrences)


def project_profile_structure(
    case: Case, options: CaseDocument, *, seal: _Seal,
) -> dict[str, PlainJsonValue]:
    """Project a logical or physical graph with the caller's canonical wire digest."""
    from .case_bridge import decode_structure_request

    return _structure(case, decode_structure_request(case, options), seal).document


def compare_profile_cohorts(
    case: Case, mapping: CaseDocument, *, seal: _Seal,
) -> dict[str, PlainJsonValue]:
    """Regenerate identities before scoring any observed duration against the sealed plan."""
    from .case_bridge import decode_cohorts

    ingress = decode_cohorts(case, mapping, lambda request: _structure(case, request, seal))
    return _compare_cohorts(case, ingress)


def _compare_cohorts(case: Case, ingress: CohortIngress) -> dict[str, PlainJsonValue]:
    from mindie_agent.sim import cohort_accuracy as accuracy
    from mindie_agent.sim.frontend import evaluate_compiled_step
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.schema.json_wire import (
        normalize_json_object,
        plain_json_object,
        plain_json_value,
        project_json,
    )

    from .case_bridge import encode_cohort_outcome

    regenerated = ingress.manifest
    evaluated = evaluate_compiled_step(regenerated.compiled.value).evaluated_origin.value
    by_occurrence = {kernel.occurrence_key: kernel for kernel in evaluated.kernels}
    if len(by_occurrence) != len(evaluated.kernels) or by_occurrence.keys() != set(regenerated.occurrences.values()):
        raise ValueError("cohort_plan_receipt_occurrence_mismatch")
    windows: list[accuracy._ReportValue] = []
    counts: Counter[str] = Counter()
    matched: list[tuple[float, float]] = []
    priced: set[str] = set()
    failures = 0
    for window in ingress.windows:
        rows: list[accuracy._ReportValue] = []
        for cohort in window.cohorts:
            # Never use timings to choose among repeated layers of unequal cost.
            durations = {by_occurrence[regenerated.occurrences[key]].duration_ns for key in cohort.target_ids}
            duration_ms: Slot[float] = EMPTY_SLOT
            if len(durations) == 1:
                duration_ms = Slot.of(next(iter(durations)) / 1_000_000)
                priced.add(cohort.signature)
            else:
                failures += 1
            result = encode_cohort_outcome(cohort, duration_ms)
            counts[result.status] += 1
            if result.timings_us.present:
                matched.append(result.timings_us.value)
            rows.append(result.output)
        windows.append({**window.output, "cohorts": rows})
    verdict = accuracy.grade_law5(accuracy.TIER1_SINGLE_OP, () if failures else matched)
    return plain_json_object(normalize_json_object({
        "schema_version": accuracy.SCHEMA, "graph_id": regenerated.graph_id,
        "declared_execution": regenerated.execution, "structure_source": ingress.structure_source,
        "hardware_declaration": plain_json_value(project_json(case.machine.to_dict())),
        "declared_kernel_bindings": dict(case.runtime.kernels),
        "accuracy_policy": accuracy.accuracy_policy(), "windows": windows,
        "status_counts": dict(counts), "distinct_priced_programs": len(priced),
        "mapping_coverage": ingress.coverage,
        "law5": {
            "evidence": "matched_single_program_comparisons", "matched_cohorts": len(matched),
            "failed_predictions": failures, "passed": verdict is not None and verdict.passed and not failures,
            "verdict": plain_json_value(project_json(verdict)) if verdict is not None else None,
        },
    }))
