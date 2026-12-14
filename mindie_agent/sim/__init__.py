# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Extensible mechanism simulator.

[Role] Publish the single prediction engine and neutral input contracts.
[Invariants] Simulation, primitive calibration and validation are independent.
[Timeouts & Locks] Imports perform no hardware access or file writes.
[Side-Effect Policy] Pure declarations.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import cache
from types import ModuleType
from typing import TYPE_CHECKING, Literal, Protocol

from .prediction import execution as _prediction_execution

if TYPE_CHECKING:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode

    from .custom_hardware import _HardwareValue
    from .ir.total_values import Slot
    from .primitives.schema import PrimitiveTable
    from .schema.case import Case
    from .schema.step import StepRequest
    from .schema.workload import IterationPlan


def _admit_prediction(
    case: Case, request: StepRequest | Mapping[int, IterationPlan], /, *,
    mode: SimulationAdmissionMode, table: PrimitiveTable | Literal[False] | None,
    resource_fusion: bool, captures: frozenset[str] = frozenset(),
) -> Slot[_prediction_execution.AdmissionIdentity]:
    from .hub.spine import CanonicalOriginSpine
    from .ir.total_values import EMPTY_SLOT, Slot
    from .schema.step import StepRequest

    primitives = EMPTY_SLOT if table is None or table is False else Slot.of(table)
    spine = CanonicalOriginSpine(case, primitive_table=primitives, resource_fusion=resource_fusion)
    if isinstance(request, StepRequest):
        spine.admit_step_request(request, captures)
        return EMPTY_SLOT
    admitted = spine.admit_serving_iteration(request, mode)
    if not admitted.present:
        return EMPTY_SLOT
    result = admitted.value
    return Slot.of((result.admission_mode.value, result.provenance_tier.value, result.ledger_sha256))


_prediction_execution.admit_prediction = _admit_prediction

__all__ = [
    '__version__',
    'observations',
    'evaluate_origin',
    'CapabilityGap',
    'UnmodeledCapabilityError',
    'predict',
    'predict_pd',
    'graph_costs',
    'operator_costs',
    'target_graphs',
    'target_operators',
    'parse_case',
    'study',
    'call_costs',
    'build_call',
    'compose_case',
    'resolve_hardware_sku',
    'derive_hardware_sku',
    'EfficiencyCurve',
    'customize_model_spec',
    'HARDWARE_ARCHETYPE_TEMPLATES',
    'export_hardware_sku_template',
    'build_custom_hardware_machine',
    'register_custom_hardware_sku',
    'unregister_custom_hardware_sku',
    'clear_custom_hardware_skus',
    'list_custom_hardware_skus',
    'load_custom_hardware_skus_from_file',
    'resolve_custom_hardware_sku',
    'compose_custom_case',
    'analyze_network_efficiency',
    'analyze_operator_row',
    'scale_case_hardware',
    'solve_sla_sizing',
    'ep_group_exchange_volume',
    'ep_intra_node_volume',
    'standard_alltoall_volume',
    'analyze_shared_expert_overlap',
    'OffloadPolicy',
    'compute_speculative_accept_step',
    'enumerate_parallel_candidates',
    'sweep_topologies',
    'sweep_topology_grid',
    'sweep_topologies_iter',
    'sweep_topology_grid_iter',
    'reconstruct_sweep_summary',
    'solve_hardware_sla_throughput',
    'sweep_pd_disaggregation_ratios',
    'compute_pareto_frontier',
    'CORE_PROVIDER',
    'ENTRY_POINT_GROUP',
    'INTERFACE_VERSION',
    'ExecutionEnvironment',
    'Extension',
    'ExtensionContext',
    'ExtensionError',
    'Provider',
    'FormulaTensorSpec',
    'FormulaKernelSpec',
    'FormulaKernelEvaluation',
    'evaluate_formula_kernel',
    'simulate_formula_kernel',
    'bind_kernel_implementation',
    'model_target_ceiling',
    'load_extensions',
    'simulate_operator',
    'simulate_native_call',
    'simulate_cann_call',
    'simulate_graph',
    'simulate_model',
    'simulate_service',
    'Case',
    'Software',
    'Hardware',
    'Device',
    'Link',
    'ModelSpec',
    'LayerPlan',
    'RequestSpec',
    'WorkloadSpec',
    'SloSpec',
    'ParallelSpec',
    'ModelingError',
    'OptimizationMechanism',
    'register_optimization_mechanism',
    'list_optimization_mechanisms',
    'RuntimeStackProfile',
    'StackMechanismBinding',
    'register_runtime_stack',
    'load_runtime_stack_manifest',
    'compare_feature_tracks',
    'compare_modeling',
    'build_modeling_report',
    'evaluate_modeling',
    'MegaKernelFeasibilityProof',
    'ModelingReport',
]

_LAZY_SUBMODULES = ("api", "cohort_accuracy", "structure")
_LAZY_ALIASES: dict[str, str] = {}


class _NamedExport(Protocol):
    @property
    def __name__(self) -> str: ...


_Export = _NamedExport | ModuleType | str | Mapping[str, Mapping[str, "_HardwareValue"]]


def _load_export(name: str) -> _Export:
    """Resolve just the requested symbol to keep package imports lazy."""
    export: _Export
    match name:
        case "solve_sla_sizing":
            from .hub.spine import CanonicalOriginSpine

            export = CanonicalOriginSpine.solve_sla_sizing
        case "ep_group_exchange_volume":
            from .prediction.frontend.expert_parallelism import ep_group_exchange_volume

            export = ep_group_exchange_volume
        case "ep_intra_node_volume":
            from .prediction.frontend.expert_parallelism import ep_intra_node_volume

            export = ep_intra_node_volume
        case "standard_alltoall_volume":
            from .prediction.frontend.expert_parallelism import standard_alltoall_volume

            export = standard_alltoall_volume
        case "analyze_shared_expert_overlap":
            from .prediction.network.analysis import analyze_shared_expert_overlap

            export = analyze_shared_expert_overlap
        case "__version__":
            from .public.version import __version__

            export = __version__
        case "observations":
            import mindie_agent.sim.observations as loaded_module

            export = loaded_module
        case "evaluate_origin":
            from .public.sdk import evaluate_origin

            export = evaluate_origin
        case "CapabilityGap":
            from .public.errors import CapabilityGap

            export = CapabilityGap
        case "UnmodeledCapabilityError":
            from .public.errors import UnmodeledCapabilityError

            export = UnmodeledCapabilityError
        case "ExtensionError":
            from .public.errors import ExtensionError

            export = ExtensionError
        case "predict":
            from .prediction.api import predict

            export = predict
        case "predict_pd":
            from .prediction.disaggregated.serving import predict_pd

            export = predict_pd
        case "graph_costs" | "operator_costs":
            from .public.operator_replay import with_leaf_replay

            if name == "graph_costs":
                from .prediction.graph_analysis import graph_costs

                export = with_leaf_replay(graph_costs)
            else:
                from .prediction.operator_analysis import operator_costs

                export = with_leaf_replay(operator_costs)
        case "target_graphs":
            from .prediction.operator_analysis import target_graphs

            export = target_graphs
        case "target_operators":
            from .prediction.operator_analysis import target_operators

            export = target_operators
        case "parse_case":
            from .prediction.structure import parse_case

            export = parse_case
        case "study":
            from .study import study

            export = study
        case "call_costs":
            from .prediction.call_builders import call_costs

            export = call_costs
        case "build_call":
            from .prediction.call_builders import build_call

            export = build_call
        case "compose_case":
            from .compose import compose_case

            export = compose_case
        case "resolve_hardware_sku":
            from .compose import resolve_hardware_sku

            export = resolve_hardware_sku
        case "derive_hardware_sku":
            from .hardware_derivation import derive_hardware_sku

            export = derive_hardware_sku
        case "EfficiencyCurve":
            from .hardware_derivation import EfficiencyCurve

            export = EfficiencyCurve
        case "customize_model_spec":
            from .model_catalog import customize_model_spec

            export = customize_model_spec
        case "HARDWARE_ARCHETYPE_TEMPLATES":
            from .custom_hardware import HARDWARE_ARCHETYPE_TEMPLATES

            export = HARDWARE_ARCHETYPE_TEMPLATES
        case "export_hardware_sku_template":
            from .custom_hardware import export_hardware_sku_template

            export = export_hardware_sku_template
        case "build_custom_hardware_machine":
            from .custom_hardware import build_custom_hardware_machine

            export = build_custom_hardware_machine
        case "register_custom_hardware_sku":
            from .custom_hardware import register_custom_hardware_sku

            export = register_custom_hardware_sku
        case "unregister_custom_hardware_sku":
            from .custom_hardware import unregister_custom_hardware_sku

            export = unregister_custom_hardware_sku
        case "clear_custom_hardware_skus":
            from .custom_hardware import clear_custom_hardware_skus

            export = clear_custom_hardware_skus
        case "list_custom_hardware_skus":
            from .custom_hardware import list_custom_hardware_skus

            export = list_custom_hardware_skus
        case "load_custom_hardware_skus_from_file":
            from .custom_hardware import load_custom_hardware_skus_from_file

            export = load_custom_hardware_skus_from_file
        case "resolve_custom_hardware_sku":
            from .custom_hardware import resolve_custom_hardware_sku

            export = resolve_custom_hardware_sku
        case "compose_custom_case":
            import mindie_agent.sim.custom_hardware as compose_custom_case_module

            # Resolve the legacy name on its original module, including its AttributeError.
            compose_custom_case_source: ModuleType = compose_custom_case_module
            export = compose_custom_case_source.compose_custom_case
        case "analyze_network_efficiency":
            from .prediction.network.analysis import analyze_network_efficiency

            export = analyze_network_efficiency
        case "scale_case_hardware":
            from .prediction.network.analysis import scale_case_hardware

            export = scale_case_hardware
        case "analyze_operator_row":
            from .prediction.network.peaks import analyze_operator_row

            export = analyze_operator_row
        case "OffloadPolicy":
            from .prediction.offload import OffloadPolicy

            export = OffloadPolicy
        case "compute_speculative_accept_step":
            from .schema.speculative import compute_speculative_accept_step

            export = compute_speculative_accept_step
        case "enumerate_parallel_candidates":
            import mindie_agent.sim.sweep as enumerate_parallel_candidates_module

            # Resolve the legacy name on its original module, including its AttributeError.
            enumerate_parallel_candidates_source: ModuleType = enumerate_parallel_candidates_module
            export = enumerate_parallel_candidates_source.enumerate_parallel_candidates
        case "sweep_topologies":
            from .sweep import sweep_topologies

            export = sweep_topologies
        case "sweep_topology_grid":
            from .sweep import sweep_topology_grid

            export = sweep_topology_grid
        case "sweep_topologies_iter":
            from .sweep import sweep_topologies_iter

            export = sweep_topologies_iter
        case "sweep_topology_grid_iter":
            from .sweep import sweep_topology_grid_iter

            export = sweep_topology_grid_iter
        case "reconstruct_sweep_summary":
            from .sweep import reconstruct_sweep_summary

            export = reconstruct_sweep_summary
        case "solve_hardware_sla_throughput":
            from .sweep import solve_hardware_sla_throughput

            export = solve_hardware_sla_throughput
        case "sweep_pd_disaggregation_ratios":
            from .sweep import sweep_pd_disaggregation_ratios

            export = sweep_pd_disaggregation_ratios
        case "compute_pareto_frontier":
            import mindie_agent.sim.sweep as compute_pareto_frontier_module

            compute_pareto_frontier_source: ModuleType = compute_pareto_frontier_module
            export = compute_pareto_frontier_source.compute_pareto_frontier
        case "CORE_PROVIDER":
            from .public.contracts import CORE_PROVIDER

            export = CORE_PROVIDER
        case "ENTRY_POINT_GROUP":
            from .public.contracts import ENTRY_POINT_GROUP

            export = ENTRY_POINT_GROUP
        case "INTERFACE_VERSION":
            from .public.contracts import INTERFACE_VERSION

            export = INTERFACE_VERSION
        case "Extension":
            from .public.contracts import Extension

            export = Extension
        case "ExtensionContext":
            from .public.contracts import ExtensionContext

            export = ExtensionContext
        case "Provider":
            from .public.contracts import Provider

            export = Provider
        case "load_extensions":
            from .public.contracts import load_extensions

            export = load_extensions
        case "ExecutionEnvironment":
            from .public.environment import ExecutionEnvironment

            export = ExecutionEnvironment
        case "FormulaTensorSpec":
            from .public.formula_sdk import FormulaTensorSpec

            export = FormulaTensorSpec
        case "FormulaKernelSpec":
            from .public.formula_sdk import FormulaKernelSpec

            export = FormulaKernelSpec
        case "FormulaKernelEvaluation":
            from .public.formula_sdk import FormulaKernelEvaluation

            export = FormulaKernelEvaluation
        case "evaluate_formula_kernel":
            from .public.formula_sdk import evaluate_formula_kernel

            export = evaluate_formula_kernel
        case "simulate_formula_kernel":
            from .public.formula_sdk import simulate_formula_kernel

            export = simulate_formula_kernel
        case "bind_kernel_implementation":
            from .public.formula_sdk import bind_kernel_implementation

            export = bind_kernel_implementation
        case "model_target_ceiling":
            from .public.formula_sdk import model_target_ceiling

            export = model_target_ceiling
        case "simulate_operator":
            from .public.api import simulate_operator

            export = simulate_operator
        case "simulate_native_call":
            from .public.api import simulate_native_call

            export = simulate_native_call
        case "simulate_cann_call":
            from .public.api import simulate_cann_call

            export = simulate_cann_call
        case "simulate_graph":
            from .public.api import simulate_graph

            export = simulate_graph
        case "simulate_model":
            from .public.api import simulate_model

            export = simulate_model
        case "simulate_service":
            from .public.api import simulate_service

            export = simulate_service
        case "Case":
            from .schema.case import Case

            export = Case
        case "Software":
            from .schema.case import Software

            export = Software
        case "Hardware":
            from .schema.hardware import Hardware

            export = Hardware
        case "Device":
            from .schema.hardware import Device

            export = Device
        case "Link":
            from .schema.hardware import Link

            export = Link
        case "ModelSpec":
            from .schema.model import ModelSpec

            export = ModelSpec
        case "LayerPlan":
            from .schema.model import LayerPlan

            export = LayerPlan
        case "RequestSpec":
            from .schema.model import RequestSpec

            export = RequestSpec
        case "WorkloadSpec":
            from .schema.model import WorkloadSpec

            export = WorkloadSpec
        case "SloSpec":
            from .schema.model import SloSpec

            export = SloSpec
        case "ParallelSpec":
            from .schema.parallel import ParallelSpec

            export = ParallelSpec
        case "ModelingError":
            from .schema.common import ModelingError

            export = ModelingError
        case "OptimizationMechanism":
            from .feature_mechanisms import OptimizationMechanism

            export = OptimizationMechanism
        case "register_optimization_mechanism":
            from .feature_mechanisms import register_optimization_mechanism

            export = register_optimization_mechanism
        case "list_optimization_mechanisms":
            from .feature_mechanisms import list_optimization_mechanisms

            export = list_optimization_mechanisms
        case "RuntimeStackProfile":
            from .feature_mechanisms import RuntimeStackProfile

            export = RuntimeStackProfile
        case "StackMechanismBinding":
            from .feature_mechanisms import StackMechanismBinding

            export = StackMechanismBinding
        case "register_runtime_stack":
            from .feature_mechanisms import register_runtime_stack

            export = register_runtime_stack
        case "load_runtime_stack_manifest":
            from .feature_mechanisms import load_runtime_stack_manifest

            export = load_runtime_stack_manifest
        case "compare_feature_tracks":
            from .hub.spine import CanonicalOriginSpine

            export = CanonicalOriginSpine.compare_feature_tracks
        case "api":
            import mindie_agent.sim.api as loaded_api

            export = loaded_api
        case "compare_modeling":
            from .api import compare_modeling

            export = compare_modeling
        case "evaluate_modeling":
            from .api import evaluate_modeling

            export = evaluate_modeling
        case "build_modeling_report":
            from .modeling import build_modeling_report

            export = build_modeling_report
        case "MegaKernelFeasibilityProof":
            from .ir.modeling_contracts import MegaKernelFeasibilityProof

            export = MegaKernelFeasibilityProof
        case "ModelingReport":
            from .ir.modeling_contracts import ModelingReport

            export = ModelingReport
        case "cohort_accuracy":
            import mindie_agent.sim.cohort_accuracy as loaded_cohort_accuracy

            export = loaded_cohort_accuracy
        case "structure":
            import mindie_agent.sim.structure as loaded_structure

            export = loaded_structure
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return export


_cache_export: Callable[[Callable[[str], _Export]], Callable[[str], _Export]] = cache


@_cache_export
def _resolve_export(name: str) -> _Export:
    if name == "simulate_aclnn_call":
        return _resolve_export("simulate_cann_call")
    return _load_export(name)


# Publish the cached lazy loader as the package hook.
__getattr__ = _resolve_export


# Keep a live view of the namespace for dir().
_module_names: Iterable[str] = locals()


def __dir__() -> list[str]:
    return sorted(set(_module_names) | set(__all__) | set(_LAZY_SUBMODULES))
