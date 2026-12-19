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

[Role] Publish the single prediction backend spine and neutral typed contracts.
[Invariants] Simulation, primitive calibration and validation are independent.
  Deprecated compose/public/cli/stacks/prediction.frontend shells are removed;
  Wave 0B/Wave 1 attach clean ``spec``, ``resolve``, ``frontend``, ``explain``,
  and ``agent`` surfaces above this backend boundary.
[Timeouts & Locks] Imports perform no hardware access or file writes.
[Side-Effect Policy] Pure declarations.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeVar, Unpack

_TargetT = TypeVar("_TargetT")
_ReqT = TypeVar("_ReqT")
_CandT = TypeVar("_CandT")

if TYPE_CHECKING:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode

    from .agent import (
        expert as expert,
    )
    from .agent import (
        intervene as intervene,
    )
    from .agent.api import (
        ExplainReport,
        StepBackend,
        SweepRankKey,
        SweepResult,
    )
    from .agent.api import (
        ServicePrediction as ServicePrediction,
    )
    from .agent.api import (
        StepPrediction as StepPrediction,
    )
    from .agent.api import (
        analyze as analyze,
    )
    from .agent.api import (
        compare as compare,
    )
    from .agent.api import (
        compile_step as compile_step,
    )
    from .agent.api import (
        explain as explain,
    )
    from .agent.api import (
        predict as predict,
    )
    from .agent.api import (
        reconcile as reconcile,
    )
    from .agent.api import (
        sweep as sweep,
    )
    from .custom_hardware import _HardwareValue
    from .explain import (
        CausalExplainMap as CausalExplainMap,
    )
    from .explain import (
        KernelTraceEntry,
        RenderFormat,
    )
    from .frontend.driver import FrontendBuildResult, _DiffusionCapsule
    from .ir.total_values import Slot
    from .prediction.execution import AdmissionIdentity, _PredictionAdmission
    from .primitives.schema import PrimitiveTable
    from .resolve import (
        ResidentMemoryReceipt as ResidentMemoryReceipt,
    )
    from .resolve import (
        ResolvedScenario as ResolvedScenario,
    )
    from .resolve import (
        ResolvedStep as ResolvedStep,
    )
    from .resolve import (
        compute_resident_memory as compute_resident_memory,
    )
    from .resolve import (
        resolve_scenario as resolve_scenario,
    )
    from .resolve import (
        resolve_step as resolve_step,
    )
    from .resolve.deployment import Deployment
    from .schema.json_wire import JsonTree, PlainJsonValue
    from .schema.runtime_contracts import Case
    from .schema.step import StepRequest
    from .schema.workload import IterationPlan
    from .solve import SolveArtifactWriter, _ExportSource, _Spec
    from .spec import (
        UNSET as UNSET,
    )
    from .spec import (
        CompositionReceipt as CompositionReceipt,
    )
    from .spec import (
        DecodeRequest as DecodeRequest,
    )
    from .spec import (
        DenoiseRequest as DenoiseRequest,
    )
    from .spec import (
        ExpertOverrides as ExpertOverrides,
    )
    from .spec import (
        HardwareTarget as HardwareTarget,
    )
    from .spec import (
        OptimizationSpec as OptimizationSpec,
    )
    from .spec import (
        ParallelSpec as ParallelSpec,
    )
    from .spec import (
        PrefillRequest as PrefillRequest,
    )
    from .spec import (
        RuntimeEnv as RuntimeEnv,
    )
    from .spec import (
        SimDiagnosticError as SimDiagnosticError,
    )
    from .spec import (
        SimulationSpec as SimulationSpec,
    )
    from .spec import (
        SpeculationSpec as SpeculationSpec,
    )
    from .spec import (
        UnsetType,
    )
    from .spec import (
        VerifyRequest as VerifyRequest,
    )
    from .spec import (
        WorkloadSpec as WorkloadSpec,
    )
    from .spec import (
        from_launch as from_launch,
    )
    from .study import _CandidateInput, _StudyOptions
    from .study import study as study


__version__ = "0.9.20"


def _admit_prediction(
    case: Case, request: StepRequest | Mapping[int, IterationPlan], /, *,
    mode: SimulationAdmissionMode, table: PrimitiveTable | Literal[False] | None,
    resource_fusion: bool, captures: frozenset[str] = frozenset(),
) -> Slot[AdmissionIdentity]:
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


_EXPLAIN_MODULE = "mindie_agent.sim.explain"
_STUDY_MODULE = "mindie_agent.sim.study"
_SWEEP_MODULE = "mindie_agent.sim.sweep"
_EXECUTION_MODULE = "mindie_agent.sim.prediction.execution"
_DRIVER_MODULE = "mindie_agent.sim.frontend.driver"
_SOLVE_MODULE = "mindie_agent.sim.solve"
_HOOKED_MODULES: frozenset[str] = frozenset({
    _EXPLAIN_MODULE, _SWEEP_MODULE, _STUDY_MODULE, _EXECUTION_MODULE, _DRIVER_MODULE, _SOLVE_MODULE,
})


class _ExplainSubpackage(ModuleType):
    """Callable subpackage preserving ``sim.explain(...)`` across both import orders."""

    def __call__(
        self,
        target: StepPrediction | _TargetT,
        *,
        request: _ReqT | None = None,
        spec_field: str | None = None,
        kernel_id: str | None = None,
        bottleneck: str | None = None,
        against_trace: str | Path | Sequence[KernelTraceEntry] | None = None,
        fmt: RenderFormat = "text",
        backend: StepBackend | None = None,
        kv_pool_num_blocks: int | None = None,
        include_opportunities: bool = False,
        max_opportunity_trials: int = 16,
        jobs: int | str | None = None,
    ) -> ExplainReport:
        from .agent.api import explain as run_explain

        return run_explain(
            target,
            request=request,
            spec_field=spec_field,
            kernel_id=kernel_id,
            bottleneck=bottleneck,
            against_trace=against_trace,
            fmt=fmt,
            backend=backend,
            kv_pool_num_blocks=kv_pool_num_blocks,
            include_opportunities=include_opportunities,
            max_opportunity_trials=max_opportunity_trials,
            jobs=jobs,
        )


class _StudyModule(ModuleType):
    """Keep both the module and the public function available in either import order."""

    def __call__(
        self, candidates: Sequence[_CandidateInput], probes: Sequence[Mapping[str, JsonTree]],
        **options: Unpack[_StudyOptions],
    ) -> dict[str, PlainJsonValue]:
        from .study import study as run_study

        return run_study(candidates, probes, **options)


class _SweepSubpackage(ModuleType):
    """Callable subpackage preserving ``sim.sweep(...)`` across both import orders."""

    def __call__(
        self,
        candidates: Sequence[tuple[str, _CandT]],
        *,
        evaluator: Callable[[_CandT], StepPrediction | ServicePrediction] | None = None,
        rank_by: SweepRankKey = "step_time_ns",
        kv_pool_num_blocks: int | None = None,
    ) -> SweepResult:
        from .agent.api import sweep as run_sweep

        return run_sweep(
            candidates,
            evaluator=evaluator,
            rank_by=rank_by,
            kv_pool_num_blocks=kv_pool_num_blocks,
        )


class _HookedSimModule(ModuleType):
    """Base module subtype that binds package-level lazy hooks after module execution."""

    def bind_lazy_hooks(self) -> None:
        return None


class _ExecutionSubpackage(_HookedSimModule):
    """Execution subpackage binding ``admit_prediction`` lazily on first import."""

    def bind_lazy_hooks(self) -> None:
        self.admit_prediction = _admit_prediction

    admit_prediction: _PredictionAdmission


class _LazyDiffusionCapsule:
    """Lazy diffusion frontend capsule registered onto ``sim.frontend.driver`` on import."""

    def build_diffusion_graph(self, step: ResolvedStep, deployment: Deployment, request: StepRequest) -> FrontendBuildResult:
        from .frontend.diffusion import build_diffusion_graph

        return build_diffusion_graph(step, deployment, request)


def _default_solve_artifact_writer(
    *,
    model: str | Mapping[str, JsonTree],
    hardware: str | Mapping[str, JsonTree],
    runtime_stack: _Spec,
    wf_kw: Mapping[str, JsonTree],
    before_solved: _ExportSource,
    after_solved: _ExportSource | None,
    prompt_tokens: int,
    output_tokens: int,
    scope: str,
    xlsx_path: str | Path | None,
    trace_path: str | Path | None,
    compare_track: str,
    target_track: str,
    mode: str,
) -> dict[str, JsonTree]:
    """Lazily emit solve ``xlsx`` / ``trace`` artifacts without reversing the L5 -> L6 DAG."""
    del hardware, runtime_stack, wf_kw
    from .export.bundle import ExportBundle, project_sealed_winner
    from .export.trace_exporter import export_msprof_trace
    from .export.xlsx_exporter import export_comparison_xlsx, prepare_comparison_xlsx
    from .ir.origin_receipt import EvaluatedOriginReceipt
    from .ir.physical_plan import PhysicalKernelPlan
    from .prediction.runtime.engine import check_active_deadline
    from .reporting import prepare_msprof_trace
    from .schema.common import ModelingError
    from .schema.report import ComparisonRequest
    from .schema.step import StepRequest

    model_label = model if isinstance(model, str) else ""

    def _to_bundle(src: _ExportSource) -> ExportBundle:
        raw_pair = src.get("export_bundle")
        raw_req = src.get("step_request")
        if (
            not isinstance(raw_pair, tuple)
            or len(raw_pair) != 2
            or not isinstance(raw_pair[0], EvaluatedOriginReceipt)
            or not isinstance(raw_pair[1], PhysicalKernelPlan)
            or not isinstance(raw_req, StepRequest)
        ):
            raise ModelingError("solution_export_requires_sealed_winner_bundle")
        raw_mode = src.get("winner_mode")
        dep_mode = raw_mode if isinstance(raw_mode, str) and raw_mode else "colocated"
        return project_sealed_winner(
            raw_pair[0],
            raw_pair[1],
            raw_req,
            deployment_mode=dep_mode,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            model_name=model_label,
        )

    before_bundle = _to_bundle(before_solved)
    after_bundle = _to_bundle(after_solved) if after_solved is not None else before_bundle
    out: dict[str, JsonTree] = {
        "mode": mode,
        "compare_track": compare_track,
        "target_track": target_track,
        "phase": after_bundle.phase,
    }
    if xlsx_path is not None:
        check_active_deadline()
        if after_solved is not None:
            cmp_req = ComparisonRequest(
                before_case_digest=before_bundle.case_digest,
                after_case_digest=after_bundle.case_digest,
                comparison_policy="signed_comparison",
                require_model_scope=(scope == "model"),
            )
            proj = prepare_comparison_xlsx(before_bundle, after_bundle=after_bundle, comparison_request=cmp_req)
        else:
            proj = prepare_comparison_xlsx(after_bundle)
        out["xlsx"] = export_comparison_xlsx(proj, xlsx_path).to_dict()
    if trace_path is not None:
        check_active_deadline()
        trace_proj = prepare_msprof_trace(after_bundle)
        out["trace"] = export_msprof_trace(trace_proj, trace_path).to_dict()
    return out


class _SolveModule(_HookedSimModule):
    """Solver module hook binding the lazy default artifact writer on first import."""

    _register_artifact_writer: Callable[[SolveArtifactWriter], None]

    def bind_lazy_hooks(self) -> None:
        self._register_artifact_writer(_default_solve_artifact_writer)


class _DriverModule(_HookedSimModule):
    """Frontend driver module hook binding the lazy diffusion capsule on first import."""

    register_diffusion_capsule: Callable[[_DiffusionCapsule], None]

    def bind_lazy_hooks(self) -> None:
        self.register_diffusion_capsule(_LazyDiffusionCapsule())


class _SimLazyLoader(Loader):
    def __init__(self, fullname: str, inner: Loader) -> None:
        self._fullname = fullname
        self._inner = inner

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        if self._fullname == _EXPLAIN_MODULE:
            return _ExplainSubpackage(spec.name)
        if self._fullname == _STUDY_MODULE:
            return _StudyModule(spec.name)
        if self._fullname == _SWEEP_MODULE:
            return _SweepSubpackage(spec.name)
        if self._fullname == _EXECUTION_MODULE:
            return _ExecutionSubpackage(spec.name)
        if self._fullname == _DRIVER_MODULE:
            return _DriverModule(spec.name)
        if self._fullname == _SOLVE_MODULE:
            return _SolveModule(spec.name)
        created = self._inner.create_module(spec)
        return created if created is not None else ModuleType(spec.name)

    def exec_module(self, module: ModuleType) -> None:
        self._inner.exec_module(module)
        if isinstance(module, _HookedSimModule):
            module.bind_lazy_hooks()


class _SimLazyFinder(MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname not in _HOOKED_MODULES:
            return None
        for finder in sys.meta_path:
            if isinstance(finder, _SimLazyFinder):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _SimLazyLoader(fullname, spec.loader)
                return spec
        return None


if not any(isinstance(finder, _SimLazyFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _SimLazyFinder())

__all__ = [
    "__version__",
    # Clean-sheet Wave 0B user API surface
    "SimulationSpec",
    "from_launch",
    "UNSET",
    "HardwareTarget",
    "ParallelSpec",
    "RuntimeEnv",
    "OptimizationSpec",
    "SpeculationSpec",
    "WorkloadSpec",
    "ExpertOverrides",
    "DecodeRequest",
    "PrefillRequest",
    "VerifyRequest",
    "DenoiseRequest",
    "resolve_scenario",
    "resolve_step",
    "compute_resident_memory",
    "compile_step",
    "predict",
    "analyze",
    "compare",
    "explain",
    "reconcile",
    "sweep",
    "intervene",
    "expert",
    "SimDiagnosticError",
    "CompositionReceipt",
    "ResolvedScenario",
    "ResolvedStep",
    "ResidentMemoryReceipt",
    "CausalExplainMap",
    "StepPrediction",
    "ServicePrediction",
    # Backend spine & hardware/analysis utilities
    "CanonicalOriginSpine",
    "CapabilityGap",
    "UnmodeledCapabilityError",
    "observations",
    "predict_pd",
    "graph_costs",
    "operator_costs",
    "target_graphs",
    "target_operators",
    "parse_case",
    "study",
    "call_costs",
    "resolve_hardware_sku",
    "derive_hardware_sku",
    "EfficiencyCurve",
    "customize_model_spec",
    "HARDWARE_ARCHETYPE_TEMPLATES",
    "export_hardware_sku_template",
    "build_custom_hardware_machine",
    "register_custom_hardware_sku",
    "unregister_custom_hardware_sku",
    "clear_custom_hardware_skus",
    "list_custom_hardware_skus",
    "load_custom_hardware_skus_from_file",
    "resolve_custom_hardware_sku",
    "analyze_network_efficiency",
    "analyze_operator_row",
    "scale_case_hardware",
    "solve_sla_sizing",
    "analyze_shared_expert_overlap",
    "OffloadPolicy",
    "compute_speculative_accept_step",
    "sweep_topologies",
    "sweep_topology_grid",
    "sweep_topologies_iter",
    "sweep_topology_grid_iter",
    "reconstruct_sweep_summary",
    "solve_hardware_sla_throughput",
    "sweep_pd_disaggregation_ratios",
    "Case",
    "Software",
    "Hardware",
    "Device",
    "Link",
    "ModelSpec",
    "LayerPlan",
    "RequestSpec",
    "SloSpec",
    "ModelingError",
    "OptimizationMechanism",
    "register_optimization_mechanism",
    "list_optimization_mechanisms",
    "RuntimeStackProfile",
    "StackMechanismBinding",
    "register_runtime_stack",
    "load_runtime_stack_manifest",
    "build_modeling_report",
    "MegaKernelFeasibilityProof",
    "ModelingReport",
]

_LAZY_SUBMODULES = ("api", "cohort_accuracy", "structure")


class _NamedExport(Protocol):
    @property
    def __name__(self) -> str: ...


_Export: TypeAlias = (
    "_NamedExport | ModuleType | str | UnsetType | Mapping[str, Mapping[str, _HardwareValue]]"
)


def _load_export(name: str) -> _Export:
    """Resolve just the requested symbol to keep package imports lazy."""
    export: _Export
    match name:
        case "SimulationSpec":
            from .spec import SimulationSpec

            export = SimulationSpec
        case "from_launch":
            from .spec import from_launch

            export = from_launch
        case "UNSET":
            from .spec import UNSET

            export = UNSET
        case "HardwareTarget":
            from .spec import HardwareTarget

            export = HardwareTarget
        case "ParallelSpec":
            from .spec import ParallelSpec

            export = ParallelSpec
        case "RuntimeEnv":
            from .spec import RuntimeEnv

            export = RuntimeEnv
        case "OptimizationSpec":
            from .spec import OptimizationSpec

            export = OptimizationSpec
        case "SpeculationSpec":
            from .spec import SpeculationSpec

            export = SpeculationSpec
        case "WorkloadSpec":
            from .spec import WorkloadSpec

            export = WorkloadSpec
        case "ExpertOverrides":
            from .spec import ExpertOverrides

            export = ExpertOverrides
        case "DecodeRequest":
            from .spec import DecodeRequest

            export = DecodeRequest
        case "PrefillRequest":
            from .spec import PrefillRequest

            export = PrefillRequest
        case "VerifyRequest":
            from .spec import VerifyRequest

            export = VerifyRequest
        case "DenoiseRequest":
            from .spec import DenoiseRequest

            export = DenoiseRequest
        case "SimDiagnosticError":
            from .spec import SimDiagnosticError

            export = SimDiagnosticError
        case "CompositionReceipt":
            from .spec import CompositionReceipt

            export = CompositionReceipt
        case "resolve_scenario":
            from .resolve import resolve_scenario

            export = resolve_scenario
        case "resolve_step":
            from .resolve import resolve_step

            export = resolve_step
        case "compute_resident_memory":
            from .resolve import compute_resident_memory

            export = compute_resident_memory
        case "ResolvedScenario":
            from .resolve import ResolvedScenario

            export = ResolvedScenario
        case "ResolvedStep":
            from .resolve import ResolvedStep

            export = ResolvedStep
        case "ResidentMemoryReceipt":
            from .resolve import ResidentMemoryReceipt

            export = ResidentMemoryReceipt
        case "CausalExplainMap":
            from .explain import CausalExplainMap

            export = CausalExplainMap
        case "compile_step":
            from .agent import compile_step

            export = compile_step
        case "predict":
            from .agent import predict

            export = predict
        case "analyze":
            from .agent import analyze

            export = analyze
        case "compare":
            from .agent.api import compare

            export = compare
        case "explain":
            import mindie_agent.sim.explain as loaded_explain

            export = loaded_explain
        case "reconcile":
            from .agent import reconcile

            export = reconcile
        case "sweep":
            import mindie_agent.sim.sweep as loaded_sweep

            export = loaded_sweep
        case "intervene":
            from .agent import intervene

            export = intervene
        case "expert":
            from .agent import expert

            export = expert
        case "StepPrediction":
            from .agent import StepPrediction

            export = StepPrediction
        case "ServicePrediction":
            from .agent import ServicePrediction

            export = ServicePrediction
        case "CanonicalOriginSpine":
            from .hub.spine import CanonicalOriginSpine

            export = CanonicalOriginSpine
        case "solve_sla_sizing":
            from .hub.spine import CanonicalOriginSpine

            export = CanonicalOriginSpine.solve_sla_sizing
        case "analyze_shared_expert_overlap":
            from .prediction.network.analysis import analyze_shared_expert_overlap

            export = analyze_shared_expert_overlap
        case "observations":
            import mindie_agent.sim.observations as loaded_module

            export = loaded_module
        case "CapabilityGap":
            from .schema.common import CapabilityGap

            export = CapabilityGap
        case "UnmodeledCapabilityError":
            from .schema.common import UnmodeledCapabilityError

            export = UnmodeledCapabilityError
        case "predict_pd":
            from .prediction.disaggregated.serving import predict_pd

            export = predict_pd
        case "graph_costs":
            from .prediction.graph_analysis import graph_costs

            export = graph_costs
        case "operator_costs":
            from .prediction.operator_analysis import operator_costs

            export = operator_costs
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
            import mindie_agent.sim.study as loaded_study

            export = loaded_study
        case "call_costs":
            from .prediction.call_builders import call_costs

            export = call_costs
        case "resolve_hardware_sku":
            from .backends.ascend import resolve_ascend_sku

            export = resolve_ascend_sku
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
        case "Case":
            from .schema.runtime_contracts import Case

            export = Case
        case "Software":
            from .schema.runtime_contracts import Software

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
        case "SloSpec":
            from .schema.model import SloSpec

            export = SloSpec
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
        case "api":
            import mindie_agent.sim.api as loaded_api

            export = loaded_api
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
    return _load_export(name)


__getattr__ = _resolve_export

_module_names: Iterable[str] = locals()


def __dir__() -> list[str]:
    return sorted(set(_module_names) | set(__all__) | set(_LAZY_SUBMODULES))
