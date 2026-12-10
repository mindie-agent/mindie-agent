# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Prepare canonical graph inputs and project sealed step structure.

[Role] Apply stack contracts, graph rewrites, and operator-family plans before
  hub evaluation. Project structure from the prepared graph and graph ID.
[Invariants] Preparation preserves operator occurrence identity and never
  mutates the caller's case. Device replay is owned by the hub evaluator.
[Timeouts & Locks] In-memory preparation with no live device contexts.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import clear_operation_memos, memoized_operation
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import FrozenJsonValue
from mindie_agent.sim.schema.json_wire import JsonObject as WireJsonObject
from mindie_agent.sim.schema.json_wire import JsonValue as WireJsonValue
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    WireEncoder,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.operators import (
    OpSpec,
    operator_choice,
)
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, ScenarioContract
from mindie_agent.sim.schema.stack import (
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackTrackSpec,
    compile_selector_lowering_policy,
)
from mindie_agent.sim.schema.step import (
    EngineStepReceipt,
    FrozenJsonMapping,
    JsonObject,
    LoweringRequest,
    OpOccurrence,
    OriginKind,
    ReplayOptions,
    ResolvedBase,
    StructureExport,
    StructureRequest,
    WaveBreakdown,
    WorkItem,
    WorkUnit,
    _LazyStructureCell,
    freeze_json_dedup,
    validate_dual_track_bound_chains,
)
from mindie_agent.sim.schema.subgraphs import SemanticRegion

from . import mechanism
from .body_defaults import consume_target_declaration
from .evaluation import Report, ReportValue
from .mechanism import Geometry
from .ownership import _bounded_lru_cache
from .rewrite import RewritePipeline, RewrittenStep
from .streams import StreamOwners, StreamPlan, bind_stream_owners

if TYPE_CHECKING:
    from mindie_agent.sim.schema.device_input import TransferChannels
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.hardware_links import Link
    from mindie_agent.sim.schema.step import StepRequest

    from .frontend.ports import _TransportRecord, _TransportValue

MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
DEFAULT_OPTIMIZE_TRIALS = 16
_LOG = logging.getLogger(__name__)
_DEFAULT_REPLAY = ReplayOptions()
_ORIGIN_KINDS: tuple[OriginKind, ...] = ("caller", "stack_profile", "body_default")
_PLAN_METADATA_OPTION_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({
    "mla_prolog": frozenset({"preprocess_mode"}),
})


class PreparedStep:
    """Prepared lowering session with a lazily materialized structure digest."""

    __slots__ = (
        "graph", "case", "operators", "_graph_id", "_structure_payload", "scenario_contract",
        "runtime_quant_plan", "stack_lowering_plan", "semantic_regions", "_structure_cell",
    )

    def __init__(
        self, graph: RewrittenStep, case: Case, operators: tuple[OpSpec, ...], _graph_id: Slot[str],
        _structure_payload: Slot[JsonObject] = EMPTY_SLOT,
        scenario_contract: ScenarioContract | None = None,
        runtime_quant_plan: RuntimeQuantPlan | None = None,
        stack_lowering_plan: StackLoweringPlan | None = None,
        semantic_regions: tuple[SemanticRegion, ...] = (),
        *, _structure_cell: Slot[_LazyStructureCell] = EMPTY_SLOT,
    ) -> None:
        self.graph = graph
        self.case = case
        self.operators = operators
        self._graph_id = _graph_id
        self._structure_payload = _structure_payload
        self.scenario_contract = scenario_contract
        self.runtime_quant_plan = runtime_quant_plan
        self.stack_lowering_plan = stack_lowering_plan
        self.semantic_regions = semantic_regions
        self._structure_cell = _structure_cell

    @property
    def graph_id(self) -> str:
        if self._graph_id.present:
            return self._graph_id.value
        return self._structure_cell.value.graph_id()

    @property
    def structure_payload(self) -> Slot[JsonObject]:
        if self._structure_cell.present:
            return self._structure_cell.value.structure_payload()
        return self._structure_payload

    def __reduce__(self) -> tuple[type[PreparedStep], tuple[
        RewrittenStep, Case, tuple[OpSpec, ...], Slot[str], Slot[JsonObject],
        ScenarioContract | None, RuntimeQuantPlan | None, StackLoweringPlan | None, tuple[SemanticRegion, ...],
    ]]:
        return (
            PreparedStep,
            (
                self.graph,
                self.case,
                self.operators,
                Slot.of(self.graph_id),
                self.structure_payload,
                self.scenario_contract,
                self.runtime_quant_plan,
                self.stack_lowering_plan,
                self.semantic_regions,
            ),
        )

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "graph": encode(self.graph),
            "case": encode(self.case),
            "operators": encode(self.operators),
            "graph_id": encode(self.graph_id),
            "structure_payload": encode(self.structure_payload),
            "scenario_contract": encode(self.scenario_contract),
            "runtime_quant_plan": encode(self.runtime_quant_plan),
            "stack_lowering_plan": encode(self.stack_lowering_plan),
            "semantic_regions": encode(self.semantic_regions),
        }


@runtime_checkable
class _SemanticProgram(Protocol):
    @property
    def semantic_regions(self) -> Sequence[SemanticRegion]: ...


@runtime_checkable
class _ProgramGraphs(Protocol):
    def program(self, replica: int, /) -> _SemanticProgram: ...


def _has_program(graphs: Mapping[int, tuple[OpSpec, ...]] | None) -> TypeGuard[_ProgramGraphs]:
    return isinstance(graphs, _ProgramGraphs)


def _extract_prepared_semantic_regions(
    rewritten: RewrittenStep,
    *,
    effective_case: Case,
    runtime_quant_plan: RuntimeQuantPlan | None,
    stack_id: str,
) -> tuple[SemanticRegion, ...]:
    """Attach each prepared semantic boundary to its executable owner."""
    from .frontend.iteration import _resolve_semantic_context
    from .frontend.ports import _reattach_semantic_regions, build_semantic_regions
    from .topology import Topology

    parallel = effective_case.runtime.parallel
    topology = Topology(effective_case.machine, parallel)
    tg = rewritten.target_graphs
    owned: dict[tuple[int, int, int, str], SemanticRegion] = {}
    for entry in rewritten.executable:
        if not entry.ops:
            continue
        regions: tuple[SemanticRegion, ...] = ()
        if _has_program(tg) and callable(tg.program):
            program = tg.program(entry.replica)
            if isinstance(program, _SemanticProgram):
                regions = tuple(program.semantic_regions or ())
        if regions:
            if {oid for region in regions for oid in region.op_ids} != {op.op_id for op in entry.ops}:
                regions = _reattach_semantic_regions(regions, entry.ops, parallel=parallel)
        elif runtime_quant_plan is not None:
            eff_stack, eff_scope = _resolve_semantic_context(
                effective_case.model, effective_case.runtime, quant_plan=runtime_quant_plan, stack_id=stack_id,
            )
            regions = build_semantic_regions(
                entry.ops, parallel=parallel, quant_plan=runtime_quant_plan, stack_id=eff_stack, scope=eff_scope,
            )
        for region in regions:
            die = topology.ranks(entry.replica, region.stage)[0]
            key = entry.replica, region.stage, die, region.region_id
            owned.setdefault(key, replace(region, replica=entry.replica, die=die))
    return tuple(owned.values())


@runtime_checkable
class _DualTrackReport(Protocol):
    @property
    def dual_track_bounds(self) -> DualTrackBoundSummary | None: ...


def propagate_receipt_dual_track_bounds(
    receipt: EngineStepReceipt,
    *,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    ladder_report: _DualTrackReport | None = None,
    t_obs_ns: int | None = None,
) -> EngineStepReceipt:
    """Attach L0 ``DualTrackBoundSummary`` cleanly onto an immutable ``EngineStepReceipt``."""
    if not isinstance(receipt, EngineStepReceipt):
        raise ModelingError(f"spine_engine_step_receipt_invalid:{type(receipt).__name__}")
    candidate = dual_track_bounds
    if candidate is None and isinstance(ladder_report, _DualTrackReport):
        candidate = ladder_report.dual_track_bounds
    if candidate is None and receipt.dual_track_bounds.present:
        candidate = receipt.dual_track_bounds.value
    if candidate is None:
        return receipt
    if not isinstance(candidate, DualTrackBoundSummary):
        raise ModelingError(f"spine_dual_track_bounds_invalid:{type(candidate).__name__}")
    eff = (
        replace(candidate, t_obs_ns=Metric.present(int(t_obs_ns)))
        if (t_obs_ns is not None and (candidate.t_obs_ns.value if candidate.t_obs_ns.status == "present" else None) != int(t_obs_ns))
        else candidate
    )
    validate_dual_track_bound_chains(eff)
    if receipt.dual_track_bounds.present and receipt.dual_track_bounds.value == eff:
        return receipt
    return replace(receipt, dual_track_bounds=Slot.of(eff))


def _reconcile_injected_contracts(
    request: LoweringRequest,
    *,
    scenario_contract: ScenarioContract,
    runtime_quant_plan: RuntimeQuantPlan,
    stack_lowering_plan: StackLoweringPlan,
) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    if not isinstance(scenario_contract, ScenarioContract):
        raise ModelingError("spine_lower_scenario_contract_required")
    if not isinstance(runtime_quant_plan, RuntimeQuantPlan):
        raise ModelingError("spine_lower_runtime_quant_plan_required")
    if not isinstance(stack_lowering_plan, StackLoweringPlan):
        raise ModelingError("spine_lower_stack_lowering_plan_required")
    if (
        request.scenario_contract.present
        and request.scenario_contract.value.digest() != scenario_contract.digest()
    ):
        raise ModelingError("spine_lower_scenario_contract_conflict")
    if (
        request.runtime_quant_plan.present
        and request.runtime_quant_plan.value.plan_digest != runtime_quant_plan.plan_digest
    ):
        raise ModelingError("spine_lower_runtime_quant_plan_conflict")
    if runtime_quant_plan.plan_digest != scenario_contract.quant_plan.plan_digest:
        raise ModelingError("spine_lower_quant_plan_scenario_mismatch")
    if (
        request.stack_lowering_plan.present
        and request.stack_lowering_plan.value.plan_digest != stack_lowering_plan.plan_digest
    ):
        raise ModelingError("spine_lower_stack_lowering_plan_conflict")
    if stack_lowering_plan.plan_digest != scenario_contract.lowering_plan.plan_digest:
        raise ModelingError("spine_lower_lowering_plan_scenario_mismatch")
    return scenario_contract, runtime_quant_plan, stack_lowering_plan


_STACK_PASS_TO_TRANSFORM_PASSES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "norm_quant_fusion": ("norm_quant", "residual_norm"),
    "mm_reduce_scatter_fusion": ("tp_mc2_overlap",),
    "add_rmsnorm_quant_fusion": ("norm_quant", "residual_norm"),
})


def _map_executable_lowering_passes(
    existing_passes: tuple[str, ...],
    stack_passes: tuple[str, ...],
    *,
    excluded: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    from mindie_agent.sim.prediction.transforms import LOWERING_PASSES

    excluded_mapped: set[str] = set(excluded)
    for ex in excluded:
        excluded_mapped.update(_STACK_PASS_TO_TRANSFORM_PASSES.get(ex, ()))
    out: list[str] = list(existing_passes)
    for name in stack_passes:
        if name in excluded:
            continue
        if name in LOWERING_PASSES:
            if name not in excluded_mapped and name not in out:
                out.append(name)
        elif name in _STACK_PASS_TO_TRANSFORM_PASSES:
            for mapped in _STACK_PASS_TO_TRANSFORM_PASSES[name]:
                if mapped in LOWERING_PASSES and mapped not in excluded_mapped and mapped not in out:
                    out.append(mapped)
    return tuple(out)


def _lowering_origin(existing_origins: ReportValue, selector: str) -> str | None:
    if not isinstance(existing_origins, Mapping):
        return None
    dotted = existing_origins.get(f"lowerings.{selector}")
    if isinstance(dotted, str):
        return dotted
    nested = existing_origins.get("lowerings")
    if isinstance(nested, Mapping):
        val = nested.get(selector)
        if isinstance(val, str):
            return val
    return None


def _declaration_items(value: ReportValue) -> Sequence[ReportValue]:
    if not value:
        return ()
    if isinstance(value, Mapping):
        return tuple(value)
    if isinstance(value, Sequence):
        return value
    raise TypeError(f"expected iterable declaration, got {type(value).__name__}")


def _report_int(value: ReportValue | _TransportValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"expected integer declaration, got {type(value).__name__}")


def _report_float(value: ReportValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"expected numeric declaration, got {type(value).__name__}")


def _declaration_record(value: ReportValue) -> Report:
    """Copy runtime bindings in their mapping or historical pair-sequence form."""
    if not value:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Sequence):
        fields: Report = {}
        for entry in value:
            if not isinstance(entry, Sequence):
                raise TypeError("runtime_binding_pair_required")
            key, item = entry
            if not isinstance(key, str):
                raise TypeError("runtime_binding_key_required")
            fields[key] = item
        return fields
    raise TypeError(f"runtime_binding_record_invalid:{type(value).__name__}")


class _RuntimeUpdate(Protocol):
    def __call__(
        self, runtime: Software, /, *, kernels: Report, tensor_layouts: WireJsonObject,
        lowering_passes: tuple[str, ...], graph_capture_mode: str, graph_capture_keys: tuple[int, ...],
        piecewise_capture_keys: tuple[int, ...], graph_buckets: tuple[int, ...],
        metadata: tuple[tuple[str, ReportValue | StackTrackSpec], ...],
    ) -> Software: ...


def _build_injected_base(
    case: Case,
    request: LoweringRequest,
    *,
    scenario_contract: ScenarioContract,
    runtime_quant_plan: RuntimeQuantPlan,
    stack_lowering_plan: StackLoweringPlan,
) -> ResolvedBase:
    """[Cohesive-Pipeline] Assemble the injected baseline spine workload and operator binding map."""
    from mindie_agent.sim.compose.bindings import (
        AUTOMATIC_LOWERINGS_KEY,
        RECIPE_BINDING_ORIGINS_KEY,
    )
    from mindie_agent.sim.prediction.frontend.software_bindings import (
        binding_option_keys,
        declared_selectors,
    )
    from mindie_agent.sim.prediction.implementation_selection import (
        ALLOWED_BINDING_ORIGINS,
        is_automatic_lowering,
        record_binding_origin,
    )

    kernels: Report = deepcopy(_declaration_record(case.runtime.kernels))
    declarations: Report = deepcopy({key: value for key, value in case.runtime.metadata})
    layouts = deepcopy(dict(case.runtime.tensor_layouts))
    lowerings = _declaration_record(kernels.get("lowerings"))
    existing_origins = declarations.get(RECIPE_BINDING_ORIGINS_KEY)
    selector_remap: dict[str, str] = {}
    # The policy compiler preserves the frozen option values supplied by the stack.
    compile_policy: Callable[[Sequence[tuple[RecipeLoweringBinding, Mapping[str, ReportValue]]]], ReportValue] = partial(compile_selector_lowering_policy)

    if request.tier == "unmerge":
        lowerings = {
            key: value for key, value in lowerings.items()
            if _lowering_origin(existing_origins, key) == "caller"
        }
        exec_policy = _declaration_record(declarations.get("execution_policy"))
        exec_policy["automatic_optional_fusions"] = False
        declarations["execution_policy"] = exec_policy
    else:
        lowerings = {
            key: value for key, value in lowerings.items()
            if _lowering_origin(existing_origins, key) not in {"stack_profile", "body_default"}
            and not is_automatic_lowering(declarations, key)
        }
        grouped_bindings: dict[str, list[tuple[RecipeLoweringBinding, Mapping[str, ReportValue]]]] = {}
        for binding in stack_lowering_plan.recipe_bindings:
            opts_dict = dict(binding.options) if binding.options else {}
            if binding.collective_policy and "shipping_collective_policy" not in declarations:
                declarations["shipping_collective_policy"] = dict(binding.collective_policy)
            selectors = declared_selectors(binding.recipe_id)
            if not selectors:
                if binding.recipe_id == "ascend_mlapo_decode":
                    add_cfg = _declaration_record(declarations.get("stack_extra_config"))
                    add_cfg["enable_mlapo"] = True
                    declarations["stack_extra_config"] = add_cfg
                elif binding.recipe_id == "cann_megamoe_fusion" and "enable_fused_mc2" in opts_dict:
                    add_cfg = _declaration_record(declarations.get("stack_extra_config"))
                    add_cfg["enable_fused_mc2"] = _report_int(opts_dict["enable_fused_mc2"])
                    declarations["stack_extra_config"] = add_cfg
                continue
            if binding.selector in selectors:
                canon_selector = binding.selector
            else:
                raise ModelingError(
                    f"spine_lowering_selector_mismatch:{binding.selector}:{binding.recipe_id}:"
                    f"allowed={sorted(selectors)}"
                )
            selector_remap[binding.selector] = canon_selector
            plan_meta_keys = _PLAN_METADATA_OPTION_KEYS.get(canon_selector, frozenset())
            allowed_opt_keys = binding_option_keys(binding.recipe_id)
            unknown_opts = sorted(
                k for k in opts_dict if k not in allowed_opt_keys and k not in plan_meta_keys
            )
            if unknown_opts:
                raise ModelingError(
                    f"spine_lowering_option_unknown:{canon_selector}:{binding.recipe_id}:{unknown_opts}"
                )
            valid_opts = {k: v for k, v in opts_dict.items() if k in allowed_opt_keys}
            grouped_bindings.setdefault(canon_selector, []).append((binding, valid_opts))
        for canon_selector, entries in grouped_bindings.items():
            lowerings.setdefault(canon_selector, compile_policy(entries))

    if stack_lowering_plan.collective_policy and "shipping_collective_policy" not in declarations:
        declarations["shipping_collective_policy"] = dict(stack_lowering_plan.collective_policy)

    bound_selectors = set(selector_remap.values())
    declarations.pop(AUTOMATIC_LOWERINGS_KEY, None)
    if stack_lowering_plan.track_spec.present:
        declarations.pop("abi_track_spec", None)
        declarations.pop("abi_pr_track", None)
        declarations.pop("abi_manifest_bindings", None)
    elif stack_lowering_plan.track:
        declarations["abi_pr_track"] = stack_lowering_plan.track
        declarations.pop("abi_track_spec", None)
        declarations.pop("abi_manifest_bindings", None)
    if (
        "kda" not in bound_selectors
        and _lowering_origin(existing_origins, "kda") != "caller"
        and any(str(p.attention).lower() == "kda" for p in case.model.layer_plans)
    ):
        implementations = list(_declaration_items(declarations.get("analytical_implementations")))
        if "kda" not in implementations:
            implementations.append("kda")
        declarations["analytical_implementations"] = tuple(implementations)
    if lowerings:
        kernels["lowerings"] = lowerings
    elif "lowerings" in kernels:
        kernels["lowerings"] = {}
    for scope_key, role_key, layout_name in stack_lowering_plan.tensor_layouts:
        layouts[f"{scope_key}.{role_key}" if scope_key else role_key] = layout_name

    origins: list[tuple[str, OriginKind]] = []
    declarations.setdefault(RECIPE_BINDING_ORIGINS_KEY, {})
    for key, origin in stack_lowering_plan.binding_origins:
        if origin not in ALLOWED_BINDING_ORIGINS:
            raise ModelingError(
                f"spine_binding_origin_invalid:{key}:{origin!r}:allowed={sorted(ALLOWED_BINDING_ORIGINS)}"
            )
        origins.append((key, operator_choice(origin, _ORIGIN_KINDS)))
        if "." in key:
            section, name = key.split(".", 1)
        else:
            section, name = "lowerings", selector_remap.get(key, key)
        declarations = record_binding_origin(declarations, section, name, origin)

    runtime = case.runtime
    runtime_passes = runtime.lowering_passes
    if (stack_lowering_plan.track == "target"
            and "mm_reduce_scatter_fusion" not in stack_lowering_plan.lowering_passes):
        # The target declaration can advertise TP overlap before the phase admits its ABI.
        declarations.pop("tp_mc2_overlap", None)
        runtime_passes = tuple(name for name in runtime_passes if name != "tp_mc2_overlap")
    if request.tier == "unmerge":
        runtime_passes = ()
    elif (stack_lowering_plan.lowering_passes
          and _declaration_record(declarations.get("execution_policy")).get("automatic_optional_fusions", True)):
        ss_meta = declarations.get("single_spine")
        ci_meta = ss_meta.get("contract_inputs") if isinstance(ss_meta, Mapping) else None
        req_ci = ci_meta.get("requested_options") if isinstance(ci_meta, Mapping) else None
        excluded_opt = frozenset(
            str(x).strip()
            for x in _declaration_items(req_ci.get("exclude_optimizations") if isinstance(req_ci, Mapping) else None)
            if str(x).strip()
        )
        exec_passes = _map_executable_lowering_passes(
            tuple(runtime_passes),
            tuple(stack_lowering_plan.lowering_passes),
            excluded=excluded_opt,
        )
        if exec_passes:
            runtime_passes = exec_passes
    cap_rule = stack_lowering_plan.scheduling.capture_bucket_rule
    graph_capture_mode = runtime.graph_capture_mode
    graph_capture_keys = runtime.graph_capture_keys
    piecewise_capture_keys = runtime.piecewise_capture_keys
    graph_buckets = runtime.graph_buckets
    if cap_rule.present:
        proj = cap_rule.value.project_runtime_capture()
        graph_capture_mode = proj["graph_capture_mode"]
        graph_capture_keys = proj["graph_capture_keys"]
        piecewise_capture_keys = proj["piecewise_capture_keys"]
        graph_buckets = proj["graph_buckets"]
        declarations["captured_execution_mode"] = proj["captured_execution_mode"]
        raw_policy = declarations.get("execution_policy")
        if isinstance(raw_policy, Mapping):
            exec_policy = dict(raw_policy)
            exec_policy["graph_capture_mode"] = graph_capture_mode
            exec_policy["captured_execution_mode"] = proj["captured_execution_mode"]
            declarations["execution_policy"] = exec_policy
    runtime_fields: dict[str, ReportValue | StackTrackSpec] = {**declarations}
    if stack_lowering_plan.track_spec.present:
        runtime_fields["abi_track_spec"] = stack_lowering_plan.track_spec.value
    update_runtime: _RuntimeUpdate = replace
    working = replace(case, runtime=update_runtime(
        runtime, kernels=kernels, tensor_layouts=layouts, lowering_passes=runtime_passes,
        graph_capture_mode=graph_capture_mode, graph_capture_keys=graph_capture_keys,
        piecewise_capture_keys=piecewise_capture_keys, graph_buckets=graph_buckets,
        metadata=tuple(sorted(runtime_fields.items())),
    ))
    eff_req = replace(
        request,
        scenario_contract=Slot.of(scenario_contract),
        runtime_quant_plan=Slot.of(runtime_quant_plan),
        stack_lowering_plan=Slot.of(stack_lowering_plan),
    )
    return ResolvedBase(
        case=working,
        request=eff_req,
        stack=EMPTY_SLOT,
        recipe_origins=tuple(origins),
        sources=(),
        scenario_contract=Slot.of(scenario_contract),
        runtime_quant_plan=Slot.of(runtime_quant_plan),
        stack_lowering_plan=Slot.of(stack_lowering_plan),
    )


def _step_seam_metadata(
    step: PreparedStep,
    scenario_contract: ScenarioContract | None,
    bound_table: PrimitiveTable | None,
) -> Report:
    if (
        scenario_contract is not None
        and step.scenario_contract is not None
        and scenario_contract.digest() != step.scenario_contract.digest()
    ):
        raise ModelingError("spine_run_step_scenario_contract_conflict")
    active_scenario = scenario_contract or step.scenario_contract
    pt_digest = str(bound_table.envelope_sha256 or "") if bound_table is not None else ""
    if (
        active_scenario is not None
        and active_scenario.primitive_table_digest
        and pt_digest
        and active_scenario.primitive_table_digest != pt_digest
    ):
        raise ModelingError(
            "spine_primitive_table_digest_mismatch:"
            f"contract={active_scenario.primitive_table_digest}:bound={pt_digest}"
        )
    quant_plan = step.runtime_quant_plan or (
        active_scenario.quant_plan if active_scenario is not None else None
    )
    lowering_plan = step.stack_lowering_plan or (
        active_scenario.lowering_plan if active_scenario is not None else None
    )
    stack_id = (
        active_scenario.stack_id
        if active_scenario is not None
        else (lowering_plan.stack_id if lowering_plan is not None else (
            quant_plan.stack_id if quant_plan is not None else ""
        ))
    )
    return {
        "execution_stage": active_scenario.execution_stage if active_scenario is not None else None,
        "stack_id": stack_id,
        "scenario_digest": active_scenario.digest() if active_scenario is not None else "",
        "quant_plan_digest": quant_plan.plan_digest if quant_plan is not None else "",
        "lowering_plan_digest": lowering_plan.plan_digest if lowering_plan is not None else "",
        "primitive_table_digest": pt_digest,
    }


def _work_items(op: OpSpec) -> tuple[WorkItem, ...]:
    items: list[WorkItem] = []
    if op.matrix_flops_typed:
        items.extend(
            WorkItem("cube", "flop", term.flops, Slot.of(term.dtype.value))
            for term in op.matrix_flops_typed if term.flops
        )
    else:
        for dtype, flops in op.matrix_flops:
            if flops:
                items.append(WorkItem("cube", "flop", float(flops), Slot.of(str(dtype))))
    if not items and op.flops:
        items.append(WorkItem("cube", "flop", float(op.flops), Slot.of(op.dtype) if op.dtype else EMPTY_SLOT))
    work: tuple[tuple[str, WorkUnit, float], ...] = (
        ("hbm", "bytes", op.hbm_bytes),
        ("mte2", "bytes", op.mte2_bytes),
        ("mte3", "bytes", op.mte3_bytes),
        ("vector", "op", op.vector_ops),
        ("link", "bytes", op.link_bytes),
    )
    for role, unit, amount in work:
        if amount:
            items.append(WorkItem(role, unit, float(amount), Slot.of(op.dtype) if op.dtype else EMPTY_SLOT))
    resource_work = op.execution.lowering.resource_work
    if resource_work.present:
        extra = resource_work.value
        extra_bytes = (
            ("fixpipe", extra.fixpipe_bytes),
            ("hbm_read", extra.hbm_read_bytes),
            ("hbm_write", extra.hbm_write_bytes),
            ("l2", extra.l2_bytes),
            ("mte1", extra.mte1_bytes),
            ("mte2_aic", extra.mte2_aic_bytes),
            ("mte2_aiv", extra.mte2_aiv_bytes),
        )
        dtype_slot = Slot.of(op.dtype) if op.dtype else EMPTY_SLOT
        items.extend(WorkItem(role, "bytes", amount, dtype_slot) for role, amount in extra_bytes if amount)
        for term in extra.extended:
            extended_unit: WorkUnit
            match term.unit:
                case "flops":
                    extended_unit = "flop"
                case "ops":
                    extended_unit = "op"
                case "instructions":
                    extended_unit = "instruction"
                case "bytes":
                    extended_unit = "bytes"
                case _:
                    continue
            if term.amount:
                items.append(WorkItem(term.pipe, extended_unit, term.amount, dtype_slot))
    return tuple(items)


def _parse_occurrence(node_id: str, fallback_replica: int, stage: int) -> OpOccurrence:
    if node_id.startswith("r") and ":" in node_id:
        prefix, op_id = node_id.split(":", 1)
        if prefix[1:].isdigit():
            return OpOccurrence(int(prefix[1:]), stage, EMPTY_SLOT, op_id)
    return OpOccurrence(fallback_replica, stage, EMPTY_SLOT, node_id)


def _wave_breakdown_from_report(report: Mapping[str, ReportValue]) -> WaveBreakdown | None:
    raw = report.get("wave_breakdown")
    if not isinstance(raw, Mapping):
        return None
    return WaveBreakdown(
        waves=_report_int(raw["waves"]),
        active_owners=_report_int(raw["active_owners"]),
        total_owners=_report_int(raw["total_owners"]),
        tail_owners=_report_int(raw["tail_owners"]),
        cube_ms=_report_float(raw["cube_ms"]),
        vector_ms=_report_float(raw["vector_ms"]),
        memory_ms=_report_float(raw["memory_ms"]),
        communication_ms=_report_float(raw["communication_ms"]),
        control_ms=_report_float(raw["control_ms"]),
        overlap_ratio=_report_float(raw["overlap_ratio"]),
    )


_SPINE_COMM_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul",
    "mc2_transport", "mc2_protocol",
})


def _occurrence_for_op(case: Case, replica: int, op: OpSpec) -> OpOccurrence:
    parallel = case.runtime.parallel
    p_width = parallel.tp * parallel.pcp
    dies = case.machine.dies
    stage = int(op.stage)
    rank_idx = (int(replica) * parallel.pp + stage) * p_width
    physical_rank = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else None
    return OpOccurrence(replica=int(replica), stage=stage, rank=EMPTY_SLOT if physical_rank is None else Slot.of(physical_rank), op_id=str(op.op_id))


def _parse_exec_transport_key(
    raw_key: Hashable,
    val: Mapping[str, ReportValue],
) -> tuple[int, int, str]:
    rep = _report_int(val.get("replica") or 0)
    stage = _report_int(val.get("stage") or 0)
    oid = str(val.get("op_id") or "")
    if not oid and isinstance(raw_key, str) and raw_key.startswith("r") and ":" in raw_key:
        prefix, tail = raw_key.split(":", 1)
        if prefix[1:].isdigit():
            rep = int(prefix[1:])
            oid = tail
    return rep, stage, oid


def _transport_projection_signature(op: OpSpec) -> tuple[Hashable, ...]:
    return (
        op.family,
        int(op.stage),
        op.dtype,
        op.recipe,
        float(op.link_bytes or 0.0),
        op.link_scope,
        op.semantic_shape,
        op.local_shape,
        op.padded_shape,
        op.launch_shape,
        op.precision_abi.value if op.precision_abi.present else None,
        op.semantics,
        replace(op.sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT),
        op.execution.moe.megamoe_geometry,
        op.execution.transport,
    )


def _rebind_transport_receipt(
    rep_receipt: Mapping[str, _TransportValue],
    *,
    op_id: str,
    replica: int,
    stage: int,
    communicator_id: str,
) -> _TransportRecord:
    out = dict(rep_receipt)
    out["op_id"] = op_id
    out["replica"] = int(replica)
    out["stage"] = int(stage)
    eff_comm = communicator_id or op_id
    out["communicator_id"] = eff_comm
    groups = out.get("groups")
    axis = str(out.get("group_axis") or "")
    coll = str(out.get("collective") or "")
    coset = str(out.get("coset_id") or "")
    if groups:
        if not isinstance(groups, (list, tuple)):
            raise ModelingError("transport_groups_array_required")
        ranks: list[str] = []
        for group in groups:
            if not isinstance(group, (list, tuple)):
                raise ModelingError("transport_group_array_required")
            ranks.append(",".join(str(_report_int(rank)) for rank in group))
        group_sig = ";".join(ranks)
        out["invocation_id"] = (
            f"{op_id}|s{int(stage)}|{axis}|{coll}|{eff_comm}|{coset}|g:{group_sig}"
        )
    else:
        out["invocation_id"] = (
            f"{op_id}|s{int(stage)}|r{int(replica)}|{axis}|{coll}|{eff_comm}|{coset}"
        )
    return out


def _occurrence_order(
    item: tuple[OpOccurrence, Mapping[str, ReportValue | _TransportValue]],
) -> tuple[int, int, int, str]:
    occurrence, _ = item
    return occurrence.replica, occurrence.stage, occurrence.rank.value_or(-1), occurrence.op_id


def _frozen_receipt(value: Mapping[str, ReportValue | _TransportValue]) -> TypeGuard[FrozenJsonMapping]:
    return isinstance(value, FrozenJsonMapping)


def pack_step_transport_obligations(
    obs_by_occ: Mapping[OpOccurrence, Mapping[str, ReportValue | _TransportValue]],
) -> FrozenJsonMapping:
    """Freeze per-occurrence evaluated transport receipts into a JSON-safe step mapping."""
    if not obs_by_occ:
        return FrozenJsonMapping()
    rep_op_counts: dict[tuple[int, str], int] = {}
    for occ in obs_by_occ:
        ro = (int(occ.replica), str(occ.op_id))
        rep_op_counts[ro] = rep_op_counts.get(ro, 0) + 1
    out: dict[str, Mapping[str, ReportValue | _TransportValue]] = {}
    ordered = sorted(obs_by_occ.items(), key=_occurrence_order)
    for occ, val in ordered:
        rep, stg, oid = int(occ.replica), int(occ.stage), str(occ.op_id)
        rk = occ.rank.value if occ.rank.present else None
        if rep_op_counts.get((rep, oid), 0) > 1:
            key = f"r{rep}:s{stg}:d{rk}:{oid}" if rk is not None else f"r{rep}:s{stg}:{oid}"
        else:
            key = f"r{rep}:{oid}"
        out[key] = val
    frozen_entries = [(key, value) for key, value in out.items() if _frozen_receipt(value)]
    if len(frozen_entries) == len(out):
        return FrozenJsonMapping(frozen_entries)
    frozen = freeze_json_dedup(project_json(out))
    if not isinstance(frozen, FrozenJsonMapping):
        raise ModelingError("transport_obligation_mapping_required")
    return frozen


def _group_missing_transport_ops(
    missing: list[OpSpec],
) -> tuple[list[OpSpec], dict[str, list[OpSpec]]]:
    reps: list[OpSpec] = []
    by_sig: dict[tuple[Hashable, ...], str] = {}
    groups: dict[str, list[OpSpec]] = {}
    for op in missing:
        sig = _transport_projection_signature(op)
        rep_id = by_sig.get(sig)
        if rep_id is None:
            by_sig[sig] = op.op_id
            reps.append(op)
            groups[op.op_id] = [op]
        else:
            groups[rep_id].append(op)
    return reps, groups


def resolve_step_transport_obligations(
    case: Case,
    graphs: Mapping[int, tuple[OpSpec, ...]],
    report: Mapping[str, ReportValue],
) -> tuple[dict[OpOccurrence, _TransportRecord | Report], dict[OpOccurrence, ReshardAction]]:
    """Consume ``Execution.transport_obligations()`` one-way via canonical receipts keyed by ``OpOccurrence``."""
    from .collectives.band_plan import (
        EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        publish_evaluated_transport_receipt,
    )
    from .collectives.topology import Topology
    from .frontend.ports import (
        _transport_record,
        project_directed_transport_obligations,
        project_rank_reshard_actions,
    )

    parallel = case.runtime.parallel
    p_width = parallel.tp * parallel.pcp
    dies = case.machine.dies
    occ_by_rep_stage_op: dict[tuple[int, int, str], OpOccurrence] = {}
    occ_by_rep_op: dict[tuple[int, str], list[OpOccurrence]] = {}
    for replica, ops in graphs.items():
        for op in ops:
            occurrence = _occurrence_for_op(case, int(replica), op)
            occ_by_rep_stage_op[(occurrence.replica, occurrence.stage, occurrence.op_id)] = occurrence
            occ_by_rep_op.setdefault((occurrence.replica, occurrence.op_id), []).append(occurrence)

    obs_by_occ: dict[OpOccurrence, _TransportRecord | Report] = {}
    exec_block = report.get("execution")
    raw_exec_obs = exec_block.get("transport_obligations") if isinstance(exec_block, Mapping) else None
    if isinstance(raw_exec_obs, Mapping):
        for raw_key, val in raw_exec_obs.items():
            if not isinstance(val, Mapping):
                continue
            rep, stage, oid = _parse_exec_transport_key(raw_key, val)
            if not oid:
                continue
            occ = occ_by_rep_stage_op.get((rep, stage, oid))
            if occ is None:
                cands: Sequence[OpOccurrence] = occ_by_rep_op.get((rep, oid), [])
                if len(cands) == 1:
                    occ = cands[0]
                else:
                    rank_idx = (rep * parallel.pp + stage) * p_width
                    phys_rank = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else None
                    occ = OpOccurrence(replica=rep, stage=stage, rank=EMPTY_SLOT if phys_rank is None else Slot.of(phys_rank), op_id=oid)
            if val.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA:
                obs_by_occ[occ] = dict(val)
            else:
                obs_by_occ[occ] = _transport_record(publish_evaluated_transport_receipt(
                    val, op_id=occ.op_id, replica=occ.replica, stage=occ.stage,
                ))

    reshard_by_occ: dict[OpOccurrence, ReshardAction] = {}
    topo: Topology | None = None
    for replica, ops in graphs.items():
        if not ops:
            continue
        rep_int = int(replica)
        ops_by_stage: dict[int, list[OpSpec]] = {}
        for op in ops:
            ops_by_stage.setdefault(int(op.stage), []).append(op)
        for stg, stg_ops in ops_by_stage.items():
            rank_idx = (rep_int * parallel.pp + stg) * p_width
            stg_rank = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else 0
            actions = project_rank_reshard_actions(stg_ops, parallel=parallel, source_rank=stg_rank)
            for op in stg_ops:
                act = actions.get(op.op_id)
                if act is not None:
                    reshard_by_occ[_occurrence_for_op(case, rep_int, op)] = act
        if not case.machine.links:
            continue
        missing = [
            op for op in ops
            if _occurrence_for_op(case, rep_int, op) not in obs_by_occ
            and op.family != "barrier"
            and (
                float(op.link_bytes or 0.0) > 0.0
                or op.family in _SPINE_COMM_FAMILIES
                or op.execution.moe.megamoe_geometry.present
            )
        ]
        if not missing:
            continue
        if topo is None:
            topo = Topology(case.machine, parallel)
        reps, dup_groups = _group_missing_transport_ops(missing)
        try:
            projected = project_directed_transport_obligations(
                reps, topology=topo, replica=rep_int,
            )
        except ValueError as exc:
            raise ModelingError(f"step_transport_projection_failed:r{rep_int}:{exc}") from exc
        for rep_op in reps:
            rec = projected.get(rep_op.op_id)
            if rec is None:
                continue
            rep_reshard = rec["reshard"]
            raw_receipt = rec["receipt"]
            rep_receipt: _TransportRecord | None = None
            if raw_receipt is not None:
                rep_receipt = dict(raw_receipt)
            elif rec["obligations"] is not None:
                rep_occ = _occurrence_for_op(case, rep_int, rep_op)
                rep_receipt = _transport_record(publish_evaluated_transport_receipt(
                    rec, op_id=rep_occ.op_id, replica=rep_occ.replica, stage=rep_occ.stage,
                ))
            for op in dup_groups[rep_op.op_id]:
                occ = _occurrence_for_op(case, rep_int, op)
                if rep_reshard is not None:
                    act = rep_reshard if op is rep_op else replace(rep_reshard, op_id=op.op_id)
                    reshard_by_occ.setdefault(occ, act)
                if rep_receipt is None:
                    continue
                if op is rep_op:
                    obs_by_occ[occ] = rep_receipt
                elif rep_receipt.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA:
                    comm = op.sharding.collective_id
                    dup_comm = comm.value.value if comm.present else ""
                    obs_by_occ[occ] = _rebind_transport_receipt(
                        rep_receipt,
                        op_id=occ.op_id,
                        replica=occ.replica,
                        stage=_report_int(rep_receipt.get("stage", occ.stage)),
                        communicator_id=dup_comm,
                    )
                else:
                    obs_by_occ[occ] = _transport_record(publish_evaluated_transport_receipt(
                        rec, op_id=occ.op_id, replica=occ.replica, stage=occ.stage,
                    ))
    return obs_by_occ, reshard_by_occ


class _GeometryBuilder(Protocol):
    def __call__(
        self, devices: Sequence[Device], /, *, links: Sequence[Link], transfer_channels: TransferChannels,
    ) -> Geometry: ...


class _GeometryFactory(Protocol):
    def from_devices(
        self, devices: Sequence[Device], /, *, links: Sequence[Link], transfer_channels: TransferChannels,
    ) -> Geometry: ...


class _GeometryModule(Protocol):
    @property
    def Geometry(self) -> _GeometryFactory: ...


# Keep tuples already present in a structure report intact at the frozen-wire boundary.
_freeze_structure: Callable[[Report], FrozenJsonValue] = partial(freeze_json_dedup)


def _structure_payload(report: Report) -> FrozenJsonMapping:
    payload = _freeze_structure(report)
    if not isinstance(payload, FrozenJsonMapping):
        raise ModelingError("structure_payload_mapping_required")
    return payload


def _structure_source(source: JsonObject | None) -> Mapping[str, PlainJsonValue | WireJsonValue] | None:
    if source is None:
        return None
    # Structure hashing projects the source separately. Preserve frozen source values.
    copy_source: Callable[[JsonObject], Mapping[str, PlainJsonValue | WireJsonValue]] = partial(dict)
    return copy_source(source)


class PredictionSpine:
    """Prepare canonical graph inputs and their read-only structure projection."""

    def __init__(
        self,
        rewrite: RewritePipeline | None = None,
    ) -> None:
        self.rewrite = RewritePipeline() if rewrite is None else rewrite

    def _stage_geometry(self, case: Case, replica: int, stage: int) -> Geometry:
        p = case.runtime.parallel
        width = p.tp * p.pcp
        start = (int(replica) * p.pp + int(stage)) * width
        dies = case.machine.dies[start : start + width]
        if start < 0 or start + width > len(case.machine.dies) or not dies:
            raise ModelingError(
                f"stage_geometry_dies_out_of_range:replica={replica}:stage={stage}:"
                f"start={start}:width={width}:available={len(case.machine.dies)}"
            )
        geometry_module: _GeometryModule = mechanism
        return geometry_module.Geometry.from_devices(
            dies,
            links=case.machine.links,
            transfer_channels=case.machine.transfer_channels,
        )

    def _bind_stream_plans(
        self,
        case: Case,
        streams: tuple[StreamPlan, ...],
        active_replicas: frozenset[int],
    ) -> dict[tuple[int, int, str], StreamOwners]:
        if not streams:
            return {}
        p = case.runtime.parallel
        bound: dict[tuple[int, int, str], StreamOwners] = {}
        for plan in streams:
            rep = int(plan.rank)
            if rep not in active_replicas:
                raise ModelingError(f"stream_plan_unmatched_rank:{plan.rank}")
            for stage in range(p.pp):
                geom = self._stage_geometry(case, rep, stage)
                if geom.datapath is None:
                    raise ModelingError("stream_plan_datapath_required")
                owners_map = bind_stream_owners(plan, geom.datapath)
                for stream_id, owners in owners_map.items():
                    bound[(rep, stage, stream_id)] = owners
        return bound

    def _compute_structure_payload(
        self,
        case: Case,
        rewritten: RewrittenStep,
        *,
        replicas: tuple[int, ...] | None = None,
        expand_calls: bool = True,
        native_evidence: bool = False,
        source: JsonObject | None = None,
        include_payload: bool = True,
    ) -> tuple[str, JsonObject | None]:
        from mindie_agent.sim.prediction.structure_graph import (
            build_structure_graph,
            structure_inputs_from_graphs,
        )

        req = rewritten.base.request
        requested_step: StepRequest | None = req.step.value if req.step.present else None
        if (
            requested_step is not None
            and rewritten.target_graphs is not None
            and not self.rewrite.rules
        ):
            phys_map = {entry.replica: entry.ops for entry in rewritten.executable}
            graphs_in, options = structure_inputs_from_graphs(
                rewritten.base.case,
                rewritten.target_graphs,
                phase=requested_step.phase,
                tokens=requested_step.tokens,
                context=requested_step.context,
                sequences=requested_step.sequences,
                scope=requested_step.scope,
                source=_structure_source(source),
                expand_calls=expand_calls,
                apply_body_defaults=req.apply_body_defaults,
                replicas=list(replicas) if replicas is not None else None,
                draft_prepare=requested_step.draft_prepare,
                physical_graphs=phys_map,
                media_tokens_per_sequence=(requested_step.media_tokens_per_sequence.value
                                           if requested_step.media_tokens_per_sequence.present else None),
            )
            report = build_structure_graph(
                graphs_in, native_evidence=native_evidence, **options
            )
            gid = str(report["graph_id"])
            if not include_payload:
                return gid, None
            return gid, _structure_payload(report)

        graphs = {entry.replica: entry.ops for entry in rewritten.executable}
        if replicas is not None:
            graphs = {r: graphs[r] for r in replicas if r in graphs}
        phases = {ops[0].phase for ops in graphs.values() if ops and ops[0].phase}
        active_phases = phases - {"idle"}
        inferred_phase: str
        if requested_step is not None:
            inferred_phase = requested_step.phase
        elif len(active_phases) == 1:
            inferred_phase = next(iter(active_phases))
        elif active_phases:
            inferred_phase = "mixed"
        else:
            inferred_phase = "idle" if "idle" in phases else "decode"
        execution: Report = {
            "phase": inferred_phase,
            "scope": requested_step.scope if requested_step is not None else "declared",
        }
        draft_prepare = requested_step.draft_prepare if requested_step is not None else any(
            view.phase == "prefill" and not view.padding and view.draft_prepare
            for replica in graphs for view in rewritten.request_views.get(replica, ())
        )
        if draft_prepare:
            execution["draft_prepare"] = True
        if requested_step is not None and requested_step.media_tokens_per_sequence.present:
            execution["media_tokens_per_sequence"] = requested_step.media_tokens_per_sequence.value
        if rewritten.streams:
            execution["streams"] = {
                str(plan.rank): list(plan.lane_ids()) for plan in rewritten.streams
            }
        report = build_structure_graph(
            graphs,
            model={key: plain_json_value(value) for key, value in case.model.to_dict().items()},
            execution=execution,
            kernels=case.runtime.kernels,
            expand_calls=expand_calls,
            native_evidence=native_evidence,
            source=_structure_source(source),
        )
        gid = str(report["graph_id"])
        if not include_payload:
            return gid, None
        return gid, _structure_payload(report)

    def prepare_base(
        self,
        case: Case,
        request: LoweringRequest,
        /,
        *,
        scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan,
        stack_lowering_plan: StackLoweringPlan,
    ) -> ResolvedBase:
        """Build the single contract-injected ``ResolvedBase`` with zero fallback re-resolution."""
        eff_scenario, eff_quant, eff_lowering = _reconcile_injected_contracts(
            request,
            scenario_contract=scenario_contract,
            runtime_quant_plan=runtime_quant_plan,
            stack_lowering_plan=stack_lowering_plan,
        )
        return _build_injected_base(
            case,
            request,
            scenario_contract=eff_scenario,
            runtime_quant_plan=eff_quant,
            stack_lowering_plan=eff_lowering,
        )

    @memoized_operation
    def lower(
        self,
        case: Case,
        request: LoweringRequest,
        /,
        *,
        scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan,
        stack_lowering_plan: StackLoweringPlan,
        streams: tuple[StreamPlan, ...] = (),
    ) -> PreparedStep:
        """Lower ``case`` + ``request`` into a prepared step with canonical ``graph_id``."""
        base = self.prepare_base(
            case,
            request,
            scenario_contract=scenario_contract,
            runtime_quant_plan=runtime_quant_plan,
            stack_lowering_plan=stack_lowering_plan,
        )
        rewritten = self.rewrite.apply(base, streams=streams)
        effective_case = (
            consume_target_declaration(base.case, rewritten.target_graphs)
            if rewritten.target_graphs is not None else base.case
        )
        def _build_structure(include_payload: bool) -> tuple[str, Slot[JsonObject]]:
            graph_id, payload = self._compute_structure_payload(
                effective_case, rewritten, include_payload=include_payload,
            )
            return graph_id, EMPTY_SLOT if payload is None else Slot.of(payload)

        structure_cell = _LazyStructureCell(_build_structure)
        scenario = base.scenario_contract.value if base.scenario_contract.present else None
        quant_plan = base.runtime_quant_plan.value if base.runtime_quant_plan.present else None
        semantic_regions = _extract_prepared_semantic_regions(
            rewritten,
            effective_case=effective_case,
            runtime_quant_plan=quant_plan,
            stack_id=scenario.stack_id if scenario is not None else quant_plan.stack_id if quant_plan is not None else "",
        )
        return PreparedStep(
            graph=rewritten,
            case=effective_case,
            operators=tuple(op for rank in rewritten.executable for op in rank.ops),
            _graph_id=EMPTY_SLOT,
            scenario_contract=scenario,
            runtime_quant_plan=quant_plan,
            stack_lowering_plan=base.stack_lowering_plan.value if base.stack_lowering_plan.present else None,
            semantic_regions=semantic_regions,
            _structure_cell=Slot.of(structure_cell),
        )

    def attach_dual_track_bounds(
        self,
        receipt: EngineStepReceipt,
        *,
        dual_track_bounds: DualTrackBoundSummary | None = None,
        ladder_report: _DualTrackReport | None = None,
        t_obs_ns: int | None = None,
    ) -> EngineStepReceipt:
        """Propagate L0 ``DualTrackBoundSummary`` onto an ``EngineStepReceipt``."""
        return propagate_receipt_dual_track_bounds(
            receipt,
            dual_track_bounds=dual_track_bounds,
            ladder_report=ladder_report,
            t_obs_ns=t_obs_ns,
        )

    @memoized_operation
    def project_structure(
        self,
        step: PreparedStep,
        request: StructureRequest,
        /,
    ) -> StructureExport:
        """Project a canonical ``StructureExport`` sealed by ``graph_id``."""
        if (
            not request.replicas.present
            and request.expand_calls
            and not request.native_evidence
            and not request.source.present
            and step.structure_payload.present
        ):
            return StructureExport(graph_id=step.graph_id, payload=step.structure_payload.value)
        graph_id, payload = self._compute_structure_payload(
            step.case,
            step.graph,
            replicas=request.replicas.value if request.replicas.present else None,
            expand_calls=request.expand_calls,
            native_evidence=request.native_evidence,
            source=request.source.value if request.source.present else None,
        )
        assert payload is not None
        return StructureExport(graph_id=graph_id, payload=payload)


@_bounded_lru_cache(maxsize=1)
def default_spine() -> PredictionSpine:
    """Return the shared default ``PredictionSpine`` instance."""
    return PredictionSpine()


__all__ = (
    "PredictionSpine",
    "PreparedStep",
    "default_spine",
    "pack_step_transport_obligations",
    "propagate_receipt_dual_track_bounds",
    "resolve_step_transport_obligations",
)


@runtime_checkable
class _CacheClearable(Protocol):
    def cache_clear(self) -> None: ...


def _clear_cache(cache: Hashable) -> None:
    if isinstance(cache, _CacheClearable):
        cache.cache_clear()


def clear_evaluation_memos() -> None:
    import sys

    from mindie_agent.sim.prediction.engine_periodic.interner import (
        reset_state_caches as clear_interner,
    )
    from mindie_agent.sim.prediction.program.physical_key import _normalize_reference_cached
    from mindie_agent.sim.templates.catlass_lower import _PURE_LOWER_CACHE

    clear_operation_memos()
    clear_interner()
    _clear_cache(_normalize_reference_cached)
    _PURE_LOWER_CACHE.clear()
    # Release only caches belonging to modules already used by the evaluation.
    prefix = "mindie_agent.sim.prediction."
    if prefix + "ownership" in sys.modules:
        from .ownership import _full_units, _partition_template, _unit_mask, unit_group

        for cache in (unit_group, _full_units, _unit_mask, _partition_template):
            cache.cache_clear()
    if prefix + "operators.sharedkv.leaf" in sys.modules:
        from .operators.sharedkv.leaf import query_partitions

        clear_query_cache: _CacheClearable = query_partitions
        clear_query_cache.cache_clear()
    if prefix + "sharding.routing" in sys.modules:
        from .sharding.routing import _explicit_ledger, ledger

        if isinstance(ledger, _CacheClearable):
            ledger.cache_clear()
        _clear_cache(_explicit_ledger)
    if prefix + "engine_periodic.frontier" in sys.modules:
        from .engine_periodic.frontier import _freeze_pair_slots

        frontier_cache: _CacheClearable = _freeze_pair_slots
        frontier_cache.cache_clear()
