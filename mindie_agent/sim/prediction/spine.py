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

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import clear_operation_memos, memoized_operation
from mindie_agent.sim.ir.feature_plan import CapturedExecutionMode
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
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
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    RecipeBindingOriginEntry,
    RuntimeExecutionOverrides,
    ShippingCollectivePolicy,
    Software,
    StackExtraOptions,
)
from mindie_agent.sim.schema.scenario_contracts import DualTrackBoundSummary, ScenarioContract
from mindie_agent.sim.schema.stack_contracts import (
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackPairs,
    compile_selector_lowering_policy,
)
from mindie_agent.sim.schema.step import (
    EngineStepReceipt,
    FrozenJsonMapping,
    JsonObject,
    LoweringRequest,
    OpOccurrence,
    OriginKind,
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

from .evaluation import Report, ReportValue
from .ownership import _bounded_lru_cache
from .rewrite import RewritePipeline, RewrittenStep
from .streams import StreamPlan
from .structure_physical import _node_program_label
from .structure_types import LogicalTargetGraphSet, consume_target_declaration

if TYPE_CHECKING:
    from mindie_agent.sim.schema.step import StepRequest

    from .operator_analysis import LogicalModelGraphSet
    from .results import _TransportRecord, _TransportValue

_ORIGIN_KINDS: tuple[OriginKind, ...] = ("caller", "stack_profile", "body_default")
_CAPTURE_MODES: tuple[CapturedExecutionMode, ...] = (
    "", "NONE", "PIECEWISE", "FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE",
)
_PLAN_METADATA_OPTION_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({"mla_prolog": frozenset({"preprocess_mode"})})
_STACK_PASS_TO_TRANSFORM_PASSES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "norm_quant_fusion": ("norm_quant", "residual_norm"),
    "mm_reduce_scatter_fusion": ("tp_mc2_overlap",),
    "add_rmsnorm_quant_fusion": ("norm_quant", "residual_norm"),
})
_SPINE_COMM_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "pp_p2p", "tp_allreduce",
    "matmul_reduce_scatter", "allgather_matmul", "all_gather_matmul", "mc2_transport", "mc2_protocol",
})


class PreparedStep:
    """Prepared lowering session with a lazily materialized structure digest."""

    __slots__ = (
        "graph", "case", "operators", "_graph_id", "_structure_payload", "scenario_contract",
        "runtime_quant_plan", "stack_lowering_plan", "semantic_regions", "_structure_cell",
    )

    def __init__(
        self, graph: RewrittenStep, case: Case, operators: tuple[LogicalOpNode, ...], _graph_id: Slot[str],
        _structure_payload: Slot[JsonObject] = EMPTY_SLOT, scenario_contract: ScenarioContract | None = None,
        runtime_quant_plan: RuntimeQuantPlan | None = None, stack_lowering_plan: StackLoweringPlan | None = None,
        semantic_regions: tuple[SemanticRegion, ...] = (), *, _structure_cell: Slot[_LazyStructureCell] = EMPTY_SLOT,
    ) -> None:
        self.graph, self.case, self.operators = graph, case, operators
        self._graph_id, self._structure_payload = _graph_id, _structure_payload
        self.scenario_contract, self.runtime_quant_plan = scenario_contract, runtime_quant_plan
        self.stack_lowering_plan, self.semantic_regions, self._structure_cell = stack_lowering_plan, semantic_regions, _structure_cell

    @property
    def graph_id(self) -> str:
        return self._graph_id.value if self._graph_id.present else self._structure_cell.value.graph_id()

    @property
    def structure_payload(self) -> Slot[JsonObject]:
        return self._structure_cell.value.structure_payload() if self._structure_cell.present else self._structure_payload

    def __reduce__(self) -> tuple[type[PreparedStep], tuple[
        RewrittenStep, Case, tuple[LogicalOpNode, ...], Slot[str], Slot[JsonObject],
        ScenarioContract | None, RuntimeQuantPlan | None, StackLoweringPlan | None, tuple[SemanticRegion, ...],
    ]]:
        return (PreparedStep, (
            self.graph, self.case, self.operators, Slot.of(self.graph_id), self.structure_payload,
            self.scenario_contract, self.runtime_quant_plan, self.stack_lowering_plan, self.semantic_regions,
        ))

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "graph": encode(self.graph), "case": encode(self.case), "operators": encode(self.operators),
            "graph_id": encode(self.graph_id), "structure_payload": encode(self.structure_payload),
            "scenario_contract": encode(self.scenario_contract), "runtime_quant_plan": encode(self.runtime_quant_plan),
            "stack_lowering_plan": encode(self.stack_lowering_plan), "semantic_regions": encode(self.semantic_regions),
        }


@runtime_checkable
class _SemanticProgram(Protocol):
    @property
    def semantic_regions(self) -> Sequence[SemanticRegion]: ...


@runtime_checkable
class _ProgramGraphs(Protocol):
    def program(self, replica: int, /) -> _SemanticProgram: ...


@runtime_checkable
class _ProgramsCarrier(Protocol):
    @property
    def programs(self) -> Mapping[int, _SemanticProgram]: ...


def _has_program(
    graphs: LogicalTargetGraphSet | LogicalModelGraphSet | None,
) -> TypeGuard[_ProgramGraphs]:
    return isinstance(graphs, _ProgramGraphs)


def _has_programs(
    graphs: LogicalTargetGraphSet | LogicalModelGraphSet | None,
) -> TypeGuard[_ProgramsCarrier]:
    return isinstance(graphs, _ProgramsCarrier)


def _extract_prepared_semantic_regions(
    rewritten: RewrittenStep, *, effective_case: Case, runtime_quant_plan: RuntimeQuantPlan | None, stack_id: str,
) -> tuple[SemanticRegion, ...]:
    """Attach each prepared semantic boundary to its executable owner."""
    from .semantic_regions import (
        build_semantic_regions_logical,
        reattach_semantic_regions_logical,
    )
    from .structure_types import _resolve_semantic_context
    from .topology import Topology

    parallel = effective_case.runtime.parallel
    topology = Topology(effective_case.machine, parallel)
    tg = rewritten.target_graphs
    owned: dict[tuple[int, int, int, str], SemanticRegion] = {}
    for replica, nodes in rewritten.executable_nodes:
        if not nodes:
            continue
        regions: tuple[SemanticRegion, ...] = ()
        if _has_programs(tg) and replica in tg.programs:
            regions = tuple(tg.programs[replica].semantic_regions)
        elif _has_program(tg) and callable(tg.program) and isinstance(prog := tg.program(replica), _SemanticProgram):
            regions = tuple(prog.semantic_regions)
        if regions:
            if {oid for r in regions for oid in r.op_ids} != {node.op_id for node in nodes}:
                regions = reattach_semantic_regions_logical(regions, nodes, parallel=parallel)
        elif runtime_quant_plan is not None:
            eff_stack, eff_scope = _resolve_semantic_context(
                effective_case.model, effective_case.runtime, quant_plan=runtime_quant_plan, stack_id=stack_id,
            )
            regions = build_semantic_regions_logical(
                nodes, parallel=parallel, quant_plan=runtime_quant_plan, stack_id=eff_stack, scope=eff_scope,
            )
        for region in regions:
            die = topology.ranks(replica, region.stage)[0]
            owned.setdefault((replica, region.stage, die, region.region_id), replace(region, replica=replica, die=die))
    return tuple(owned.values())


@runtime_checkable
class _DualTrackReport(Protocol):
    @property
    def dual_track_bounds(self) -> DualTrackBoundSummary | None: ...


def propagate_receipt_dual_track_bounds(
    receipt: EngineStepReceipt, *, dual_track_bounds: DualTrackBoundSummary | None = None,
    ladder_report: _DualTrackReport | None = None, t_obs_ns: int | None = None,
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
    obs = candidate.t_obs_ns.value if candidate.t_obs_ns.status == "present" else None
    eff = replace(candidate, t_obs_ns=Metric.present(int(t_obs_ns))) if (t_obs_ns is not None and obs != int(t_obs_ns)) else candidate
    validate_dual_track_bound_chains(eff)
    return receipt if (receipt.dual_track_bounds.present and receipt.dual_track_bounds.value == eff) else replace(receipt, dual_track_bounds=Slot.of(eff))


def _reconcile_injected_contracts(
    request: LoweringRequest, *, scenario_contract: ScenarioContract,
    runtime_quant_plan: RuntimeQuantPlan, stack_lowering_plan: StackLoweringPlan,
) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    if not isinstance(scenario_contract, ScenarioContract):
        raise ModelingError("spine_lower_scenario_contract_required")
    if not isinstance(runtime_quant_plan, RuntimeQuantPlan):
        raise ModelingError("spine_lower_runtime_quant_plan_required")
    if not isinstance(stack_lowering_plan, StackLoweringPlan):
        raise ModelingError("spine_lower_stack_lowering_plan_required")
    if request.scenario_contract.present and request.scenario_contract.value.digest() != scenario_contract.digest():
        raise ModelingError("spine_lower_scenario_contract_conflict")
    if request.runtime_quant_plan.present and request.runtime_quant_plan.value.plan_digest != runtime_quant_plan.plan_digest:
        raise ModelingError("spine_lower_runtime_quant_plan_conflict")
    if runtime_quant_plan.plan_digest != scenario_contract.quant_plan.plan_digest:
        raise ModelingError("spine_lower_quant_plan_scenario_mismatch")
    if request.stack_lowering_plan.present and request.stack_lowering_plan.value.plan_digest != stack_lowering_plan.plan_digest:
        raise ModelingError("spine_lower_stack_lowering_plan_conflict")
    if stack_lowering_plan.plan_digest != scenario_contract.lowering_plan.plan_digest:
        raise ModelingError("spine_lower_lowering_plan_scenario_mismatch")
    return scenario_contract, runtime_quant_plan, stack_lowering_plan


def _map_executable_lowering_passes(
    existing_passes: tuple[str, ...], stack_passes: tuple[str, ...], *, excluded: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    from mindie_agent.sim.prediction.transforms import LOWERING_PASSES_LOGICAL

    excluded_mapped = set(excluded)
    for ex in excluded:
        excluded_mapped.update(_STACK_PASS_TO_TRANSFORM_PASSES.get(ex, ()))
    out = list(existing_passes)
    for name in stack_passes:
        if name in excluded:
            continue
        targets: tuple[str, ...]
        if name in LOWERING_PASSES_LOGICAL:
            targets = (name,)
        else:
            targets = lookup_or(_STACK_PASS_TO_TRANSFORM_PASSES, name, ())
        for mapped in targets:
            if mapped in LOWERING_PASSES_LOGICAL and mapped not in excluded_mapped and mapped not in out:
                out.append(mapped)
    return tuple(out)


def _lowering_origin(overrides: RuntimeExecutionOverrides, selector: str) -> str | None:
    found = overrides.binding_origin_for("lowerings", selector)
    return found.value if found.present else None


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
    ) -> Software: ...


def _shipping_collective_policy(
    entries: StackPairs,
) -> ShippingCollectivePolicy:
    fields_map = {k: str(v) for k, v in entries if isinstance(v, str)}
    return ShippingCollectivePolicy(
        allreduce_algo=fields_map.get("allreduce_algo") or "",
        allgather_algo=fields_map.get("allgather_algo") or "",
        reduce_scatter_algo=fields_map.get("reduce_scatter_algo") or "",
        alltoall_algo=fields_map.get("alltoall_algo") or "",
        alltoallv_algo=fields_map.get("alltoallv_algo") or "",
        transport=fields_map.get("transport") or "",
    )


def _build_injected_base(
    case: Case, request: LoweringRequest, *, scenario_contract: ScenarioContract,
    runtime_quant_plan: RuntimeQuantPlan, stack_lowering_plan: StackLoweringPlan,
) -> ResolvedBase:
    """[Cohesive-Pipeline] Assemble the injected baseline spine workload and operator binding map."""
    from mindie_agent.sim.prediction.binding_provenance import (
        binding_option_keys,
        declared_selectors,
    )
    from mindie_agent.sim.prediction.implementation_selection import (
        ALLOWED_BINDING_ORIGINS,
    )

    runtime = case.runtime
    exec_ov = runtime.execution_overrides
    shard_ov = runtime.sharding_overrides
    stack_ctx = runtime.stack_context
    spine_slot = runtime.spine_contract
    auto_lowerings = frozenset(exec_ov.automatic_lowerings)
    kernels: Report = deepcopy(_declaration_record(runtime.kernels))
    layouts = deepcopy(dict(runtime.tensor_layouts))
    lowerings = _declaration_record(kernels.get("lowerings"))
    selector_remap: dict[str, str] = {}
    compile_policy: Callable[[Sequence[tuple[RecipeLoweringBinding, Mapping[str, ReportValue]]]], ReportValue] = partial(compile_selector_lowering_policy)

    exec_policy = exec_ov.execution_policy
    enable_mlapo = exec_ov.enable_mlapo
    ship_coll = shard_ov.shipping_collective_policy
    fused_mc2_override: int | None = None

    if request.tier == "unmerge":
        lowerings = {k: v for k, v in lowerings.items() if _lowering_origin(exec_ov, k) == "caller"}
        base_pol = exec_policy.value if exec_policy.present else OpExecutionPolicy()
        exec_policy = Slot.of(replace(base_pol, automatic_optional_fusions=Slot.of(False)))
    else:
        lowerings = {
            k: v for k, v in lowerings.items()
            if _lowering_origin(exec_ov, k) not in {"stack_profile", "body_default"}
            and k not in auto_lowerings
        }
        grouped_bindings: dict[str, list[tuple[RecipeLoweringBinding, Mapping[str, ReportValue]]]] = {}
        for binding in stack_lowering_plan.recipe_bindings:
            opts_dict = dict(binding.options) if binding.options else {}
            if binding.collective_policy and not ship_coll.present:
                ship_coll = Slot.of(_shipping_collective_policy(binding.collective_policy))
            selectors = declared_selectors(binding.recipe_id)
            if not selectors:
                if binding.recipe_id == "ascend_mlapo_decode":
                    enable_mlapo = Slot.of(True)
                elif binding.recipe_id == "cann_megamoe_fusion" and "enable_fused_mc2" in opts_dict:
                    fused_mc2_override = _report_int(opts_dict["enable_fused_mc2"])
                continue
            if binding.selector not in selectors:
                raise ModelingError(f"spine_lowering_selector_mismatch:{binding.selector}:{binding.recipe_id}:allowed={sorted(selectors)}")
            canon_selector = selector_remap[binding.selector] = binding.selector
            plan_meta_keys = _PLAN_METADATA_OPTION_KEYS.get(canon_selector, frozenset())
            allowed_opt_keys = binding_option_keys(binding.recipe_id)
            if unknown := sorted(k for k in opts_dict if k not in allowed_opt_keys and k not in plan_meta_keys):
                raise ModelingError(f"spine_lowering_option_unknown:{canon_selector}:{binding.recipe_id}:{unknown}")
            grouped_bindings.setdefault(canon_selector, []).append((binding, {k: v for k, v in opts_dict.items() if k in allowed_opt_keys}))
        for canon_selector, entries in grouped_bindings.items():
            lowerings.setdefault(canon_selector, compile_policy(entries))

    if stack_lowering_plan.collective_policy and not ship_coll.present:
        ship_coll = Slot.of(_shipping_collective_policy(stack_lowering_plan.collective_policy))

    analytical_impls = list(exec_ov.analytical_implementations)
    if ("kda" not in set(selector_remap.values()) and _lowering_origin(exec_ov, "kda") != "caller"
            and any(str(p.attention).lower() == "kda" for p in case.model.layer_plans)
            and "kda" not in analytical_impls):
        analytical_impls.append("kda")
    if lowerings:
        kernels["lowerings"] = lowerings
    elif "lowerings" in kernels:
        kernels["lowerings"] = {}
    for scope_key, role_key, layout_name in stack_lowering_plan.tensor_layouts:
        layouts[f"{scope_key}.{role_key}" if scope_key else role_key] = layout_name

    origins: list[tuple[str, OriginKind]] = []
    origin_entries: dict[str, RecipeBindingOriginEntry] = {e.binding_key: e for e in exec_ov.recipe_binding_origins}
    for key, origin in stack_lowering_plan.binding_origins:
        if origin not in ALLOWED_BINDING_ORIGINS:
            raise ModelingError(f"spine_binding_origin_invalid:{key}:{origin!r}:allowed={sorted(ALLOWED_BINDING_ORIGINS)}")
        typed_origin = operator_choice(origin, _ORIGIN_KINDS)
        origins.append((key, typed_origin))
        section, name = key.split(".", 1) if "." in key else ("lowerings", lookup_or(selector_remap, key, key))
        origin_entries[f"{section}.{name}"] = RecipeBindingOriginEntry(f"{section}.{name}", typed_origin)

    runtime_passes = runtime.lowering_passes
    drop_tp_mc2 = stack_lowering_plan.track == "target" and "mm_reduce_scatter_fusion" not in stack_lowering_plan.lowering_passes
    if drop_tp_mc2:
        runtime_passes = tuple(n for n in runtime_passes if n != "tp_mc2_overlap")
    auto_fusions = exec_policy.value.automatic_optional_fusions.value_or(True) if exec_policy.present else True
    if request.tier == "unmerge":
        runtime_passes = ()
    elif stack_lowering_plan.lowering_passes and auto_fusions:
        excluded_opt = frozenset(
            x.strip() for x in (spine_slot.value.requested_options.exclude_optimizations if spine_slot.present else ()) if x.strip()
        )
        if exec_passes := _map_executable_lowering_passes(tuple(runtime_passes), tuple(stack_lowering_plan.lowering_passes), excluded=excluded_opt):
            runtime_passes = exec_passes

    cap_mode, cap_keys, pw_keys, buckets = runtime.graph_capture_mode, runtime.graph_capture_keys, runtime.piecewise_capture_keys, runtime.graph_buckets
    cap_exec_override: CapturedExecutionMode | None = None
    if stack_lowering_plan.scheduling.capture_bucket_rule.present:
        proj = stack_lowering_plan.scheduling.capture_bucket_rule.value.project_runtime_capture()
        cap_mode, cap_keys, pw_keys, buckets = proj["graph_capture_mode"], proj["graph_capture_keys"], proj["piecewise_capture_keys"], proj["graph_buckets"]
        cap_exec_override = operator_choice(proj["captured_execution_mode"], _CAPTURE_MODES)
        stack_ctx = replace(stack_ctx, captured_execution_mode=cap_exec_override)
        if exec_policy.present:
            exec_policy = Slot.of(replace(
                exec_policy.value,
                graph_capture_mode=Slot.of(operator_choice(cap_mode, ("none", "piecewise", "full"))),
                captured_execution_mode=Slot.of(cap_exec_override),
            ))

    if fused_mc2_override is not None and spine_slot.present:
        req_opts = spine_slot.value.requested_options
        prev_extra = req_opts.stack_extra_config.value if req_opts.stack_extra_config.present else StackExtraOptions()
        spine_slot = Slot.of(replace(
            spine_slot.value,
            requested_options=replace(req_opts, stack_extra_config=Slot.of(replace(prev_extra, enable_fused_mc2=Slot.of(fused_mc2_override)))),
        ))

    new_exec_ov = replace(
        exec_ov, execution_policy=exec_policy, enable_mlapo=enable_mlapo, automatic_lowerings=(),
        analytical_implementations=tuple(analytical_impls),
        recipe_binding_origins=tuple(origin_entries[k] for k in sorted(origin_entries)),
    )
    new_shard_ov = replace(shard_ov, shipping_collective_policy=ship_coll)

    if stack_lowering_plan.track_spec.present:
        stack_ctx = replace(stack_ctx, abi_track_spec=stack_lowering_plan.track_spec, abi_pr_track="", abi_manifest_bindings=())
    elif stack_lowering_plan.track:
        stack_ctx = replace(stack_ctx, abi_track_spec=EMPTY_SLOT, abi_pr_track=stack_lowering_plan.track, abi_manifest_bindings=())
    update_runtime: _RuntimeUpdate = replace
    bridged_rt = update_runtime(
        runtime, kernels=kernels, tensor_layouts=layouts, lowering_passes=runtime_passes,
        graph_capture_mode=cap_mode, graph_capture_keys=cap_keys, piecewise_capture_keys=pw_keys,
        graph_buckets=buckets,
    )
    updated_rt = replace(
        bridged_rt, environment=runtime.environment, stack_context=stack_ctx, admission=runtime.admission,
        speculative_input=runtime.speculative_input, sharding_overrides=new_shard_ov,
        execution_overrides=new_exec_ov, media_engram=runtime.media_engram,
        spine_contract=spine_slot, profiler_provenance=runtime.profiler_provenance,
    )
    working = replace(case, runtime=updated_rt)
    sc_slot, rq_slot, sl_slot = Slot.of(scenario_contract), Slot.of(runtime_quant_plan), Slot.of(stack_lowering_plan)
    return ResolvedBase(
        case=working, request=replace(request, scenario_contract=sc_slot, runtime_quant_plan=rq_slot, stack_lowering_plan=sl_slot),
        stack=EMPTY_SLOT, recipe_origins=tuple(origins), sources=(),
        scenario_contract=sc_slot, runtime_quant_plan=rq_slot, stack_lowering_plan=sl_slot,
    )


def _append_work_scalars(
    items: list[WorkItem], entries: tuple[tuple[str, WorkUnit, float], ...], dtype_slot: Slot[str],
) -> None:
    items.extend(WorkItem(role, unit, float(amt), dtype_slot) for role, unit, amt in entries if amt)


def _append_resource_work_items(items: list[WorkItem], extra: ResourceWorkTerms, dtype_slot: Slot[str]) -> None:
    _append_work_scalars(items, (
        ("fixpipe", "bytes", extra.fixpipe_bytes), ("hbm_read", "bytes", extra.hbm_read_bytes),
        ("hbm_write", "bytes", extra.hbm_write_bytes), ("l2", "bytes", extra.l2_bytes),
        ("mte1", "bytes", extra.mte1_bytes), ("mte2_aic", "bytes", extra.mte2_aic_bytes),
        ("mte2_aiv", "bytes", extra.mte2_aiv_bytes),
    ), dtype_slot)
    unit_map: Mapping[str, WorkUnit] = {"flops": "flop", "ops": "op", "instructions": "instruction", "bytes": "bytes"}
    for term in extra.extended:
        if term.amount and (unit := unit_map.get(term.unit)) is not None:
            items.append(WorkItem(term.pipe, unit, term.amount, dtype_slot))


def _work_items_logical(node: LogicalOpNode) -> tuple[WorkItem, ...]:
    items: list[WorkItem] = []
    dt = node_primary_dtype(node).value
    dtype_slot = Slot.of(dt) if dt else EMPTY_SLOT
    if node.execution.lowering.resource_work.present:
        extra = node.execution.lowering.resource_work.value
        items.extend(WorkItem("cube", "flop", float(amt), Slot.of(d)) for d, amt in extra.aic_flops if amt)
        _append_work_scalars(items, (
            ("hbm", "bytes", extra.hbm_read_bytes + extra.hbm_write_bytes),
            ("mte2", "bytes", extra.mte2_aic_bytes + extra.mte2_aiv_bytes),
            ("mte3", "bytes", extra.mte3_bytes),
            ("vector", "op", extra.aiv_ops + sum(a for _, a in extra.aiv_ops_by_dtype)),
            ("link", "bytes", node.sharding.wire_bytes.value_or(extra.hccl_bytes)),
        ), dtype_slot)
        _append_resource_work_items(items, extra, dtype_slot)
    elif node.sharding.wire_bytes.present and node.sharding.wire_bytes.value > 0.0:
        items.append(WorkItem("link", "bytes", float(node.sharding.wire_bytes.value), dtype_slot))
    return tuple(items)


def _work_items_physical(kernel: PhysicalKernelOp) -> tuple[WorkItem, ...]:
    items: list[WorkItem] = []
    aic, aiv = kernel_work_totals(kernel)
    dtype_slot = Slot.of(kernel.outputs[0].dtype.value) if kernel.outputs else EMPTY_SLOT
    rd, wr = float(sum(t.physical_bytes for t in kernel.inputs)), float(sum(t.physical_bytes for t in kernel.outputs))
    _append_work_scalars(items, (
        ("cube", "flop", aic), ("hbm", "bytes", rd + wr), ("mte2", "bytes", rd), ("mte3", "bytes", wr), ("vector", "op", aiv),
    ), dtype_slot)
    return tuple(items)


def _work_items(op: LogicalOpNode | PhysicalKernelOp) -> tuple[WorkItem, ...]:
    match op:
        case LogicalOpNode():
            return _work_items_logical(op)
        case PhysicalKernelOp():
            return _work_items_physical(op)


def _wave_breakdown_from_report(report: Mapping[str, ReportValue]) -> WaveBreakdown | None:
    if not isinstance(raw := report.get("wave_breakdown"), Mapping):
        return None
    return WaveBreakdown(
        waves=_report_int(raw["waves"]), active_owners=_report_int(raw["active_owners"]),
        total_owners=_report_int(raw["total_owners"]), tail_owners=_report_int(raw["tail_owners"]),
        cube_ms=_report_float(raw["cube_ms"]), vector_ms=_report_float(raw["vector_ms"]),
        memory_ms=_report_float(raw["memory_ms"]), communication_ms=_report_float(raw["communication_ms"]),
        control_ms=_report_float(raw["control_ms"]), overlap_ratio=_report_float(raw["overlap_ratio"]),
    )


def _occurrence_for_node(case: Case, replica: int, node: LogicalOpNode) -> OpOccurrence:
    par, dies, stage = case.runtime.parallel, case.machine.dies, int(node.stage)
    rank_idx = (int(replica) * par.pp + stage) * (par.tp * par.pcp)
    phys = Slot.of(int(dies[rank_idx].rank)) if 0 <= rank_idx < len(dies) else EMPTY_SLOT
    return OpOccurrence(replica=int(replica), stage=stage, rank=phys, op_id=str(node.op_id))


def _parse_exec_transport_key(raw_key: Hashable, val: Mapping[str, ReportValue]) -> tuple[int, int, str]:
    rep = _report_int(r) if (r := val.get("replica")) is not None else 0
    stage = _report_int(s) if (s := val.get("stage")) is not None else 0
    oid = str(o) if (o := val.get("op_id")) else ""
    if not oid and isinstance(raw_key, str) and raw_key.startswith("r") and ":" in raw_key:
        prefix, tail = raw_key.split(":", 1)
        if prefix[1:].isdigit():
            rep, oid = int(prefix[1:]), tail
    return rep, stage, oid


def _transport_projection_signature_logical(node: LogicalOpNode) -> tuple[Hashable, ...]:
    return (
        node.semantic_kind, int(node.stage), node_primary_dtype(node), _node_program_label(node),
        node_matrix_shape(node), node_primary_shape(node), node.logical_inputs, node.logical_outputs,
        node.quant, node.semantics, replace(node.sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT),
        node.execution.moe.megamoe_geometry, node.execution.transport,
    )


def _rebind_transport_receipt(
    rep_receipt: Mapping[str, _TransportValue], *, op_id: str, replica: int, stage: int, communicator_id: str,
) -> _TransportRecord:
    out = dict(rep_receipt)
    eff_comm = communicator_id or op_id
    out.update({"op_id": op_id, "replica": int(replica), "stage": int(stage), "communicator_id": eff_comm})
    groups, axis = out.get("groups"), str(out.get("group_axis") or "")
    coll, coset = str(out.get("collective") or ""), str(out.get("coset_id") or "")
    if groups:
        if not isinstance(groups, (list, tuple)):
            raise ModelingError("transport_groups_array_required")
        ranks: list[str] = []
        for g in groups:
            if not isinstance(g, (list, tuple)):
                raise ModelingError("transport_group_array_required")
            ranks.append(",".join(str(_report_int(r)) for r in g))
        out["invocation_id"] = f"{op_id}|s{int(stage)}|{axis}|{coll}|{eff_comm}|{coset}|g:{';'.join(ranks)}"
    else:
        out["invocation_id"] = f"{op_id}|s{int(stage)}|r{int(replica)}|{axis}|{coll}|{eff_comm}|{coset}"
    return out


def _occurrence_order(item: tuple[OpOccurrence, Mapping[str, ReportValue | _TransportValue]]) -> tuple[int, int, int, str]:
    occ, _ = item
    return occ.replica, occ.stage, occ.rank.value_or(-1), occ.op_id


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
    for occ, val in sorted(obs_by_occ.items(), key=_occurrence_order):
        rep, stg, oid = int(occ.replica), int(occ.stage), str(occ.op_id)
        rk = occ.rank.value if occ.rank.present else None
        key = (f"r{rep}:s{stg}:d{rk}:{oid}" if rk is not None else f"r{rep}:s{stg}:{oid}") if rep_op_counts.get((rep, oid), 0) > 1 else f"r{rep}:{oid}"
        out[key] = val
    frozen_entries = [(k, v) for k, v in out.items() if _frozen_receipt(v)]
    if len(frozen_entries) == len(out):
        return FrozenJsonMapping(frozen_entries)
    if not isinstance(frozen := freeze_json_dedup(project_json(out)), FrozenJsonMapping):
        raise ModelingError("transport_obligation_mapping_required")
    return frozen


def _group_missing_transport_nodes(missing: list[LogicalOpNode]) -> tuple[list[LogicalOpNode], dict[str, list[LogicalOpNode]]]:
    reps, by_sig, groups = list[LogicalOpNode](), dict[tuple[Hashable, ...], str](), dict[str, list[LogicalOpNode]]()
    for node in missing:
        sig = _transport_projection_signature_logical(node)
        if (rep_id := by_sig.get(sig)) is None:
            by_sig[sig] = node.op_id
            reps.append(node)
            groups[node.op_id] = [node]
        else:
            groups[rep_id].append(node)
    return reps, groups


def _node_has_transport_demand(node: LogicalOpNode) -> bool:
    if node.semantic_kind == "barrier":
        return False
    if node.sharding.wire_bytes.value_or(0.0) > 0.0:
        return True
    if node.execution.lowering.resource_work.present and node.execution.lowering.resource_work.value.hccl_bytes > 0.0:
        return True
    return node.semantic_kind in _SPINE_COMM_FAMILIES or node.execution.moe.megamoe_geometry.present


def _resolve_step_transport_obligations_logical(
    case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], report: Mapping[str, ReportValue],
) -> tuple[dict[OpOccurrence, _TransportRecord | Report], dict[OpOccurrence, ReshardAction]]:
    from .collectives.band_plan import (
        EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        publish_evaluated_transport_receipt,
    )
    from .collectives.directed_obligations import (
        project_directed_transport_obligations_logical,
    )
    from .collectives.directed_obligations import (
        transport_record as _transport_record,
    )
    from .collectives.topology import Topology
    from .sharding.ports_projection import project_rank_reshard_actions_logical

    par, dies = case.runtime.parallel, case.machine.dies
    p_width = par.tp * par.pcp
    occ_by_rso: dict[tuple[int, int, str], OpOccurrence] = {}
    occ_by_ro: dict[tuple[int, str], list[OpOccurrence]] = {}
    for replica, nodes in graphs.items():
        for node in nodes:
            occ = _occurrence_for_node(case, int(replica), node)
            occ_by_rso[(occ.replica, occ.stage, occ.op_id)] = occ
            occ_by_ro.setdefault((occ.replica, occ.op_id), []).append(occ)

    obs_by_occ: dict[OpOccurrence, _TransportRecord | Report] = {}
    exec_block = report.get("execution")
    if isinstance(raw_exec_obs := exec_block.get("transport_obligations") if isinstance(exec_block, Mapping) else None, Mapping):
        for raw_key, val in raw_exec_obs.items():
            if not isinstance(val, Mapping):
                continue
            rep, stage, oid = _parse_exec_transport_key(raw_key, val)
            if not oid:
                continue
            found_occ = occ_by_rso.get((rep, stage, oid))
            if found_occ is None:
                cands: Sequence[OpOccurrence] = lookup_or(occ_by_ro, (rep, oid), ())
                if len(cands) == 1:
                    resolved_occ = cands[0]
                else:
                    ridx = (rep * par.pp + stage) * p_width
                    phys = Slot.of(int(dies[ridx].rank)) if 0 <= ridx < len(dies) else EMPTY_SLOT
                    resolved_occ = OpOccurrence(replica=rep, stage=stage, rank=phys, op_id=oid)
            else:
                resolved_occ = found_occ
            obs_by_occ[resolved_occ] = (
                dict(val) if val.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
                else _transport_record(
                    publish_evaluated_transport_receipt(
                        val, op_id=resolved_occ.op_id, replica=resolved_occ.replica, stage=resolved_occ.stage,
                    )
                )
            )

    reshard_by_occ: dict[OpOccurrence, ReshardAction] = {}
    topo: Topology | None = None
    for replica, nodes in graphs.items():
        if not nodes:
            continue
        rep_int = int(replica)
        by_stage: dict[int, list[LogicalOpNode]] = {}
        for node in nodes:
            by_stage.setdefault(int(node.stage), []).append(node)
        for stg, stg_nodes in by_stage.items():
            ridx = (rep_int * par.pp + stg) * p_width
            actions = project_rank_reshard_actions_logical(stg_nodes, parallel=par, source_rank=int(dies[ridx].rank) if 0 <= ridx < len(dies) else 0)
            for node in stg_nodes:
                if (act := actions.get(node.op_id)) is not None:
                    reshard_by_occ[_occurrence_for_node(case, rep_int, node)] = act
        if not case.machine.links:
            continue
        missing = [n for n in nodes if _occurrence_for_node(case, rep_int, n) not in obs_by_occ and _node_has_transport_demand(n)]
        if not missing:
            continue
        if topo is None:
            topo = Topology(case.machine, par)
        reps, dup_groups = _group_missing_transport_nodes(missing)
        try:
            projected = project_directed_transport_obligations_logical(reps, topology=topo, replica=rep_int)
        except ValueError as exc:
            raise ModelingError(f"step_transport_projection_failed:r{rep_int}:{exc}") from exc
        for rep_node in reps:
            if (rec := projected.get(rep_node.op_id)) is None:
                continue
            rep_reshard, raw_receipt = rec["reshard"], rec["receipt"]
            rep_receipt: _TransportRecord | None = (
                dict(raw_receipt) if raw_receipt is not None else (
                    _transport_record(publish_evaluated_transport_receipt(
                        rec, op_id=rep_node.op_id, replica=rep_int, stage=int(rep_node.stage),
                    )) if rec["obligations"] is not None else None
                )
            )
            for node in dup_groups[rep_node.op_id]:
                occ = _occurrence_for_node(case, rep_int, node)
                if rep_reshard is not None:
                    reshard_by_occ.setdefault(occ, rep_reshard if node is rep_node else replace(rep_reshard, op_id=node.op_id))
                if rep_receipt is None:
                    continue
                if node is rep_node:
                    obs_by_occ[occ] = rep_receipt
                elif rep_receipt.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA:
                    comm = node.sharding.collective_id
                    obs_by_occ[occ] = _rebind_transport_receipt(
                        rep_receipt, op_id=occ.op_id, replica=occ.replica,
                        stage=_report_int(lookup_or(rep_receipt, "stage", occ.stage)),
                        communicator_id=comm.value.value if comm.present else "",
                    )
                else:
                    obs_by_occ[occ] = _transport_record(publish_evaluated_transport_receipt(rec, op_id=occ.op_id, replica=occ.replica, stage=occ.stage))
    return obs_by_occ, reshard_by_occ


def resolve_step_transport_obligations(
    case: Case, graphs: Mapping[int, Sequence[LogicalOpNode]], report: Mapping[str, ReportValue],
) -> tuple[dict[OpOccurrence, _TransportRecord | Report], dict[OpOccurrence, ReshardAction]]:
    """Consume ``Execution.transport_obligations()`` one-way via canonical receipts keyed by ``OpOccurrence``."""
    return _resolve_step_transport_obligations_logical(
        case, {int(replica): tuple(nodes) for replica, nodes in graphs.items()}, report,
    )


_freeze_structure: Callable[[Report], FrozenJsonValue] = partial(freeze_json_dedup)


def _structure_payload(report: Report) -> FrozenJsonMapping:
    if not isinstance(payload := _freeze_structure(report), FrozenJsonMapping):
        raise ModelingError("structure_payload_mapping_required")
    return payload


def _structure_source(source: JsonObject | None) -> Mapping[str, PlainJsonValue | WireJsonValue] | None:
    if source is None:
        return None
    copy_source: Callable[[JsonObject], Mapping[str, PlainJsonValue | WireJsonValue]] = partial(dict)
    return copy_source(source)


class PredictionSpine:
    """Prepare canonical graph inputs and their read-only structure projection."""

    def __init__(self, rewrite: RewritePipeline | None = None) -> None:
        self.rewrite = RewritePipeline() if rewrite is None else rewrite

    def _compute_structure_payload(
        self, case: Case, rewritten: RewrittenStep, *, replicas: tuple[int, ...] | None = None,
        expand_calls: bool = True, native_evidence: bool = False, source: JsonObject | None = None,
        include_payload: bool = True,
    ) -> tuple[str, JsonObject | None]:
        from mindie_agent.sim.prediction.structure_graph import (
            build_structure_graph,
            structure_inputs_from_graphs,
        )

        req = rewritten.base.request
        requested_step: StepRequest | None = req.step.value if req.step.present else None
        exec_graphs: dict[int, tuple[LogicalOpNode, ...]] = {r: ns for r, ns in rewritten.executable_nodes}
        tg = rewritten.target_graphs
        if requested_step is not None and tg is not None and not self.rewrite.rules:
            graphs_in, options = structure_inputs_from_graphs(
                rewritten.base.case, tg, phase=requested_step.phase, tokens=requested_step.tokens,
                context=requested_step.context, sequences=requested_step.sequences, scope=requested_step.scope,
                source=_structure_source(source), expand_calls=expand_calls, apply_body_defaults=req.apply_body_defaults,
                replicas=list(replicas) if replicas is not None else None, draft_prepare=requested_step.draft_prepare,
                physical_graphs=exec_graphs,
                media_tokens_per_sequence=requested_step.media_tokens_per_sequence.value if requested_step.media_tokens_per_sequence.present else None,
            )
            report = build_structure_graph(graphs_in, native_evidence=native_evidence, **options)
            gid = str(report["graph_id"])
            return (gid, _structure_payload(report)) if include_payload else (gid, None)

        graphs = exec_graphs
        if replicas is not None:
            graphs = {r: graphs[r] for r in replicas if r in graphs}
        phases: set[str] = {str(ops[0].role) for ops in graphs.values() if ops} - {""}
        active_phases = phases - {"idle"}
        inferred: str
        if requested_step is not None:
            inferred = requested_step.phase
        elif len(active_phases) == 1:
            inferred = next(iter(active_phases))
        elif active_phases:
            inferred = "mixed"
        else:
            inferred = "idle" if "idle" in phases else "decode"
        execution: Report = {"phase": inferred, "scope": requested_step.scope if requested_step is not None else "declared"}
        draft_prepare = requested_step.draft_prepare if requested_step is not None else any(
            v.phase == "prefill" and not v.padding and v.draft_prepare for r in graphs for v in lookup_or(rewritten.request_views, r, ())
        )
        if draft_prepare:
            execution["draft_prepare"] = True
        if requested_step is not None and requested_step.media_tokens_per_sequence.present:
            execution["media_tokens_per_sequence"] = requested_step.media_tokens_per_sequence.value
        if rewritten.streams:
            execution["streams"] = {str(p.rank): list(p.lane_ids()) for p in rewritten.streams}
        report = build_structure_graph(
            graphs, model={k: plain_json_value(v) for k, v in case.model.to_dict().items()},
            execution=execution, kernels=case.runtime.kernels, expand_calls=expand_calls,
            native_evidence=native_evidence, source=_structure_source(source),
        )
        gid = str(report["graph_id"])
        return (gid, _structure_payload(report)) if include_payload else (gid, None)

    def prepare_base(
        self, case: Case, request: LoweringRequest, /, *, scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan, stack_lowering_plan: StackLoweringPlan,
    ) -> ResolvedBase:
        """Build the single contract-injected ``ResolvedBase`` with zero fallback re-resolution."""
        sc, rq, sl = _reconcile_injected_contracts(
            request, scenario_contract=scenario_contract, runtime_quant_plan=runtime_quant_plan, stack_lowering_plan=stack_lowering_plan,
        )
        return _build_injected_base(case, request, scenario_contract=sc, runtime_quant_plan=rq, stack_lowering_plan=sl)

    @memoized_operation
    def lower(
        self, case: Case, request: LoweringRequest, /, *, scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan, stack_lowering_plan: StackLoweringPlan, streams: tuple[StreamPlan, ...] = (),
    ) -> PreparedStep:
        """Lower ``case`` + ``request`` into a prepared step with canonical ``graph_id``."""
        base = self.prepare_base(
            case, request, scenario_contract=scenario_contract, runtime_quant_plan=runtime_quant_plan, stack_lowering_plan=stack_lowering_plan,
        )
        rewritten = self.rewrite.apply(base, streams=streams)
        effective_case = consume_target_declaration(base.case, rewritten.target_graphs) if rewritten.target_graphs is not None else base.case

        def _build_structure(include_payload: bool) -> tuple[str, Slot[JsonObject]]:
            gid, payload = self._compute_structure_payload(effective_case, rewritten, include_payload=include_payload)
            return gid, EMPTY_SLOT if payload is None else Slot.of(payload)

        scenario = base.scenario_contract.value if base.scenario_contract.present else None
        quant_plan = base.runtime_quant_plan.value if base.runtime_quant_plan.present else None
        semantic_regions = _extract_prepared_semantic_regions(
            rewritten, effective_case=effective_case, runtime_quant_plan=quant_plan,
            stack_id=scenario.stack_id if scenario is not None else (quant_plan.stack_id if quant_plan is not None else ""),
        )
        return PreparedStep(
            graph=rewritten, case=effective_case,
            operators=tuple(node for _, rank_nodes in rewritten.executable_nodes for node in rank_nodes),
            _graph_id=EMPTY_SLOT, scenario_contract=scenario, runtime_quant_plan=quant_plan,
            stack_lowering_plan=base.stack_lowering_plan.value if base.stack_lowering_plan.present else None,
            semantic_regions=semantic_regions, _structure_cell=Slot.of(_LazyStructureCell(_build_structure)),
        )

    def attach_dual_track_bounds(
        self, receipt: EngineStepReceipt, *, dual_track_bounds: DualTrackBoundSummary | None = None,
        ladder_report: _DualTrackReport | None = None, t_obs_ns: int | None = None,
    ) -> EngineStepReceipt:
        """Propagate L0 ``DualTrackBoundSummary`` onto an ``EngineStepReceipt``."""
        return propagate_receipt_dual_track_bounds(receipt, dual_track_bounds=dual_track_bounds, ladder_report=ladder_report, t_obs_ns=t_obs_ns)

    @memoized_operation
    def project_structure(self, step: PreparedStep, request: StructureRequest, /) -> StructureExport:
        """Project a canonical ``StructureExport`` sealed by ``graph_id``."""
        if (not request.replicas.present and request.expand_calls and not request.native_evidence
                and not request.source.present and step.structure_payload.present):
            return StructureExport(graph_id=step.graph_id, payload=step.structure_payload.value)
        gid, payload = self._compute_structure_payload(
            step.case, step.graph, replicas=request.replicas.value if request.replicas.present else None,
            expand_calls=request.expand_calls, native_evidence=request.native_evidence,
            source=request.source.value if request.source.present else None,
        )
        assert payload is not None
        return StructureExport(graph_id=gid, payload=payload)


@_bounded_lru_cache(maxsize=1)
def default_spine() -> PredictionSpine:
    """Return the shared default ``PredictionSpine`` instance."""
    return PredictionSpine()


__all__ = (
    "PredictionSpine", "PreparedStep", "default_spine", "pack_step_transport_obligations",
    "propagate_receipt_dual_track_bounds", "resolve_step_transport_obligations",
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

    clear_operation_memos()
    clear_interner()
    _clear_cache(_normalize_reference_cached)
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
