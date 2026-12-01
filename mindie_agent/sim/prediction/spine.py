# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single internal lowering, causal replay, and projection spine for ``mindie_sim``.

[Role] Unify stack resolution, graph rewrite, governed operator-family plan
  dispatch, ``runtime.Engine`` replay, certified primal-dual 5-level ladder
  optimization (zero ``0.80x`` heuristic scaling), canonical ``graph_id``
  structure projection, SLA sizing, and topology/P-D sweeps behind one
  ``PredictionSpine`` class.
[Invariants] One fixed-step replay creates exactly one ``ExecutionBindings``
  and one ``CostModel`` via ``EvaluationContext.create``. Governed families
  execute directly through ``RecipeBook`` + ``FamilyDispatcher`` with zero
  adapter shims. ``graph_id`` matches ``mindie_sim.structure.build_structure_graph``.
[Timeouts & Locks] Bounded per-step virtual replay honoring optional
  ``ReplayOptions.deadline_mono``; no locks or device contexts.
[Side-Effect Policy] Pure in-memory evaluation; never mutates caller cases.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, ScenarioContract
from mindie_agent.sim.schema.stack import (
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    StackLoweringPlan,
    compile_selector_lowering_policy,
)
from mindie_agent.sim.schema.step import (
    _LAZY_STRUCTURE,
    EngineStepReceipt,
    FrozenJsonMapping,
    JsonObject,
    JsonValue,
    LoweringRequest,
    OperatorSequenceRow,
    OpOccurrence,
    OriginKind,
    ReplayOptions,
    ResolvedBase,
    ServiceEvaluation,
    SlaCandidate,
    SlaEvaluation,
    SlaRequest,
    StepEvaluation,
    StepRequest,
    StructureExport,
    StructureRequest,
    WaveBreakdown,
    WorkItem,
    _LazyStructureCell,
    coerce_stream,
    freeze_json,
    freeze_json_dedup,
    resolve_arch_family_tag,
    validate_dual_track_bound_chains,
)
from mindie_agent.sim.schema.subgraphs import SemanticRegion

from .body_defaults import consume_target_declaration
from .evaluation import ACTIVE_DEADLINE_MONO, EvaluationContext
from .graph_analysis import graph_costs
from .mechanism import Geometry
from .operators.contracts import (
    OperatorPlanningContext,
    ResolvedOperator,
)
from .operators.recipe_book import recipe_book_from_mapping
from .operators.registry import (
    FamilyDispatcher,
    FamilyRegistry,
    builtin_family_registry,
)
from .program import RecipeBook
from .results import resolve_operator_kernel_binding
from .rewrite import ReplayRecipeBook, RewritePipeline, RewrittenStep
from .streams import MAIN_STREAM, StreamOwners, StreamPlan, bind_stream_owners

MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
DEFAULT_OPTIMIZE_TRIALS = 16
_DEFAULT_REPLAY = ReplayOptions()
_PLAN_METADATA_OPTION_KEYS: Mapping[str, frozenset[str]] = {
    "mla_prolog": frozenset({"preprocess_mode"}),
}


@dataclass(frozen=True, slots=True)
class PreparedStep:
    """Lowered step carrying executable rank graphs, governed plans, and ``graph_id``."""

    graph: RewrittenStep
    case: Case
    operators: tuple[ResolvedOperator, ...]
    graph_id: str
    structure_payload: JsonObject | None = None
    scenario_contract: ScenarioContract | None = None
    runtime_quant_plan: RuntimeQuantPlan | None = None
    stack_lowering_plan: StackLoweringPlan | None = None
    semantic_regions: tuple[SemanticRegion, ...] = ()
    _structure_cell: _LazyStructureCell | None = field(
        default=None, repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )

    def __post_init__(self) -> None:
        if (
            object.__getattribute__(self, "graph_id") is not _LAZY_STRUCTURE
            and object.__getattribute__(self, "structure_payload") is not _LAZY_STRUCTURE
            and object.__getattribute__(self, "_structure_cell") is not None
        ):
            object.__setattr__(self, "_structure_cell", None)

    def __getattribute__(self, name: str) -> object:
        value = object.__getattribute__(self, name)
        if value is _LAZY_STRUCTURE and name in ("graph_id", "structure_payload"):
            cell = object.__getattribute__(self, "_structure_cell")
            if cell is not None:
                return cell.graph_id() if name == "graph_id" else cell.structure_payload()
        return value

    def __reduce__(self):
        return (
            PreparedStep,
            (
                self.graph,
                self.case,
                self.operators,
                self.graph_id,
                self.structure_payload,
                self.scenario_contract,
                self.runtime_quant_plan,
                self.stack_lowering_plan,
                self.semantic_regions,
            ),
        )


def _extract_prepared_semantic_regions(
    rewritten: RewrittenStep,
    *,
    effective_case: Case,
    runtime_quant_plan: RuntimeQuantPlan | None,
    stack_id: str,
) -> tuple[SemanticRegion, ...]:
    """Thread single-source ``SemanticRegion``s from ``ModelProgram.semantic_regions``."""
    if not rewritten.executable:
        return ()
    first_rank = rewritten.executable[0]
    if not first_rank.ops:
        return ()
    tg = rewritten.target_graphs
    if tg is not None and callable(getattr(tg, "program", None)):
        prog = tg.program(first_rank.replica)
        regions = tuple(getattr(prog, "semantic_regions", ()) or ())
        if regions:
            exec_ids = {op.op_id for op in first_rank.ops}
            region_ids = {oid for reg in regions for oid in reg.op_ids}
            if region_ids == exec_ids:
                return regions
            from .frontend.ports import _reattach_semantic_regions
            return _reattach_semantic_regions(
                regions,
                first_rank.ops,
                parallel=effective_case.runtime.parallel,
            )
    if runtime_quant_plan is None:
        return ()
    from .frontend.iteration import _resolve_semantic_context
    from .frontend.ports import build_semantic_regions

    eff_stack, eff_scope = _resolve_semantic_context(
        effective_case.model,
        effective_case.runtime,
        quant_plan=runtime_quant_plan,
        stack_id=stack_id,
    )
    return build_semantic_regions(
        first_rank.ops,
        parallel=effective_case.runtime.parallel,
        quant_plan=runtime_quant_plan,
        stack_id=eff_stack,
        scope=eff_scope,  # type: ignore[arg-type]
    )


def propagate_receipt_dual_track_bounds(
    receipt: EngineStepReceipt,
    *,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    ladder_report: Any = None,
    t_obs_ns: int | None = None,
) -> EngineStepReceipt:
    """Attach L0 ``DualTrackBoundSummary`` cleanly onto an immutable ``EngineStepReceipt``."""
    if not isinstance(receipt, EngineStepReceipt):
        raise ModelingError(f"spine_engine_step_receipt_invalid:{type(receipt).__name__}")
    candidate: Any = dual_track_bounds
    if candidate is None and ladder_report is not None:
        candidate = getattr(ladder_report, "dual_track_bounds", None)
    if candidate is None:
        candidate = receipt.dual_track_bounds
    if candidate is None:
        return receipt
    if not isinstance(candidate, DualTrackBoundSummary):
        raise ModelingError(f"spine_dual_track_bounds_invalid:{type(candidate).__name__}")
    eff = (
        replace(candidate, t_obs_ns=int(t_obs_ns))
        if (t_obs_ns is not None and candidate.t_obs_ns != int(t_obs_ns))
        else candidate
    )
    validate_dual_track_bound_chains(eff)
    if receipt.dual_track_bounds == eff:
        return receipt
    return replace(receipt, dual_track_bounds=eff)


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
        request.scenario_contract is not None
        and request.scenario_contract.digest() != scenario_contract.digest()
    ):
        raise ModelingError("spine_lower_scenario_contract_conflict")
    if (
        request.runtime_quant_plan is not None
        and request.runtime_quant_plan.plan_digest != runtime_quant_plan.plan_digest
    ):
        raise ModelingError("spine_lower_runtime_quant_plan_conflict")
    if runtime_quant_plan.plan_digest != scenario_contract.quant_plan.plan_digest:
        raise ModelingError("spine_lower_quant_plan_scenario_mismatch")
    if (
        request.stack_lowering_plan is not None
        and request.stack_lowering_plan.plan_digest != stack_lowering_plan.plan_digest
    ):
        raise ModelingError("spine_lower_stack_lowering_plan_conflict")
    if stack_lowering_plan.plan_digest != scenario_contract.lowering_plan.plan_digest:
        raise ModelingError("spine_lower_lowering_plan_scenario_mismatch")
    return scenario_contract, runtime_quant_plan, stack_lowering_plan


_STACK_PASS_TO_TRANSFORM_PASSES: dict[str, tuple[str, ...]] = {
    "norm_quant_fusion": ("norm_quant", "residual_norm"),
    "mm_reduce_scatter_fusion": ("tp_mc2_overlap",),
    "add_rmsnorm_quant_fusion": ("norm_quant", "residual_norm"),
}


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


def _lowering_origin(existing_origins: Any, selector: str) -> str | None:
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
    from mindie_agent.sim.prediction.implementation_selection import (
        ALLOWED_BINDING_ORIGINS,
        is_automatic_lowering,
        record_binding_origin,
    )
    from mindie_agent.sim.prediction.program.implementation_registry import IMPLEMENTATIONS

    kernels = deepcopy(dict(case.runtime.kernels))
    meta = deepcopy(dict(case.runtime.metadata))
    layouts = deepcopy(dict(case.runtime.tensor_layouts))
    lowerings = dict(kernels.get("lowerings") or {})
    existing_origins = meta.get(RECIPE_BINDING_ORIGINS_KEY)
    selector_remap: dict[str, str] = {}

    if request.tier == "unmerge":
        lowerings = {
            key: value for key, value in lowerings.items()
            if _lowering_origin(existing_origins, key) == "caller"
        }
        exec_policy = dict(meta.get("execution_policy") or {})
        exec_policy["automatic_optional_fusions"] = False
        meta["execution_policy"] = exec_policy
    else:
        lowerings = {
            key: value for key, value in lowerings.items()
            if _lowering_origin(existing_origins, key) not in {"stack_profile", "body_default"}
            and not is_automatic_lowering(meta, key)
        }
        grouped_bindings: dict[str, list[tuple[RecipeLoweringBinding, dict[str, Any]]]] = {}
        for binding in stack_lowering_plan.recipe_bindings:
            opts_dict = dict(binding.options) if binding.options else {}
            if binding.collective_policy and "shipping_collective_policy" not in meta:
                meta["shipping_collective_policy"] = dict(binding.collective_policy)
            impl = IMPLEMENTATIONS.get(binding.recipe_id)
            if impl is None:
                if binding.recipe_id == "vllm_ascend_mlapo_decode":
                    add_cfg = dict(meta.get("additional_config") or {})
                    add_cfg["enable_mlapo"] = True
                    meta["additional_config"] = add_cfg
                elif binding.recipe_id == "cann_megamoe_fusion" and "enable_fused_mc2" in opts_dict:
                    add_cfg = dict(meta.get("additional_config") or {})
                    add_cfg["enable_fused_mc2"] = int(opts_dict["enable_fused_mc2"])
                    meta["additional_config"] = add_cfg
                continue
            if binding.selector in impl.blocks or binding.selector in impl.operators:
                canon_selector = binding.selector
            else:
                raise ModelingError(
                    f"spine_lowering_selector_mismatch:{binding.selector}:{binding.recipe_id}:"
                    f"allowed={sorted((*impl.blocks, *impl.operators))}"
                )
            selector_remap[binding.selector] = canon_selector
            plan_meta_keys = _PLAN_METADATA_OPTION_KEYS.get(canon_selector, frozenset())
            allowed_opt_keys = frozenset(impl.options)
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
            lowerings.setdefault(canon_selector, compile_selector_lowering_policy(entries))

    if stack_lowering_plan.collective_policy and "shipping_collective_policy" not in meta:
        meta["shipping_collective_policy"] = dict(stack_lowering_plan.collective_policy)

    bound_selectors = set(selector_remap.values())
    meta.pop(AUTOMATIC_LOWERINGS_KEY, None)
    if stack_lowering_plan.track_spec is not None:
        meta["abi_track_spec"] = stack_lowering_plan.track_spec
        meta.pop("abi_pr_track", None)
        meta.pop("abi_manifest_bindings", None)
    elif stack_lowering_plan.track:
        meta["abi_pr_track"] = stack_lowering_plan.track
        meta.pop("abi_track_spec", None)
        meta.pop("abi_manifest_bindings", None)
    if (
        "kda" not in bound_selectors
        and _lowering_origin(existing_origins, "kda") != "caller"
        and any(str(p.attention).lower() == "kda" for p in case.model.layer_plans)
    ):
        analytical = list(meta.get("analytical_implementations") or ())
        if "kda" not in analytical:
            analytical.append("kda")
        meta["analytical_implementations"] = tuple(analytical)
    if lowerings:
        kernels["lowerings"] = lowerings
    elif "lowerings" in kernels:
        kernels["lowerings"] = {}
    for scope_key, role_key, layout_name in stack_lowering_plan.tensor_layouts:
        layouts[f"{scope_key}.{role_key}" if scope_key else role_key] = layout_name

    origins: list[tuple[str, OriginKind]] = []
    meta.setdefault(RECIPE_BINDING_ORIGINS_KEY, {})
    for key, origin in stack_lowering_plan.binding_origins:
        if origin not in ALLOWED_BINDING_ORIGINS:
            raise ModelingError(
                f"spine_binding_origin_invalid:{key}:{origin!r}:allowed={sorted(ALLOWED_BINDING_ORIGINS)}"
            )
        origins.append((key, origin))  # type: ignore[arg-type]
        if "." in key:
            section, name = key.split(".", 1)
        else:
            section, name = "lowerings", selector_remap.get(key, key)
        meta = record_binding_origin(meta, section, name, origin)

    rt_updates: dict[str, Any] = {
        "kernels": kernels,
        "tensor_layouts": layouts,
    }
    if request.tier == "unmerge":
        rt_updates["lowering_passes"] = ()
    elif (stack_lowering_plan.lowering_passes
          and dict(meta.get("execution_policy") or {}).get("automatic_optional_fusions", True)):
        ss_meta = meta.get("single_spine")
        ci_meta = ss_meta.get("contract_inputs") if isinstance(ss_meta, Mapping) else None
        req_ci = ci_meta.get("requested_options") if isinstance(ci_meta, Mapping) else None
        excluded_opt = frozenset(
            str(x).strip()
            for x in (
                (req_ci.get("exclude_optimizations") if isinstance(req_ci, Mapping) else None)
                or ()
            )
            if str(x).strip()
        )
        exec_passes = _map_executable_lowering_passes(
            tuple(case.runtime.lowering_passes),
            tuple(stack_lowering_plan.lowering_passes),
            excluded=excluded_opt,
        )
        if exec_passes:
            rt_updates["lowering_passes"] = exec_passes
    cap_rule = stack_lowering_plan.scheduling.capture_bucket_rule
    if cap_rule is not None:
        proj = cap_rule.project_runtime_capture()
        rt_updates["graph_capture_mode"] = proj["graph_capture_mode"]
        rt_updates["graph_capture_keys"] = proj["graph_capture_keys"]
        rt_updates["piecewise_capture_keys"] = proj["piecewise_capture_keys"]
        rt_updates["graph_buckets"] = proj["graph_buckets"]
        meta["captured_execution_mode"] = proj["captured_execution_mode"]
        if isinstance(meta.get("execution_policy"), Mapping):
            exec_policy = dict(meta["execution_policy"])
            exec_policy["graph_capture_mode"] = proj["graph_capture_mode"]
            exec_policy["captured_execution_mode"] = proj["captured_execution_mode"]
            meta["execution_policy"] = exec_policy
    rt_updates["metadata"] = tuple(sorted(meta.items()))
    working = replace(case, runtime=replace(case.runtime, **rt_updates))
    eff_req = replace(
        request,
        scenario_contract=scenario_contract,
        runtime_quant_plan=runtime_quant_plan,
        stack_lowering_plan=stack_lowering_plan,
    )
    return ResolvedBase(
        case=working,
        request=eff_req,
        stack=None,
        recipe_origins=tuple(origins),
        sources=(),
        scenario_contract=scenario_contract,
        runtime_quant_plan=runtime_quant_plan,
        stack_lowering_plan=stack_lowering_plan,
    )


def _step_seam_metadata(
    step: PreparedStep,
    scenario_contract: ScenarioContract | None,
    bound_table: Any,
) -> dict[str, Any]:
    if (
        scenario_contract is not None
        and step.scenario_contract is not None
        and scenario_contract.digest() != step.scenario_contract.digest()
    ):
        raise ModelingError("spine_run_step_scenario_contract_conflict")
    active_scenario = scenario_contract or step.scenario_contract
    pt_digest = str(getattr(bound_table, "envelope_sha256", "") or "")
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
    for dtype, flops in op.matrix_flops:
        if flops:
            items.append(WorkItem("cube", "flop", float(flops), str(dtype)))
    if not items and op.flops:
        items.append(WorkItem("cube", "flop", float(op.flops), op.dtype or None))
    for role, unit, amount in (
        ("hbm", "bytes", op.hbm_bytes),
        ("mte2", "bytes", op.mte2_bytes),
        ("mte3", "bytes", op.mte3_bytes),
        ("vector", "op", op.vector_ops),
        ("link", "bytes", op.link_bytes),
    ):
        if amount:
            items.append(WorkItem(role, unit, float(amount), op.dtype or None))
    meta = dict(op.metadata) if op.metadata else {}
    for role, amount in sorted(dict(meta.get("resource_work", {})).items()):
        if amount:
            items.append(WorkItem(str(role), "bytes", float(amount), op.dtype or None))
    return tuple(items)


def _parse_occurrence(node_id: str, fallback_replica: int, stage: int) -> OpOccurrence:
    if node_id.startswith("r") and ":" in node_id:
        prefix, op_id = node_id.split(":", 1)
        if prefix[1:].isdigit():
            return OpOccurrence(int(prefix[1:]), stage, None, op_id)
    return OpOccurrence(fallback_replica, stage, None, node_id)


def _wave_breakdown_from_report(report: Mapping[str, Any]) -> WaveBreakdown | None:
    raw = report.get("wave_breakdown")
    if not isinstance(raw, Mapping):
        return None
    return WaveBreakdown(
        waves=int(raw["waves"]),
        active_owners=int(raw["active_owners"]),
        total_owners=int(raw["total_owners"]),
        tail_owners=int(raw["tail_owners"]),
        cube_ms=float(raw["cube_ms"]),
        vector_ms=float(raw["vector_ms"]),
        memory_ms=float(raw["memory_ms"]),
        communication_ms=float(raw["communication_ms"]),
        control_ms=float(raw["control_ms"]),
        overlap_ratio=float(raw["overlap_ratio"]),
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
    return OpOccurrence(replica=int(replica), stage=stage, rank=physical_rank, op_id=str(op.op_id))


def _parse_exec_transport_key(
    raw_key: object,
    val: Mapping[str, Any],
) -> tuple[int, int, str]:
    rep = int(val.get("replica", 0) or 0)
    stage = int(val.get("stage", 0) or 0)
    oid = str(val.get("op_id") or "")
    if not oid and isinstance(raw_key, str) and raw_key.startswith("r") and ":" in raw_key:
        prefix, tail = raw_key.split(":", 1)
        if prefix[1:].isdigit():
            rep = int(prefix[1:])
            oid = tail
    return rep, stage, oid


_NON_TRANSPORT_META_KEYS: frozenset[str] = frozenset({
    "fused_origin_scopes",
    "collective_id",
    "reverse_of_collective",
    "storage",
    "binding_name",
    "receive_allocation",
    "structure_block",
    "structure_role",
    "structure_subgraphs",
    "structure_subgraph_memberships",
    "structure_subgraph_entries",
    "structure_model_scope",
    "graph_segment",
    "layer_scope",
    "producer_scope",
})


def _freeze_sig_value(value: Any) -> Any:
    val_type = type(value)
    if value is None or val_type in (bool, int, float, str):
        return (val_type, value)
    if val_type is tuple or val_type is list:
        return ("T", tuple(_freeze_sig_value(item) for item in value))
    if isinstance(value, Mapping):
        return (
            "M",
            tuple(
                sorted(
                    ((str(k), _freeze_sig_value(v)) for k, v in value.items()),
                    key=lambda kv: kv[0],
                )
            ),
        )
    if isinstance(value, (set, frozenset)):
        return ("S", tuple(sorted((_freeze_sig_value(item) for item in value), key=repr)))
    try:
        hash(value)
    except TypeError:
        return None
    return (val_type, value)


def _transport_projection_signature(op: OpSpec) -> tuple[Any, ...] | None:
    meta_pairs: list[tuple[str, Any]] = []
    for key, val in op.metadata:
        if key in _NON_TRANSPORT_META_KEYS:
            continue
        frozen = _freeze_sig_value(val)
        if frozen is None and val is not None:
            return None
        meta_pairs.append((str(key), frozen))
    meta_pairs.sort(key=lambda kv: kv[0])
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
        op.precision_abi,
        tuple(meta_pairs),
    )


def _rebind_transport_receipt(
    rep_receipt: Mapping[str, Any],
    *,
    op_id: str,
    replica: int,
    stage: int,
    communicator_id: str,
) -> dict[str, Any]:
    out = dict(rep_receipt)
    out["op_id"] = op_id
    out["replica"] = int(replica)
    out["stage"] = int(stage)
    eff_comm = communicator_id or op_id
    out["communicator_id"] = eff_comm
    groups = out.get("groups") or ()
    axis = str(out.get("group_axis") or "")
    coll = str(out.get("collective") or "")
    coset = str(out.get("coset_id") or "")
    if groups:
        group_sig = ";".join(",".join(str(int(r)) for r in grp) for grp in groups)
        out["invocation_id"] = (
            f"{op_id}|s{int(stage)}|{axis}|{coll}|{eff_comm}|{coset}|g:{group_sig}"
        )
    else:
        out["invocation_id"] = (
            f"{op_id}|s{int(stage)}|r{int(replica)}|{axis}|{coll}|{eff_comm}|{coset}"
        )
    return out


def pack_step_transport_obligations(
    obs_by_occ: Mapping[OpOccurrence, Mapping[str, Any]],
) -> Any:
    """Freeze per-occurrence evaluated transport receipts into a JSON-safe step mapping."""
    if not obs_by_occ:
        return FrozenJsonMapping(_deep_frozen=True)
    rep_op_counts: dict[tuple[int, str], int] = {}
    for occ in obs_by_occ:
        ro = (int(occ.replica), str(occ.op_id))
        rep_op_counts[ro] = rep_op_counts.get(ro, 0) + 1
    out: dict[str, Any] = {}
    ordered = sorted(
        obs_by_occ.items(),
        key=lambda kv: (
            int(kv[0].replica),
            int(kv[0].stage),
            int(kv[0].rank) if kv[0].rank is not None else -1,
            str(kv[0].op_id),
        ),
    )
    all_deep_frozen = True
    for occ, val in ordered:
        rep, stg, rk, oid = int(occ.replica), int(occ.stage), occ.rank, str(occ.op_id)
        if rep_op_counts.get((rep, oid), 0) > 1:
            key = f"r{rep}:s{stg}:d{rk}:{oid}" if rk is not None else f"r{rep}:s{stg}:{oid}"
        else:
            key = f"r{rep}:{oid}"
        out[key] = val
        if not (isinstance(val, FrozenJsonMapping) and val._deep_frozen):
            all_deep_frozen = False
    if all_deep_frozen:
        return FrozenJsonMapping(out, _deep_frozen=True)
    return freeze_json_dedup(out)


def _group_missing_transport_ops(
    missing: list[OpSpec],
) -> tuple[list[OpSpec], dict[str, list[OpSpec]]]:
    reps: list[OpSpec] = []
    by_sig: dict[tuple[Any, ...], str] = {}
    groups: dict[str, list[OpSpec]] = {}
    for op in missing:
        sig = _transport_projection_signature(op)
        if sig is None:
            reps.append(op)
            groups[op.op_id] = [op]
            continue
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
    report: Mapping[str, Any],
) -> tuple[dict[OpOccurrence, dict[str, Any]], dict[OpOccurrence, Any]]:
    """Consume ``Execution.transport_obligations()`` one-way via canonical receipts keyed by ``OpOccurrence``."""
    from .collectives.band_plan import (
        EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        publish_evaluated_transport_receipt,
    )
    from .collectives.topology import Topology
    from .frontend.ports import project_directed_transport_obligations, project_rank_reshard_actions

    parallel = case.runtime.parallel
    p_width = parallel.tp * parallel.pcp
    dies = case.machine.dies
    occ_by_rep_stage_op: dict[tuple[int, int, str], OpOccurrence] = {}
    occ_by_rep_op: dict[tuple[int, str], list[OpOccurrence]] = {}
    for replica, ops in graphs.items():
        for op in ops:
            occ = _occurrence_for_op(case, int(replica), op)
            occ_by_rep_stage_op[(occ.replica, occ.stage, occ.op_id)] = occ
            occ_by_rep_op.setdefault((occ.replica, occ.op_id), []).append(occ)

    obs_by_occ: dict[OpOccurrence, dict[str, Any]] = {}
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
                cands = occ_by_rep_op.get((rep, oid), ())
                if len(cands) == 1:
                    occ = cands[0]
                else:
                    rank_idx = (rep * parallel.pp + stage) * p_width
                    phys_rank = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else None
                    occ = OpOccurrence(replica=rep, stage=stage, rank=phys_rank, op_id=oid)
            if val.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA:
                obs_by_occ[occ] = dict(val)
            else:
                obs_by_occ[occ] = publish_evaluated_transport_receipt(
                    val, op_id=occ.op_id, replica=occ.replica, stage=occ.stage,
                )

    reshard_by_occ: dict[OpOccurrence, Any] = {}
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
                or any(k == "megamoe_geometry" and isinstance(v, Mapping) for k, v in op.metadata)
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
        except (ModelingError, ValueError):
            continue
        for rep_op in reps:
            rec = projected.get(rep_op.op_id)
            if rec is None:
                continue
            rep_reshard = rec.get("reshard")
            raw_receipt = rec.get("receipt")
            rep_receipt: dict[str, Any] | None = None
            if isinstance(raw_receipt, Mapping):
                rep_receipt = dict(raw_receipt)
            elif rec.get("obligations") is not None:
                rep_occ = _occurrence_for_op(case, rep_int, rep_op)
                rep_receipt = publish_evaluated_transport_receipt(
                    rec, op_id=rep_occ.op_id, replica=rep_occ.replica, stage=rep_occ.stage,
                )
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
                    dup_comm = str(
                        next((v for k, v in op.metadata if k == "collective_id"), "") or ""
                    )
                    obs_by_occ[occ] = _rebind_transport_receipt(
                        rep_receipt,
                        op_id=occ.op_id,
                        replica=occ.replica,
                        stage=int(rep_receipt.get("stage", occ.stage)),
                        communicator_id=dup_comm,
                    )
                else:
                    obs_by_occ[occ] = publish_evaluated_transport_receipt(
                        rec, op_id=occ.op_id, replica=occ.replica, stage=occ.stage,
                    )
    return obs_by_occ, reshard_by_occ


class PredictionSpine:
    """Single internal orchestration spine for lowering, replay, and projection."""

    def __init__(
        self,
        rewrite: RewritePipeline | None = None,
        families: FamilyRegistry | None = None,
    ) -> None:
        self.families = builtin_family_registry() if families is None else families
        self.dispatcher = FamilyDispatcher(self.families)
        self.rewrite = (
            RewritePipeline(self.families.rewrite_rules())
            if rewrite is None else rewrite
        )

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
        return Geometry.from_devices(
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
                owners_map = bind_stream_owners(plan, geom.datapath)  # type: ignore[arg-type]
                for stream_id, owners in owners_map.items():
                    bound[(rep, stage, stream_id)] = owners
        return bound

    def _admission_memory_view(self, case: Case) -> Any:
        from .runtime.l2_residency import AdmissionMemoryView
        die_l2 = {int(die.rank): int(dict(die.buffers).get("l2", 0)) for die in case.machine.dies}
        if 0 not in die_l2 and case.machine.dies:
            die_l2[0] = int(dict(case.machine.dies[0].buffers).get("l2", 0))
        memory_access = {int(die.rank): die.memory_access for die in case.machine.dies}
        if case.machine.dies:
            memory_access.setdefault(0, case.machine.dies[0].memory_access)
        return AdmissionMemoryView(die_l2, memory_access_by_die=memory_access)

    def _resolve_governed_operators(
        self,
        case: Case,
        rewritten: RewrittenStep,
        book: RecipeBook,
        stream_owners: Mapping[tuple[int, int, str], StreamOwners] = (),  # type: ignore[assignment]
    ) -> tuple[ResolvedOperator, ...]:
        geometries: dict[tuple[int, int], Geometry] = {}
        resolved: list[ResolvedOperator] = []
        p = case.runtime.parallel
        width = p.tp * p.pcp
        owners_lookup = dict(stream_owners) if stream_owners else {}
        admission_view = self._admission_memory_view(case)
        for rank_ops in rewritten.executable:
            for op in rank_ops.ops:
                spec = self.families.match(op)
                if spec is None:
                    continue
                key = (rank_ops.replica, int(op.stage))
                geom = geometries.get(key)
                if geom is None:
                    geom = self._stage_geometry(case, rank_ops.replica, int(op.stage))
                    geometries[key] = geom
                rank_idx = (rank_ops.replica * p.pp + int(op.stage)) * width
                physical_rank = (
                    int(case.machine.dies[rank_idx].rank)
                    if rank_idx < len(case.machine.dies) else None
                )
                meta = dict(op.metadata) if op.metadata else {}
                req_abi = meta.get("requested_abi")
                owners = owners_lookup.get(
                    (rank_ops.replica, int(op.stage), op.stream or MAIN_STREAM)
                )
                ctx = OperatorPlanningContext(
                    occurrence=OpOccurrence(
                        replica=rank_ops.replica,
                        stage=int(op.stage),
                        rank=physical_rank,
                        op_id=op.op_id,
                    ),
                    geometry=geom,
                    datapath=geom.datapath,  # type: ignore[arg-type]
                    recipe_book=book,
                    requested_abi=str(req_abi) if req_abi else None,
                    stream_owners=owners,
                    admission_memory_view=admission_view,
                    **rewritten.sequence_context(rank_ops.replica, op),
                )
                resolved.append(self.dispatcher.resolve_plan(op, ctx))
        return tuple(resolved)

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
        if (
            req.step is not None
            and rewritten.target_graphs is not None
            and not self.rewrite.rules
        ):
            phys_map = {entry.replica: entry.ops for entry in rewritten.executable}
            graphs_in, options = structure_inputs_from_graphs(
                rewritten.base.case,
                rewritten.target_graphs,
                phase=req.step.phase,
                tokens=req.step.tokens,
                context=req.step.context,
                sequences=req.step.sequences,
                scope=req.step.scope,
                source=dict(source) if source is not None else None,
                expand_calls=expand_calls,
                apply_body_defaults=req.apply_body_defaults,
                replicas=list(replicas) if replicas is not None else None,
                draft_prepare=req.step.draft_prepare,
                physical_graphs=phys_map,
                media_tokens_per_sequence=req.step.media_tokens_per_sequence,
            )
            report = build_structure_graph(
                graphs_in, native_evidence=native_evidence, **options
            )
            gid = str(report["graph_id"])
            if not include_payload:
                return gid, None
            return gid, freeze_json_dedup(report)  # type: ignore[return-value]

        graphs = {entry.replica: entry.ops for entry in rewritten.executable}
        if replicas is not None:
            graphs = {r: graphs[r] for r in replicas if r in graphs}
        phases = {ops[0].phase for ops in graphs.values() if ops and ops[0].phase}
        active_phases = phases - {"idle"}
        if req.step is not None:
            inferred_phase = req.step.phase
        elif len(active_phases) == 1:
            inferred_phase = next(iter(active_phases))
        elif active_phases:
            inferred_phase = "mixed"
        else:
            inferred_phase = "idle" if "idle" in phases else "decode"
        exec_meta: dict[str, Any] = {
            "phase": inferred_phase,
            "scope": req.step.scope if req.step is not None else "declared",
        }
        draft_prepare = req.step.draft_prepare if req.step is not None else any(
            view.phase == "prefill" and not view.padding and view.draft_prepare
            for replica in graphs for view in rewritten.request_views.get(replica, ())
        )
        if draft_prepare:
            exec_meta["draft_prepare"] = True
        if req.step is not None and req.step.media_tokens_per_sequence is not None:
            exec_meta["media_tokens_per_sequence"] = req.step.media_tokens_per_sequence
        if rewritten.streams:
            exec_meta["streams"] = {
                str(plan.rank): list(plan.lane_ids()) for plan in rewritten.streams
            }
        report = build_structure_graph(
            graphs,
            model=case.model.to_dict(),
            execution=exec_meta,
            kernels=case.runtime.kernels,
            expand_calls=expand_calls,
            native_evidence=native_evidence,
            source=dict(source) if source is not None else None,
        )
        gid = str(report["graph_id"])
        if not include_payload:
            return gid, None
        return gid, freeze_json_dedup(report)  # type: ignore[return-value]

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
        active_replicas = frozenset(entry.replica for entry in rewritten.executable)
        bound_owners = self._bind_stream_plans(
            effective_case, rewritten.streams, active_replicas
        )
        book = recipe_book_from_mapping(
            effective_case.runtime.kernels, family_registry=self.families
        )
        resolved_ops = self._resolve_governed_operators(
            effective_case, rewritten, book, bound_owners
        )

        def _build_structure(include_payload: bool) -> tuple[str, JsonObject | None]:
            return self._compute_structure_payload(
                effective_case, rewritten, include_payload=include_payload,
            )

        structure_cell = _LazyStructureCell(_build_structure)
        semantic_regions = _extract_prepared_semantic_regions(
            rewritten,
            effective_case=effective_case,
            runtime_quant_plan=base.runtime_quant_plan,
            stack_id=(
                base.scenario_contract.stack_id
                if base.scenario_contract is not None
                else (base.runtime_quant_plan.stack_id if base.runtime_quant_plan is not None else "")
            ),
        )
        return PreparedStep(
            graph=rewritten,
            case=effective_case,
            operators=resolved_ops,
            graph_id=_LAZY_STRUCTURE,
            structure_payload=_LAZY_STRUCTURE,
            scenario_contract=base.scenario_contract,
            runtime_quant_plan=base.runtime_quant_plan,
            stack_lowering_plan=base.stack_lowering_plan,
            semantic_regions=semantic_regions,
            _structure_cell=structure_cell,
        )

    def run_step(
        self,
        step: PreparedStep,
        replay: ReplayOptions = _DEFAULT_REPLAY,
        /,
        *,
        primitives: Any = None,
        primitive_table: Any = None,
        scenario_contract: ScenarioContract | None = None,
    ) -> StepEvaluation:
        """[Cohesive-Pipeline] Execute ``step`` once on ``runtime.Engine`` using a single ``EvaluationContext``."""
        case = step.case
        book = recipe_book_from_mapping(
            case.runtime.kernels, family_registry=self.families, book_cls=ReplayRecipeBook,
        )
        book.graph = step.graph
        evaluation = EvaluationContext.create(
            case, book, primitives, primitive_table=primitive_table
        )
        graphs: Mapping[int, tuple[OpSpec, ...]] = {
            entry.replica: entry.ops for entry in step.graph.executable
        }
        req = step.graph.base.request
        step_req = req.step or StepRequest(phase="decode")
        external_inputs = {"analysis_input": 0.0} if any(
            "analysis_input" in op.deps
            for ops in graphs.values() for op in ops
        ) else None

        token = ACTIVE_DEADLINE_MONO.set(replay.deadline_mono)
        try:
            report = graph_costs(
                case,
                graphs,
                recipes=book,
                primitives=primitives,
                external_inputs=external_inputs,
                include_submission=replay.include_submission,
                isolated=replay.isolated,
                trace_limit=replay.event_limit,
                evaluation=evaluation,
                stream_plans=step.graph.streams or None,
                request_views=step.graph.request_views,
                padded_tokens=step_req.padded_tokens,
                sequence_layout=step_req.layout,
            )
        finally:
            ACTIVE_DEADLINE_MONO.reset(token)

        op_index: dict[tuple[int, str], OpSpec] = {
            (entry.replica, op.op_id): op
            for entry in step.graph.executable
            for op in entry.ops
        }
        prepared_ops_raw = getattr(evaluation, "prepared_ops", None) or report.get("prepared_ops") or {}
        if isinstance(prepared_ops_raw, Mapping):
            for key, val in prepared_ops_raw.items():
                if isinstance(val, OpSpec) and isinstance(key, tuple) and len(key) == 2:
                    op_index[(int(key[0]), str(key[1]))] = val
        resolved_by_occ = {
            (res.occurrence.replica, res.occurrence.op_id): res
            for res in step.operators
        }
        arch_tag = resolve_arch_family_tag(case)
        from .network.peaks import occurrence_transport_bound_ms

        obs_by_occ, reshard_by_occ = resolve_step_transport_obligations(case, graphs, report)
        obs_intern: dict[object, JsonValue] = {}
        obs_id_memo: dict[int, tuple[object, JsonValue]] = {}
        frozen_obs_by_occ: dict[OpOccurrence, JsonObject] = {}
        ob_bound_by_occ: dict[OpOccurrence, float] = {}
        for ob_occ, raw_ob in obs_by_occ.items():
            ob_bound = occurrence_transport_bound_ms(raw_ob)
            if ob_bound is not None:
                ob_bound_by_occ[ob_occ] = ob_bound[0]
            frozen_obs_by_occ[ob_occ] = freeze_json_dedup(
                raw_ob, intern=obs_intern, id_memo=obs_id_memo,
            )  # type: ignore[assignment]
        del obs_by_occ, obs_intern, obs_id_memo
        rows: list[OperatorSequenceRow] = []
        p = case.runtime.parallel
        width = p.tp * p.pcp
        timeline = report.get("timeline") or report.get("operators") or ()
        occ_by_node: dict[str, OpOccurrence] = {}
        row_occs: list[OpOccurrence] = []
        for row in timeline:
            replica = int(row.get("replica", 0))
            op_id = str(row.get("op_id", ""))
            spec = op_index.get((replica, op_id))
            stage = int(spec.stage) if spec is not None else int(row.get("stage", 0))
            res = resolved_by_occ.get((replica, op_id))
            rank_idx = (replica * p.pp + stage) * width
            physical_rank = (
                res.occurrence.rank
                if res is not None
                else (int(case.machine.dies[rank_idx].rank)
                      if 0 <= rank_idx < len(case.machine.dies) else None)
            )
            occ = OpOccurrence(replica=replica, stage=stage, rank=physical_rank, op_id=op_id)
            row_occs.append(occ)
            if physical_rank is not None:
                occ_by_node[f"r{replica}:s{stage}:d{physical_rank}:{op_id}"] = occ
            occ_by_node[f"r{replica}:s{stage}:{op_id}"] = occ
            occ_by_node[f"r{replica}:{op_id}"] = occ
            if row.get("id"):
                occ_by_node[str(row["id"])] = occ
        for ordinal, (row, occ) in enumerate(zip(timeline, row_occs, strict=False)):
            replica = occ.replica
            op_id = occ.op_id
            stage = occ.stage
            spec = op_index.get((replica, op_id))
            res = resolved_by_occ.get((replica, op_id))
            preds = tuple(
                occ_by_node.get(str(dep))
                or _parse_occurrence(str(dep), replica, stage)
                for dep in row.get("predecessors", ())
            )
            impl = (
                res.implementation
                if res is not None else str(row.get("program") or row.get("recipe") or "")
            )
            effective_spec = spec if spec is not None else (res.op if res is not None else None)
            ready = row.get("ready_ms")
            complete = row.get("complete_ms")
            iso = row.get("isolated_ms")
            stream_val = effective_spec.stream if effective_spec is not None else row.get("stream")
            fam_val = str(row.get("family", "") or (effective_spec.family if effective_spec is not None else ""))
            kb = resolve_operator_kernel_binding(
                effective_spec, family=fam_val, implementation=impl, arch_family=arch_tag, resolved=res,
            )
            rows.append(OperatorSequenceRow(
                occurrence=occ,
                ordinal=ordinal,
                family=fam_val,
                implementation=impl,
                predecessors=preds,
                stream=coerce_stream(stream_val),
                shape=tuple(int(x) for x in (effective_spec.local_shape if effective_spec is not None else ())),
                dtype=str(effective_spec.dtype if effective_spec is not None else ""),
                work=_work_items(effective_spec) if effective_spec is not None else (),
                ready_ms=float(ready) if ready is not None else None,
                start_ms=float(ready) if ready is not None else None,
                end_ms=float(complete) if complete is not None else None,
                isolated_ms=float(iso) if iso is not None else None,
                kernel_binding=kb,
                precision_abi=(effective_spec.precision_abi if effective_spec is not None else None),
                recipe=str(effective_spec.recipe if effective_spec is not None else (row.get("recipe") or "")),
                op_spec=effective_spec,
                sources=(res.sources if res is not None else ()),
                transport_obligations=frozen_obs_by_occ.get(occ),
                reshard_action=reshard_by_occ.get(occ),
                transport_bound_ms=ob_bound_by_occ.get(occ),
            ))

        pipelines = tuple(
            res.descriptor for res in step.operators if res.descriptor is not None
        )
        accel = report.get("accel_status") or {}
        wave = _wave_breakdown_from_report(report)
        duration_ms = float(report["duration_ms"])
        engine_backend = str(
            report.get("engine_backend")
            or accel.get("accel_backend")
            or accel.get("backend")
            or ""
        )
        native_steps = int(accel.get("native_steps", 0) or 0)
        del report
        bound_pt = (
            False if primitive_table is False else evaluation.bindings.primitive_table
        )
        seam_meta = _step_seam_metadata(
            step, scenario_contract, None if bound_pt is False else bound_pt
        )
        step_transport_obs = pack_step_transport_obligations(frozen_obs_by_occ)
        raw_gid = object.__getattribute__(step, "graph_id")
        cell = object.__getattribute__(step, "_structure_cell")
        if raw_gid is _LAZY_STRUCTURE and cell is not None:
            cached_gid = cell.cached_graph_id()
            if cached_gid is not None:
                eval_gid: Any = cached_gid
                eval_lazy_cell: _LazyStructureCell | None = None
            else:
                eval_gid = _LAZY_STRUCTURE
                eval_lazy_cell = cell
        else:
            eval_gid = step.graph_id
            eval_lazy_cell = None
        return StepEvaluation(
            graph_id=eval_gid,
            request=step_req,
            tier=req.tier,
            span_ms=duration_ms,
            operators=tuple(rows),
            pipelines=pipelines,
            wave_breakdown=wave,
            accel_backend=engine_backend,
            native_steps=native_steps,
            primitive_table=bound_pt,
            streams=step.graph.streams,
            effective_case=case,
            transport_obligations=step_transport_obs,  # type: ignore[arg-type]
            _lazy_graph_id=eval_lazy_cell,
            **seam_meta,
        )

    def attach_dual_track_bounds(
        self,
        receipt: EngineStepReceipt,
        *,
        dual_track_bounds: DualTrackBoundSummary | None = None,
        ladder_report: Any = None,
        t_obs_ns: int | None = None,
    ) -> EngineStepReceipt:
        """Propagate L0 ``DualTrackBoundSummary`` onto an ``EngineStepReceipt``."""
        return propagate_receipt_dual_track_bounds(
            receipt,
            dual_track_bounds=dual_track_bounds,
            ladder_report=ladder_report,
            t_obs_ns=t_obs_ns,
        )

    def run_service(
        self,
        case: Case,
        replay: ReplayOptions = _DEFAULT_REPLAY,
        /,
        *,
        primitives: Any = None,
        primitive_table: Any = None,
    ) -> ServiceEvaluation:
        """Evaluate a full serving workload on the shared simulation driver."""
        from .api import predict

        token = ACTIVE_DEADLINE_MONO.set(replay.deadline_mono)
        try:
            report = predict(
                case,
                primitives=primitives,
                event_limit=replay.event_limit,
                primitive_table=primitive_table,
            )
        finally:
            ACTIVE_DEADLINE_MONO.reset(token)
        metrics = report.get("metrics") or {}
        completed = int(metrics.get("served_requests", 0) or 0)
        emitted = int(metrics.get("output_tokens", 0) or 0)
        span_ms = float(metrics.get("makespan_ms", 0.0) or 0.0)
        return ServiceEvaluation(
            summary=freeze_json(report),  # type: ignore[arg-type]
            completed_requests=completed,
            emitted_tokens=emitted,
            span_ms=span_ms,
        )

    def solve_sla(self, case: Case, request: SlaRequest, /) -> SlaEvaluation:
        """Solve SLA-constrained concurrency sizing through the canonical solver."""
        from mindie_agent.sim.prediction.network.sla import solve_sla_sizing

        report = solve_sla_sizing(
            case,
            sla_ms=request.latency_ms,
            context=request.step.context,
            tokens_per_seq=request.step.tokens,
            max_sequences_per_dp=request.max_sequences_per_dp,
            phase=request.step.phase,
            scope=request.step.scope,
            output_budget=request.output_budget,
        )
        candidates: list[SlaCandidate] = []
        hw_label = str(case.machine.sku or case.machine.name)
        for scenario in report.get("scenarios", ()):
            label = str(scenario.get("scenario_id") or scenario.get("id") or hw_label)
            seqs = int(scenario.get("b_feasible", 0) or 0)
            raw_span = scenario.get("step_ms_feasible")
            if raw_span is None:
                raw_span = scenario.get("step_ms_at_b1", 0.0)
            span = float(raw_span or 0.0)
            tps = float(scenario.get("tps_feasible", 0.0) or 0.0)
            fits = bool(scenario.get("capacity_feasible", False))
            candidates.append(SlaCandidate(
                hardware=label,
                sequences_per_dp=seqs,
                span_ms=span,
                throughput_tokens_s=tps,
                fits_memory=fits,
            ))
        feasible = [
            c for c, scen in zip(candidates, report.get("scenarios", ()), strict=False)
            if bool(scen.get("feasible", False)) and c.sequences_per_dp > 0
        ]
        best = max(feasible, key=lambda c: c.throughput_tokens_s) if feasible else None
        return SlaEvaluation(best=best, candidates=tuple(candidates))

    def project_structure(
        self,
        step: PreparedStep,
        request: StructureRequest,
        /,
    ) -> StructureExport:
        """Project a canonical ``StructureExport`` sealed by ``graph_id``."""
        if (
            request.replicas is None
            and request.expand_calls
            and not request.native_evidence
            and request.source is None
            and step.structure_payload is not None
        ):
            return StructureExport(graph_id=step.graph_id, payload=step.structure_payload)
        graph_id, payload = self._compute_structure_payload(
            step.case,
            step.graph,
            replicas=request.replicas,
            expand_calls=request.expand_calls,
            native_evidence=request.native_evidence,
            source=request.source,
        )
        assert payload is not None
        return StructureExport(graph_id=graph_id, payload=payload)


@lru_cache(maxsize=1)
def default_spine() -> PredictionSpine:
    """Return the shared default ``PredictionSpine`` instance."""
    return PredictionSpine()


__all__ = [
    "PredictionSpine",
    "PreparedStep",
    "default_spine",
    "pack_step_transport_obligations",
    "propagate_receipt_dual_track_bounds",
    "resolve_step_transport_obligations",
]


_RECLAIM_LRU_PREFIXES = (
    'mindie_agent.sim.prediction.operators.',
    'mindie_agent.sim.prediction.ownership',
    'mindie_agent.sim.prediction.sharding.',
    'mindie_agent.sim.prediction.runtime.memory_physics',
    'mindie_agent.sim.prediction.engine_periodic.',
)

def clear_evaluation_memos() -> None:
    import sys

    from mindie_agent.sim.prediction.body_evaluation import _GRAPH_CACHE, _GRAPH_CACHE_LOCK
    from mindie_agent.sim.prediction.execution.runner import Execution
    from mindie_agent.sim.prediction.execution.streams import clear_stream_caches
    from mindie_agent.sim.prediction.frontend.features import _NORMAL_SUMMARY_CACHE
    from mindie_agent.sim.prediction.operators.matrix.matrix_mapping import _SELECT_CACHE
    from mindie_agent.sim.prediction.program.invocation import _HW_INV_CACHE
    from mindie_agent.sim.prediction.program.physical_key import (
        _METADATA_MEMO,
        _SIGNATURE_MEMO,
        _normalize_reference_cached,
    )
    from mindie_agent.sim.prediction.projections import _REPLICATED_MEMO
    from mindie_agent.sim.prediction.runtime.engine_types import _UNITS_MASK_CACHE
    from mindie_agent.sim.prediction.structure import _PARSE_MEMO
    from mindie_agent.sim.templates.catlass_lower import _PURE_LOWER_CACHE

    clear_stream_caches()
    _normalize_reference_cached.cache_clear()
    with _GRAPH_CACHE_LOCK:
        _GRAPH_CACHE.clear()
    for memo in (
        Execution._isolated_scripts, _SELECT_CACHE, _PARSE_MEMO, _UNITS_MASK_CACHE,
        _NORMAL_SUMMARY_CACHE, _METADATA_MEMO, _SIGNATURE_MEMO,
        _PURE_LOWER_CACHE, _HW_INV_CACHE, _REPLICATED_MEMO,
    ):
        memo.clear()
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name.endswith(".registry"):
            continue
        if not mod_name.startswith(_RECLAIM_LRU_PREFIXES):
            continue
        for obj in vars(mod).values():
            clear_fn = getattr(obj, "cache_clear", None)
            if callable(clear_fn):
                clear_fn()
