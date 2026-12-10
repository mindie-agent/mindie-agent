# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower one scheduling iteration into executable operator work.

[Role] Assemble request views, draft work, the target body, and service events.
[Invariants] Direct and homogeneous lowering preserve scheduled rows and readiness.
[Timeouts & Locks] Bounded by active views and graph size. No locks or I/O.
[Side-Effect Policy] Updates the frontend's most recent lowering cache.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack, runtime_checkable

from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.context_parallel import pcp_rank_chunk_ranges, split_pcp_pairs
from mindie_agent.sim.catalog.media import lower_media
from mindie_agent.sim.catalog.ops import barrier_op, vector_op
from mindie_agent.sim.catalog.parameter_obligations import native_layer_id
from mindie_agent.sim.catalog.projection_roles import tag_parameter_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    domain_id_text,
    parse_dtype_code,
    state_input_node_id,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    KDA_COMMIT_PLAN_OPS_PER_REQUEST,
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    RequestTokenCount,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpRecurrentContract,
    OpSpeculationContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.prediction.frontend import recurrent_builders as recurrent
from mindie_agent.sim.prediction.frontend.body import (
    _expand_target_cohort_views,
    _FrontendBody,
    _resolve_hc_final_collapse,
    _strip_recover_intents,
    _verify_query_len,
)
from mindie_agent.sim.prediction.frontend.collective_builders import (
    vocab_embedding,
    vocab_local_rows,
    vocab_mask_embedding,
)
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.draft_builders import (
    expand_markov_sampling_op_groups,
    rewrite_mla_draft_body_prolog,
)
from mindie_agent.sim.prediction.frontend.draft_gqa_builders import (
    emit_dspark_aux_attnres_taps,
    strip_gqa_draft_sequence_parallel,
)
from mindie_agent.sim.prediction.frontend.features import (
    _ENV_FEATURES,
    _ENV_MACHINE,
    _ENV_MODEL,
    _ENV_REPLICA,
    _ENV_RUNTIME,
    _TRIGGERS,
    FINAL_LAYER,
    SERVICE_FAMILIES,
    FeatureConfig,
    mark_analytical_runtime,
)
from mindie_agent.sim.prediction.frontend.mla_cache_builders import (
    paired_mla_pool_operands,
    paired_mla_pool_writer,
)
from mindie_agent.sim.prediction.frontend.ports import ModelProgram, _ports_for_work
from mindie_agent.sim.prediction.graph import annotate_geometry
from mindie_agent.sim.prediction.implementation_selection import (
    LoweringRegion,
    SelectionRecord,
    lower_regions,
    selection_delivery,
)
from mindie_agent.sim.prediction.implementation_selection import annotate as annotate_selections
from mindie_agent.sim.prediction.implementation_selection import resolve as resolve_implementations
from mindie_agent.sim.prediction.operators.recurrent.leaf import (
    ASYNC_COMMIT_STREAM,
    async_recover_ssm_commit_enabled,
    is_recover_ssm_intent,
    is_recover_ssm_verify_view,
)
from mindie_agent.sim.prediction.program.implementation_audit import add_input_ports
from mindie_agent.sim.prediction.projections import bind_gdn_projection_quant
from mindie_agent.sim.prediction.sharding.local_tp import vocab_tp_width
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import is_wire_null, parse_json, project_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import (
    IterationWork,
    KernelBinding,
    KernelReadiness,
    OpSpec,
    declared_control_order,
)
from mindie_agent.sim.schema.parallel import right_padded_sequence_parallel
from mindie_agent.sim.schema.workload import (
    IterationPlan,
    RequestView,
    commit_tokens_for_view,
    selected_mode,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack import RuntimeQuantPlan
    from mindie_agent.sim.schema.subgraphs import PortSet, SemanticRegion


_REJECTION_VOCAB_TILE = 8192  # rejection_sampler_utils.py, VOCAB_BLOCK_SIZE

_NON_NEURAL_SPEC_METHODS = frozenset({"ngram", "ngram_gpu"})
_NGRAM_HISTORY_TOKEN_BYTES = 4
_NGRAM_MATCH_INDEX_BYTES = 8
_NGRAM_DEFAULT_MIN_N = 2
_NGRAM_DEFAULT_MAX_N = 4


_Views = tuple[RequestView, ...]
_CohortViews = Mapping[int, Sequence[RequestView]]
_Selections = tuple[SelectionRecord, ...]
_SelectionCache = tuple[_Selections, tuple[OpSpec, ...], _Selections, OpSpec | None]
_IterationInputs = tuple[OpSpec, list[LoweringRegion], list[OpSpec], str, _Views, int, bool]
_DraftProducer = tuple[Sequence[RequestView], bool, tuple[int, str]]


class _DispatchBinding(Protocol):
    """Original scheduler slots and versions for a dispatched microbatch."""

    @property
    def replica(self) -> int: ...
    @property
    def microbatch(self) -> int: ...
    @property
    def microbatches(self) -> int: ...

    def slot_of(self, request_id: str) -> int | None: ...
    def version_of(self, request_id: str) -> int | None: ...


class _IterationOptions(TypedDict, total=False):
    global_tokens: int | None
    global_views: _Views | None
    resource_fusion: bool | None
    replica: int
    source_rows_by_replica: Sequence[int] | None
    routing_global_tokens: int | None
    routing_views: _Views | None
    cohort_views_by_replica: _CohortViews | None
    physical_rank: int | None
    explicit_physical_rank: bool | None
    query_position: int | None
    dispatch_binding: _DispatchBinding | None
    dispatch_fast_step: bool


class _ProgramOptions(_IterationOptions, total=False):
    quant_plan: RuntimeQuantPlan | None
    stack_id: str | None


@runtime_checkable
class _ModelWithDitConfig(Protocol):
    @property
    def dit_config(self) -> JsonValue: ...


@runtime_checkable
class _ModelWithFamily(Protocol):
    @property
    def family(self) -> str: ...


@runtime_checkable
class _StackIdentity(Protocol):
    @property
    def stack_id(self) -> str: ...


def _runtime_fields(runtime: Software | None) -> JsonObject:
    if runtime is None:
        return {}
    return {key: value for key, value in runtime.metadata or ()}


def _recover_ssm_active(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    if runtime.recover_ssm:
        return True
    return (
        runtime.engine_feature_essence.present
        and runtime.engine_feature_essence.value.speculative.recover_recurrent_state_enabled
    )


def _async_recover_ssm_commit(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    if (
        runtime.engine_feature_essence.present
        and runtime.engine_feature_essence.value.speculative.cube_speculative_verify
    ):
        return True
    return async_recover_ssm_commit_enabled(runtime.metadata)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    unique: dict[str, None] = dict.fromkeys(values)
    return tuple(unique)


def _metadata_int(value: JsonValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'"
    )


def _spec_method(runtime: Software | None) -> str:
    if runtime is not None and runtime.engine_feature_essence.present:
        spec_policy = runtime.engine_feature_essence.value.speculative
        if spec_policy.method != "none":
            return spec_policy.method
        if spec_policy.draft_mode:
            return spec_policy.draft_mode
    rt_fields = _runtime_fields(runtime)
    raw = rt_fields.get("spec_method") or rt_fields.get("draft_mode") or ""
    return str(raw).strip().lower()


def _is_non_neural_spec(runtime: Software | None) -> bool:
    return _spec_method(runtime) in _NON_NEURAL_SPEC_METHODS


def _resolve_semantic_context(
    model: ModelSpec, runtime: Software | None, *,
    quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> tuple[str, Literal["diffusion", "target"]]:
    """Resolve ``(stack_id, region_scope)`` from already-bound model/runtime metadata."""
    rt_meta = _runtime_fields(runtime)
    single_spine = rt_meta.get("single_spine")
    spine_map = single_spine if isinstance(single_spine, dict) else {}
    eff_stack = (
        stack_id
        or (str(quant_stack).strip()
            if isinstance(quant_plan, _StackIdentity) and (quant_stack := quant_plan.stack_id)
            else "")
        or str(rt_meta.get("stack_id") or "").strip()
        or str(spine_map.get("stack_id") or "").strip()
    )
    domain = str(spine_map.get("workload_domain") or "").strip().lower()
    entries = model.metadata
    is_dit = (
        eff_stack == "diffusion-native"
        or domain == "diffusion"
        or (
            runtime is not None
            and runtime.engine_feature_essence.present
            and runtime.engine_feature_essence.value.diffusion.enabled
        )
        or (isinstance(model, _ModelWithDitConfig) and bool(model.dit_config))
        or bool(declared_field(entries, "dit_config").value_or(False))
        or (isinstance(model, _ModelWithFamily)
            and str(model.family or "").strip().lower().startswith("dit"))
        or str(declared_field(entries, "family").value_or("") or "").strip().lower().startswith("dit")
    )
    if is_dit:
        return eff_stack or "diffusion-native", "diffusion"
    return eff_stack, "target"


def _restore_target_pcp_hidden(
    frontend: _FrontendIteration, ops: list[OpSpec], previous: str, *,
    views: Sequence[RequestView], model: ModelSpec, runtime: Software, mode: str,
    local_tokens: int, padded: int, requests: tuple[str, ...],
) -> tuple[str, int]:
    """Gather and unpermute full physical PCP rows before target logits row selection."""
    from mindie_agent.sim.prediction.sharding.context_parallel import (
        emit_pcp_hidden_gather_restore,
    )
    final_stage = runtime.parallel.pp + FINAL_LAYER
    if runtime.final_norm_scope == "all":
        finals, previous = frontend.final_mixer(
            model, previous, prefix="", mode=mode,
            stage=final_stage, tokens=local_tokens, requests=requests,
        )
        ops.extend(finals)
    pcp = int(runtime.parallel.pcp)
    per_peer_rows, global_rows = pcp_uniform_peer_rows(
        views, pcp, local_rows=local_tokens,
    )
    restored_rows = max(global_rows, int(padded))
    extra = max(0, int(padded) - sum(int(v.q_len) for v in views))
    if extra > 0:
        decode_rows = sum(int(v.q_len) for v in views if v.phase != "prefill")
        prefill_views = tuple(v for v in views if v.phase == "prefill")
        rank_totals = (
            decode_rows
            + sum(
                sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(
                    int(v.global_q_len or v.q_len), pcp, r))
                for v in prefill_views
            )
            + sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(extra, pcp, r))
            for r in range(pcp)
        )
        per_peer_rows = max(per_peer_rows, max(rank_totals, default=0))
    per_peer_rows = max(per_peer_rows, (restored_rows + pcp - 1) // pcp)
    hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
    has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
    gather_hidden = (
        hc_mult * model.hidden_size
        if runtime.final_norm_scope != "all" and hc_mult > 1 and (has_lowrank or collapse_mode != "none")
        else model.hidden_size
    )
    pcp_ops: list[OpSpec] = []
    previous = emit_pcp_hidden_gather_restore(
        pcp_ops, prefix="", gather_name="pcp_hidden_gather",
        restore_name="pcp_hidden_restore", stage=final_stage,
        layer=FINAL_LAYER, requests=requests, mode=mode,
        dep=previous, local_rows=local_tokens, global_rows=restored_rows,
        hidden=gather_hidden, pcp=int(runtime.parallel.pcp),
        act_dtype=model.activation_dtype, runtime=runtime,
        source=evidence.SOURCE_ATTENTION_CONTEXT_PARALLEL_PCP_MANAGER.reference,
        per_peer_rows=per_peer_rows,
    )
    rename = {
        op.op_id: op.op_id.lstrip(".")
        for op in pcp_ops if op.op_id.startswith(".")
    }
    if rename:
        pcp_ops = [
            replace(
                op,
                op_id=rename.get(op.op_id, op.op_id),
                deps=tuple(rename.get(dep, dep) for dep in op.deps),
            )
            for op in pcp_ops
        ]
        previous = rename.get(previous, previous)
    ops.extend(pcp_ops)
    return previous, restored_rows


def _is_view_eos(view: RequestView, output_tokens_by_req: dict[str, int]) -> bool:
    """Detect whether a prefill or decode view reaches EOS on the current step."""
    if view.padding:
        return False
    req_id = str(view.request_id)
    target_out = output_tokens_by_req.get(req_id)
    if target_out is None or int(target_out) <= 0:
        return False
    phase = str(view.phase)
    if phase == "prefill":
        return bool(view.samples) and int(target_out) <= 1
    if phase != "decode":
        return False
    prompt = int(view.prompt_tokens or 0)
    if prompt <= 0:
        return False
    generated_before = max(0, int(view.context or 0) - prompt) + 1
    advance = max(1, int(view.draft_advanced_tokens or 0))
    return (generated_before + advance) >= int(target_out)


def _configured_spec_k(runtime: Software | None) -> int:
    """Configured speculative proposal count from typed SpeculativeExecutionPolicy or runtime config."""
    from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens

    if runtime is not None and runtime.engine_feature_essence.present:
        spec_policy = runtime.engine_feature_essence.value.speculative
        if spec_policy.method == "none" or spec_policy.draft_mode == "none":
            return 0
        if spec_policy.num_speculative_tokens > 0:
            return validate_fia_speculative_tokens(spec_policy.num_speculative_tokens)
    rt_fields = _runtime_fields(runtime)
    explicit_method = ""
    if "spec_method" in rt_fields:
        explicit_method = str(rt_fields["spec_method"]).strip().lower()
    raw_mode = ""
    if "draft_mode" in rt_fields:
        raw_mode = str(rt_fields["draft_mode"]).strip().lower()
    if explicit_method == "none" or raw_mode == "none":
        return 0
    if explicit_method == "medusa":
        raise ModelingError("unsupported_speculative_method_on_ascend_v2:medusa")
    resolved_k = 0
    for key in ("draft_proposal_tokens", "num_speculative_tokens"):
        if key in rt_fields and rt_fields[key] is not None and rt_fields[key] != "":
            resolved_k = _metadata_int(rt_fields[key])
            break
    else:
        if "speculative" in rt_fields and not is_wire_null(rt_fields["speculative"]):
            raw_spec = rt_fields["speculative"]
            if isinstance(raw_spec, str) and raw_spec.strip():
                raw_spec = parse_json(raw_spec)
            if isinstance(raw_spec, dict) and "draft_len" in raw_spec and not is_wire_null(raw_spec["draft_len"]):
                resolved_k = _metadata_int(raw_spec["draft_len"])
    if resolved_k != 0:
        return validate_fia_speculative_tokens(resolved_k)
    return 0


def _next_proposal_width_for_view(
    view: RequestView, *, runtime: Software | None, output_tokens_by_req: dict[str, int],
) -> int:
    """Determine next-step draft proposal width independently of the previous verify width."""
    if view.padding or _spec_method(runtime) == "none":
        return 0
    if _is_view_eos(view, output_tokens_by_req):
        return 0
    explicit = view.next_draft_proposal_tokens
    if explicit.present:
        from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
        return validate_fia_speculative_tokens(explicit.value)
    cfg_k = _configured_spec_k(runtime)
    phase = str(view.phase)
    req_id = str(view.request_id)
    target_out = output_tokens_by_req.get(req_id)
    if phase == "prefill":
        if not bool(view.samples):
            return 0
        cap = cfg_k
        if target_out is not None and int(target_out) > 0:
            cap = min(cap, max(0, int(target_out) - 2))
        return max(0, cap)
    if phase == "decode":
        base_k = cfg_k if cfg_k > 0 else max(0, int(view.draft_proposal_tokens or 0))
        if base_k <= 0:
            return 0
        from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
        base_k = validate_fia_speculative_tokens(base_k)
        prompt = int(view.prompt_tokens or 0)
        if prompt > 0 and target_out is not None and int(target_out) > 0:
            generated_before = max(0, int(view.context or 0) - prompt) + 1
            advance = max(1, int(view.draft_advanced_tokens or 0))
            rem_after = max(0, int(target_out) - (generated_before + advance))
            return min(base_k, max(0, rem_after - 1))
        return base_k
    return 0


def _validate_decode_ready_state(runtime: Software | None, mode: str) -> None:
    """Verify decode-only pd_decode runs carry a valid ReadyStateAssumption seed."""
    if mode != "decode":
        return
    rt_fields = _runtime_fields(runtime)
    spine = rt_fields.get("single_spine")
    if isinstance(spine, dict):
        scenario = spine.get("scenario_contract")
        if isinstance(scenario, dict) and scenario.get("workload_mode") == "pd_decode":
            ready = scenario.get("ready_state")
            if not isinstance(ready, dict) or _metadata_int(ready.get("context_tokens", 0) or 0) < 1 or not str(ready.get("layout", "")).strip():
                raise ModelingError("decode_only_requires_ready_state_assumption")
    if str(rt_fields.get("role", "")).strip().lower() == "pd_decode" and "ready_state" in rt_fields:
        ready = rt_fields.get("ready_state")
        if ready is None:
            raise ModelingError("decode_only_requires_ready_state_assumption")
        if isinstance(ready, dict) and (_metadata_int(ready.get("context_tokens", 0) or 0) < 1 or not str(ready.get("layout", "")).strip()):
            raise ModelingError("decode_only_requires_ready_state_assumption")


def _recover_state_owner(op: OpSpec) -> str:
    rewrite = op.execution.rewrite
    return domain_id_text(rewrite.value.owner_id, f"layer{op.layer}") if rewrite.present else f"layer{op.layer}"


# Service-only fragments. A pure-model assembly removes these from the selected
# program; the generic execution graph still prices them as ordinary nodes.
def _without_service_fragments(regions: Sequence[LoweringRegion]) -> tuple[LoweringRegion, ...]:
    """Remove service-only ops from ordered regions and reconnect consumers.

    Dependencies are rewired to the removed op's own predecessors, so a pure
    model keeps the same shared work and readiness edges without inventing a
    layer or a zero-work service marker. Regions are processed in execution
    order because draft/commit boundaries can cross a region edge.
    """
    aliases: dict[str, tuple[str, ...]] = {}
    publications: dict[str, str] = {}
    result = []
    for region in regions:
        kept = []
        region_ops: tuple[OpSpec, ...] = region.ops
        for op in region_ops:
            deps = (
                _ordered_unique(parent for dep in op.deps for parent in aliases.get(dep, (dep,)))
                if aliases else _ordered_unique(op.deps)
            )
            if op.family in SERVICE_FAMILIES and op.family != "acceptance":
                aliases[op.op_id] = deps
                if op.ports.published_call_output.present:
                    publications.update((dep, op.ports.published_call_output.value.value) for dep in deps)
                continue
            control = declared_control_order(op)
            expanded_control = (
                _ordered_unique(parent for dep in control for parent in aliases.get(dep, (dep,)))
                if aliases else _ordered_unique(control)
            )
            ports = op.ports
            if control != expanded_control:
                edges = tuple(ControlEdgeRecord(NodeId(dep)) for dep in expanded_control)
                ports = replace(ports, control_edges=Slot.of(edges))
            kept.append(replace(op, deps=deps, ports=ports) if deps != op.deps or ports is not op.ports else op)
        kept_ops = tuple(kept)
        result.append(replace(region, ops=kept_ops))
    if publications:
        return tuple(replace(region, ops=tuple(
            replace(op, ports=replace(op.ports, published_call_output=Slot.of(PortName(publications[op.op_id]))))
            if op.op_id in publications else op for op in region.ops
        )) for region in result)
    return tuple(result)


def _publish_draft_result(regions: list[LoweringRegion], ready: str | Sequence[str], port: str) -> None:
    """Declare the draft payload handed back to the caller of the model step."""
    owners = {ready} if isinstance(ready, str) else set(ready)
    for index, region in enumerate(regions):
        if any(op.op_id in owners for op in region.ops):
            regions[index] = replace(region, ops=tuple(
                replace(op, ports=replace(op.ports, published_call_output=Slot.of(PortName(port))))
                if op.op_id in owners else op for op in region.ops
            ))


def bind_iteration_cache_pool(
    ops: tuple[OpSpec, ...], model: ModelSpec, abis: tuple[CacheStateABI, ...], *, arch: str, flat_slab: bool,
) -> tuple[OpSpec, ...]:
    pools = {
        abi.native_layer: abi for abi in abis
        if abi.scope == "target" and abi.component_role == "mla_latent" and abi.pool_region.present
    }
    if not pools:
        return ops
    layers = {layer.index: native_layer_id(layer) for layer in model.layer_plans}
    bound: list[OpSpec] = []
    versions: Counter[str] = Counter()
    for op in ops:
        abi = pools.get(layers[op.layer]) if op.layer in layers else None
        if abi is not None and not op.phase.startswith("draft"):
            backing = abi.pool_region.value.backing_id
            operands = paired_mla_pool_operands(op, abi, arch=arch, flat_slab=flat_slab, version=versions[backing])
            bound.extend(operands)
            if len(operands) > 1 and paired_mla_pool_writer(op):
                versions[backing] += 1
        else:
            bound.append(op)
    return tuple(bound)


def _media_counts(runtime: Software) -> dict[str, int]:
    raw = _runtime_fields(runtime).get("media_tokens_by_request", {})
    if isinstance(raw, str):
        raw = parse_json(raw)
    if not isinstance(raw, dict):
        raise AttributeError(
            f"'{type(raw).__name__}' object has no attribute 'items'", name="items", obj=raw,
        )
    return {str(request): _metadata_int(count) for request, count in raw.items()}


def _append_non_neural_ngram_propose(
    ops: list[OpSpec],
    *,
    spec_method: str,
    declared_runtime: Software,
    runtime: Software,
    committed: OpSpec,
    ngram_propose_views: Sequence[RequestView],
    next_proposal_widths: Mapping[str, int],
    mode: str,
) -> list[OpSpec]:
    """Append NgramGPUSpeculator scan+finalize ops (MRV2 default for ngram & ngram_gpu) or MRV1 host metadata."""
    rt_meta = _runtime_fields(declared_runtime)
    explicit_window = rt_meta.get("ngram_history_window")
    window_cap = max(1, _metadata_int(explicit_window)) if (explicit_window is not None and _metadata_int(explicit_window) > 0) else 0
    typed_min_n, typed_max_n = (
        declared_runtime.engine_feature_essence.value.speculative.prompt_lookup_min_max
        if declared_runtime.engine_feature_essence.present
        else (0, 0)
    )
    raw_min_n = (
        typed_min_n
        if typed_min_n > 0
        else (
            _metadata_int(rt_meta["prompt_lookup_min"])
            if "prompt_lookup_min" in rt_meta and rt_meta["prompt_lookup_min"]
            else _NGRAM_DEFAULT_MIN_N
        )
    )
    min_n = max(1, raw_min_n)
    raw_max_n = (
        typed_max_n
        if typed_max_n > 0
        else (
            _metadata_int(rt_meta["prompt_lookup_max"])
            if "prompt_lookup_max" in rt_meta and rt_meta["prompt_lookup_max"]
            else _NGRAM_DEFAULT_MAX_N
        )
    )
    max_n = max(min_n, raw_max_n)
    num_n = max_n - min_n + 1
    hist_lens: list[int] = []
    for v in ngram_propose_views:
        if str(v.phase) == "prefill":
            base_len = int(v.context or 0) + int(v.global_q_len or v.q_len or 0) + 1
        else:
            adv = max(1, int(v.draft_advanced_tokens or 0))
            base_len = int(v.context or 0) + adv
        h_len = max(1, base_len)
        if window_cap > 0:
            h_len = min(h_len, window_cap)
        hist_lens.append(h_len)
    next_pairs = tuple(
        (v.request_id, int(next_proposal_widths.get(v.request_id) or 0))
        for v in ngram_propose_views
    )
    use_gpu_speculator = (
        spec_method == "ngram_gpu"
        or rt_meta.get("model_runner_v2", True) is not False
    )
    if use_gpu_speculator:
        stage = runtime.parallel.pp - 1
        reqs = tuple(v.request_id for v in ngram_propose_views)
        batch = len(ngram_propose_views)
        total_hist = sum(hist_lens)
        scan_comparisons = sum(
            max(0, h_len - n) * n
            for h_len in hist_lens
            for n in range(min_n, max_n + 1)
        )
        scan_read = float(total_hist * _NGRAM_HISTORY_TOKEN_BYTES)
        scan_write = float(batch * num_n * _NGRAM_MATCH_INDEX_BYTES)
        k_max = max(
            1,
            _configured_spec_k(declared_runtime),
            max((k for _, k in next_pairs), default=0),
        )
        finalize_read = float(batch * (num_n * _NGRAM_MATCH_INDEX_BYTES + k_max * _NGRAM_HISTORY_TOKEN_BYTES))
        finalize_write = float(batch * (k_max + 1) * _NGRAM_HISTORY_TOKEN_BYTES)
        scan_op = replace(
            vector_op(
                op_id="ngram_gpu_scan",
                deps=(committed.op_id,),
                stage=stage,
                layer=-1,
                requests=reqs,
                elements=max(1, total_hist),
                ops_per_element=0,
                dtype="int32",
                family="elementwise",
                phase=mode,
                recipe="ngram_gpu_scan",
                read_bytes_override=Slot.of(scan_read),
                write_bytes_override=Slot.of(scan_write),
                shape=Slot.of((batch, max(hist_lens, default=1))),
            ),
            execution=OpExecutionContract(
                speculation=OpSpeculationContract(
                    ngram_speculator=Slot.of("NgramGPUSpeculator"),
                    prompt_lookup_min=Slot.of(min_n),
                    prompt_lookup_max=Slot.of(max_n),
                )
            ),
        )
        scan_op = replace(scan_op, vector_ops=float(scan_comparisons))
        finalize_op = replace(
            vector_op(
                op_id="ngram_gpu_propose",
                deps=(scan_op.op_id,),
                stage=stage,
                layer=-1,
                requests=reqs,
                elements=batch * (num_n + k_max),
                ops_per_element=1,
                dtype="int32",
                family="elementwise",
                phase=mode,
                recipe="ngram_gpu_propose",
                read_bytes_override=Slot.of(finalize_read),
                write_bytes_override=Slot.of(finalize_write),
                shape=Slot.of((batch, k_max)),
            ),
            execution=OpExecutionContract(
                speculation=OpSpeculationContract(
                    ngram_speculator=Slot.of("NgramGPUSpeculator"),
                    prompt_lookup_min=Slot.of(min_n),
                    prompt_lookup_max=Slot.of(max_n),
                )
            ),
        )
        ops.extend((scan_op, finalize_op))
        return ops
    return [
        op.with_execution(replace(
            op.execution,
            speculation=replace(
                op.execution.speculation, ngram_speculator=Slot.of("NgramHostSpeculator"),
                prompt_lookup_min=Slot.of(min_n), prompt_lookup_max=Slot.of(max_n),
            ),
        )) if op.op_id == committed.op_id else op
        for op in ops
    ]


def _lower_rejection(
    views: Sequence[RequestView], model: ModelSpec, runtime: Software, previous: str, *,
    stage: int, mode: str, requests: tuple[str, ...],
) -> OpSpec:
    sampled = tuple(view for view in views if view.samples and not view.padding)
    verify_widths = tuple(view.q_len if view.phase == "decode" else 1 for view in sampled)
    rows = sum(verify_widths)
    batch = len(sampled)
    vocab = model.vocab_size
    vocab_tiles = (vocab + _REJECTION_VOCAB_TILE - 1) // _REJECTION_VOCAB_TILE
    policy = _runtime_fields(runtime)
    raw_temperature = policy.get("temperature") or 0
    if not isinstance(raw_temperature, (int, float, str)):
        raise TypeError(
            f"float() argument must be a string or a real number, not '{type(raw_temperature).__name__}'"
        )
    temperature = float(raw_temperature)
    word, token, score = map(dtype_bytes, ("int32", "int64", "fp32"))
    # The greedy loop scans the max for each vocabulary tile and reads
    # the winning tile's token ID. Bonus tokens are handled by resample.
    # With no sampled advancement, the scheduled proposals bound the visits.
    visited = sum(
        min(view.draft_advanced_tokens or width, width - 1)
        for view, width in zip(sampled, verify_widths, strict=True)
    )
    request_reads = batch * (word + word + word + token + score)
    request_writes = batch * (word + score + score)
    per_visit_read = vocab_tiles * score + token + token
    per_visit_ops = vocab_tiles - 1 + 1
    if temperature > 0:
        # The non-greedy path merges max and sumexp and loads the target
        # logit and position for the tested draft token.
        logit = dtype_bytes(model.activation_dtype)
        per_visit_read = 2 * vocab_tiles * score + token + token + logit
        per_visit_ops = 2 * (vocab_tiles - 1) + vocab_tiles * (1 + 1 + 1)
        if policy.get("draft_sample_method") == "probabilistic" and not _is_non_neural_spec(runtime):
            per_visit_read += 2 * vocab_tiles * score + logit
            per_visit_ops += 2 * (vocab_tiles - 1) + vocab_tiles * (1 + 1 + 1)
    accept = replace(vector_op(
        op_id="accept", deps=(previous,), stage=stage, layer=-1, requests=requests,
        elements=rows, ops_per_element=0, dtype="fp32", phase=mode, family="acceptance",
        recipe="speculative_acceptance",
        shape=Slot.of((rows, 1)), vector_ops_override=Slot.of(visited * per_visit_ops),
        read_bytes_override=Slot.of(request_reads + visited * per_visit_read),
        write_bytes_override=Slot.of(request_writes + visited * token),
    ),
                 execution=OpExecutionContract(
                     token_work=OpTokenWorkContract(vocab_size=Slot.of(vocab)),
                     speculation=OpSpeculationContract(consumes_rng=Slot.of(temperature > 0)),
                 ),
                 ports=OpPortContract(published_call_output=Slot.of(PortName('acceptance'))),
             )
    return replace(accept, speculative_role=Slot.of('rejection_sample'))


def _append_service_tail(
    ops: list[OpSpec], plan: IterationPlan, views: Sequence[RequestView], previous: str, *,
    stage: int, mode: str, requests: tuple[str, ...],
) -> tuple[int, OpSpec]:
    """Publish the service token-commit boundary."""
    proposal_count = sum(view.draft_proposal_tokens for view in plan.requests if not view.padding)
    committed = barrier_op(
        op_id="token_commit", deps=(previous,), stage=stage, layer=-1,
        requests=tuple(view.request_id for view in views if view.samples),
        phase=mode, recipe="token_commit", shape=(len(requests),),
    )
    ops.append(replace(committed, family="token_commit",
                       speculative_role=Slot.of('cache_commit') if proposal_count else Slot()))
    return proposal_count, committed


def _selection_matches_any(op: OpSpec, records: _Selections) -> bool:
    rec_name = op.recipe
    impl = op.execution.lowering.implementation.value_or("")
    for record in records:
        selected = record.get("selected") or {}
        if not isinstance(selected, Mapping):
            raise AttributeError(
                f"'{type(selected).__name__}' object has no attribute 'get'", name="get", obj=selected,
            )
        sel_impl = selected.get("implementation")
        if sel_impl and impl == sel_impl:
            return True
        if rec_name:
            plan = record.get("plan") or {}
            if not isinstance(plan, Mapping):
                raise AttributeError(
                    f"'{type(plan).__name__}' object has no attribute 'get'", name="get", obj=plan,
                )
            recipes = plan.get("recipes") or ()
            if not isinstance(recipes, (list, tuple, dict, str)):
                raise TypeError(f"argument of type '{type(recipes).__name__}' is not iterable")
            if rec_name in recipes:
                return True
    return False


def _selection_json(records: _Selections) -> tuple[JsonObject, ...]:
    return tuple({key: project_json(value) for key, value in record.items()} for record in records)


class _DraftOptions(TypedDict, total=False):
    global_views: Sequence[RequestView] | None
    prefill: bool
    replica: int
    replay_scope: str
    machine: Hardware | None
    assembly: str
    next_proposal_widths: Mapping[str, int] | None
    physical_rank: int | None


_DraftRegions = tuple[list[LoweringRegion], str | Sequence[str], tuple[int, str] | None]


def _finalize_repeated_selections(
    frontend: _FrontendBody, raw_final_ops: tuple[OpSpec, ...], selections: _Selections,
    prev_sel_cache: _SelectionCache | None,
) -> tuple[tuple[OpSpec, ...], _Selections, _SelectionCache]:
    """Attach implementation receipts to the expanded iteration graph."""
    annotate: Callable[[Sequence[OpSpec], _Selections], tuple[OpSpec, ...]] = annotate_selections
    final_ops: tuple[OpSpec, ...]
    final_selections: _Selections
    reused_sel = False
    if prev_sel_cache is not None:
        prev_sel_in, prev_raw_ops, prev_final_sels, prev_ann_first = prev_sel_cache
        if (prev_sel_in == selections
                and len(prev_raw_ops) == len(raw_final_ops)
                and not any(
                    _selection_matches_any(p_op, selections)
                    or _selection_matches_any(n_op, selections)
                    for p_op, n_op in zip(prev_raw_ops, raw_final_ops, strict=True)
                    if p_op is not n_op)):
            final_selections = prev_final_sels
            if raw_final_ops and raw_final_ops[0] is prev_raw_ops[0]:
                assert prev_ann_first is not None
                final_ops = (prev_ann_first, *raw_final_ops[1:])
            else:
                final_ops = annotate(raw_final_ops, final_selections)
            frontend._prev_work_ops = final_ops
            reused_sel = True
    if not reused_sel:
        final_selections = selection_delivery(raw_final_ops, selections, ())
        final_ops = annotate(raw_final_ops, final_selections)
        final_ops = frontend._reuse_identical_ops(final_ops)
    sel_cache = (
        selections, raw_final_ops, final_selections,
        final_ops[0] if final_ops else None,
    )
    return final_ops, final_selections, sel_cache


if TYPE_CHECKING:
    # The implementations live in sibling modules. Describe the portions of
    # their interfaces used by iteration lowering while those modules are typed.
    class _FeatureFactory(Protocol):
        def __call__(
            self, runtime: Software, model: ModelSpec, /, *, machine: Hardware | None,
        ) -> FeatureConfig: ...

    class _AnnotateGeometry(Protocol):
        def __call__(
            self, ops: Sequence[OpSpec], /, *, active_rows: int, physical_rows: int,
        ) -> Sequence[OpSpec]: ...

    class _LowerRegions(Protocol):
        def __call__(
            self, regions: Sequence[LoweringRegion], /, *, graph: GraphPolicy,
            replay_scope: str, runtime: Software, prefix: tuple[OpSpec, ...], resource_fusion: bool,
        ) -> tuple[tuple[OpSpec, ...], _Selections]: ...

    class _ResolveImplementations(Protocol):
        def __call__(
            self, runtime: Software, views: _Views, /, *, padded_tokens: int,
            replay_scope: str, global_views: _Views | None,
        ) -> tuple[Software, _Selections]: ...

    class _LowerHomogeneous(Protocol):
        def __call__(
            self, *, entry: OpSpec, pre_ops: tuple[OpSpec, ...], body_ready: str,
            plan: IterationPlan, model: ModelSpec, runtime: Software, views: _Views,
            local_views: _Views, valid: int, padded: int, local_tokens: int,
            bucket: int | None, scope: str, mode: str, requests: tuple[str, ...],
            selections: _Selections, resource_fusion: bool, assembly: str, replica: int,
            features: FeatureConfig, body_global_tokens: int | None,
            source_rows_by_replica: Sequence[int] | None, routing_global_tokens: int | None,
            routing_views: _Views, physical_rank: int | None, query_position: int | None,
            before: Sequence[LoweringRegion], has_after_draft: bool, pcp_prefill: bool,
            dispatch_fast_step: bool, machine: Hardware | None,
        ) -> IterationWork | None: ...


class _FrontendIteration(_FrontendBody):
    if TYPE_CHECKING:
        features: FeatureConfig | None
        resource_fusion: bool
        _try_lower_homogeneous: _LowerHomogeneous

    _prev_call_env: tuple[ModelSpec, Software, Hardware | None, int, FeatureConfig | None,
                          ModelSpec, int | None, FeatureConfig] | None
    _active_draft_target_model: ModelSpec | None = None

    def body(
        self, model: ModelSpec, runtime: Software, views: Sequence[RequestView], *,
        prefix: str = "", ready: str = "", tokens: int | None = None,
        mode: str = "prefill", global_tokens: int | None = None, stages: Sequence[int] | None = None,
        replica: int = 0, features: FeatureConfig | None = None,
        source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: Sequence[RequestView] | None = None,
        cohort_views_by_replica: _CohortViews | None = None,
        physical_rank: int | None = None, explicit_physical_rank: bool = False,
        query_position: int | None = None,
        include_recover_commits: bool = False, machine: Hardware | None = None,
        layer_limit: int | None = None, topk_scope: dict[int, str] | None = None,
        reuse_index_selection: bool = False, rank_ledger: RankLedger | None = None,
        hc_collapse_before_sp_gather: bool = False,
        draft_attention_indices: str = "",
    ) -> tuple[list[OpSpec] | tuple[OpSpec, ...], str]:
        effective_runtime = strip_gqa_draft_sequence_parallel(model, runtime, mode)
        ops, body_ready = super().body(
            model, effective_runtime, views,
            prefix=prefix, ready=ready, tokens=tokens, mode=mode,
            global_tokens=global_tokens, stages=stages, replica=replica, features=features,
            source_rows_by_replica=source_rows_by_replica,
            routing_global_tokens=routing_global_tokens, routing_views=routing_views,
            cohort_views_by_replica=cohort_views_by_replica,
            physical_rank=physical_rank, explicit_physical_rank=explicit_physical_rank,
            query_position=query_position, include_recover_commits=include_recover_commits,
            machine=machine, layer_limit=layer_limit, topk_scope=topk_scope,
            reuse_index_selection=reuse_index_selection, rank_ledger=rank_ledger,
            hc_collapse_before_sp_gather=hc_collapse_before_sp_gather,
            draft_attention_indices=draft_attention_indices,
        )
        if mode in {"draft", "draft_prefill"}:
            ops = rewrite_mla_draft_body_prolog(
                ops, model=model, runtime=effective_runtime, mode=mode, machine=machine,
                target_model=self._active_draft_target_model,
            )
        else:
            ops = emit_dspark_aux_attnres_taps(
                ops, model=model, runtime=effective_runtime, mode=mode,
            )
        return ops, body_ready

    @staticmethod
    def partition_views(
        views: _Views, runtime: Software, padded: int, *,
        model: ModelSpec | None = None, lane: int | None = None,
    ) -> tuple[_Views, int, bool]:
        degree = runtime.parallel.pcp
        if degree == 1 or not any(v.phase == "prefill" for v in views):
            return views, padded, False
        plans = model.layer_plans if model is not None else ()
        attn_plans = [
            lp for lp in plans
            if lp.attention in {"gqa", "mla"} and lp.cache_kind != "recurrent_unmodeled"
        ]
        costs = [0.0] * degree
        for view in views:
            if view.phase != "prefill":
                continue
            if attn_plans:
                for lp in attn_plans:
                    win = (int(lp.window)
                           if int(lp.window) > 0 and not lp.compress_ratio and not lp.index_topk
                           else 0)
                    split = split_pcp_pairs(view.q_len, view.context, degree, window=win)
                    costs = [old + current for old, current in zip(costs, split.per_rank, strict=True)]
            else:
                split = split_pcp_pairs(view.q_len, view.context, degree, window=0)
                costs = [old + current for old, current in zip(costs, split.per_rank, strict=True)]
        rank = max(range(degree), key=costs.__getitem__) if lane is None else lane
        ranges = [pcp_rank_chunk_ranges(view.q_len, degree, rank) for view in views]
        local = tuple(replace(view, q_len=sum(end - start for start, end in parts),
                              global_q_len=view.q_len, query_ranges=parts)
                      if view.phase == "prefill" else view for view, parts in zip(views, ranges, strict=True))
        extra = max(0, padded - sum(view.q_len for view in views))
        padding = sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(extra, degree, rank))
        return local, sum(view.q_len for view in local) + padding, True

    @staticmethod
    def pcp_cohort_tokens(
        views: Sequence[RequestView], local_views: Sequence[RequestView], local_tokens: int,
        runtime: Software, global_tokens: int | None = None,
        global_views: Sequence[RequestView] | None = None,
    ) -> int | None:
        p = runtime.parallel
        if global_tokens is None and not p.ep_spans_pcp:
            return None
        pcp_in_ep = min(p.pcp, max(1, p.ep // p.tp)) if p.ep_spans_pcp else 1
        gviews = global_views if global_views is not None else views
        expand = global_views is not None and (
            global_tokens is None or sum(v.q_len for v in gviews) < global_tokens)
        def q_of(v: RequestView) -> int:
            return v.q_len + (v.draft_proposal_tokens if expand else 0)
        dec_g = sum(q_of(v) for v in gviews if v.phase != "prefill")
        pf_views = tuple(v for v in gviews if v.phase == "prefill")
        pf_unpadded = sum(q_of(v) for v in pf_views)
        rank_totals = [
            sum(sum(e - s for s, e in pcp_rank_chunk_ranges(q_of(v), p.pcp, r))
                for v in pf_views)
            for r in range(p.pcp)
        ]
        pf_local_sum = max(
            (sum(rank_totals[g:g + pcp_in_ep]) for g in range(0, p.pcp, pcp_in_ep)),
            default=0,
        )
        pad_extra = max(0, (global_tokens - dec_g - pf_unpadded) if global_tokens is not None else 0)
        return max(local_tokens, dec_g + pf_local_sum + (pad_extra * pcp_in_ep + p.pcp - 1) // p.pcp)

    def program(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware | None, *,
        assembly: str = "service", **options: Unpack[_ProgramOptions],
    ) -> ModelProgram:
        """Return executable model work with typed ports and occurrence triggers.

        ``assembly="model"`` selects only the forward plan and its necessary
        implementation support. ``assembly="service"`` keeps sampling,
        acceptance and token commit as declared service fragments.
        """
        quant_plan = options.pop("quant_plan", None)
        explicit_stack_id = str(options.pop("stack_id", "") or "").strip()
        call_options: _IterationOptions = options
        if quant_plan is not None:
            model = bind_gdn_projection_quant(model, quant_plan)
        work = self(plan, model, runtime, machine, assembly=assembly, **call_options)
        counts = Counter(op.family for op in work.ops)
        triggers = tuple((family, counts[family], _TRIGGERS[family])
                         for family in sorted(SERVICE_FAMILIES) if counts[family])
        semantic_regions: tuple[SemanticRegion, ...] = ()
        if quant_plan is not None:
            from mindie_agent.sim.prediction.frontend.ports import build_semantic_regions
            eff_stack_id, eff_scope = _resolve_semantic_context(
                model, runtime, quant_plan=quant_plan, stack_id=explicit_stack_id,
            )
            semantic_regions = build_semantic_regions(
                work.ops,
                parallel=runtime.parallel,
                quant_plan=quant_plan,
                stack_id=eff_stack_id,
                scope=eff_scope,
            )
        ports_for_work: Callable[[IterationWork], PortSet] = _ports_for_work
        return ModelProgram(
            work=work,
            ports=ports_for_work(work),
            triggers=triggers,
            assembly=assembly,
            layer_scope=("per_model_layer" if any(op.layer >= 0 for op in work.ops)
                         else "none"),
            semantic_regions=semantic_regions,
        )

    def _resolve_call_environment(
        self, model: ModelSpec, runtime: Software, machine: Hardware | None,
        replica: int, physical_rank: int | None,
    ) -> tuple[ModelSpec, int | None, FeatureConfig]:
        s_env = self._prev_call_env
        if (s_env is not None and s_env[_ENV_MODEL] is model
                and (s_env[_ENV_RUNTIME] is runtime
                     or s_env[_ENV_RUNTIME] == runtime)
                and s_env[_ENV_MACHINE] is machine
                and s_env[_ENV_REPLICA] == replica
                and s_env[_ENV_FEATURES] is self.features):
            _, _, _, _, _, model, auto_rank, features = s_env
            if physical_rank is None:
                physical_rank = auto_rank
        else:
            raw_model = model
            model = normalize_model(model)
            auto_rank = None
            if (
                machine is not None
                and runtime.parallel is not None
                and machine.dies
            ):
                from mindie_agent.sim.prediction.topology import Topology
                topo = Topology(machine, runtime.parallel)
                ranks_for_replica = topo.ranks(replica, 0) if 0 <= int(replica) < int(runtime.parallel.dp) else ()
                if ranks_for_replica:
                    auto_rank = ranks_for_replica[0]
            if self.features is not None:
                features = self.features
            else:
                feature_type: type[FeatureConfig] = FeatureConfig
                from_runtime: _FeatureFactory = feature_type.from_runtime
                features = from_runtime(runtime, model, machine=machine)
            self._prev_call_env = (
                raw_model, runtime, machine, replica, self.features,
                model, auto_rank, features,
            )
            if physical_rank is None:
                physical_rank = auto_rank
        return model, physical_rank, features

    def _lower_iteration_inputs(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software,
        declared_runtime: Software, machine: Hardware | None, views: _Views, *,
        global_views: _Views | None, replica: int, requested_rank: int | None,
        mode: str, scope: str, valid: int, padded: int, requests: tuple[str, ...],
    ) -> _IterationInputs:
        ops: list[OpSpec] = []
        entry = barrier_op(
            op_id="iteration_input", deps=(), stage=0, layer=-1, requests=requests, phase=mode,
            recipe="input_ready", shape=(valid, model.hidden_size),
        )
        previous = entry.op_id
        for pub in _ordered_unique(
            str(v.previous_state_publication or "")
            for v in views
            if not v.padding and str(v.previous_state_publication or "")
        ):
            pub_reqs = tuple(
                str(v.request_id) for v in views
                if not v.padding
                and str(v.previous_state_publication or "") == pub
            )
            ops.append(barrier_op(
                op_id=state_input_node_id(pub).value, deps=(entry.op_id,), stage=0, layer=-1,
                requests=pub_reqs, phase=mode, recipe="state_input_ready", shape=(len(pub_reqs),),
            ))
        before: list[LoweringRegion] = []
        media_counts = _media_counts(runtime)
        media_outputs: list[str] = []
        for index, view in enumerate(views):
            if view.media_encoded or view.phase != "prefill" or not media_counts.get(view.request_id):
                continue
            media = lower_media(
                model=model, runtime=runtime, parallel=runtime.parallel, quant=model.quant.value,
                mode=mode, views=(view,), media_tokens_override=Slot.of(media_counts[view.request_id]),
            )
            rename = {op.op_id: f"media{index}:{op.op_id}" for op in media.ops}
            ops.extend(replace(op, op_id=rename[op.op_id],
                               deps=tuple(rename[dep] for dep in op.deps) or (entry.op_id,))
                       for op in media.ops)
            media_outputs.append(rename[media.last])
        from mindie_agent.sim.prediction.execution.rank_ledger import selected_lane
        select_lane: Callable[[ParallelSpec, Hardware | None, int, int | None], int | None] = selected_lane
        lane = select_lane(runtime.parallel, machine, replica, requested_rank)
        local_views, local_tokens, pcp_prefill = self.partition_views(
            views, runtime, padded, model=model, lane=lane,
        )
        embedding_group = vocab_tp_width(runtime, embedding=True)
        if embedding_group > 1 and (valid or local_tokens > 0):
            vocab_ops = vocab_embedding(
                deps=tuple(media_outputs) or (previous,), requests=requests, phase=mode,
                dtype=model.activation_dtype, ranks=embedding_group, rows=local_tokens,
                padded_rows=max(local_tokens, runtime.max_num_batched_tokens),
                hidden=model.hidden_size, stride=runtime.parallel.tp,
            )
            ops.extend(vocab_ops)
            previous = vocab_ops[-1].op_id
        elif valid or (scope == "full" and local_tokens > 0):
            embedding = vector_op(
                op_id="embedding", deps=tuple(media_outputs) or (previous,), stage=0, layer=-1, requests=requests,
                elements=local_tokens * model.hidden_size, ops_per_element=1,
                dtype=model.activation_dtype, family="embedding", phase=mode, recipe="embedding",
                shape=Slot.of((local_tokens, model.hidden_size)),
            )
            ops.append(embedding)
            previous = embedding.op_id
            tp = int(runtime.parallel.tp)
            if tp > 1 and local_tokens > 0:
                if any(layer.attention == "kda" for layer in model.layer_plans):
                    masked = vocab_mask_embedding(embedding)
                    ops.append(masked)
                    previous = masked.op_id
                reduction = replace(comm_op(
                    op_id="embedding_allreduce", deps=(previous,), stage=0, layer=-1,
                    requests=requests, family="allreduce", phase=mode, recipe="ring_allreduce",
                    link_bytes=(
                        2 * (tp - 1) / tp * local_tokens * model.hidden_size
                        * dtype_bytes(model.activation_dtype)
                    ),
                    shape=(local_tokens, model.hidden_size),
                    dtype=model.activation_dtype,
                ),
                                sharding=OpShardingContract(group_axis=Slot.of(AxisName('tp')), steps=Slot.of(2 * (tp - 1))),
                            )
                ops.append(reduction)
                previous = reduction.op_id
        if (local_tokens > 0 and ops and ops[-1].op_id == previous
                and any(layer.residual_block_size and layer.attention == "kda" for layer in model.layer_plans)):
            source = ops[-1]
            ready = previous
            live = min(local_tokens, sum(view.q_len for view in local_views if not view.padding))
            for label, rows, value in (("live", live, 0), ("pad", local_tokens - live, 1)):
                if rows <= 0:
                    continue
                mask = vector_op(
                    op_id=f"runner_padding_mask.{label}", deps=(ready,), stage=0, layer=-1,
                    requests=requests, phase=mode, family="fill",
                    recipe="runner_padding_mask", dtype="bool", elements=rows, ops_per_element=0,
                    read_bytes_override=Slot.of(0.0),
                    ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(ready)),))),
                    execution=OpExecutionContract(matrix=Slot.of(MatrixExecutionDeclaration(
                        group_list_values=Slot.of((value,)),
                    ))),
                )
                ops.append(mask)
                ready = mask.op_id
            ready_view = vocab_local_rows(source, op_id="runner_model_input", rows=local_tokens, width=model.hidden_size)
            ops.append(replace(ready_view, deps=(previous, ready), ports=replace(
                ready_view.ports, control_edges=Slot.of((ControlEdgeRecord(NodeId(ready)),)),
            )))
            previous = ready_view.op_id
        return entry, before, [tag_parameter_op(op) for op in ops], previous, local_views, local_tokens, pcp_prefill

    def _lower_draft_regions(
        self, model: ModelSpec, runtime: Software, views: Sequence[RequestView],
        ready: str | Sequence[str], **options: Unpack[_DraftOptions],
    ) -> _DraftRegions:
        raise NotImplementedError

    def _lower_iteration_outputs(
        self, ops: list[OpSpec], previous: str, *, entry: OpSpec, plan: IterationPlan,
        views: _Views, model: ModelSpec, runtime: Software, declared_runtime: Software,
        machine: Hardware | None, before: Sequence[LoweringRegion], assembly: str,
        replica: int, requested_rank: int | None, scope: str, mode: str, valid: int,
        padded: int, bucket: int | None, local_tokens: int, requests: tuple[str, ...],
        pcp_prefill: bool, deferred_commits: bool, has_prefill_draft: bool,
        has_decode_draft: bool, decode_proposal_views: _Views, global_decode_proposals: _Views,
        preparation_views: _Views, global_views: _Views | None, global_preparation: _Views,
        selections: _Selections, resource_fusion: bool, next_proposal_widths: Mapping[str, int],
        ngram_propose_views: _Views, vocab_head_rows: int = 0,
    ) -> IterationWork:
        """[Cohesive-Pipeline] Lower target logits, service tail, async RecoverSSM commits, and draft steps."""
        restored_rows = padded
        if pcp_prefill:
            previous, restored_rows = _restore_target_pcp_hidden(
                self, ops, previous, views=views, model=model, runtime=runtime,
                mode=mode, local_tokens=local_tokens, padded=padded, requests=requests,
            )
        verify = any(view.draft_proposal_tokens and not view.padding for view in views)
        selected_rows = sum(
            view.q_len if view.phase == "decode" else 1
            for view in views if view.samples and not view.padding
        ) if verify else None
        heads, previous = self.logits(
            model, runtime, views, previous, mode=mode, sample=not verify,
            selected_logit_rows=selected_rows, input_tokens=restored_rows, lmhead_pad_rows=vocab_head_rows,
            normalized=pcp_prefill and runtime.final_norm_scope == "all")
        ops.extend(heads)
        output_stage = runtime.parallel.pp - 1
        if verify and selected_rows:
            rejection = _lower_rejection(views, model, runtime, previous, stage=output_stage,
                                         mode=mode, requests=requests)
            ops.append(rejection)
            previous = rejection.op_id
        proposal_count, committed = _append_service_tail(
            ops, plan, views, previous, stage=output_stage, mode=mode, requests=requests)
        commit_ids: tuple[str, ...] = ()
        if deferred_commits:
            intents = tuple(op for op in ops if _is_pending_commit(op))
            unresolved_advancement = any(
                view.draft_proposal_tokens and not view.draft_advanced_tokens
                for view in views if view.phase == "decode" and not view.padding
            )
            if intents and assembly == "model" and (not proposal_count or unresolved_advancement):
                strip_intents: Callable[[Sequence[OpSpec]], Sequence[OpSpec]] = _strip_recover_intents
                ops = list(strip_intents(ops))
            elif intents:
                if unresolved_advancement:
                    raise ModelingError("speculative_acceptance_length_required:recover_ssm_commit")
                spec_views = tuple(view for view in views if is_recover_ssm_verify_view(view))
                anchor = next(
                    (op for op in reversed(ops)
                     if op.speculative_role.value_or("none") == "rejection_sample" or op.family == "sampling"), None)
                if anchor is None:
                    raise ModelingError(
                        "recover_ssm_commit_requires_acceptance_boundary")
                kept = [op for op in ops if not _is_pending_commit(op)]
                raw_bindings = _runtime_fields(runtime).get(
                    "recover_ssm_state_bindings", {})
                rt_state_bindings: JsonObject = dict(raw_bindings) if isinstance(raw_bindings, dict) else {}
                state_bindings = {
                    _recover_state_owner(intent): str(rt_state_bindings[_recover_state_owner(intent)])
                    for intent in intents
                    if _recover_state_owner(intent) in rt_state_bindings
                }
                bound = bind_recover_ssm_commits(
                    intents, views=spec_views,
                    acceptance_events={view.request_id: anchor.op_id
                                       for view in spec_views},
                    state_bindings=state_bindings, runtime=runtime,
                    machine=machine, shared_kda_launch=True, layer_plans=model.layer_plans)
                position = next(
                    index for index, op in enumerate(kept)
                    if op.op_id == anchor.op_id) + 1
                consumed = {dep for op in bound for dep in op.deps}
                commit_ids = tuple(
                    op.op_id for op in bound if op.op_id not in consumed
                    and op.execution.recurrent.state_contract.text_or("") in {"commit", "commit_boundary", "state_publish"}
                )
                if assembly == "model":
                    # Model scope returns the committed layer state directly.
                    # The service token commit is removed below.
                    bound = tuple(
                        op.with_ports(replace(op.ports, component_exit=Slot.of(True)))
                        if op.op_id in commit_ids else op for op in bound
                    )
                kept[position:position] = bound
                async_commit = bool(
                    has_decode_draft
                    and not has_prefill_draft
                    and _async_recover_ssm_commit(runtime)
                )
                ops = [
                    replace(
                        op,
                        deps=_ordered_unique((*op.deps, *commit_ids)),
                        stream=(ASYNC_COMMIT_STREAM if async_commit else op.stream),
                    )
                    if op.family == "token_commit" else op
                    for op in kept
                ]
        after: list[LoweringRegion] = []
        transfer_producers: list[_DraftProducer] = []
        if has_decode_draft or has_prefill_draft:
            from .speculation import append_draft_proposal_transfer
            previous_target = self._active_draft_target_model
            self._active_draft_target_model = model
            try:
                if has_decode_draft:
                    decode_anchor = previous
                    async_decode_commit = _async_recover_ssm_commit(runtime)
                    decode_ready: str | tuple[str, ...] = (
                        _ordered_unique((decode_anchor, *commit_ids))
                        if (commit_ids and not async_decode_commit) else decode_anchor
                    )
                    draft_regions = self._lower_draft_regions(
                        model, declared_runtime, decode_proposal_views, decode_ready,
                        global_views=global_decode_proposals if global_views else None,
                        prefill=False, replica=replica, replay_scope=scope, machine=machine,
                        assembly=assembly, next_proposal_widths=next_proposal_widths,
                        physical_rank=requested_rank)
                    dec_regions, dec_prev, dec_last = draft_regions
                    _publish_draft_result(dec_regions, dec_prev, "proposals")
                    base_idx = len(after)
                    after.extend(dec_regions)
                    if dec_last is not None:
                        transfer_producers.append((
                            decode_proposal_views, False, (base_idx + dec_last[0], dec_last[1]),
                        ))
                if has_prefill_draft:
                    draft_regions = self._lower_draft_regions(
                        model, declared_runtime, preparation_views, committed.op_id,
                        global_views=global_preparation if global_views else None, prefill=True,
                        replica=replica, replay_scope=scope, machine=machine,
                        assembly=assembly, next_proposal_widths=next_proposal_widths,
                        physical_rank=requested_rank)
                    pre_regions, pre_prev, pre_last = draft_regions
                    _publish_draft_result(pre_regions, pre_prev, "draft_ready")
                    base_idx = len(after)
                    after.extend(pre_regions)
                    if pre_last is not None:
                        transfer_producers.append((
                            preparation_views, True, (base_idx + pre_last[0], pre_last[1]),
                        ))
            finally:
                self._active_draft_target_model = previous_target
            if after and transfer_producers:
                append_draft_proposal_transfer(
                    after, producers=transfer_producers, runtime=declared_runtime,
                    previous=previous, widths=next_proposal_widths,
                )
        spec_m = _spec_method(declared_runtime)
        if spec_m in _NON_NEURAL_SPEC_METHODS and ngram_propose_views and assembly == "service":
            ops = _append_non_neural_ngram_propose(
                ops, spec_method=spec_m, declared_runtime=declared_runtime,
                runtime=runtime, committed=committed,
                ngram_propose_views=ngram_propose_views,
                next_proposal_widths=next_proposal_widths, mode=mode,
            )
        # A capture descriptor is distinct from each kernel's active/sliced
        # tensor. Preserve both so native responses cannot alias two buckets
        # merely because their logical attention shapes are equal.
        attach_geometry: _AnnotateGeometry = annotate_geometry
        region_ops = tuple(attach_geometry(ops, active_rows=valid, physical_rows=padded))
        target_region = LoweringRegion(region_ops, runtime, model.activation_dtype, local_tokens, selections)
        regions = (*before, target_region, *after)
        expanded_groups = expand_markov_sampling_op_groups(
            tuple(region.ops for region in regions), machine=machine, runtime=runtime,
        )
        regions = tuple(replace(region, ops=ops) for region, ops in zip(regions, expanded_groups, strict=True))
        if assembly == "model":
            # Scope selection happens before lowering so service-only nodes do
            # not enter native fusion, capture or implementation decisions.
            regions = _without_service_fragments(regions)
        lower: _LowerRegions = lower_regions
        final_ops, selections = lower(
            regions, graph=self.graph, replay_scope=scope, runtime=runtime,
            prefix=(entry,), resource_fusion=resource_fusion)
        final_ops = self._reuse_identical_ops(final_ops)
        return IterationWork(
            ops=final_ops,
            plan=plan, stage_count=runtime.parallel.pp,
            valid_tokens=valid, padded_tokens=padded, graph_bucket=Slot.of(bucket) if bucket is not None else Slot(), mode=mode,
            recipe="structural", replay_scope=scope,
            implementation_selections=_selection_json(selections),
        )

    def _resolve_speculative_draft_plan(
        self, plan: IterationPlan, runtime: Software, declared_runtime: Software,
        global_views: _Views | None, assembly: str,
    ) -> tuple[dict[str, int], _Views, _Views, bool, _Views, _Views, bool, _Views, bool]:
        output_tokens_by_req = {str(k): int(v) for k, v in (plan.output_tokens or ())}
        spec_disabled = (_spec_method(declared_runtime) == "none")
        non_neural_spec = _is_non_neural_spec(declared_runtime)
        all_plan_views = tuple(plan.requests) + tuple(global_views or ())
        if not spec_disabled:
            from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
            for view in all_plan_views:
                if not view.padding:
                    prop = int(view.draft_proposal_tokens or 0)
                    if prop != 0:
                        validate_fia_speculative_tokens(prop)
        next_proposal_widths = {
            str(view.request_id): (
                0 if spec_disabled else _next_proposal_width_for_view(
                    view, runtime=declared_runtime, output_tokens_by_req=output_tokens_by_req,
                )
            )
            for view in all_plan_views
            if not view.padding
        }
        decode_proposal_views = () if spec_disabled else tuple(
            view for view in plan.requests
            if view.phase == "decode" and next_proposal_widths.get(str(view.request_id), 0) > 0
        )
        global_decode_proposals = () if spec_disabled else tuple(
            view for view in (global_views or plan.requests)
            if view.phase == "decode" and next_proposal_widths.get(str(view.request_id), 0) > 0
        )
        has_decode_draft = (not spec_disabled) and (not non_neural_spec) and bool(
            decode_proposal_views or (global_views and global_decode_proposals)
        )
        preparation_views = () if spec_disabled else tuple(
            view for view in plan.requests if view.phase == "prefill" and view.draft_prepare
        )
        global_preparation = () if spec_disabled else tuple(
            view for view in (global_views or plan.requests) if view.phase == "prefill" and view.draft_prepare
        )
        has_prefill_draft = (not spec_disabled) and (not non_neural_spec) and bool(
            (_spec_method(runtime) or _spec_method(declared_runtime))
            and (preparation_views or (global_views and global_preparation))
        )
        configured_k = 0 if spec_disabled else _configured_spec_k(declared_runtime)
        ngram_propose_views = () if spec_disabled else tuple(
            view for view in plan.requests
            if not view.padding
            and bool(view.samples)
            and not _is_view_eos(view, output_tokens_by_req)
            and (
                configured_k > 0
                or next_proposal_widths.get(str(view.request_id), 0) > 0
            )
        )
        has_ngram_propose = bool(non_neural_spec and not spec_disabled and assembly == "service" and ngram_propose_views)
        return (
            next_proposal_widths, decode_proposal_views, global_decode_proposals,
            has_decode_draft, preparation_views, global_preparation,
            has_prefill_draft, ngram_propose_views, has_ngram_propose,
        )

    def __call__(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware | None, *,
        global_tokens: int | None = None, global_views: _Views | None = None,
        resource_fusion: bool | None = None, replica: int = 0,
        source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: _Views | None = None,
        cohort_views_by_replica: _CohortViews | None = None,
        physical_rank: int | None = None, explicit_physical_rank: bool | None = None,
        query_position: int | None = None, assembly: str = "service",
        dispatch_binding: _DispatchBinding | None = None, dispatch_fast_step: bool = False,
    ) -> IterationWork:
        """[Cohesive-Pipeline] Lower a scheduled step from admission through delivery."""
        # ``dispatch_binding`` is the T14 PP/EP microbatch envelope (original
        # slot/version/replica). The ordinary producer keeps using the views in
        # ``plan``; a cached template owner can read this envelope without
        # inferring a slot from local list positions.
        requested_rank = physical_rank
        resolved_explicit_rank = (
            requested_rank is not None
            if explicit_physical_rank is None
            else bool(explicit_physical_rank)
        )
        if assembly not in {"model", "service"}:
            raise ModelingError(f"assembly_scope_unknown:{assembly}")
        if resource_fusion is None:
            resource_fusion = self.resource_fusion
        model, physical_rank, features = self._resolve_call_environment(
            model, runtime, machine, replica, physical_rank)
        if (runtime.parallel.tp > 1 and runtime.parallel.ep > 1
                and any(layer.residual_block_size and layer.attention == "kda" for layer in model.layer_plans)
                and "sequence_parallel" not in runtime.kernels):
            runtime = replace(runtime, kernels={
                **runtime.kernels, "sequence_parallel": project_json(right_padded_sequence_parallel()),
            })
        # An empty local query set can still receive expert rows. Its execution
        # phase belongs to the active cohort, not a fictitious "idle" kernel.
        mode = selected_mode(plan if plan.requests else replace(
            plan, requests=tuple(global_views or ())))
        _validate_decode_ready_state(runtime, mode)
        acceptance = runtime.mtp_acceptance_length
        if assembly == "model" and acceptance.present:
            from math import floor

            mean = float(acceptance.value)
            plan = replace(plan, requests=tuple(
                replace(view,
                        draft_advanced_tokens=min(
                            _verify_query_len(view),
                            max(1, floor((index + 1) * mean) - floor(index * mean))))
                if view.draft_proposal_tokens and not view.draft_advanced_tokens
                else view for index, view in enumerate(plan.requests)))
        views = tuple(
            view if (query_len := _verify_query_len(view)) == view.q_len else replace(view, q_len=query_len)
            for view in plan.requests
        )
        cohort_target_views: _CohortViews | None = _expand_target_cohort_views(cohort_views_by_replica)
        valid = sum(view.logical_q_len for view in views)
        physical = sum(view.q_len for view in views)
        bucket, scope = self.graph.select(views, runtime) if views else (None, "none")
        verify = any(view.draft_proposal_tokens and not view.padding for view in views)
        if verify and mode == "decode":
            # A uniform speculative capture is provisioned for B * (1 + K).
            request_sizes = runtime.decode_cudagraph_capture_request_sizes
            full_slots = runtime.graph_capture_keys if runtime.graph_capture_keys != request_sizes else ()
            slot_sizes = (*full_slots, *runtime.piecewise_capture_keys)
            verify_capacity = len(views) * max(
                1 + _configured_spec_k(runtime), max(view.q_len for view in views),
            )
            if slot_sizes and verify_capacity > max(slot_sizes):
                bucket, scope = None, "none"
        padded = max(physical, bucket or 0)
        declared_runtime = runtime
        resolve: _ResolveImplementations = resolve_implementations
        runtime, selections = resolve(
            runtime, views, padded_tokens=padded, replay_scope=scope,
            global_views=global_views)
        runtime = mark_analytical_runtime(runtime, _selection_json(selections))
        # A speculative decode leaves state publication to the service
        # acceptance boundary. The homogeneous fast path splices one layer
        # template across copies, which would lose those deferred intents.
        deferred_commits = (
            _recover_ssm_active(runtime)
            and any(is_recover_ssm_verify_view(view) for view in views)
        )
        requests = tuple(view.request_id for view in views)
        (entry, before, ops, previous, local_views, local_tokens,
         pcp_prefill) = self._lower_iteration_inputs(
            plan, model, runtime, declared_runtime, machine, views,
            global_views=global_views, replica=replica, requested_rank=requested_rank,
            mode=mode, scope=scope, valid=valid, padded=padded, requests=requests,
        )
        pcp_cohort = runtime.parallel.pcp > 1 and any(
            v.phase == "prefill" for v in (global_views or views))
        body_global_tokens = (
            self.pcp_cohort_tokens(views, local_views, local_tokens, runtime,
                                   global_tokens=global_tokens, global_views=global_views)
            if pcp_cohort else global_tokens
        )
        eff_routing_views = routing_views if routing_views is not None else views
        first_query = next((view for view in (routing_views or views) if not view.padding), None)
        eff_query_pos = query_position
        if eff_query_pos is None and first_query is not None:
            eff_query_pos = first_query.context
        (next_proposal_widths, decode_proposal_views, global_decode_proposals,
         has_decode_draft, preparation_views, global_preparation,
         has_prefill_draft, ngram_propose_views, has_ngram_propose) = self._resolve_speculative_draft_plan(
            plan, runtime, declared_runtime, global_views, assembly,
        )
        has_after_draft = has_prefill_draft or has_decode_draft or has_ngram_propose
        vocab_width = vocab_tp_width(runtime)
        vocab_head_rows = 0
        if vocab_width > 1 and cohort_target_views is not None:
            first_replica = (replica // vocab_width) * vocab_width
            vocab_head_rows = max(
                (sum(view.q_len if view.phase == "decode" else 1
                     for view in cohort_target_views.get(peer, ()) if view.samples and not view.padding)
                 for peer in range(first_replica, first_replica + vocab_width)),
                default=0,
            )
        fast_result = (
            None if (verify or deferred_commits or resolved_explicit_rank or vocab_head_rows)
            else self._try_lower_homogeneous(
                entry=entry, pre_ops=tuple(ops), body_ready=previous,
                plan=plan, model=model, runtime=runtime,
                views=views, local_views=local_views,
                valid=valid, padded=padded, local_tokens=local_tokens,
                bucket=bucket, scope=scope, mode=mode, requests=requests,
                selections=selections, resource_fusion=resource_fusion,
                assembly=assembly, replica=replica, features=features,
                body_global_tokens=body_global_tokens,
                source_rows_by_replica=source_rows_by_replica,
                routing_global_tokens=routing_global_tokens,
                routing_views=eff_routing_views,
                physical_rank=physical_rank,
                query_position=eff_query_pos,
                before=before, has_after_draft=has_after_draft,
                pcp_prefill=pcp_prefill,
                dispatch_fast_step=dispatch_fast_step,
                machine=machine,
            )
        )
        if fast_result is not None:
            return fast_result
        body, previous = self.body(model, runtime, local_views, ready=previous, tokens=local_tokens,
                                   mode=mode, global_tokens=body_global_tokens, replica=replica,
                                   features=features,
                                   source_rows_by_replica=source_rows_by_replica,
                                   routing_global_tokens=routing_global_tokens,
                                   routing_views=eff_routing_views,
                                   cohort_views_by_replica=cohort_target_views,
                                   physical_rank=physical_rank,
                                   explicit_physical_rank=resolved_explicit_rank,
                                   query_position=eff_query_pos,
                                   include_recover_commits=(assembly == "service" or any(
                                       view.draft_proposal_tokens for view in plan.requests)),
                                   machine=machine)
        ops.extend(body)
        return self._lower_iteration_outputs(
            ops, previous, entry=entry, plan=plan, views=views, model=model,
            runtime=runtime, declared_runtime=declared_runtime, machine=machine,
            before=before, assembly=assembly, replica=replica,
            requested_rank=requested_rank, scope=scope,
            mode=mode, valid=valid, padded=padded, bucket=bucket,
            local_tokens=local_tokens, requests=requests, pcp_prefill=pcp_prefill,
            deferred_commits=deferred_commits, has_prefill_draft=has_prefill_draft,
            has_decode_draft=has_decode_draft,
            decode_proposal_views=decode_proposal_views,
            global_decode_proposals=global_decode_proposals,
            preparation_views=preparation_views, global_views=global_views,
            global_preparation=global_preparation, selections=selections,
            resource_fusion=resource_fusion,
            next_proposal_widths=next_proposal_widths,
            ngram_propose_views=ngram_propose_views, vocab_head_rows=vocab_head_rows,
        )

KDA_VERIFY_KERNEL_NAME = "_kda_recoverssm_verify_kernel"
KDA_COMMIT_PLAN_KERNEL_NAME = "_prepare_commit_plan_kernel"
KDA_CONV_COMPACT_KERNEL_NAME = "_compact_conv_state_kernel"
KDA_PLAN_INPUT_ARRAYS_BASE = 3
KDA_PLAN_INPUT_ARRAYS_ALIGN = 5
KDA_PLAN_OUTPUT_ARRAYS = 6
KDA_CONV_DEFAULT_HISTORY_LEN = 3
_KDA_REPLAY_GATE_DTYPE = "bf16"
KDA_CONV_ELEMENT_BYTES = 2
KDA_CONV_CHANNELS_PER_HEAD_FACTOR = 3

ACCEPTANCE_BOUNDARY = "sampling_acceptance"
_DRAFT_LAYER_SCOPES = frozenset({"draft", "mtp", "dspark"})
_CommitRequests = tuple[tuple[str, int], ...]
_CommitGroupKey = tuple[int, str, str, int, int, int, str, str, int, int, bool | None, int, _CommitRequests]


@dataclass(frozen=True, slots=True)
class _CommitIntent:
    family: str
    scope: str
    heads: int
    dk: int
    dv: int
    state_dtype: str
    gate_dtype: str
    conv_dim: int
    conv_history: int
    align_mode: bool | None
    mamba_block_size: int
    record_bytes: float | None
    state_bytes: float | None
    v_tile_width: int | None


_CommitMember = tuple[OpSpec, _CommitIntent, str, str, list[tuple[str, int]]]


@dataclass(frozen=True, slots=True)
class _LayerPublication:
    intent: OpSpec
    owner: str
    lengths: tuple[int, ...]
    selected: tuple[RequestTokenCount, ...]
    state_inputs: tuple[TensorGeometry, ...]
    state_outputs: tuple[TensorGeometry, ...]

_NON_NEURAL_SPEC_METHODS = frozenset({"none", "ngram", "ngram_gpu"})


def _has_following_speculative_draft(
    ops: Sequence[OpSpec], views: Sequence[RequestView], runtime: Software | None,
) -> bool:
    """Return True when speculative draft ops follow commit intents in the step."""
    if any(
        o.capture_replay.producer_scope in _DRAFT_LAYER_SCOPES
        or o.op_id.startswith("draft")
        for o in ops
    ):
        return True
    if ops and all(_is_pending_commit(o) for o in ops):
        if _spec_method(runtime) in _NON_NEURAL_SPEC_METHODS:
            return False
        return any(int(v.draft_proposal_tokens or 0) > 0 for v in views)
    return False


def _parse_version_number(raw: str) -> tuple[int | None, str]:
    text = str(raw or "").strip()
    if not text:
        return 0, "empty"
    if text.startswith("v") and text[1:].isdigit():
        return int(text[1:]), "v_prefix"
    if text.isdigit():
        return int(text), "int"
    if ":v" in text:
        tail = text.rsplit(":v", 1)[-1]
        if tail.isdigit():
            return int(tail), "owner_v"
    return None, "opaque"


def _format_next_version(base: str, owner: str, base_num: int, style: str) -> str:
    nxt = base_num + 1
    if style == "v_prefix":
        return f"v{nxt}"
    if style == "int":
        return str(nxt)
    if style == "owner_v":
        prefix = base.rsplit(":v", 1)[0]
        return f"{prefix}:v{nxt}"
    return f"{owner}:v{nxt}"


def _advance_published_version(
    input_version: str, owner: str, total_tokens: int, explicit: int | str | None = None,
    *, per_request_versions: Sequence[tuple[str, int]] = (),
    selected: Sequence[tuple[str, int]] = (),
) -> str:
    """Enforce strict single-step state-version monotonicity (published == base + int(active > 0))."""
    base = str(input_version or "").strip()
    if total_tokens <= 0:
        if explicit is not None and str(explicit).strip() and str(explicit).strip() != base:
            raise ModelingError(
                f"recover_ssm_non_monotonic_state_version:{owner}:zero_active:"
                f"base={base or 'v0'}:published={str(explicit).strip()}"
            )
        return base
    if per_request_versions and len({v for _, v in per_request_versions}) > 1:
        adv_by_req = {str(r): int(c) for r, c in selected}
        parts = [
            f"{req}:v{ver + (1 if adv_by_req.get(str(req), 0) > 0 else 0)}"
            for req, ver in per_request_versions
        ]
        expected_het = f"{owner}:per_request[{','.join(parts)}]"
        if explicit is not None and str(explicit).strip() and str(explicit).strip() != expected_het:
            raise ModelingError(
                f"recover_ssm_non_monotonic_state_version:{owner}:heterogeneous:"
                f"published={str(explicit).strip()}:expected={expected_het}"
            )
        return expected_het
    base_num, style = _parse_version_number(base)
    if base_num is None:
        base_num = 0
    expected = _format_next_version(base, owner, base_num, style)
    if explicit is not None and str(explicit).strip():
        exp_text = str(explicit).strip()
        exp_num, _ = _parse_version_number(exp_text)
        if exp_num is None or exp_num <= base_num or exp_num != base_num + 1:
            raise ModelingError(
                f"recover_ssm_non_monotonic_state_version:{owner}:base={base or 'v0'}:"
                f"published={exp_text}:expected={expected}"
            )
        return exp_text
    return expected


def _is_pending_commit(op: OpSpec) -> bool:
    if is_recover_ssm_intent(op):
        return True
    return (op.recipe == "recover_ssm_commit" and len(op.local_shape) == 4
            and not op.kernel_binding.present and not op.source_boundary
            and not (op.flops or op.vector_ops or op.hbm_bytes))


def _commit_intent(op: OpSpec, plan: LayerPlan | None) -> _CommitIntent:
    recurrent_contract = op.execution.recurrent
    kernels = op.execution.kernels
    kernel = kernels.value.recurrent if kernels.present else EMPTY_SLOT
    params = kernel.value.recover_ssm if kernel.present else EMPTY_SLOT
    conv = kernel.value.causal_conv if kernel.present else EMPTY_SLOT
    if len(op.local_shape) != 4:
        raise ModelingError(f"recover_ssm_commit_intent_geometry_required:{op.op_id}")
    _, heads, dk, dv = op.local_shape
    dk, dv = recurrent_contract.dk.value_or(dk), recurrent_contract.dv.value_or(dv)
    if kernel.present and kernel.value.gdn.present:
        heads = kernel.value.gdn.value.hv
    elif kernel.present and kernel.value.kda.present:
        heads = kernel.value.kda.value.heads
    family = recurrent_contract.recurrent_attention_kind.text_or(plan.attention if plan is not None else "kda")
    state_dtype = (op.quant.state_dtype.value.value if op.quant.state_dtype.present
                   else kernel.value.state_dtype if kernel.present
                   else plan.recurrent_state_dtype if plan is not None else "fp32")
    gate_dtype = params.value.kg_dtype if params.present else (
        "fp32" if family == "gdn" else op.dtype or _KDA_REPLAY_GATE_DTYPE
    )
    history = recurrent_contract.kernel_width.value_or(plan.conv_kernel if plan is not None else 0)
    state_port = next((port for port in op.ports.tensor_inputs if port.port.value == "state"), None)
    align_mode = params.value.align_mode == "mrv2_aligned" if params.present else None
    if family == "gdn" and align_mode is False:
        align_mode = None
    return _CommitIntent(
        family=family, scope=plan.scope if plan is not None else "",
        heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, gate_dtype=gate_dtype,
        conv_dim=conv.value.channels if conv.present else heads * (2 * dk + dv),
        conv_history=conv.value.state_history_slots if conv.present else (
            max(0, history - 1) if history else KDA_CONV_DEFAULT_HISTORY_LEN
        ),
        align_mode=align_mode,
        mamba_block_size=params.value.mamba_block_size if params.present else 0,
        record_bytes=float(params.value.record_bytes_per_token) if params.present and params.value.record_bytes_per_token else None,
        state_bytes=float(state_port.storage_bytes.value) if state_port is not None and state_port.storage_bytes.present else None,
        v_tile_width=kernel.value.gdn.value.bv if kernel.present and kernel.value.gdn.present else None,
    )


def _resolve_v_tiles(
    intent: _CommitIntent, *, arch_family: str, align_mode: bool,
) -> tuple[int, int, int]:
    width, tiles, groups = recurrent.resolve_commit_tile_geometry(
        family_kind=intent.family, dk=intent.dk, dv=intent.dv, heads=intent.heads,
        arch_family=arch_family, state_dtype=intent.state_dtype, align_mode=align_mode,
    )
    if intent.v_tile_width is not None:
        width = intent.v_tile_width
        tiles = max(1, math.ceil(max(1, intent.dv) / width))
    return width, tiles, groups


def _state_port_versions(
    op: OpSpec, owner: str, version: str, sequence: _CommitRequests, active: Sequence[RequestView],
) -> _LayerPublication:
    views = {str(view.request_id): view for view in active}
    request_versions = tuple((req, views[req].state_version) for req, _ in sequence if req in views)
    override = next((p.data_version.value for p in op.ports.tensor_outputs
                     if p.port.value == "state" and p.data_version.present), None)
    published = _advance_published_version(
        version, owner, sum(count for _, count in sequence), explicit=override,
        per_request_versions=request_versions, selected=sequence,
    )
    state = PortName("state")
    lengths = tuple(max(1, views[req].q_len) for req, _ in sequence if req in views)
    state_inputs = [TensorGeometry(state, data_version=Slot.of(version))]
    state_outputs = [TensorGeometry(state, data_version=Slot.of(published))]
    for request, count in sequence:
        view = views.get(request)
        if view is None:
            continue
        state_input = TensorGeometry(
            PortName(f"state.{request}"), data_version=Slot.of(view.state_version),
            producer=Slot.of(state_input_node_id(view.previous_state_publication))
            if view.previous_state_publication else EMPTY_SLOT,
        )
        state_inputs.append(state_input)
        state_outputs.append(replace(
            state_input, producer=EMPTY_SLOT, data_version=Slot.of(view.state_version + int(count > 0)),
        ))
    selected = tuple(RequestTokenCount(request, count) for request, count in sequence)
    return _LayerPublication(op, owner, lengths, selected, tuple(state_inputs), tuple(state_outputs))


def _publication_execution(op: OpSpec, publication: _LayerPublication) -> OpSpec:
    rewrite = op.execution.rewrite.value_or(RewriteExecutionDeclaration())
    return replace(
        op,
        ports=replace(op.ports, tensor_inputs=publication.state_inputs, tensor_outputs=publication.state_outputs),
        execution=replace(
            op.execution,
            rewrite=Slot.of(replace(rewrite, owner_id=Slot.of(NodeId(publication.owner)), state_effect=Slot.of(True))),
            token_work=replace(op.execution.token_work, selected_tokens_by_request=publication.selected),
        ),
    )


def _bind_commit_native_call(
    candidate: OpSpec, *, binding: KernelBinding, plan_kernel: str, intent: _CommitIntent,
    publication: _LayerPublication, mode: str, layers: int, active_count: int,
    record_bytes: float, v_tile_width: int, align_mode: bool, async_commit: bool, boundary_ops: int = 0,
) -> OpSpec:
    symbol = SymbolName(binding.kernel_id)
    native_kinds = (symbol, SymbolName(plan_kernel)) if plan_kernel else (symbol,)
    candidate = _publication_execution(candidate, publication)
    owner_schedule = candidate.owner_schedule.value
    recurrent_contract = replace(
        candidate.execution.recurrent, state_contract=Slot.of(op_enums.parse_recurrent_state_contract(mode)), recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(intent.family)),
        dk=Slot.of(intent.dk), dv=Slot.of(intent.dv), recover_ssm=Slot.of(True),
        async_recover_ssm_commit=Slot.of(async_commit), state_write_bytes=Slot.of(candidate.mte3_bytes),
        num_layers=Slot.of(layers), state_rows=Slot.of(active_count),
    )
    lowering = replace(
        candidate.execution.lowering, native_kind=Slot.of(symbol), native_kinds=native_kinds,
        execution_core=Slot.of("aiv"), active_aivs=Slot.of(owner_schedule.active_owners),
        launched_blocks=Slot.of(owner_schedule.launched_owners),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(binding.kernel_id), caller=Slot.of(binding.kernel_id), recipe=Slot.of(candidate.recipe),
            inputs=publication.state_inputs, outputs=publication.state_outputs,
            native_kinds=tuple(name.value for name in native_kinds),
        )),
    )
    spec = RecurrentKernelSpec(
        variant="recover_ssm_commit", lengths=publication.lengths,
        dtype=parse_dtype_code(candidate.dtype), state_dtype=parse_dtype_code(intent.state_dtype),
        gdn=Slot.of(GdnParams(intent.heads, intent.heads, intent.heads, intent.dk, intent.dv, bv=v_tile_width))
        if intent.family == "gdn" else EMPTY_SLOT,
        kda=Slot.of(KdaParams(intent.heads, intent.heads, intent.dk, intent.dv))
        if intent.family == "kda" else EMPTY_SLOT,
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=len(publication.selected), mamba_block_size=intent.mamba_block_size,
            record_bytes_per_token=int(record_bytes), kg_dtype=parse_dtype_code(intent.gate_dtype), async_commit=async_commit,
            align_mode="mrv2_aligned" if align_mode else "none",
            accepted_lengths=Slot.of(tuple(item.tokens for item in publication.selected)), num_layers=layers,
            boundary_ops=boundary_ops,
        )),
    )
    kernels = candidate.execution.kernels.value_or(KernelExecutionDeclarations())
    return replace(
        candidate,
        quant=replace(candidate.quant, state_dtype=Slot.of(DTypeCode(intent.state_dtype))),
        execution=replace(
            candidate.execution, recurrent=recurrent_contract, lowering=lowering,
            kernels=Slot.of(replace(kernels, recurrent=Slot.of(spec), lengths=Slot.of(publication.lengths),
                                    active_sequences=Slot.of(active_count))),
        ),
    )


def _kda_split_work(
    *,
    ordinary_selected: Sequence[tuple[str, int]],
    boundary_selected: Sequence[tuple[str, int]],
    heads: int,
    dk: int,
    dv: int,
    state_dtype: str,
    kg_dtype: str,
    v_tiles_ord: int,
    v_tiles_bnd: int,
    boundary_ops: int,
    boundary_write: float,
    record_override: float | None,
    state_override: float | None,
) -> tuple[dict[str, int | float], dict[str, int | float]]:
    """Compute KDA ordinary (non-crossing) and boundary (crossing) work with distinct tiles."""
    ord_work = recurrent.compute_recover_ssm_commit_work(
        family_kind="kda",
        accepted_per_request=tuple(cnt for _req, cnt in ordinary_selected),
        heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, kg_dtype=kg_dtype,
        v_tiles=v_tiles_ord, boundary_ops=0, boundary_write_bytes=0.0,
        record_bytes_override=record_override, state_bytes_override=state_override,
    )
    bnd_work = recurrent.compute_recover_ssm_commit_work(
        family_kind="kda",
        accepted_per_request=tuple(cnt for _req, cnt in boundary_selected),
        heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, kg_dtype=kg_dtype,
        v_tiles=v_tiles_bnd, boundary_ops=boundary_ops, boundary_write_bytes=boundary_write,
        record_bytes_override=record_override, state_bytes_override=state_override,
    )
    return ord_work, bnd_work


def _build_shared_kda_plan_and_conv(
    *,
    stage: int,
    phase: str,
    requests: tuple[str, ...],
    plan_deps: tuple[str, ...],
    verify_deps: tuple[str, ...],
    num_layers: int,
    active_count: int,
    align_mode: bool,
    arch_family: str,
    readiness: KernelReadiness,
    intent: _CommitIntent,
    group_suffix: str = "",
    boundary_count: int = 0,
    commit_stream: str = "",
    capped_aivs: int | None = None,
) -> tuple[OpSpec, OpSpec]:
    """Emit stage-shared ``_prepare_commit_plan_kernel`` and ``_compact_conv_state_kernel``."""
    batch = max(1, len(requests))
    plan_read = float(
        batch * (KDA_PLAN_INPUT_ARRAYS_ALIGN if align_mode else KDA_PLAN_INPUT_ARRAYS_BASE) * recurrent.FP32_RECORD_BYTES
    )
    plan_write = float(batch * KDA_PLAN_OUTPUT_ARRAYS * recurrent.FP32_RECORD_BYTES)
    plan_kb = KernelBinding(
        kernel_id=KDA_COMMIT_PLAN_KERNEL_NAME, backend=recurrent.COMMIT_KERNEL_BACKEND,
        arch_family=arch_family, submodule="recurrent_state", macro_module="attention",
        readiness=readiness, recipe_id="kda_prepare_commit_plan",
    )
    plan_execution = OpExecutionContract(
        lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName(KDA_COMMIT_PLAN_KERNEL_NAME)),
            active_aivs=Slot.of(capped_aivs) if commit_stream and capped_aivs else EMPTY_SLOT,
        ),
        recurrent=OpRecurrentContract(
            state_contract=Slot.of("commit_plan"), recurrent_attention_kind=Slot.of("kda"),
            async_recover_ssm_commit=Slot.of(bool(commit_stream)), num_layers=Slot.of(num_layers),
        ),
    )
    plan_op = OpSpec(
        op_id=f"s{stage}.kda_prepare_commit_plan{group_suffix}", family="elementwise", phase=phase,
        stage=stage, layer=-1, requests=requests,
        semantic_shape=(batch,), local_shape=(batch,), padded_shape=(batch,), launch_shape=(batch,),
        flops=0.0, vector_ops=float(batch * KDA_COMMIT_PLAN_OPS_PER_REQUEST),
        hbm_bytes=plan_read + plan_write, mte2_bytes=plan_read, mte3_bytes=plan_write,
        deps=plan_deps, recipe="kda_prepare_commit_plan", precision_abi=EMPTY_SLOT, dtype="int32",
        stream=commit_stream, source_boundary="", kernel_binding=Slot.of(plan_kb), execution=plan_execution,
    )
    conv_dim = intent.conv_dim
    conv_hist = intent.conv_history
    eff_boundary_count = max(0, int(boundary_count)) if align_mode else 0
    conv_copies = active_count + eff_boundary_count
    conv_elems = conv_copies * num_layers * conv_dim * conv_hist
    conv_bytes = float(conv_elems * KDA_CONV_ELEMENT_BYTES)
    conv_kb = KernelBinding(
        kernel_id=KDA_CONV_COMPACT_KERNEL_NAME, backend=recurrent.COMMIT_KERNEL_BACKEND,
        arch_family=arch_family, submodule="recurrent_state", macro_module="attention",
        readiness=readiness, recipe_id="kda_compact_conv_state",
    )
    conv_op = OpSpec(
        op_id=f"s{stage}.kda_compact_conv_state{group_suffix}", family="elementwise", phase=phase,
        stage=stage, layer=-1, requests=requests,
        semantic_shape=(active_count, num_layers, conv_dim, conv_hist),
        local_shape=(active_count, num_layers, conv_dim, conv_hist),
        padded_shape=(active_count, num_layers, conv_dim, conv_hist),
        launch_shape=(active_count, num_layers, conv_dim, conv_hist),
        flops=0.0, vector_ops=float(conv_elems),
        hbm_bytes=2.0 * conv_bytes, mte2_bytes=conv_bytes, mte3_bytes=conv_bytes,
        deps=_ordered_unique((plan_op.op_id, *verify_deps)),
        recipe="kda_compact_conv_state", precision_abi=EMPTY_SLOT, dtype="bf16",
        stream=commit_stream, source_boundary="", kernel_binding=Slot.of(conv_kb),
        execution=replace(
            plan_execution,
            lowering=replace(
                plan_execution.lowering, native_kind=Slot.of(SymbolName(KDA_CONV_COMPACT_KERNEL_NAME)),
            ),
            recurrent=replace(
                plan_execution.recurrent, state_contract=Slot.of("conv_compact"),
                history_shape=Slot.of((active_count, num_layers, conv_dim, conv_hist)),
                state_write_bytes=Slot.of(conv_bytes),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                variant="causal_conv_update",
                causal_conv=Slot.of(CausalConvParams(conv_dim, conv_hist + 1, state_history_slots=conv_hist)),
            )))),
        ),
    )
    return plan_op, conv_op


def _build_shared_kda_physical_commit(
    *,
    op_id: str,
    commit_kind: str,
    stage: int,
    phase: str,
    requests: tuple[str, ...],
    deps: tuple[str, ...],
    selected_subset: Sequence[tuple[str, int]],
    active: Sequence[RequestView],
    work_per_layer: Mapping[str, int | float],
    num_layers: int,
    covered_layers: tuple[int, ...],
    heads: int,
    dk: int,
    dv: int,
    state_dtype: str,
    v_tile_width: int,
    v_tiles: int,
    head_groups: int,
    align_mode: bool,
    k_binding: KernelBinding,
    available_aivs: int | None,
    publication: _LayerPublication,
    intent: _CommitIntent,
    total_aivs: int | None = None,
    commit_stream: str = "",
) -> OpSpec:
    """Build one cross-layer physical KDA commit kernel launch (ordinary or boundary)."""
    scale = float(max(1, num_layers))
    active_count = int(work_per_layer["active_sequences"])
    total_tokens = int(work_per_layer["total_tokens"])
    read = (float(work_per_layer["state_read_bytes"]) + float(work_per_layer["physical_tiled_record_read_bytes"])) * scale
    write = float(work_per_layer["state_write_bytes"]) * scale
    vector = float(work_per_layer["vector_ops"]) * scale
    req_lengths = tuple(
        max(1, next((v.q_len for v in active if v.request_id == r), 1))
        for r, _ in selected_subset
    )
    owner_schedule = recurrent._commit_owner_schedule(
        active_count, heads, dk, dv, total_tokens, read, write, vector,
        state_dtype, num_layers=num_layers, v_tiles=v_tiles,
        head_groups=head_groups, available_aivs=available_aivs,
        total_aivs=total_aivs,
    )
    candidate = OpSpec(
        op_id=op_id, family="elementwise", phase=phase, stage=stage,
        layer=covered_layers[0] if len(covered_layers) == 1 else -1,
        requests=requests,
        semantic_shape=(max(1, active_count), num_layers, heads, dv),
        local_shape=(max(1, active_count), num_layers, heads, dv),
        padded_shape=(max(1, active_count), num_layers, heads, dv),
        launch_shape=(max(1, active_count), num_layers, heads, dv),
        flops=0.0, vector_ops=vector, hbm_bytes=read + write,
        mte2_bytes=read, mte3_bytes=write, deps=deps,
        recipe="recover_ssm_commit", precision_abi=EMPTY_SLOT, dtype=state_dtype,
        stream=commit_stream, source_boundary="kernel", kernel_binding=Slot.of(k_binding),
        owner_schedule=Slot.of(owner_schedule),
        notes=("recover_ssm_commit_after_acceptance", "kda_cross_layer_shared_launch"),
    )
    return _bind_commit_native_call(
        candidate, binding=k_binding, plan_kernel=KDA_COMMIT_PLAN_KERNEL_NAME, intent=intent,
        publication=replace(publication, lengths=req_lengths, selected=tuple(RequestTokenCount(request, count) for request, count in selected_subset)),
        mode="commit" if commit_kind == "ordinary" else "commit_boundary", layers=num_layers,
        active_count=active_count, record_bytes=float(work_per_layer["record_bytes_per_token"]),
        v_tile_width=v_tile_width, align_mode=align_mode, async_commit=bool(commit_stream),
        boundary_ops=int(work_per_layer["boundary_ops"]),
    )


def _collect_group_pub_records(
    group: Sequence[_CommitMember],
    *,
    active: Sequence[RequestView],
    events: Mapping[str, str],
    bindings: Mapping[str, str],
    valid_req_ids: frozenset[str],
) -> tuple[list[str], list[str], list[_LayerPublication]]:
    """Validate acceptance events and compute null-slot-filtered per-layer publish records."""
    plan_deps: list[str] = []
    verify_deps: list[str] = []
    records: list[_LayerPublication] = []
    for op, _, owner, version, selected in group:
        missing = [req for req, _ in selected if req not in events]
        if missing:
            raise ModelingError("recover_ssm_commit_requires_acceptance_event:" + ",".join(sorted(missing)))
        plan_deps.extend(events[req] for req, _ in selected)
        binding = bindings.get(owner)
        if binding is not None:
            plan_deps.append(binding)
        verify_deps.extend(op.deps)
        sequence = tuple((req, cnt if req in valid_req_ids else 0) for req, cnt in selected)
        publication = _state_port_versions(op, owner, version, sequence, active)
        plan_deps.extend(p.producer.value.value for p in publication.state_inputs if p.producer.present)
        records.append(publication)
    return plan_deps, verify_deps, records


def _emit_layer_publish_barriers(
    records: Sequence[_LayerPublication], *, family_kind: str,
    phys_dep_tuple: tuple[str, ...], barrier_stream: str = "",
) -> list[OpSpec]:
    """Emit zero-work per-layer logical state publication barriers after a shared commit."""
    out = []
    for publication in records:
        op = publication.intent
        shape = (len(publication.selected),)
        barrier = replace(
            barrier_op(
                op_id=op.op_id, deps=phys_dep_tuple, stage=op.stage, layer=op.layer,
                requests=op.requests, phase=op.phase, recipe="recover_ssm_state_publish",
                shape=shape,
                ports=OpPortContract(
                    component_exit=Slot.of(True),
                    control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in phys_dep_tuple)),
                ),
                execution=OpExecutionContract(recurrent=OpRecurrentContract(
                    state_contract=Slot.of("state_publish"),
                    recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(family_kind)),
                )),
                notes=("recover_ssm_logical_layer_state_publish",),
            ),
            dtype="int32",
            stream=barrier_stream,
        )
        out.append(_publication_execution(barrier, publication))
    return out


def _materialize_shared_kda_group(
    group: Sequence[_CommitMember],
    *,
    active: Sequence[RequestView],
    events: Mapping[str, str],
    bindings: Mapping[str, str],
    runtime: Software | None,
    machine: Hardware | None,
    group_suffix: str = "",
    async_commit: bool = False,
) -> list[OpSpec]:
    """Upstream Option A (`recoverssm.py:1412-1568`): shared plan/conv/commit + per-layer publish barriers."""
    first_op, intent, first_owner, _, first_sel = group[0]
    stage, phase = first_op.stage, first_op.phase
    heads, dk, dv, state_dtype = intent.heads, intent.dk, intent.dv, intent.state_dtype
    arch_family = recurrent._resolve_arch_family(runtime, machine=machine)
    align_mode = recurrent._is_align_mode_active(intent.align_mode, runtime)
    phys_aivs = recurrent._available_aivs(machine)
    available_aivs = recurrent._cap_async_commit_aivs(phys_aivs, async_commit)
    commit_stream = ASYNC_COMMIT_STREAM if async_commit else ""
    readiness = recurrent._resolve_readiness(runtime, family_kind="kda")
    k_binding = recurrent._commit_kernel_binding(family_kind="kda", runtime=runtime, arch_family=arch_family)

    state_elements = heads * dk * dv
    ord_sel, bnd_sel, bnd_ops, bnd_write, bnd_count = recurrent._evaluate_align_boundaries(
        [(request, count) for request, count in first_sel if count > 0], active_views=active, runtime=runtime,
        mamba_block_size=intent.mamba_block_size, state_elements=state_elements,
        state_bytes=intent.state_bytes if intent.state_bytes is not None else state_elements * dtype_bytes(state_dtype),
        align_mode=align_mode, family_kind="kda",
    )
    valid_ids = frozenset(r for r, _ in (*ord_sel, *bnd_sel))
    plan_deps_list, verify_deps_list, layer_pub_records = _collect_group_pub_records(
        group, active=active, events=events, bindings=bindings, valid_req_ids=valid_ids,
    )
    bv_ord, vt_ord, hg_ord = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=False)
    bv_bnd, vt_bnd, hg_bnd = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=True)
    ord_work, bnd_work = _kda_split_work(
        ordinary_selected=ord_sel, boundary_selected=bnd_sel,
        heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, kg_dtype=intent.gate_dtype,
        v_tiles_ord=vt_ord, v_tiles_bnd=vt_bnd, boundary_ops=bnd_ops,
        boundary_write=bnd_write, record_override=intent.record_bytes, state_override=intent.state_bytes,
    )
    num_layers = len(group)
    covered_layers = tuple(member[0].layer for member in group)
    reqs = _ordered_unique(r for r, _ in first_sel)
    plan_deps = _ordered_unique(plan_deps_list)
    verify_deps = _ordered_unique(verify_deps_list)
    total_active = len(ord_sel) + len(bnd_sel)
    plan_op, conv_op = _build_shared_kda_plan_and_conv(
        stage=stage, phase=phase, requests=reqs, plan_deps=plan_deps,
        verify_deps=verify_deps, num_layers=num_layers, active_count=total_active,
        align_mode=align_mode, arch_family=arch_family,
        readiness=readiness, intent=intent, group_suffix=group_suffix,
        boundary_count=bnd_count, commit_stream=commit_stream,
        capped_aivs=available_aivs,
    )
    out_ops: list[OpSpec] = [plan_op, conv_op]
    commit_deps = _ordered_unique((plan_op.op_id, conv_op.op_id, *verify_deps))
    publication = replace(
        layer_pub_records[0], owner=f"stage{stage}.kda{group_suffix}" if num_layers > 1 else first_owner,
    )
    physical_ids: list[str] = []
    # Upstream kda/recoverssm.py:1544-1569 launches ALIGN_MODE=False then ALIGN_MODE=True in align mode.
    if align_mode or ord_sel or not bnd_sel:
        # The ordinary launch spans the batch, with zero replay for ineligible rows.
        ordinary_counts = dict(ord_sel)
        ord_op = _build_shared_kda_physical_commit(
            op_id=f"s{stage}.recover_ssm_commit{group_suffix}", commit_kind="ordinary",
            stage=stage, phase=phase, requests=reqs, deps=commit_deps,
            selected_subset=tuple((r, ordinary_counts.get(r, 0)) for r in reqs), active=active,
            work_per_layer=ord_work, num_layers=num_layers, covered_layers=covered_layers,
            heads=heads, dk=dk, dv=dv, state_dtype=state_dtype,
            v_tile_width=bv_ord, v_tiles=vt_ord, head_groups=hg_ord,
            align_mode=align_mode, k_binding=k_binding,
            available_aivs=available_aivs, publication=publication, intent=intent,
            total_aivs=phys_aivs, commit_stream=commit_stream,
        )
        out_ops.append(ord_op)
        physical_ids.append(ord_op.op_id)
    if bnd_sel:
        bnd_op = _build_shared_kda_physical_commit(
            op_id=f"s{stage}.recover_ssm_commit_boundary{group_suffix}", commit_kind="boundary",
            stage=stage, phase=phase, requests=tuple(r for r, _ in bnd_sel),
            deps=commit_deps, selected_subset=bnd_sel, active=active,
            work_per_layer=bnd_work, num_layers=num_layers, covered_layers=covered_layers,
            heads=heads, dk=dk, dv=dv, state_dtype=state_dtype,
            v_tile_width=bv_bnd, v_tiles=vt_bnd, head_groups=hg_bnd,
            align_mode=True, k_binding=k_binding,
            available_aivs=available_aivs, publication=publication, intent=intent,
            total_aivs=phys_aivs, commit_stream=commit_stream,
        )
        out_ops.append(bnd_op)
        physical_ids.append(bnd_op.op_id)
    out_ops.extend(_emit_layer_publish_barriers(
        layer_pub_records, family_kind="kda", phys_dep_tuple=tuple(physical_ids),
        barrier_stream=commit_stream,
    ))
    return out_ops


def _materialize_shared_gdn_group(
    group: Sequence[_CommitMember],
    *,
    active: Sequence[RequestView],
    events: Mapping[str, str],
    bindings: Mapping[str, str],
    runtime: Software | None,
    machine: Hardware | None,
    group_suffix: str = "",
    async_commit: bool = False,
) -> list[OpSpec]:
    """Upstream GDN (`gdn_recoverssm_commit.py:442`): 1 batched launch across num_layers + publish barriers."""
    first_op, intent, first_owner, _, first_sel = group[0]
    stage, phase = first_op.stage, first_op.phase
    heads, dk, dv, state_dtype = intent.heads, intent.dk, intent.dv, intent.state_dtype
    arch_family = recurrent._resolve_arch_family(runtime, machine=machine)
    align_mode = recurrent._is_align_mode_active(intent.align_mode, runtime)
    if intent.align_mode is None and runtime is not None and runtime.prefix_cache_mode == "shared":
        align_mode = True
    phys_aivs = recurrent._available_aivs(machine)
    available_aivs = recurrent._cap_async_commit_aivs(phys_aivs, async_commit)
    commit_stream = ASYNC_COMMIT_STREAM if async_commit else ""

    state_elements = heads * dk * dv
    ord_sel, bnd_sel, bnd_ops, bnd_write, _ = recurrent._evaluate_align_boundaries(
        [(request, count) for request, count in first_sel if count > 0], active_views=active, runtime=runtime,
        mamba_block_size=intent.mamba_block_size, state_elements=state_elements,
        state_bytes=intent.state_bytes if intent.state_bytes is not None else state_elements * dtype_bytes(state_dtype),
        align_mode=align_mode, family_kind="gdn",
    )
    valid_ids = frozenset(r for r, _ in (*ord_sel, *bnd_sel))
    plan_deps_list, verify_deps_list, layer_pub_records = _collect_group_pub_records(
        group, active=active, events=events, bindings=bindings, valid_req_ids=valid_ids,
    )
    v_tile_width, v_tiles, head_groups, active_count, record, read_l, write_l, vector_l = _compute_single_layer_commit_work(
        intent, ord_sel=ord_sel, bnd_sel=bnd_sel, arch_family=arch_family,
        align_mode=align_mode, boundary_ops=bnd_ops, boundary_write=bnd_write,
    )
    k_binding = recurrent._commit_kernel_binding(
        family_kind="gdn", runtime=runtime, arch_family=arch_family, grouped_heads=head_groups < heads,
    )
    num_layers = len(group)
    scale = float(num_layers)
    covered_layers = tuple(member[0].layer for member in group)
    reqs = _ordered_unique(r for r, _ in first_sel)
    commit_deps = _ordered_unique((*plan_deps_list, *verify_deps_list))
    publication = replace(
        layer_pub_records[0], owner=f"stage{stage}.gdn{group_suffix}" if num_layers > 1 else first_owner,
    )
    total_tokens = sum(request.tokens for request in publication.selected)
    read, write, vector = read_l * scale, write_l * scale, vector_l * scale
    owner_schedule = recurrent._commit_owner_schedule(
        active_count, heads, dk, dv, total_tokens, read, write, vector, state_dtype,
        num_layers=num_layers, v_tiles=v_tiles, head_groups=head_groups,
        available_aivs=available_aivs, total_aivs=phys_aivs,
    )
    commit_op = _bind_commit_native_call(
        OpSpec(
            op_id=f"s{stage}.recover_ssm_commit{group_suffix}", family="elementwise",
            phase=phase, stage=stage,
            layer=covered_layers[0] if len(covered_layers) == 1 else -1,
            requests=reqs,
            semantic_shape=(max(1, active_count), num_layers, heads, dv),
            local_shape=(max(1, active_count), num_layers, heads, dv),
            padded_shape=(max(1, active_count), num_layers, heads, dv),
            launch_shape=(max(1, active_count), num_layers, heads, dv),
            flops=0.0, vector_ops=vector, hbm_bytes=read + write,
            mte2_bytes=read, mte3_bytes=write, deps=commit_deps,
            recipe="recover_ssm_commit", precision_abi=EMPTY_SLOT, dtype=state_dtype,
            stream=commit_stream, source_boundary="kernel", kernel_binding=Slot.of(k_binding),
            owner_schedule=Slot.of(owner_schedule),
            notes=("recover_ssm_commit_after_acceptance", "gdn_cross_layer_shared_launch"),
        ),
        binding=k_binding, plan_kernel="", intent=intent, publication=publication, mode="commit",
        layers=num_layers, active_count=active_count, record_bytes=record, v_tile_width=v_tile_width,
        align_mode=align_mode, async_commit=async_commit, boundary_ops=bnd_ops,
    )
    replay = _ordered_unique(member[0].deps[0] for member in group)
    commit_op = add_input_ports(commit_op.with_ports(replace(
        commit_op.ports, component_exit=Slot.of(True),
        control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in commit_deps if dep not in replay)),
    )), tuple({"op": dep, "output": "replay"} for dep in replay))
    return [commit_op, *_emit_layer_publish_barriers(
        layer_pub_records, family_kind="gdn", phys_dep_tuple=(commit_op.op_id,),
        barrier_stream=commit_stream,
    )]


def _compute_single_layer_commit_work(
    intent: _CommitIntent, *,
    ord_sel: Sequence[tuple[str, int]], bnd_sel: Sequence[tuple[str, int]],
    arch_family: str, align_mode: bool, boundary_ops: int, boundary_write: float,
) -> tuple[int, int, int, int, float, float, float, float]:
    """Compute tile geometry and exact work totals for a single-layer commit op."""
    if intent.family == "kda":
        bv_ord, vt_ord, head_groups = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=False)
        bv_bnd, vt_bnd, _ = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=True)
        ord_w, bnd_w = _kda_split_work(
            ordinary_selected=ord_sel, boundary_selected=bnd_sel, heads=intent.heads, dk=intent.dk, dv=intent.dv,
            state_dtype=intent.state_dtype, kg_dtype=intent.gate_dtype, v_tiles_ord=vt_ord, v_tiles_bnd=vt_bnd,
            boundary_ops=boundary_ops, boundary_write=boundary_write,
            record_override=intent.record_bytes, state_override=intent.state_bytes,
        )
        v_tile_width, v_tiles = (bv_bnd, vt_bnd) if bnd_sel and not ord_sel else (bv_ord, vt_ord)
        return (
            v_tile_width, v_tiles, head_groups, int(ord_w["active_sequences"] + bnd_w["active_sequences"]),
            float(ord_w["record_bytes_per_token"]),
            sum(float(w["state_read_bytes"] + w["physical_tiled_record_read_bytes"]) for w in (ord_w, bnd_w)),
            float(ord_w["state_write_bytes"] + bnd_w["state_write_bytes"]),
            float(ord_w["vector_ops"] + bnd_w["vector_ops"]),
        )
    v_tile_width, v_tiles, head_groups = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=align_mode)
    work = recurrent.compute_recover_ssm_commit_work(
        family_kind=intent.family, accepted_per_request=tuple(count for _, count in (*ord_sel, *bnd_sel)),
        heads=intent.heads, dk=intent.dk, dv=intent.dv, state_dtype=intent.state_dtype, kg_dtype=intent.gate_dtype,
        v_tiles=v_tiles, boundary_ops=boundary_ops, boundary_write_bytes=boundary_write,
        record_bytes_override=intent.record_bytes, state_bytes_override=intent.state_bytes,
    )
    return (
        v_tile_width, v_tiles, head_groups, int(work["active_sequences"]), float(work["record_bytes_per_token"]),
        float(work["state_read_bytes"] + work["physical_tiled_record_read_bytes"]),
        float(work["state_write_bytes"]), float(work["vector_ops"]),
    )


def _materialize_commit_op(
    op: OpSpec,
    *,
    intent: _CommitIntent,
    owner: str,
    version: str,
    selected: list[tuple[str, int]],
    active: Sequence[RequestView],
    events: Mapping[str, str],
    bindings: Mapping[str, str],
    runtime: Software | None,
    machine: Hardware | None = None,
    async_commit: bool = False,
) -> OpSpec:
    """Materialize one acceptance-bound RecoverSSM commit OpSpec with Triton/native bindings."""
    dependencies = list(op.deps)
    missing = [request for request, _count in selected if request not in events]
    if missing:
        raise ModelingError(
            "recover_ssm_commit_requires_acceptance_event:" + ",".join(sorted(missing))
        )
    dependencies.extend(str(events[request]) for request, _ in selected)
    binding = bindings.get(owner)
    if binding is not None:
        dependencies.append(str(binding))
    active_selected = [(request, count) for request, count in selected if count > 0]
    total = sum(count for _request, count in active_selected)
    heads, dk, dv, state_dtype = intent.heads, intent.dk, intent.dv, intent.state_dtype
    arch_family = recurrent._resolve_arch_family(runtime, machine=machine)
    align_mode = recurrent._is_align_mode_active(intent.align_mode, runtime)
    state_elements = heads * dk * dv
    ord_sel, bnd_sel, boundary_ops, boundary_write, _ = recurrent._evaluate_align_boundaries(
        active_selected, active_views=active, runtime=runtime, mamba_block_size=intent.mamba_block_size,
        state_elements=state_elements,
        state_bytes=intent.state_bytes if intent.state_bytes is not None else state_elements * dtype_bytes(state_dtype),
        align_mode=align_mode, family_kind=intent.family,
    )
    valid_ids = frozenset(r for r, _ in (*ord_sel, *bnd_sel))
    v_tile_width, v_tiles, head_groups, active_count, record, read, write, vector = _compute_single_layer_commit_work(
        intent, ord_sel=ord_sel, bnd_sel=bnd_sel, arch_family=arch_family,
        align_mode=align_mode, boundary_ops=boundary_ops, boundary_write=boundary_write,
    )
    sequence = tuple((request, count if request in valid_ids else 0) for request, count in selected)
    publication = _state_port_versions(op, owner, version, sequence, active)
    dependencies.extend(port.producer.value.value for port in publication.state_inputs if port.producer.present)
    k_binding = recurrent._commit_kernel_binding(
        family_kind=intent.family, runtime=runtime, arch_family=arch_family, grouped_heads=head_groups < heads,
    )
    plan_kernel = "" if intent.family == "gdn" else KDA_COMMIT_PLAN_KERNEL_NAME
    owner_schedule = recurrent._commit_owner_schedule(
        active_count, heads, dk, dv, total, read, write, vector,
        state_dtype, v_tiles=v_tiles, head_groups=head_groups,
        available_aivs=recurrent._cap_async_commit_aivs(recurrent._available_aivs(machine), async_commit),
        total_aivs=recurrent._available_aivs(machine),
    )
    commit_stream = ASYNC_COMMIT_STREAM if async_commit else op.stream
    candidate = replace(
        op, deps=_ordered_unique(dependencies), recipe="recover_ssm_commit",
        stream=commit_stream,
        source_boundary="kernel", vector_ops=vector, hbm_bytes=read + write,
        mte2_bytes=read, mte3_bytes=write, kernel_binding=Slot.of(k_binding),
        owner_schedule=Slot.of(owner_schedule),
        notes=tuple(op.notes) + ("recover_ssm_commit_after_acceptance",),
    )
    return _bind_commit_native_call(
        candidate, binding=k_binding, plan_kernel=plan_kernel, intent=intent, publication=publication,
        mode="commit", layers=1, active_count=active_count, record_bytes=record,
        v_tile_width=v_tile_width, align_mode=align_mode, async_commit=async_commit, boundary_ops=boundary_ops,
    )


def bind_recover_ssm_commits(
    ops: Sequence[OpSpec], *, views: Sequence[RequestView],
    acceptance_events: Mapping[str, str] | None,
    state_bindings: Mapping[str, str] | None, runtime: Software | None,
    machine: Hardware | None = None,
    shared_kda_launch: bool | None = None,
    layer_plans: Sequence[LayerPlan] = (),
) -> tuple[OpSpec, ...]:
    """Materialize acceptance-bound commits for every declared state owner."""
    active = tuple(view for view in views if is_recover_ssm_verify_view(view))
    if not active:
        return tuple(ops)
    use_async_commit = bool(
        _async_recover_ssm_commit(runtime)
        and _has_following_speculative_draft(ops, active, runtime)
    )
    events = dict(acceptance_events or {})
    bindings = dict(state_bindings or {})
    committed_by_request = {
        str(view.request_id): commit_tokens_for_view(view)
        for view in active
    }
    active_by_id = {str(v.request_id): v for v in active}
    emitted: set[tuple[str, str, int, str]] = set()
    prepared: list[tuple[int, OpSpec, _CommitIntent | None, str, str, list[tuple[str, int]]]] = []
    kda_groups: dict[_CommitGroupKey, list[int]] = {}
    plans = {plan.index: plan for plan in layer_plans}
    for idx, op in enumerate(ops):
        if not _is_pending_commit(op):
            prepared.append((idx, op, None, "", "", []))
            continue
        intent = _commit_intent(op, plans.get(op.layer))
        owner = _recover_state_owner(op)
        request_ids = tuple(str(item) for item in op.requests)
        selected = [
            (request, committed_by_request[request]) for request in request_ids
            if request in committed_by_request
        ]
        if not selected:
            prepared.append((idx, op, None, "", "", []))
            continue
        version = next((str(port.data_version.value) for port in op.ports.tensor_inputs
                        if port.port.value == "state" and port.data_version.present), "")
        if not version:
            versions = tuple((req, active_by_id[req].state_version) for req, _ in selected)
            base_v = max((num for _, num in versions), default=0)
            if any(num != base_v for _, num in versions):
                version = f"{owner}:per_request[" + ",".join(f"{req}:v{num}" for req, num in versions) + "]"
            else:
                version = f"{owner}:v{base_v}"
        key = (owner, intent.scope, op.layer, version)
        if key in emitted:
            raise ModelingError(f"recover_ssm_duplicate_commit:{owner}:{version}")
        emitted.add(key)
        prepared.append((idx, op, intent, owner, version, selected))
        if intent.family in {"kda", "gdn"}:
            kda_groups.setdefault(
                (op.stage, intent.scope, intent.family, intent.heads, intent.dk, intent.dv,
                 intent.state_dtype, intent.gate_dtype, intent.conv_history, intent.conv_dim,
                 intent.align_mode, intent.mamba_block_size, tuple(selected)), []
            ).append(idx)

    stage_group_counts: dict[tuple[int, str], int] = {}
    for gk in kda_groups:
        stage_group_counts[(gk[0], gk[1])] = stage_group_counts.get((gk[0], gk[1]), 0) + 1
    shared_indices: dict[int, _CommitGroupKey] = {}
    for grp_key, idxs in kda_groups.items():
        grp_fam = grp_key[2]
        use_shared = (
            grp_fam == "gdn" or shared_kda_launch is True
            or (shared_kda_launch is not False and len(idxs) > 1)
        )
        if use_shared:
            for i in idxs:
                shared_indices[i] = grp_key

    result: list[OpSpec] = []
    emitted_groups: set[_CommitGroupKey] = set()
    stage_group_ordinal: dict[tuple[int, str], int] = {}
    for idx, op, pending, owner, version, selected in prepared:
        if pending is None:
            result.append(op)
            continue
        if idx in shared_indices:
            grp_key = shared_indices[idx]
            if grp_key in emitted_groups:
                continue
            emitted_groups.add(grp_key)
            ss_key = (grp_key[0], grp_key[1])
            ord_idx = stage_group_ordinal.get(ss_key, 0)
            stage_group_ordinal[ss_key] = ord_idx + 1
            suffix = f".g{ord_idx}" if stage_group_counts.get(ss_key, 1) > 1 else ""
            group_entries = []
            for i in kda_groups[grp_key]:
                _, member, declaration, state_owner, input_version, committed = prepared[i]
                if declaration is None:
                    raise ModelingError(f"recover_ssm_missing_group_intent:{member.op_id}")
                group_entries.append((member, declaration, state_owner, input_version, committed))
            if grp_key[2] == "gdn":
                result.extend(_materialize_shared_gdn_group(
                    group_entries, active=active, events=events,
                    bindings=bindings, runtime=runtime, machine=machine,
                    group_suffix=suffix, async_commit=use_async_commit,
                ))
            else:
                result.extend(_materialize_shared_kda_group(
                    group_entries, active=active, events=events,
                    bindings=bindings, runtime=runtime, machine=machine,
                    group_suffix=suffix, async_commit=use_async_commit,
                ))
            continue
        result.append(_materialize_commit_op(
            op, intent=pending, owner=owner, version=version,
            selected=selected, active=active, events=events,
            bindings=bindings, runtime=runtime, machine=machine,
            async_commit=use_async_commit,
        ))
    return tuple(result)
