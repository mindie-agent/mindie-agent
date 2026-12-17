# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet Spec -> Resolve -> Frontend fixtures for ``tests/sim/hub/``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Final

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.frontend.driver import audit_post_lowering_capture, compile_logical_step
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.lowering.types import port
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedStepEnvironment
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import (
    Deployment,
    deployment_primitives,
    resolve_deployment,
)
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec
from mindie_agent.sim.schema.model import WorkloadSpec as SchemaWorkloadSpec
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    RuntimeAdmissionPolicy,
    Software,
)
from mindie_agent.sim.schema.runtime_receipt import (
    AscendCompilationOptions,
    StackExtraOptions,
)
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.overrides import UNSET, UnsetType
from mindie_agent.sim.spec.requests import (
    DecodeRequest,
    DenoiseRequest,
    PrefillRequest,
    StepWorkloadRequest,
    VerifyRequest,
)
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

_SKU_ALIASES: Final[dict[str, str]] = {
    "a2": "Ascend910B4",
    "a3": "Ascend910_9362",
    "a5": "Ascend950DT_9582",
}

_CAPTURE_ALIASES: Final[dict[str, str]] = {
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "decode_only_graph_capture": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
}

_STACK_ALIASES: Final[dict[str, str]] = {
    "vllm_ascend": "vllm_ascend",
    "vllm-ascend": "vllm_ascend",
    "sglang": "sglang",
    "mindie": "mindie",
    "mindie-llm": "mindie",
}


@dataclass(frozen=True, slots=True)
class HubStepEvaluation:
    """Clean-sheet step evaluation bundle matching hub test expectations."""

    case: Case
    request: StepRequest
    spine: CanonicalOriginSpine
    environment: ResolvedStepEnvironment
    logical_graph: LogicalModelGraph
    physical_plan: PhysicalKernelPlan
    evaluated_origin: EvaluatedOriginReceipt

    @property
    def step_time_ms(self) -> float:
        return self.evaluated_origin.summary.step_span_us / 1000.0


def resolve_sku_alias(sku: str) -> str:
    """Map short Ascend family aliases to canonical catalog SKU names."""
    return _SKU_ALIASES.get(sku.strip().lower(), sku)


def slice_model_layers(model: ModelSpec, layers: int) -> ModelSpec:
    """Slice a ModelSpec to the requested layer count without mutating source."""
    if layers == model.layers:
        return model
    plans = LayerSequence.from_layers(
        replace(
            model.layer_plans[idx % len(model.layer_plans)],
            index=idx,
            kv_owner_layer_id=idx,
            index_k_owner_layer_id=idx,
        )
        for idx in range(layers)
    )
    return replace(model, layers=layers, body_layers=layers, layer_plans=plans)


def _explicit_quant_override(model: ModelSpec) -> str | UnsetType:
    """Return ``opt.quant`` only when the case quant differs from the catalog-native recipe."""
    if not model.quant.present or model.quant == load_model(model.name).quant:
        return UNSET
    return model.quant.value.name


def _catalog_model_overrides(model: ModelSpec) -> dict[str, object]:
    """Field-level delta of a caller-mutated ``ModelSpec`` against its catalog source."""
    base = load_model(model.name)
    return {f.name: getattr(model, f.name) for f in fields(model) if getattr(model, f.name) != getattr(base, f.name)}


def _as_int(value: object, default: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _as_optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _as_optional_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _as_optional_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _build_spec_from_options(
    model: str,
    hardware: str,
    merged: Mapping[str, object],
) -> tuple[SimulationSpec, SimulationAdmissionMode]:
    sku = resolve_sku_alias(hardware)
    nested_parallel = merged.get("parallel")
    par_map: dict[str, object] = dict(nested_parallel) if isinstance(nested_parallel, Mapping) else {}
    tp = _as_optional_int(merged.get("tp", par_map.get("tp")))
    dp = _as_optional_int(merged.get("dp", par_map.get("dp")))
    ep = _as_optional_int(merged.get("ep", par_map.get("ep")))
    pp = _as_optional_int(merged.get("pp", par_map.get("pp")))
    dcp = _as_optional_int(merged.get("dcp", par_map.get("dcp")))
    sharded_indexer = _as_optional_bool(merged.get("sfa_dcp_sharded_indexer"))
    pcp = _as_optional_int(merged.get("pcp", par_map.get("pcp")))
    sp = _as_optional_bool(merged.get("sp", par_map.get("sp")))

    eff_tp = tp or 1
    eff_dp = dp or 1
    eff_ep = ep or 1
    eff_pp = pp or 1
    num_devices = _as_int(merged.get("num_devices"), max(eff_dp * eff_tp * eff_pp, eff_ep * eff_pp, 1))

    raw_capture = _as_optional_str(merged.get("graph_capture_mode", merged.get("graph_capture")))
    graph_capture = _CAPTURE_ALIASES[raw_capture.lower()] if raw_capture is not None else UNSET

    raw_stack = _as_optional_str(merged.get("runtime_stack", merged.get("stack")))
    stack = _STACK_ALIASES.get(raw_stack.lower(), raw_stack) if raw_stack is not None else UNSET

    raw_quant = _as_optional_str(merged.get("quant"))
    kv_cache_dtype = _as_optional_str(merged.get("kv_cache_dtype"))
    indexer_kv_dtype = _as_optional_str(merged.get("indexer_kv_dtype"))
    moe_comm_mode = _as_optional_str(merged.get("moe_comm_mode"))
    force_eplb = _as_optional_bool(merged.get("enable_force_eplb", merged.get("force_eplb")))
    fused_mc2 = _as_optional_int(merged.get("fused_mc2"))
    feature_track = _as_optional_str(merged.get("feature_track"))

    raw_adm = merged.get("admission_mode")
    if isinstance(raw_adm, SimulationAdmissionMode):
        admission_mode = raw_adm
    elif isinstance(raw_adm, str) and raw_adm:
        admission_mode = SimulationAdmissionMode(raw_adm)
    else:
        admission_mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

    admission_tier = (
        "certified_shipping"
        if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        else "structural_probe"
    )

    proposals = _as_optional_int(merged.get("mtp_proposal_tokens", merged.get("proposal_tokens")))
    acceptance = _as_optional_float(merged.get("mtp_acceptance_length", merged.get("acceptance_length")))
    spec_method = "mtp" if proposals is not None and proposals > 0 else UNSET

    prompt_tokens = _as_int(merged.get("prompt_tokens"), 128)
    output_tokens = _as_int(merged.get("output_tokens"), 32)
    concurrency = _as_int(merged.get("concurrency"), 1)
    layers = _as_optional_int(merged.get("layers"))

    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=tp if tp is not None else UNSET,
            dp=dp if dp is not None else UNSET,
            ep=ep if ep is not None else UNSET,
            pp=pp if pp is not None else UNSET,
            dcp=dcp if dcp is not None else UNSET,
            pcp=pcp if pcp is not None else UNSET,
            sp=sp if sp is not None else UNSET,
        ),
        env=RuntimeEnv(
            stack=stack,
            stack_pin=_as_optional_str(merged.get("stack_pin")) or UNSET,
            cann_version=_as_optional_str(merged.get("cann_version")) or UNSET,
        ),
        opt=OptimizationSpec(
            quant=raw_quant if raw_quant is not None else UNSET,
            sfa_dcp_sharded_indexer=sharded_indexer if sharded_indexer is not None else UNSET,
            kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
            indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
            graph_capture=graph_capture,
            force_eplb=force_eplb if force_eplb is not None else UNSET,
            fused_mc2=fused_mc2 if fused_mc2 is not None else UNSET,
            moe_comm_mode=moe_comm_mode if moe_comm_mode is not None else UNSET,
            feature_track=feature_track if feature_track is not None else UNSET,
        ),
        speculation=SpeculationSpec(
            method=spec_method,
            proposal_tokens=proposals if proposals is not None else UNSET,
            acceptance_length=acceptance if acceptance is not None else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            block_size=_as_optional_int(merged.get("block_size")) or UNSET,
        ),
        expert=ExpertOverrides(
            layers=layers if layers is not None else UNSET,
        ),
        admission_tier=admission_tier,
    )
    return spec, admission_mode


def compose_hub_case(
    model: str | ModelSpec,
    hardware: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> Case:
    """Compose a backend ``Case`` purely via clean-sheet Spec -> Resolve -> Bridge.

    A caller-mutated catalog ``ModelSpec`` resolves through its catalog name; only its
    field-level delta against the catalog source is re-applied onto the resolved model.
    """
    merged: dict[str, object] = {}
    if options is not None:
        merged.update(options)
    merged.update(kwargs)

    model_name = model.name if isinstance(model, ModelSpec) else model
    spec, admission_mode = _build_spec_from_options(model_name, hardware, merged)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    case = resolve_deployment(scenario).as_case()
    if isinstance(model, ModelSpec) and (delta := _catalog_model_overrides(model)):
        case = replace(case, model=replace(case.model, **delta))

    layers = _as_optional_int(merged.get("layers"))
    if layers is not None and case.model.layers != layers:
        case = replace(case, model=slice_model_layers(case.model, layers))

    runtime: Software = case.runtime
    runtime_updates: dict[str, object] = {
        "admission": RuntimeAdmissionPolicy(stage_e_admission_mode=admission_mode.value),
    }
    raw_kernels = merged.get("kernels")
    if isinstance(raw_kernels, Mapping):
        merged_kernels: dict[str, JsonValue] = dict(runtime.kernels)
        for k, v in raw_kernels.items():
            merged_kernels[str(k)] = v  # type: ignore[assignment]
        runtime_updates["kernels"] = merged_kernels
    raw_moe_recipe = _as_optional_str(merged.get("moe_recipe"))
    if raw_moe_recipe is not None:
        runtime_updates["moe_recipe"] = raw_moe_recipe
    raw_comp = merged.get("compilation_config")
    if isinstance(raw_comp, AscendCompilationOptions):
        runtime_updates["compilation_config"] = Slot.of(raw_comp)
    raw_extra = merged.get("extra_options")
    if isinstance(raw_extra, StackExtraOptions):
        runtime_updates["extra_options"] = Slot.of(raw_extra)
    raw_force_eplb = _as_optional_bool(merged.get("enable_force_eplb", merged.get("force_eplb")))
    if raw_force_eplb is True:
        merged_routing: dict[str, JsonValue] = dict(runtime.routing)
        merged_routing["force_eplb"] = True
        runtime_updates["routing"] = merged_routing
    runtime = replace(runtime, **runtime_updates)  # type: ignore[arg-type]

    prompt_tokens = _as_int(merged.get("prompt_tokens"), 128)
    output_tokens = _as_int(merged.get("output_tokens"), 32)
    concurrency = _as_int(merged.get("concurrency"), 1)
    requests = tuple(
        RequestSpec(f"r{idx}", 0.0, prompt_tokens, output_tokens)
        for idx in range(concurrency)
    )
    return replace(case, runtime=runtime, workload=SchemaWorkloadSpec(requests))


def _dynamic_request_from_step(case: Case, request: StepRequest) -> StepWorkloadRequest:
    seq_count = (
        sum(request.sequences)
        if isinstance(request.sequences, tuple)
        else max(int(request.sequences), 1)
    )
    if case.model.domain == "diffusion" or request.phase == "denoise":
        return DenoiseRequest(bs=seq_count, steps=max(int(request.tokens), 1))
    if request.phase == "prefill":
        return PrefillRequest(bs=seq_count, prompt_len=max(int(request.tokens), 1))
    if request.phase == "verify":
        proposals = max(int(request.tokens) - 1, 1)
        return VerifyRequest(bs=seq_count, ctx=max(int(request.context), 1), proposal_tokens=proposals)
    return DecodeRequest(bs=seq_count, ctx=max(int(request.context), 1))


def _spec_from_case(case: Case) -> SimulationSpec:
    parallel = case.runtime.parallel
    num_devices = max(len(case.machine.dies), parallel.world_size, 1)
    quant_str = _explicit_quant_override(case.model)
    capture_str = (
        _CAPTURE_ALIASES[case.runtime.graph_capture_mode.lower()]
        if case.runtime.graph_capture_mode
        else UNSET
    )
    adm_val = case.runtime.admission.stage_e_admission_mode
    adm_tier = (
        "certified_shipping"
        if adm_val == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        else "structural_probe"
    )
    return SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=case.machine.sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=parallel.tp,
            dp=parallel.dp,
            ep=parallel.ep,
            pp=parallel.pp,
            dcp=parallel.cp,
        ),
        env=RuntimeEnv(stack=_STACK_ALIASES.get(case.runtime.stack_impl.lower(), case.runtime.stack_impl)),
        opt=OptimizationSpec(
            quant=quant_str,
            graph_capture=capture_str,
            force_eplb=True if case.runtime.routing.get("force_eplb") else UNSET,
        ),
        expert=ExpertOverrides(layers=case.model.layers),
        admission_tier=adm_tier,
    )


def resolve_hub_environment(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> ResolvedStepEnvironment:
    """Resolve L4 hub step environment using clean-sheet L2 contracts."""
    spec = _spec_from_case(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, _dynamic_request_from_step(case, request))
    deployment = resolve_deployment(resolved_step.scenario)
    spine = CanonicalOriginSpine(case, feature_options=feature_options)
    return spine.resolve_environment(
        request,
        scenario=deployment.contract,
    )


KV_QUANT_FP8: Final[str] = "fp8"


@dataclass(frozen=True, slots=True)
class StandaloneCase:
    """Minimal hardware+runtime carrier for LeafReplayPrograms unit checks."""

    machine: Hardware
    runtime: Software


def build_mqsmla_abi_query(
    *,
    soc_arch: str = "A5",
    sku_id: str = "Ascend950DT_9582",
    pr_track: str = "shipping",
    quant_mode: str | None = KV_QUANT_FP8,
    active_q: int = 1,
    heads: int = 128,
    batch: int = 1,
    compressed_cache: bool = True,
    topk_present: bool = False,
    topk: int = 0,
    head_dim: int = 576,
    page_size: int = 64,
    pages: int = 8,
    stack_or_cann_version: str = "",
) -> AbiQueryKey:
    """Construct a clean-sheet AbiQueryKey for MQSMLA ABI resolver tests."""
    version = stack_or_cann_version or load_cann_abi_snapshot(soc_arch).cann_version
    is_dsl = quant_mode is None
    abi_id = "tilelang_dsl.mixed_quant_sparse_flash_mla" if is_dsl else "MixedQuantSparseFlashMla"
    motif = "mixed_quant_sparse_flash_mla_dsl" if is_dsl else "mixed_quant_sparse_flash_mla"
    if is_dsl:
        ori = port("ori_kv", "fp8_e4m3fn", (pages, page_size, 1, 544), "PA_BBND")
        cmp_kv = port("cmp_kv", "fp4_e2m1", (pages, page_size, 1, 320), "PA_BBND")
    else:
        kv_bytes = 584 if quant_mode == "mxfp8" else 608
        ori = port("ori_kv", "fp8_e4m3fn", (pages, page_size, 1, kv_bytes), "PA_BBND")
        cmp_kv = port("cmp_kv", "fp8_e4m3fn", (pages, page_size, 1, kv_bytes), "PA_BBND")
    bt = port("ori_block_table", "int32", (batch, pages), "ND")
    cuq = port("cu_seqlens_q", "int32", (batch + 1,), "ND")
    sqo = port("seqused_ori_kv", "int32", (batch,), "ND")
    snk = port("sinks", "fp32", (heads,), "ND")
    meta = port("metadata", "int32", (16,), "ND")
    tail = [ori]
    if compressed_cache:
        tail.append(cmp_kv)
        if topk_present and topk > 0:
            tail.append(port("cmp_sparse_indices", "int32", (active_q, 1, topk), "ND"))
        tail.extend((bt, port("cmp_block_table", "int32", (batch, pages), "ND"), cuq, sqo))
        tail.append(port("seqused_cmp_kv", "int32", (batch,), "ND"))
        tail.extend((snk, meta))
    else:
        tail.extend((bt, cuq, sqo, snk, meta))
    operands = (port("q", "bf16", (active_q, heads, head_dim), "ND"), *tail)
    outputs = (port("attn_out", "bf16", (active_q, heads, head_dim), "ND"),)
    return AbiQueryKey.create(
        soc_arch=soc_arch,
        sku_id=sku_id,
        abi_id=abi_id,
        graph_motif=motif,
        model_scope="target",
        draft_quant_mode="none",
        pr_track=pr_track,
        operands=operands,
        outputs=outputs,
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=-1,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=64,
        mla_variant="mqsmla",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="fp8_e4m3",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=version,
    )


def compile_hub_step(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> tuple[CanonicalOriginSpine, ResolvedStepEnvironment, LogicalModelGraph, PhysicalKernelPlan]:
    """Compile a hub step cleanly through L2 Resolve + L5 Frontend + L4 Hub Spine."""
    spec = _spec_from_case(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, _dynamic_request_from_step(case, request))
    compiled = compile_logical_step(resolved_step)
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine(
        case,
        primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
        feature_options=feature_options,
        resource_fusion=False,
    )
    if not feature_options.present and case == built_graph.deployment.as_case() and request.scope == built_graph.request.scope:
        return spine, compiled.environment, compiled.verified_program.graph, compiled.physical_plan
    environment = spine.resolve_environment(request, scenario=built_graph.deployment.contract)
    raw_plan = spine.compile_logical_program(
        compiled.verified_program,
        environment=environment,
        request=request,
        request_views=dict(built_graph.request.requests_by_replica),
        resource_fusion=False,
    )
    physical_plan, _ = audit_post_lowering_capture(
        capture_intent=compiled.build_result.capture_intent,
        verified_program=compiled.verified_program,
        physical_plan=raw_plan,
        deployment=Deployment(replace(built_graph.deployment.contract, hardware=case.machine, model=case.model), case.runtime),
        request_views=dict(built_graph.request.requests_by_replica),
        env=environment,
    )
    return spine, environment, compiled.verified_program.graph, physical_plan


def evaluate_hub_step(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> HubStepEvaluation:
    """Compile and evaluate a hub step cleanly via L4 CanonicalOriginSpine."""
    spine, environment, logical_graph, physical_plan = compile_hub_step(
        case,
        request,
        feature_options=feature_options,
    )
    origin = spine.evaluate(physical_plan)
    return HubStepEvaluation(
        case=case,
        request=request,
        spine=spine,
        environment=environment,
        logical_graph=logical_graph,
        physical_plan=physical_plan,
        evaluated_origin=origin,
    )
