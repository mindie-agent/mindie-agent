# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet Spec -> Resolve -> Frontend helpers for ``tests/sim/prediction/``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import (
    FrontendCompiledStep,
    audit_post_lowering_capture,
    compile_logical_step,
)
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    ResolvedInvocation,
    ResolvedStepEnvironment,
)
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import (
    bridge_scenario_to_contracts,
)
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec
from mindie_agent.sim.schema.model import WorkloadSpec as SchemaWorkloadSpec
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    ProviderPackageDeclaration,
    RuntimeAdmissionPolicy,
    RuntimeEnvironmentDeclaration,
    Software,
)
from mindie_agent.sim.schema.runtime_policies import ScopedTpOverride
from mindie_agent.sim.schema.runtime_receipt import (
    AscendCompilationOptions,
    StackExtraOptions,
)
from mindie_agent.sim.schema.stack_quant import RuntimeQuantPlan
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.overrides import UNSET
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
from mindie_agent.sim.spec.validation import (
    AdmissionTier,
    GraphCaptureMode,
    MoeCommModeKind,
    SpeculationMethod,
)

_SKU_ALIASES: Final[dict[str, str]] = {
    "a2": "Ascend910B4",
    "a3": "Ascend910_9362",
    "a5": "Ascend950DT_9582",
}

_CAPTURE_ALIASES: Final[dict[str, GraphCaptureMode]] = {
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "decode_only_graph_capture": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
}

_STACK_ALIASES: Final[dict[str, str]] = {
    "vllm_ascend": "vllm-ascend",
    "vllm-ascend": "vllm-ascend",
    "sglang": "sglang",
    "mindie": "mindie",
    "mindie-llm": "mindie",
}

_SPEC_METHOD_ALIASES: Final[dict[str, SpeculationMethod]] = {
    "none": "none",
    "mtp": "mtp",
    "eagle": "eagle",
    "eagle3": "eagle3",
    "dflash": "dflash",
    "dflash2": "dflash2",
    "dspark": "dspark",
    "ngram": "ngram",
    "draft_model": "draft_model",
}

_MOE_COMM_ALIASES: Final[dict[str, MoeCommModeKind]] = {
    "auto": "auto",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "alltoallv": "alltoallv",
    "mc2": "mc2",
    "dynamic": "dynamic",
    "ep_alltoall": "ep_alltoall",
}

_CASE_SPECS: dict[int, SimulationSpec] = {}


@dataclass(frozen=True, slots=True)
class PredStepEvaluation:
    """Clean-sheet step evaluation bundle for prediction tests."""

    case: Case
    request: StepRequest
    spine: CanonicalOriginSpine
    environment: ResolvedStepEnvironment
    invocation: ResolvedInvocation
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


def _normalize_stack_pin(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.lower()
    if "nightly" in low or "0744daac" in low or "main" in low:
        return "nightly"
    if "rc1" in low or "0.34" in low or "0.19" in low:
        return "rc1"
    return raw


def _parse_int_pairs(raw: object) -> tuple[tuple[str, int], ...] | None:
    if raw is None:
        return None
    if isinstance(raw, LinearShardingPlan):
        return tuple(sorted((str(k), int(v)) for k, v in raw.to_dict().items()))
    if isinstance(raw, Mapping):
        return tuple(sorted((str(k), int(v)) for k, v in raw.items() if v is not None))
    return None


def _parse_providers(raw: object) -> frozenset[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (frozenset, set, tuple, list)):
        return frozenset(str(x) for x in raw)
    return None


def _parse_admission(raw: object) -> SimulationAdmissionMode:
    if isinstance(raw, SimulationAdmissionMode):
        return raw
    if isinstance(raw, str) and raw:
        return SimulationAdmissionMode(raw)
    return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _opt_int(merged: Mapping[str, object], *keys: str) -> int | None:
    for k in keys:
        val = merged.get(k)
        if type(val) is int:
            return val
    return None


def _opt_bool(merged: Mapping[str, object], *keys: str) -> bool | None:
    for k in keys:
        val = merged.get(k)
        if type(val) is bool:
            return val
    return None


def _opt_str(merged: Mapping[str, object], *keys: str) -> str | None:
    for k in keys:
        val = merged.get(k)
        if isinstance(val, str) and val:
            return val
    return None


def _opt_float(merged: Mapping[str, object], *keys: str) -> float | None:
    for k in keys:
        val = merged.get(k)
        if type(val) in (int, float):
            return float(val)
    return None


def build_pred_spec(
    model: str,
    hardware: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> tuple[SimulationSpec, SimulationAdmissionMode]:
    """Translate structured prediction test options into a clean-sheet SimulationSpec."""
    merged: dict[str, object] = {}
    if options is not None:
        merged.update(options)
    merged.update(kwargs)

    sku = resolve_sku_alias(hardware)
    nested_parallel = merged.get("parallel")
    par_map: dict[str, object] = dict(nested_parallel) if isinstance(nested_parallel, Mapping) else {}
    tp = _opt_int(merged, "tp") or _opt_int(par_map, "tp")
    dp = _opt_int(merged, "dp") or _opt_int(par_map, "dp")
    ep = _opt_int(merged, "ep") or _opt_int(par_map, "ep")
    pp = _opt_int(merged, "pp") or _opt_int(par_map, "pp")
    dcp = _opt_int(merged, "dcp") or _opt_int(par_map, "dcp")
    pcp = _opt_int(merged, "pcp") or _opt_int(par_map, "pcp")
    sp = _opt_bool(merged, "sp")
    if sp is None:
        sp = _opt_bool(par_map, "sp")

    eff_tp = tp or 1
    eff_dp = dp or 1
    eff_ep = ep or 1
    eff_pp = pp or 1
    num_devices = _opt_int(merged, "num_devices") or max(eff_dp * eff_tp * eff_pp, eff_ep * eff_pp, 1)

    raw_capture = _opt_str(merged, "graph_capture_mode", "graph_capture")
    graph_capture: GraphCaptureMode | None = (
        _CAPTURE_ALIASES[raw_capture.lower()] if raw_capture is not None else None
    )

    raw_stack = _opt_str(merged, "runtime_stack", "stack")
    stack = _STACK_ALIASES.get(raw_stack.lower(), raw_stack) if raw_stack is not None else None
    raw_pin = _opt_str(merged, "stack_pin", "stack_version")
    stack_pin = _normalize_stack_pin(raw_pin)

    raw_moe_comm = _opt_str(merged, "moe_comm_mode")
    moe_comm: MoeCommModeKind | None = (
        _MOE_COMM_ALIASES[raw_moe_comm.lower()] if raw_moe_comm is not None else None
    )

    admission_mode = _parse_admission(merged.get("admission_mode"))
    admission_tier: AdmissionTier = (
        "certified_shipping"
        if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        else "structural_probe"
    )

    proposals = _opt_int(merged, "mtp_proposal_tokens", "proposal_tokens")
    acceptance = _opt_float(merged, "mtp_acceptance_length", "acceptance_length")
    raw_spec = _opt_str(merged, "spec_method")
    spec_method: SpeculationMethod | None = None
    if raw_spec is not None:
        spec_method = _SPEC_METHOD_ALIASES[raw_spec.lower()]
    elif proposals is not None and proposals > 0:
        spec_method = "mtp"

    scoped_tp_pairs = _parse_int_pairs(merged.get("scoped_tp_config", merged.get("scoped_tp")))
    linear_sharding_pairs = _parse_int_pairs(merged.get("linear_sharding"))
    providers = _parse_providers(merged.get("installed_providers"))

    fused_mc2 = _opt_int(merged, "enable_fused_mc2", "fused_mc2")
    force_eplb = _opt_bool(merged, "enable_force_eplb", "force_eplb")
    flashcomm1 = _opt_bool(merged, "enable_flashcomm1", "flashcomm1")
    torch_compile = _opt_bool(merged, "enable_torch_compile", "torch_compile")
    mlapo = _opt_bool(merged, "enable_mlapo", "mlapo")
    sfa_dcp_sharded = _opt_bool(merged, "enable_sfa_dcp_sharded_indexer", "sfa_dcp_sharded_indexer")
    shared_expert_dp = _opt_bool(merged, "enable_shared_expert_dp", "shared_expert_dp")
    recover_ssm = _opt_bool(merged, "recover_ssm")
    draft_model = _opt_str(merged, "draft_model")
    role = _opt_str(merged, "role")
    ttft_slo_ms = _opt_float(merged, "ttft_slo_ms")

    quant = _opt_str(merged, "quant")
    kv_cache_dtype = _opt_str(merged, "kv_cache_dtype")
    indexer_kv_dtype = _opt_str(merged, "indexer_kv_dtype")
    feature_track = _opt_str(merged, "feature_track")
    cann_version = _opt_str(merged, "cann_version")

    prompt_tokens = _opt_int(merged, "prompt_tokens") or 128
    output_tokens = _opt_int(merged, "output_tokens") or 32
    concurrency = _opt_int(merged, "concurrency") or 1
    max_model_len = _opt_int(merged, "max_model_len")
    max_num_seqs = _opt_int(merged, "max_num_seqs")
    max_num_batched_tokens = _opt_int(merged, "max_num_batched_tokens")
    layers = _opt_int(merged, "layers")
    n_routed_experts = _opt_int(merged, "n_routed_experts")
    num_experts_per_tok = _opt_int(merged, "num_experts_per_tok")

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
            scoped_tp=scoped_tp_pairs if scoped_tp_pairs is not None else UNSET,
            shared_expert_dp=shared_expert_dp if shared_expert_dp is not None else UNSET,
            linear_sharding=linear_sharding_pairs if linear_sharding_pairs is not None else UNSET,
        ),
        env=RuntimeEnv(
            stack=stack if stack is not None else UNSET,
            stack_pin=stack_pin if stack_pin is not None else UNSET,
            cann_version=cann_version if cann_version is not None else UNSET,
            installed_providers=providers if providers is not None else UNSET,
        ),
        opt=OptimizationSpec(
            quant=quant if quant is not None else UNSET,
            kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
            indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
            graph_capture=graph_capture if graph_capture is not None else UNSET,
            torch_compile=torch_compile if torch_compile is not None else UNSET,
            flashcomm1=flashcomm1 if flashcomm1 is not None else UNSET,
            force_eplb=force_eplb if force_eplb is not None else UNSET,
            fused_mc2=fused_mc2 if fused_mc2 is not None else UNSET,
            mlapo=mlapo if mlapo is not None else UNSET,
            moe_comm_mode=moe_comm if moe_comm is not None else UNSET,
            sfa_dcp_sharded_indexer=sfa_dcp_sharded if sfa_dcp_sharded is not None else UNSET,
            feature_track=feature_track if feature_track is not None else UNSET,
        ),
        speculation=SpeculationSpec(
            method=spec_method if spec_method is not None else UNSET,
            draft_model=draft_model if draft_model is not None else UNSET,
            proposal_tokens=proposals if proposals is not None else UNSET,
            acceptance_length=acceptance if acceptance is not None else UNSET,
            recover_ssm=recover_ssm if recover_ssm is not None else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            max_model_len=max_model_len if max_model_len is not None else UNSET,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
            max_num_batched_tokens=max_num_batched_tokens if max_num_batched_tokens is not None else UNSET,
            role=role if role is not None else UNSET,  # type: ignore[arg-type]
            ttft_slo_ms=ttft_slo_ms if ttft_slo_ms is not None else UNSET,
        ),
        expert=ExpertOverrides(
            layers=layers if layers is not None else UNSET,
            n_routed_experts=n_routed_experts if n_routed_experts is not None else UNSET,
            num_experts_per_tok=num_experts_per_tok if num_experts_per_tok is not None else UNSET,
        ),
        admission_tier=admission_tier,
    )
    return spec, admission_mode


def compose_pred_case(
    model: str,
    hardware: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> Case:
    """Compose a backend ``Case`` purely via clean-sheet Spec -> Resolve -> Bridge."""
    merged: dict[str, object] = {}
    if options is not None:
        merged.update(options)
    merged.update(kwargs)

    spec, admission_mode = build_pred_spec(model, hardware, options=merged)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    case = bridge_scenario_to_contracts(scenario)[0]

    layers = _opt_int(merged, "layers")
    if layers is not None and case.model.layers != layers:
        case = replace(case, model=slice_model_layers(case.model, layers))

    runtime: Software = case.runtime
    runtime_updates: dict[str, object] = {
        "admission": RuntimeAdmissionPolicy(stage_e_admission_mode=admission_mode.value),
    }

    raw_stack_ver = _opt_str(merged, "stack_version")
    if raw_stack_ver is not None:
        runtime_updates["stack_version"] = raw_stack_ver

    raw_kernels = merged.get("kernels")
    if isinstance(raw_kernels, Mapping):
        merged_kernels: dict[str, JsonValue] = dict(runtime.kernels)
        for k, v in raw_kernels.items():
            merged_kernels[str(k)] = v  # type: ignore[assignment]
        runtime_updates["kernels"] = merged_kernels

    raw_moe_recipe = _opt_str(merged, "moe_recipe")
    if raw_moe_recipe is not None:
        runtime_updates["moe_recipe"] = raw_moe_recipe

    raw_comp = merged.get("compilation_config")
    if isinstance(raw_comp, AscendCompilationOptions):
        runtime_updates["compilation_config"] = Slot.of(raw_comp)

    raw_extra = merged.get("extra_options")
    if isinstance(raw_extra, StackExtraOptions):
        runtime_updates["extra_options"] = Slot.of(raw_extra)

    raw_scoped = merged.get("scoped_tp_config")
    if isinstance(raw_scoped, Mapping):
        emb_tp = _opt_int(raw_scoped, "embedding_tp", "embedding_tensor_parallel_size")
        lm_tp = _opt_int(raw_scoped, "lmhead_tp", "lmhead_tensor_parallel_size")
        o_tp = _opt_int(raw_scoped, "oproj_tp", "o_proj_tensor_parallel_size")
        mlp_tp = _opt_int(raw_scoped, "mlp_tp", "mlp_tensor_parallel_size")
        gate_tp = _opt_int(raw_scoped, "gate_tp", "gate_tensor_parallel_size", "g_proj_tp", "gproj_tensor_parallel_size")
        override = ScopedTpOverride(
            embed_tp_size=Slot.of(emb_tp) if emb_tp is not None else EMPTY_SLOT,
            lmhead_tp_size=Slot.of(lm_tp) if lm_tp is not None else EMPTY_SLOT,
            o_proj_tp_size=Slot.of(o_tp) if o_tp is not None else EMPTY_SLOT,
            mlp_tp_size=Slot.of(mlp_tp) if mlp_tp is not None else EMPTY_SLOT,
            g_proj_tp_size=Slot.of(gate_tp) if gate_tp is not None else EMPTY_SLOT,
        )
        runtime_updates["sharding_overrides"] = replace(
            runtime.sharding_overrides,
            scoped_tp_config=Slot.of(override),
        )

    raw_providers = _parse_providers(merged.get("installed_providers"))
    if raw_providers is not None:
        cur_env = (
            runtime.environment.value
            if runtime.environment.present
            else RuntimeEnvironmentDeclaration()
        )
        new_pkg = ProviderPackageDeclaration(
            installed_providers=tuple(sorted(raw_providers)),
            installed_providers_declared=True,
            provider_evidence=cur_env.packages.provider_evidence,
        )
        runtime_updates["environment"] = Slot.of(replace(cur_env, packages=new_pkg))

    raw_force_eplb = _opt_bool(merged, "enable_force_eplb", "force_eplb")
    if raw_force_eplb is True:
        merged_routing: dict[str, JsonValue] = dict(runtime.routing)
        merged_routing["force_eplb"] = True
        runtime_updates["routing"] = merged_routing

    runtime = replace(runtime, **runtime_updates)  # type: ignore[arg-type]

    prompt_tokens = _opt_int(merged, "prompt_tokens") or 128
    output_tokens = _opt_int(merged, "output_tokens") or 32
    concurrency = _opt_int(merged, "concurrency") or 1
    requests = tuple(
        RequestSpec(f"r{idx}", 0.0, prompt_tokens, output_tokens)
        for idx in range(concurrency)
    )
    built = replace(case, runtime=runtime, workload=SchemaWorkloadSpec(requests))
    _CASE_SPECS[id(built)] = spec
    return built


def _dynamic_request_from_step(case: Case, request: StepRequest) -> StepWorkloadRequest:
    seq_count = (
        sum(request.sequences)
        if isinstance(request.sequences, tuple)
        else max(int(request.sequences), 1)
    )
    if case.model.domain == "diffusion" or request.phase == "denoise_step":
        return DenoiseRequest(bs=seq_count, steps=max(int(request.tokens), 1))
    if request.phase == "prefill":
        return PrefillRequest(bs=seq_count, prompt_len=max(int(request.tokens), 1))
    if request.phase == "verify":
        proposals = max(int(request.tokens) - 1, 1)
        return VerifyRequest(bs=seq_count, ctx=max(int(request.context), 1), proposal_tokens=proposals)
    return DecodeRequest(bs=seq_count, ctx=max(int(request.context), 1))


def _spec_from_case(case: Case) -> SimulationSpec:
    cached = _CASE_SPECS.get(id(case))
    if cached is not None:
        return cached
    parallel = case.runtime.parallel
    num_devices = max(len(case.machine.dies), parallel.world_size, 1)
    q = case.model.quant.value if case.model.quant.present else None
    arch = case.machine.arch_family
    raw_qname = q.name if q is not None and q.name else ""
    if raw_qname in {"hf_fp8_block", "fp8_dynamic+mxfp4_experts"} and arch != "A5":
        quant_str: str | object = UNSET
    else:
        quant_str = raw_qname or UNSET
    kv_dtype = q.kv_dtype if q is not None and q.kv_dtype else UNSET
    idx_dtype = q.index_dtype if q is not None and q.index_dtype else UNSET
    raw_cap = case.runtime.graph_capture_mode.lower() if case.runtime.graph_capture_mode else ""
    capture_val: GraphCaptureMode | object = _CAPTURE_ALIASES.get(raw_cap, UNSET)
    adm_val = case.runtime.admission.stage_e_admission_mode
    adm_tier: AdmissionTier = (
        "certified_shipping"
        if adm_val == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        else "structural_probe"
    )
    stack_pin = _normalize_stack_pin(case.runtime.stack_version)
    sh = case.runtime.sharding_overrides
    rt_env = case.runtime.environment.value if case.runtime.environment.present else None
    pkg_providers = (
        frozenset(rt_env.packages.installed_providers)
        if rt_env is not None and rt_env.packages.installed_providers_declared
        else UNSET
    )
    spec_in = case.runtime.speculative_input
    spec_method_raw = spec_in.spec_method.lower() if spec_in.spec_method else ""
    spec_method: SpeculationMethod | object = _SPEC_METHOD_ALIASES.get(spec_method_raw, UNSET)
    proposals = spec_in.num_speculative_tokens if spec_in.num_speculative_tokens > 0 else UNSET
    fused_mc2 = case.runtime.resolved_moe_comm.value.enable_fused_mc2 if case.runtime.resolved_moe_comm.present else UNSET
    moe_comm_raw = sh.moe_comm_mode
    moe_comm_val: MoeCommModeKind | object = _MOE_COMM_ALIASES.get(moe_comm_raw.lower(), UNSET)
    scoped_pairs: list[tuple[str, int]] = []
    if sh.scoped_tp_config.present:
        sc = sh.scoped_tp_config.value
        if sc.embed_tp_size.present:
            scoped_pairs.append(("embedding", sc.embed_tp_size.value))
        if sc.lmhead_tp_size.present:
            scoped_pairs.append(("lmhead", sc.lmhead_tp_size.value))
        if sc.o_proj_tp_size.present:
            scoped_pairs.append(("o_proj", sc.o_proj_tp_size.value))
        if sc.mlp_tp_size.present:
            scoped_pairs.append(("mlp", sc.mlp_tp_size.value))
        if sc.g_proj_tp_size.present:
            scoped_pairs.append(("gate", sc.g_proj_tp_size.value))
    return SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=case.machine.sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=parallel.tp,
            dp=parallel.dp,
            ep=parallel.ep,
            pp=parallel.pp,
            dcp=parallel.dcp,
            pcp=parallel.pcp,
            sp=sh.sp_enabled.value if sh.sp_enabled.present else UNSET,
            shared_expert_dp=sh.enable_shared_expert_dp if sh.enable_shared_expert_dp else UNSET,
            scoped_tp=tuple(scoped_pairs) if scoped_pairs else UNSET,
        ),
        env=RuntimeEnv(
            stack=_STACK_ALIASES.get(case.runtime.stack_impl.lower(), case.runtime.stack_impl),
            stack_pin=stack_pin if stack_pin is not None else UNSET,
            installed_providers=pkg_providers,
        ),
        opt=OptimizationSpec(
            quant=quant_str,  # type: ignore[arg-type]
            kv_cache_dtype=kv_dtype,
            indexer_kv_dtype=idx_dtype,
            graph_capture=capture_val,  # type: ignore[arg-type]
            flashcomm1=sh.enable_flashcomm1 if sh.enable_flashcomm1 else UNSET,
            force_eplb=True if case.runtime.routing.get("force_eplb") else UNSET,
            fused_mc2=fused_mc2,
            moe_comm_mode=moe_comm_val,  # type: ignore[arg-type]
            sfa_dcp_sharded_indexer=(
                sh.enable_sfa_dcp_sharded_indexer.value
                if sh.enable_sfa_dcp_sharded_indexer.present
                else UNSET
            ),
        ),
        speculation=SpeculationSpec(
            method=spec_method,  # type: ignore[arg-type]
            proposal_tokens=proposals,
            recover_ssm=case.runtime.recover_ssm if case.runtime.recover_ssm else UNSET,
        ),
        expert=ExpertOverrides(
            layers=case.model.layers,
            n_routed_experts=case.model.num_experts if case.model.num_experts > 0 else UNSET,
        ),
        admission_tier=adm_tier,
    )


def _compile_pred_bundle(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> tuple[CanonicalOriginSpine, ResolvedStepEnvironment, FrontendCompiledStep, PhysicalKernelPlan]:
    spec = _spec_from_case(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, _dynamic_request_from_step(case, request))
    compiled = compile_logical_step(resolved_step)
    bridge = compiled.build_result.bridge
    spine = CanonicalOriginSpine(
        case,
        primitive_table=Slot.of(bridge.primitive_table),
        feature_options=feature_options,
        resource_fusion=False,
    )
    if not feature_options.present and case == bridge.case and request.scope == bridge.request.scope:
        return spine, compiled.environment, compiled, compiled.physical_plan
    environment = spine.resolve_environment_from_contracts(
        request,
        bridge.scenario_contract,
        bridge.quant_plan,
        bridge.lowering_plan,
    )
    raw_plan = spine.compile_logical_program(
        compiled.verified_program,
        environment=environment,
        request=request,
        request_views=bridge.request_views,
        resource_fusion=False,
    )
    physical_plan, _ = audit_post_lowering_capture(
        capture_intent=compiled.build_result.capture_intent,
        verified_program=compiled.verified_program,
        physical_plan=raw_plan,
        bridge=replace(bridge, case=case),
        env=environment,
    )
    return spine, environment, compiled, physical_plan


def resolve_pred_environment(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> ResolvedStepEnvironment:
    """Resolve L4 hub step environment using clean-sheet L2 contracts."""
    spec = _spec_from_case(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, _dynamic_request_from_step(case, request))
    from mindie_agent.sim.resolve.runtime_bridge import bridge_step_to_runtime

    bridge = bridge_step_to_runtime(resolved_step)
    spine = CanonicalOriginSpine(
        case,
        primitive_table=Slot.of(bridge.primitive_table),
        feature_options=feature_options,
        resource_fusion=False,
    )
    return spine.resolve_environment_from_contracts(
        request,
        bridge.scenario_contract,
        bridge.quant_plan,
        bridge.lowering_plan,
    )


def resolve_pred_invocation(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> ResolvedInvocation:
    """Resolve a ``ResolvedInvocation`` through clean-sheet Spec -> Resolve -> Frontend -> Spine."""
    spine, environment, compiled, _ = _compile_pred_bundle(
        case,
        request,
        feature_options=feature_options,
    )
    bridge = compiled.build_result.bridge
    return spine.resolve_invocation(
        request,
        environment=environment,
        program=compiled.verified_program,
        request_views=bridge.request_views,
        scenario=bridge.scenario_contract,
        quant_plan=bridge.quant_plan,
        lowering=bridge.lowering_plan,
    )


def compile_pred_step(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> tuple[CanonicalOriginSpine, ResolvedStepEnvironment, LogicalModelGraph, PhysicalKernelPlan]:
    """Compile a prediction step cleanly through L2 Resolve + L5 Frontend + L4 Hub Spine."""
    spine, environment, compiled, physical_plan = _compile_pred_bundle(
        case,
        request,
        feature_options=feature_options,
    )
    return spine, environment, compiled.verified_program.graph, physical_plan


def evaluate_pred_step(
    case: Case,
    request: StepRequest,
    *,
    feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
) -> PredStepEvaluation:
    """Compile and evaluate a prediction step cleanly via L4 CanonicalOriginSpine."""
    spine, environment, compiled, physical_plan = _compile_pred_bundle(
        case,
        request,
        feature_options=feature_options,
    )
    bridge = compiled.build_result.bridge
    invocation = spine.resolve_invocation(
        request,
        environment=environment,
        program=compiled.verified_program,
        request_views=bridge.request_views,
        scenario=bridge.scenario_contract,
        quant_plan=bridge.quant_plan,
        lowering=bridge.lowering_plan,
    )
    origin = spine.evaluate(physical_plan)
    return PredStepEvaluation(
        case=case,
        request=request,
        spine=spine,
        environment=environment,
        invocation=invocation,
        logical_graph=compiled.verified_program.graph,
        physical_plan=physical_plan,
        evaluated_origin=origin,
    )


def resolve_pred_scenario(
    model: str,
    hardware: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> ResolvedScenario:
    """Resolve a clean-sheet ``ResolvedScenario`` from structured prediction test options."""
    spec, _ = build_pred_spec(model, hardware, options=options, **kwargs)
    return resolve_scenario(spec, enforce_production_admission=False)


def resolve_pred_quant_plan(case: Case) -> RuntimeQuantPlan:
    """Derive a clean-sheet ``RuntimeQuantPlan`` from a ``Case`` via L2 Resolve."""
    spec = _spec_from_case(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    return bridge_scenario_to_contracts(scenario)[2]


def rank_nodes_of(graph: LogicalModelGraph, rank: int = 0) -> Sequence:
    """Return the LogicalOpNode tuple for a specific rank in a LogicalModelGraph."""
    for r, nodes in graph.nodes_by_rank:
        if r == rank:
            return nodes
    return ()
