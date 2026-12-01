# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime profile, lowering selection, and compilation spine helpers for ``compose``.

[Role]
  Resolve vLLM-Ascend documented runtime subsets, sequence-parallel eligibility,
  graph capture buckets, orthogonal compilation flags (``graph_capture_mode`` vs
  ``enable_torch_compile`` / ``enable_npugraph_ex``), stateless single-spine
  contract rehydration, and binding-origin stamps.

[Invariants]
  * ``do_not_compile = True`` (``supports_torch_compile == False``) keeps
    ``graph_capture_mode="full"`` intact while setting ``enable_torch_compile=False``.
  * ``graph_capture_mode != "full"`` disables ``enable_npugraph_ex``,
  * Bindings installed by ``compose_case`` stamp
    ``recipe_binding_origins`` as ``"stack_profile"`` so caller pins stay distinct.
  * Zero process-wide LRU contract caches, zero ``is_a5``-only AttnRes gates,
    zero ``except ModelingError -> fallback_note`` swallows, zero missing-SKU
    defaults, zero AG014 model-name profile lookups.

[Timeouts & Locks]
  Pure in-memory dictionary and metadata resolution; no I/O or locks.

[Side-Effect Policy]
  Returns new dictionaries or mutates only caller-supplied builder dicts in place.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from mindie_agent.sim.catalog.draft_spec import canonical_speculative_method
from mindie_agent.sim.catalog.expert_slots import resolve_moe_route_policy
from mindie_agent.sim.catalog.hardware_family import resolve_sku_host_dma_rates
from mindie_agent.sim.ir.hub_contracts import CacheStateABI
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointProvenance,
    CheckpointQuantMap,
    LayerQuantException,
    TensorPresenceDomain,
    TensorQuantRule,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.common import capture_keys as capture_keys
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.scenario import (
    ConcurrencyLimits,
    ReadyStateAssumption,
    ScenarioContract,
    SLAContract,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack import (
    CaptureBucketRule,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackTrack,
)
from mindie_agent.sim.schema.workload import SpeculativeWorkloadPolicy
from mindie_agent.sim.stacks.vllm_ascend.speculative import ZERO_NEURAL_DRAFT_METHODS

PIECEWISE_CAPTURE_BASE_KEYS = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
)
MIN_DEFAULT_MAX_SEQS = 16
PD_DECODE_DEFAULT_MAX_SEQS = 256
TRACKED_KERNEL_SECTIONS = ("families", "recipes", "lowerings", "programs")
FULL_DECODE_CUDAGRAPH_MODE = "FULL_DECODE_ONLY"
FULL_CUDAGRAPH_MODES = frozenset({"FULL", FULL_DECODE_CUDAGRAPH_MODE})
_INT_WEIGHT_FORMATS = frozenset({"int8", "int4"})
_FP4_ACT_FORMATS = frozenset({"fp4", "fp4_e2m1", "mxfp4"})
_NORM_QUANT_FAMILY_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gate_up_projection", ("dense_mlp", "shared_expert")),
    ("qkv_projection", ("attn.qkv", "attn")),
    ("latent_projection", ("mla", "mla.q_a", "mla.kv_a")),
    ("index_projection", ("indexer", "indexer.wq")),
    ("router", ("router",)),
)
_WEIGHT_NZ_ARCHES = frozenset({"a2", "a3"})
_VALID_ROLES = frozenset({"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"})
_VALID_SP_SCOPES = frozenset({"body", "draft"})


def _arch_key(sku_or_arch: str) -> str:
    from mindie_agent.sim.compose.bindings import _arch_key as _inputs_arch_key
    from mindie_agent.sim.stacks.vllm_ascend.profiles import normalize_hw_family

    hw = _inputs_arch_key(sku_or_arch)
    if hw not in {"a2", "a3", "a5"}:
        hw = normalize_hw_family(sku_or_arch)
    if hw not in {"a2", "a3", "a5"}:
        raise ModelingError(f"unsupported_hardware_arch:{sku_or_arch!r}")
    return hw


def _checkpoint_map_from_dict(raw: Mapping[str, Any]) -> CheckpointQuantMap:
    prov_raw = raw.get("provenance") or {}
    prov = CheckpointProvenance(
        checkpoint_id=str(prov_raw.get("checkpoint_id") or ""),
        source_format=prov_raw["source_format"],
        origin=prov_raw.get("origin", "verified_checkpoint_descriptor"),
        descriptor_path=str(prov_raw.get("descriptor_path") or ""),
        source_sha256=str(prov_raw.get("source_sha256") or ""),
        source_revision=str(prov_raw.get("source_revision") or ""),
    )
    rules: list[TensorQuantRule] = []
    for r in raw.get("rules") or ():
        pres_raw = r.get("presence")
        pres = (
            TensorPresenceDomain(
                scope=pres_raw["scope"],
                layer_indices=tuple(pres_raw.get("layer_indices") or ()),
                expert_indices=tuple(pres_raw.get("expert_indices") or ()),
            )
            if isinstance(pres_raw, Mapping) else None
        )
        rules.append(TensorQuantRule(
            pattern=str(r["pattern"]),
            raw_tag=str(r["raw_tag"]),
            presence=pres,
            weight_dtype=str(r.get("weight_dtype") or ""),
            activation_dtype=str(r.get("activation_dtype") or ""),
            scale_dtype=str(r.get("scale_dtype") or ""),
            group_size=tuple(int(x) for x in (r.get("group_size") or ())),
            symmetric=r.get("symmetric") if isinstance(r.get("symmetric"), bool) else None,
        ))
    exceptions = tuple(
        LayerQuantException(
            pattern=str(exc["pattern"]),
            scope=exc["scope"],
            layer_indices=tuple(exc.get("layer_indices") or ()),
            raw_tag=str(exc["raw_tag"]),
            expert_indices=tuple(exc.get("expert_indices") or ()),
        )
        for exc in (raw.get("layer_exceptions") or ())
    )
    cr = raw.get("cache_rule") or {}
    cache_rule = CacheQuantRule(
        kv_tag=str(cr.get("kv_tag") or ""),
        index_tag=str(cr.get("index_tag") or ""),
        kv_scale_dtype=str(cr.get("kv_scale_dtype") or ""),
        index_scale_dtype=str(cr.get("index_scale_dtype") or ""),
        kv_offset_dtype=str(cr.get("kv_offset_dtype") or ""),
        layer_scoped_kv=tuple((int(k), str(v)) for k, v in (cr.get("layer_scoped_kv") or ())),
        layer_scoped_index=tuple((int(k), str(v)) for k, v in (cr.get("layer_scoped_index") or ())),
        provenance=cr.get("provenance", "native"),
        scope=cr.get("scope", "target"),
        draft_layer_scoped_kv=tuple((int(k), str(v)) for k, v in (cr.get("draft_layer_scoped_kv") or ())),
        draft_layer_scoped_index=tuple((int(k), str(v)) for k, v in (cr.get("draft_layer_scoped_index") or ())),
    )
    hf_pairs = tuple((str(k), v) for k, v in (raw.get("hf_quant_config") or ()))
    return CheckpointQuantMap(
        provenance=prov,
        native_float_dtype=str(raw.get("native_float_dtype") or ""),
        model_quant_type=str(raw.get("model_quant_type") or ""),
        rules=tuple(rules),
        layer_exceptions=exceptions,
        auxiliary_buffers=tuple(str(x) for x in (raw.get("auxiliary_buffers") or ())),
        hf_quant_config=hf_pairs,
        ignored_modules=tuple(str(x) for x in (raw.get("ignored_modules") or ())),
        cache_rule=cache_rule,
    )


def _encode_checkpoint_for_metadata(checkpoint_map: CheckpointQuantMap) -> dict[str, Any]:
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    cid = str(checkpoint_map.checkpoint_id or "")
    digest = checkpoint_map.digest()
    if cid:
        curated = lookup_curated_checkpoint(cid)
        if curated is not None and curated.digest() == digest:
            return {"ref": cid, "digest": digest}
    return {"payload": checkpoint_map.to_dict(), "digest": digest}


def _rehydrate_checkpoint_from_metadata(encoded: Mapping[str, Any]) -> CheckpointQuantMap:
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    ref = str(encoded.get("ref") or "")
    checkpoint = lookup_curated_checkpoint(ref) if ref else None
    if checkpoint is None:
        payload = encoded.get("payload")
        if not isinstance(payload, Mapping):
            raise ModelingError("single_spine_checkpoint_payload_missing")
        checkpoint = _checkpoint_map_from_dict(payload)
    if checkpoint.digest() != encoded.get("digest"):
        raise ModelingError("single_spine_checkpoint_digest_mismatch")
    return checkpoint


def register_composed_contracts(
    *,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    scenario_contract: ScenarioContract | None = None,
) -> None:
    """Stateless contract validation hook (zero process-wide mutable LRU caches)."""
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError("register_composed_contracts_invalid_quant_plan")
    if not isinstance(lowering_plan, StackLoweringPlan):
        raise ModelingError("register_composed_contracts_invalid_lowering_plan")
    if scenario_contract is not None and not isinstance(scenario_contract, ScenarioContract):
        raise ModelingError("register_composed_contracts_invalid_scenario_contract")


def _hw_selector_for_machine(machine: Any) -> str:
    from mindie_agent.sim.compose.bindings import _arch_key as _inputs_arch_key
    from mindie_agent.sim.stacks.vllm_ascend.profiles import (
        hardware_backend_kind,
        normalize_hw_family,
    )

    hw_gen = normalize_hw_family(machine)
    if hw_gen not in {"a2", "a3", "a5"} and getattr(machine, "sku", None):
        hw_gen = _inputs_arch_key(machine.sku)
    if hw_gen in {"a2", "a3", "a5"}:
        return hw_gen
    backend_kind = hardware_backend_kind(machine)
    raw_arch = str(getattr(machine, "arch_family", "") or "").strip()
    return (
        backend_kind if backend_kind != "generic"
        else (raw_arch if raw_arch and raw_arch.lower() != "generic" else "generic")
    )


def _select_adapter_track(
    supported: tuple[str, ...], *, stack_id: str, tier: str, stored: str,
) -> str:
    if tier == "unmerge" or supported == ("eager",):
        return "eager"
    if tier == "should_achieve":
        return "target" if "target" in supported else supported[-1]
    if stored in supported:
        return stored
    if stack_id == "ideal-target" and "target" in supported:
        return "target"
    return "shipping" if "shipping" in supported else supported[0]


def _declare_case_contract_inputs(case: Case) -> tuple[dict[str, Any], CheckpointQuantMap]:
    """Bind a standalone Case from its declared model, runtime and checkpoint."""
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
    from mindie_agent.sim.compose.inputs import (
        default_work_unit_for_domain,
        infer_workload_domain,
        synthetic_checkpoint_quant_map,
    )

    runtime = case.runtime
    metadata = dict(runtime.metadata)
    role = metadata.get("deployment_role", "colocated")
    domain = infer_workload_domain(case.model)
    checkpoint_id = dict(case.model.metadata).get("checkpoint_repo_id")
    checkpoint = lookup_curated_checkpoint(checkpoint_id) if checkpoint_id else None
    if checkpoint is None:
        quant = case.model.quant
        checkpoint = synthetic_checkpoint_quant_map(
            case.model, canon=case.model.name, native_dtype=quant.native_format if quant else "bf16",
        )
    options = {
        "graph_capture_mode": runtime.graph_capture_mode,
        "enable_torch_compile": runtime.enable_torch_compile,
        "enable_npugraph_ex": runtime.enable_npugraph_ex,
    }
    return {
        "stack_id": metadata.get("stack_id"),
        "stack_track": metadata.get("feature_track", "shipping"),
        "workload_domain": domain,
        "work_unit_kind": default_work_unit_for_domain(domain),
        "deployment_mode": role,
        "contract_inputs": {"eff_role": role, "requested_options": options},
    }, checkpoint


def resolve_case_contracts(
    case_or_dict: Any,
    *,
    stack_id: str | None = None,
    tier: str = "mainline",
    phase: str | None = None,
    prompt_tokens: int | None = None,
    publish_scenario: bool = True,
) -> tuple[ScenarioContract | None, RuntimeQuantPlan, StackLoweringPlan]:
    """Single authoritative publisher rehydrating ``(ScenarioContract, RuntimeQuantPlan, StackLoweringPlan)``."""
    from mindie_agent.sim.compose.case import decode_case
    from mindie_agent.sim.stacks.registry import resolve_stack_for_scenario

    parsed = decode_case(case_or_dict) if isinstance(case_or_dict, Mapping) else case_or_dict
    meta = dict(parsed.runtime.metadata)
    single_spine = meta.get("single_spine")
    inputs = single_spine.get("contract_inputs") if isinstance(single_spine, Mapping) else None
    if single_spine is None:
        single_spine, checkpoint_map = _declare_case_contract_inputs(parsed)
    else:
        if not isinstance(inputs, Mapping):
            raise ModelingError("single_spine_contract_inputs_missing")
        ckpt_encoded = inputs.get("checkpoint")
        if not isinstance(ckpt_encoded, Mapping):
            raise ModelingError("single_spine_checkpoint_inputs_missing")
        checkpoint_map = _rehydrate_checkpoint_from_metadata(ckpt_encoded)

    requested_stack = str(stack_id or "").strip() or None
    stored_stack = str(single_spine.get("stack_id") or "").strip() or None
    workload_domain = str(single_spine.get("workload_domain") or "llm")
    work_unit_kind = str(single_spine.get("work_unit_kind") or "token")
    hw_selector = _hw_selector_for_machine(parsed.machine)

    adapter = resolve_stack_for_scenario(
        requested_stack=(requested_stack or stored_stack),
        workload_domain=workload_domain,
        work_unit=work_unit_kind,
        hardware_family=hw_selector,
    )
    if tier == "unmerge" and "eager" not in adapter.capabilities().supported_tracks:
        adapter = resolve_stack_for_scenario(
            requested_stack="raw-eager",
            workload_domain=workload_domain,
            work_unit=work_unit_kind,
            hardware_family=hw_selector,
        )
    return _bind_case_contracts(
        parsed,
        single_spine,
        adapter,
        checkpoint_map,
        tier=tier,
        phase=phase,
        prompt_tokens_override=prompt_tokens,
        publish_scenario=publish_scenario,
    )


def resolve_step_contracts(
    case_or_dict: Any,
    step: Any = None,
    *,
    stack_id: str | None = None,
    tier: str = "mainline",
    phase: str | None = None,
) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    """Resolve non-null ``(ScenarioContract, RuntimeQuantPlan, StackLoweringPlan)`` for one lowering step."""
    eff_phase = phase or (getattr(step, "phase", None) if step is not None else None)
    sc, qp, lp = resolve_case_contracts(case_or_dict, stack_id=stack_id, tier=tier, phase=eff_phase)
    if sc is None:
        hint = max(1, int(getattr(step, "context", 0) or getattr(step, "tokens", 0) or 1))
        sc, qp, lp = resolve_case_contracts(
            case_or_dict, stack_id=stack_id, tier=tier, phase=eff_phase, prompt_tokens=hint,
        )
    if sc is None:
        raise ModelingError("single_spine_scenario_contract_required")
    return sc, qp, lp


def _resolve_stack_plans(adapter, model, hardware, parallel, checkpoint, options, *, role, phase):
    quant = adapter.resolve_quant_instantiation(model, checkpoint, hardware, parallel, options,
                                               role=role, phase=phase)
    return quant, adapter.select_lowering_plan(model, quant, hardware, parallel, options)


def _bind_case_contracts(
    parsed,
    single_spine,
    adapter,
    checkpoint_map,
    *,
    tier: str = "mainline",
    phase: str | None = None,
    prompt_tokens_override: int | None = None,
    publish_scenario: bool = True,
):
    """Bind the scenario and plans to the final parsed case on compose and replay."""
    inputs = single_spine["contract_inputs"]
    cap = adapter.capabilities()
    stack_id = cap.stack_id
    stored_track = str(single_spine.get("stack_track") or "shipping")
    adapter_track = _select_adapter_track(
        cap.supported_tracks, stack_id=stack_id, tier=tier, stored=stored_track,
    )
    workload_domain = str(single_spine.get("workload_domain") or "llm")
    work_unit_kind = str(single_spine.get("work_unit_kind") or "token")
    deployment_role = dict(parsed.runtime.metadata).get("deployment_role")
    eff_role = str(deployment_role or inputs.get("eff_role") or single_spine.get("deployment_mode") or "colocated")
    eff_phase = str(phase or inputs.get("eff_phase") or "decode").strip().lower()
    if eff_phase not in cap.supported_phases:
        eff_phase = cap.supported_phases[0]
    req_opts = dict(inputs.get("requested_options") or {})
    if workload_domain != "diffusion":
        req_opts["phase"] = eff_phase
    if tier == "unmerge":
        req_opts.update({"cudagraph_mode": "NONE", "enforce_eager": True})
        req_opts.pop("cudagraph_capture_sizes", None)
    eff_prompt_tokens = (
        prompt_tokens_override if prompt_tokens_override is not None else inputs.get("prompt_tokens")
    )
    if "prompt_tokens" not in req_opts:
        pt_val = eff_prompt_tokens
        if pt_val is None and parsed.workload.requests:
            pt_val = max(int(r.prompt_tokens) for r in parsed.workload.requests)
        if pt_val is not None:
            req_opts["prompt_tokens"] = int(pt_val)
    if "pp_layer_partition" not in req_opts and parsed.runtime.pp_layer_partition:
        req_opts["pp_layer_partition"] = tuple(int(x) for x in parsed.runtime.pp_layer_partition)
    field_origins = dict(inputs.get("field_origins") or {})
    resolved_opts = adapter.resolve_options(
        parsed.model, parsed.machine, parsed.runtime.parallel,
        role=eff_role, track=adapter_track,  # type: ignore[arg-type]
        requested_options=req_opts, field_origins=field_origins,
    )
    quant_plan, lowering_plan = _resolve_stack_plans(
        adapter, parsed.model, parsed.machine, parsed.runtime.parallel, checkpoint_map, resolved_opts,
        role=eff_role, phase=eff_phase,
    )
    if not publish_scenario:
        return None, quant_plan, lowering_plan
    canonical_track = (
        "target" if adapter_track == "target"
        else str(inputs.get("canonical_track") or adapter_track)
    )
    scenario_contract = _build_scenario_contract(
        case=parsed,
        checkpoint_map=checkpoint_map,
        stack_id=stack_id,
        adapter_track=adapter_track,  # type: ignore[arg-type]
        workload_domain=workload_domain,
        work_unit_kind=work_unit_kind,
        resolved_opts=resolved_opts,
        quant_plan=quant_plan,
        lowering_plan=lowering_plan,
        eff_role=eff_role,
        norm_role=inputs.get("norm_role"),
        prompt_tokens=eff_prompt_tokens,
        concurrency=inputs.get("concurrency"),
        canonical_track=canonical_track,
        mtp_tokens=int(inputs.get("mtp_tokens") or 0),
        require_scenario=bool(inputs.get("require_scenario", False)),
    )
    return scenario_contract, quant_plan, lowering_plan


def bind_prefill_cache_store(case: Case, abi: CacheStateABI) -> Case:
    """Bind a split producer's local KV store independently of its wire format."""
    if abi.prefill_kv_handoff_dtype is None:
        return case
    metadata = dict(case.model.metadata)
    formats = dict(metadata.get("cache_representations") or {})
    formats["gqa_kv:prefill"] = {"dtype": abi.main_kv_dtype}
    metadata["cache_representations"] = formats
    return replace(case, model=replace(case.model, metadata=tuple(metadata.items())))


def _apply_capture_bucket_rule_to_runtime_dict(
    rt: dict[str, Any],
    meta: dict[str, Any],
    cap_rule: CaptureBucketRule,
    *,
    ensure_compilation_config: bool = False,
) -> None:
    """Apply ``CaptureBucketRule.project_runtime_capture`` unconditionally to a raw runtime dict."""
    proj = cap_rule.project_runtime_capture(
        existing_compilation_config=rt.get("compilation_config"),
        ensure_compilation_config=ensure_compilation_config,
    )
    rt["graph_capture_mode"] = proj["graph_capture_mode"]
    rt["graph_capture_keys"] = list(proj["graph_capture_keys"])
    rt["piecewise_capture_keys"] = list(proj["piecewise_capture_keys"])
    rt["graph_buckets"] = list(proj["graph_buckets"])
    if proj["compilation_config"] is None:
        rt.pop("compilation_config", None)
    else:
        rt["compilation_config"] = proj["compilation_config"]
    meta["captured_execution_mode"] = proj["captured_execution_mode"]
    if isinstance(meta.get("execution_policy"), Mapping):
        policy = dict(meta["execution_policy"])
        policy["graph_capture_mode"] = proj["graph_capture_mode"]
        policy["captured_execution_mode"] = proj["captured_execution_mode"]
        meta["execution_policy"] = policy


def sync_case_lowerings_from_plan(case_dict: dict[str, Any], lowering_plan: StackLoweringPlan) -> None:
    """Project canonical ``StackLoweringPlan`` lowerings, layouts, and capture rule into composed runtime."""
    from mindie_agent.sim.compose.bindings import (
        AUTOMATIC_LOWERINGS_KEY,
        RECIPE_BINDING_ORIGINS_KEY,
        is_automatic_lowering,
        record_binding_origin,
    )
    from mindie_agent.sim.schema.stack import compile_selector_lowering_policy

    rt = case_dict["runtime"]
    meta = dict(rt.get("metadata") or {})
    kernels = dict(rt.get("kernels") or {})
    origins_raw = meta.get(RECIPE_BINDING_ORIGINS_KEY)
    nested_orig = origins_raw.get("lowerings") if isinstance(origins_raw, Mapping) else {}
    lowerings = {
        k: v for k, v in dict(kernels.get("lowerings") or {}).items()
        if ((origins_raw.get(f"lowerings.{k}") if isinstance(origins_raw, Mapping) else None)
            or (nested_orig.get(k) if isinstance(nested_orig, Mapping) else None)) not in {"stack_profile", "body_default"}
        and not is_automatic_lowering(meta, k)
    }
    grouped: dict[str, list[tuple[Any, dict[str, Any]]]] = {}
    for binding in lowering_plan.recipe_bindings:
        if binding.recipe_id == "sparse_indexer":
            continue
        opts = dict(binding.options) if binding.options else {}
        if binding.recipe_id == "vllm_ascend_mlapo_decode":
            meta.setdefault("additional_config", {})["enable_mlapo"] = True
            continue
        if binding.recipe_id == "cann_megamoe_fusion":
            meta.setdefault("additional_config", {})["enable_fused_mc2"] = int(opts["enable_fused_mc2"])
            continue
        opts.pop("preprocess_mode", None)
        grouped.setdefault(binding.selector, []).append((binding, opts))
    for sel, entries in grouped.items():
        if sel not in lowerings:
            lowerings[sel] = compile_selector_lowering_policy(entries)
            meta = record_binding_origin(meta, "lowerings", sel, "stack_profile")
    meta.pop(AUTOMATIC_LOWERINGS_KEY, None)
    if lowerings:
        kernels["lowerings"] = lowerings
        rt["kernels"] = kernels
    elif "lowerings" in kernels:
        kernels["lowerings"] = {}
        rt["kernels"] = kernels
    if lowering_plan.collective_policy and "shipping_collective_policy" not in meta:
        meta["shipping_collective_policy"] = dict(lowering_plan.collective_policy)
    if lowering_plan.tensor_layouts:
        layouts = dict(rt.get("tensor_layouts") or {})
        for scope_key, role_key, layout_name in lowering_plan.tensor_layouts:
            layouts[f"{scope_key}.{role_key}" if scope_key else role_key] = layout_name
        rt["tensor_layouts"] = layouts
    cap_rule = lowering_plan.scheduling.capture_bucket_rule
    if cap_rule is not None:
        _apply_capture_bucket_rule_to_runtime_dict(rt, meta, cap_rule)
    rt["metadata"] = meta


def summarize_single_spine_metadata(
    *,
    stack_id: str,
    stack_track: str,
    workload_domain: str,
    work_unit_kind: str,
    deployment_mode: str,
    deployment_mode_origin: str,
    checkpoint_map: Any,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    scenario_contract: ScenarioContract | None = None,
    contract_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact JSON-serializable summary & stateless rehydration payload."""
    summary: dict[str, Any] = {
        "stack_id": stack_id,
        "stack_track": stack_track,
        "workload_domain": workload_domain,
        "work_unit_kind": work_unit_kind,
        "deployment_mode": deployment_mode,
        "deployment_mode_origin": deployment_mode_origin,
        "checkpoint_id": checkpoint_map.checkpoint_id,
        "checkpoint_digest": checkpoint_map.digest(),
        "checkpoint_format": checkpoint_map.source_format,
        "checkpoint_origin": checkpoint_map.provenance.origin,
        "quant_plan_digest": quant_plan.plan_digest,
        "quant_provenance": quant_plan.provenance,
        "kv_cache_abi_count": len(quant_plan.kv_cache_abi),
        "index_cache_abi_count": len(quant_plan.index_cache_abi),
        "recurrent_state_abi_count": len(quant_plan.recurrent_state_abi),
        "prepared_weights": [item.allocation_id for item in quant_plan.prepared_weights],
        "packed_groups_count": len(quant_plan.packed_groups),
        "lowering_plan_digest": lowering_plan.plan_digest,
        "allowed_rewrite_tracks": list(lowering_plan.allowed_rewrite_tracks),
        "recipe_bindings_count": len(lowering_plan.recipe_bindings),
        "scenario_contract_digest": scenario_contract.digest() if scenario_contract is not None else "",
    }
    if contract_inputs is not None:
        encoded = dict(contract_inputs)
        encoded["checkpoint"] = _encode_checkpoint_for_metadata(checkpoint_map)
        summary["contract_inputs"] = encoded
    return summary


def uses_integer_weights(model_spec: ModelSpec) -> bool:
    """Return True when resident target weights use integer quantization (W8/W4)."""
    quant = model_spec.quant
    if quant is None:
        return False
    return (
        quant.weight_format.strip().lower() in _INT_WEIGHT_FORMATS
        or quant.expert_weight_format.strip().lower() in _INT_WEIGHT_FORMATS
    )


def apply_arch_weight_nz_policy(
    additional: dict[str, Any],
    *,
    arch: str,
    model_spec: ModelSpec,
) -> None:
    """Enable FRACTAL_NZ weight layout only on A2/A3 integer weights; never on A5 MXFP."""
    if arch in _WEIGHT_NZ_ARCHES and uses_integer_weights(model_spec):
        additional.setdefault("enable_weight_nz_layout", True)
    elif arch == "a5":
        additional.pop("enable_weight_nz_layout", None)


def sync_moe_route_on_runtime(
    runtime_dict: dict[str, Any],
    *,
    arch: str,
    model_spec: ModelSpec,
    tp: int,
    strict_level3: bool = False,
) -> dict[str, Any]:
    """Enforce upstream ``enable_fused_mc2`` vs MSO mutex and level-3 legality on runtime."""
    meta = dict(runtime_dict.get("metadata") or {})
    additional = dict(meta.get("additional_config") or {})
    prev_route = meta.get("moe_route") if isinstance(meta.get("moe_route"), Mapping) else {}
    requested_fused = additional.get("enable_fused_mc2")
    if requested_fused is None and prev_route.get("requested_enable_fused_mc2") is not None:
        requested_fused = prev_route.get("requested_enable_fused_mc2")
    requested_mso = bool(
        runtime_dict.get("multistream_overlap_shared_expert", False)
        or meta.get("multistream_overlap_shared_expert", False)
        or prev_route.get("requested_multistream_overlap_shared_expert", False)
    )
    route = resolve_moe_route_policy(
        arch=arch,
        model=model_spec,
        requested_fused_mc2=requested_fused,
        requested_mso=requested_mso,
        tp=int(tp),
        enable_shared_expert_dp=bool(meta.get("enable_shared_expert_dp", False)),
        strict_level3=strict_level3,
    )
    if (prev_route.get("requested_enable_fused_mc2") is not None
            and requested_fused == prev_route.get("effective_enable_fused_mc2")
            and prev_route.get("requested_enable_fused_mc2") != requested_fused):
        route["requested_enable_fused_mc2"] = prev_route["requested_enable_fused_mc2"]
        if not route["shared_fusion_disabled_reason"] and prev_route.get("shared_fusion_disabled_reason"):
            route["shared_fusion_disabled_reason"] = prev_route["shared_fusion_disabled_reason"]
    eff_fused = route["effective_enable_fused_mc2"]
    if eff_fused is not None:
        additional["enable_fused_mc2"] = int(eff_fused)
    if additional:
        meta["additional_config"] = additional
    if route["effective_multistream_overlap_shared_expert"]:
        runtime_dict["multistream_overlap_shared_expert"] = True
        meta["multistream_overlap_shared_expert"] = True
    else:
        runtime_dict.pop("multistream_overlap_shared_expert", None)
        meta.pop("multistream_overlap_shared_expert", None)
    meta["moe_route"] = route
    runtime_dict["metadata"] = meta
    return route


def va_recommended_config(
    model: ModelSpec | str, hardware: str = "a3", *, role: str | None = None,
) -> dict[str, Any]:
    """Derive vLLM-Ascend runtime defaults purely structurally from ``ModelSpec``, hardware, and role."""
    from mindie_agent.sim.compose.inputs import resolve_hardware_sku
    from mindie_agent.sim.model_catalog import load_model
    from mindie_agent.sim.stacks.vllm_ascend.profiles import simulation_config

    hw_raw = str(hardware or "").strip()
    if not hw_raw:
        raise ModelingError("va_recommended_config_hardware_required")
    sku = resolve_hardware_sku(hw_raw)
    arch = _arch_key(sku)
    role_norm = str(role or "colocated").strip().lower()
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"va_recommended_config_invalid_role:{role!r}")
    spec = model if isinstance(model, ModelSpec) else load_model(str(model))
    return simulation_config(spec, sku, arch, role=role_norm, model=spec)


def _supports_sequence_parallel(
    model_spec: ModelSpec, profile: Mapping[str, Any], *,
    tp: int, ep: int, pp: int, pcp: int, notes: list[dict[str, Any]],
) -> bool:
    """Structural sequence-parallel applicability without catching/swallowing ModelingError."""
    del notes
    if profile.get("sp") is False:
        return False
    if not (pcp >= 1 and pp >= 1 and tp > 1 and ep >= tp and ep % tp == 0):
        return False
    return bool(model_spec.layer_plans) and all(
        layer.scope in _VALID_SP_SCOPES for layer in model_spec.layer_plans
    )


def filter_fp4_norm_quant_domain(
    kernels: Mapping[str, Any], quant: Any,
) -> dict[str, Any]:
    """Exclude FP4-activation consumers from ``norm_quant`` fusion domains."""
    out = dict(kernels)
    if quant is None:
        return out
    domains = dict(out.get("fusion_domains") or {})
    nq = domains.get("norm_quant")
    if not isinstance(nq, Mapping):
        return out
    blocked: set[str] = set()
    for family, categories in _NORM_QUANT_FAMILY_CATEGORIES:
        if any(
            str(quant.for_category(cat).activation_format).strip().lower() in _FP4_ACT_FORMATS
            for cat in categories
        ):
            blocked.add(family)
    if not blocked:
        return out
    consumers = [
        item for item in (nq.get("consumers") or ())
        if not (isinstance(item, Mapping) and str(item.get("family", "")) in blocked)
    ]
    domains["norm_quant"] = {**nq, "consumers": consumers}
    out["fusion_domains"] = domains
    return out


def snapshot_kernel_keys(kernels: Mapping[str, Any] | None) -> dict[str, set[str]]:
    raw = kernels or {}
    return {
        section: set((raw.get(section) or {}).keys())
        for section in TRACKED_KERNEL_SECTIONS
    }


def stamp_stack_profile_origins(
    runtime_dict: dict[str, Any],
    *,
    prior_keys: Mapping[str, set[str]] | None = None,
) -> None:
    """Stamp ``stack_profile`` origin on kernel bindings added by compose/profile."""
    from mindie_agent.sim.compose.bindings import record_binding_origin

    kernels = runtime_dict.get("kernels")
    if not isinstance(kernels, Mapping):
        return
    meta = dict(runtime_dict.get("metadata") or {})
    baseline = prior_keys or {}
    changed = False
    for section in TRACKED_KERNEL_SECTIONS:
        sec_map = kernels.get(section)
        if not isinstance(sec_map, Mapping):
            continue
        existing = baseline.get(section, set())
        for name in sorted(set(sec_map.keys()) - existing):
            meta = record_binding_origin(meta, section, str(name), "stack_profile")
            changed = True
    if changed:
        runtime_dict["metadata"] = meta


def finalize_compilation_spine(
    runtime_dict: dict[str, Any],
    *,
    raw_eager: bool,
) -> None:
    """Enforce orthogonal ``graph_capture_mode`` vs ``torch.compile``/``npugraph_ex``."""
    capture_mode = "none" if raw_eager else str(runtime_dict.get("graph_capture_mode") or "none")
    runtime_dict["graph_capture_mode"] = capture_mode
    runtime_dict["graph_mode"] = capture_mode
    raw_comp = runtime_dict.get("compilation_config")
    if capture_mode == "full":
        comp = dict(raw_comp) if isinstance(raw_comp, Mapping) else {}
        if str(comp.get("cudagraph_mode") or "").upper() not in FULL_CUDAGRAPH_MODES:
            comp["cudagraph_mode"] = FULL_DECODE_CUDAGRAPH_MODE
        runtime_dict["compilation_config"] = comp
        captured_mode = str(comp["cudagraph_mode"]).upper()
    else:
        existing_cg = (
            str(raw_comp.get("cudagraph_mode") or "").upper()
            if isinstance(raw_comp, Mapping)
            else ""
        )
        if capture_mode == "piecewise" and existing_cg == "FULL_AND_PIECEWISE":
            captured_mode = "FULL_AND_PIECEWISE"
        else:
            captured_mode = "PIECEWISE" if capture_mode == "piecewise" else "NONE"
            if isinstance(raw_comp, Mapping):
                comp = dict(raw_comp)
                if capture_mode == "none":
                    comp.pop("cudagraph_mode", None)
                    comp.pop("cudagraph_capture_sizes", None)
                elif existing_cg and existing_cg != "PIECEWISE":
                    comp.pop("cudagraph_mode", None)
                if comp:
                    runtime_dict["compilation_config"] = comp
                else:
                    runtime_dict.pop("compilation_config", None)
    compile_on = False if raw_eager else bool(runtime_dict.get("enable_torch_compile", True))
    raw_npugraph = runtime_dict.get("enable_npugraph_ex")
    full_decode_eligible = captured_mode in FULL_CUDAGRAPH_MODES
    npugraph_on = bool(
        compile_on
        and full_decode_eligible
        and (True if raw_npugraph is None else bool(raw_npugraph))
    )
    runtime_dict["enable_torch_compile"] = compile_on
    runtime_dict["enable_npugraph_ex"] = npugraph_on
    meta = dict(runtime_dict.get("metadata") or {})
    meta["captured_execution_mode"] = captured_mode
    policy = dict(meta.get("execution_policy") or {})
    policy.update({
        "graph_capture_mode": capture_mode,
        "captured_execution_mode": captured_mode,
        "enable_torch_compile": compile_on,
        "enable_npugraph_ex": npugraph_on,
    })
    meta["execution_policy"] = policy
    runtime_dict["metadata"] = meta


def bind_sku_host_dma_rates(
    machine: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind SKU-calibrated L0/profile PCIe H2D/D2H & host DDR rates onto ``machine``."""
    host_rates = resolve_sku_host_dma_rates(machine)
    missing = [
        name
        for name, key in (("h2d", "h2d_bps"), ("host_memory", "host_memory_bps"))
        if not host_rates.get(key)
    ]
    if missing:
        raise ModelingError(
            "missing_required_hardware_host_dma_rate:" + ",".join(missing)
        )
    updated = dict(machine)
    dev = dict(updated.get("device") or {})
    rates = dict(dev.get("rates") or {})
    rates.setdefault("h2d", float(host_rates["h2d_bps"]))
    if host_rates.get("d2h_bps"):
        rates.setdefault("d2h", float(host_rates["d2h_bps"]))
    rates.setdefault("host_memory", float(host_rates["host_memory_bps"]))
    if host_rates.get("host_vector_ops_per_s"):
        rates.setdefault("host_vector", float(host_rates["host_vector_ops_per_s"]))
    dev["rates"] = rates
    updated["device"] = dev
    if isinstance(updated.get("devices"), list) and updated["devices"]:
        patched_devices = []
        for entry in updated["devices"]:
            if isinstance(entry, Mapping):
                ed = dict(entry)
                ed_rates = dict(ed.get("rates") or {})
                for k, v in rates.items():
                    ed_rates.setdefault(k, v)
                ed["rates"] = ed_rates
                patched_devices.append(ed)
            else:
                patched_devices.append(entry)
        updated["devices"] = patched_devices
    return updated, host_rates


def needs_activation_quantization(model_spec: ModelSpec) -> bool:
    """Return True when top-level or any category override quantizes activations."""
    quant = model_spec.quant
    if quant is None:
        return False
    act_dtype = model_spec.activation_dtype
    if str(quant.activation_format) != act_dtype:
        return True
    for _, override in quant.category_overrides:
        for key, value in override:
            if key == "activation_format" and str(value) != act_dtype:
                return True
    return False






def _build_speculative_policy(
    workload_domain: str,
    model_spec: Any,
    mtp_tokens: int,
    resolved_opts: Any,
    lowering_plan: Any,
) -> SpeculativeWorkloadPolicy | None:
    """Resolve ``SpeculativeWorkloadPolicy`` structurally (zero model-name dispatch tables)."""
    if workload_domain == "diffusion":
        return None
    sched_k = int(getattr(getattr(lowering_plan, "scheduling", None), "speculative_proposal_count", 0) or 0)
    plan_stack_id = str(getattr(lowering_plan, "stack_id", "") or "")
    eff_k = sched_k if (sched_k > 0 or plan_stack_id in {"raw-eager", "ideal-target"}) else int(mtp_tokens)
    if eff_k <= 0:
        return SpeculativeWorkloadPolicy(
            spec_method="none", num_speculative_tokens=0, allow_synthetic_gqa=False,
        )
    aux = getattr(model_spec, "auxiliary", None)
    dspark = getattr(aux, "dspark", None) if aux is not None else None
    mtp = getattr(aux, "mtp", None) if aux is not None else None
    draft = mtp if mtp is not None else dspark
    is_synth = bool(getattr(draft, "is_synthetic", False)) if draft is not None else False
    eff_map = dict(getattr(resolved_opts, "effective_mechanisms", ()) or ())
    raw_method = str(eff_map.get("spec_method") or "").strip().lower()
    canon_method = canonical_speculative_method(raw_method) if raw_method else ""
    if is_synth:
        spec_method = "eagle3"
    elif canon_method in ZERO_NEURAL_DRAFT_METHODS:
        spec_method = canon_method
    elif canon_method in {"dspark", "dflash"}:
        spec_method = "dspark"
    elif canon_method in {"eagle", "eagle3"}:
        spec_method = canon_method
    elif canon_method == "mtp" or canon_method.endswith("_mtp"):
        spec_method = "mtp"
    elif draft is not None and (str(draft.kind).lower() == "eagle3" or str(getattr(draft, "execution_mode", "")).lower() == "eagle3_serial"):
        spec_method = "eagle3"
    elif dspark is not None or (draft is not None and str(draft.kind).lower() in {"dspark", "mtp_dspark", "standalone_draft"}):
        spec_method = "dspark"
    else:
        spec_method = "mtp"
    return SpeculativeWorkloadPolicy(
        spec_method=spec_method,
        num_speculative_tokens=eff_k,
        allow_synthetic_gqa=is_synth,
        synthetic_draft_provenance=str(getattr(draft, "draft_provenance", "")) if is_synth else "",
    )


def _build_scenario_contract(
    *,
    case: Case,
    checkpoint_map: Any,
    stack_id: str,
    adapter_track: StackTrack,
    workload_domain: str,
    work_unit_kind: str,
    resolved_opts: Any,
    quant_plan: Any,
    lowering_plan: Any,
    eff_role: str,
    norm_role: str | None,
    prompt_tokens: int | None,
    concurrency: int | None,
    canonical_track: str,
    mtp_tokens: int = 0,
    require_scenario: bool = False,
) -> ScenarioContract | None:
    """Validate all 4 deployment modes strictly via ``schema.scenario`` (zero 4096 fallback)."""
    mode = validate_deployment_mode(eff_role)
    boundaries = {}
    ready = None
    if mode == "pd_decode":
        if prompt_tokens is None:
            if not require_scenario:
                return None
        else:
            abis = quant_plan.all_cache_abis()
            ready = ReadyStateAssumption(
                source="pre_populated_hbm",
                context_tokens=int(prompt_tokens),
                layout=abis[0].planes[0].layout if abis else "BNSD",
                cache_abi_digests=tuple(abi.digest() for abi in abis),
            )
        boundaries = {"ttft_boundary": "unavailable", "tpot_boundary": "ready_state_decode"}
    elif mode == "pd_prefill":
        boundaries = {"ttft_boundary": "prefill_completion_only", "tpot_boundary": "unavailable"}
    return ScenarioContract(
        deployment_mode=mode,
        deployment_mode_origin="api_argument",
        workload_domain=workload_domain,  # type: ignore[arg-type]
        work_unit_kind=work_unit_kind,  # type: ignore[arg-type]
        model=case.model,
        checkpoint=checkpoint_map,
        stack_id=stack_id,
        stack_track=adapter_track,
        stack_options=resolved_opts,
        quant_plan=quant_plan,
        lowering_plan=lowering_plan,
        hardware=case.machine,
        workload=case.workload if prompt_tokens is not None else None,
        parallel=case.runtime.parallel,
        primitive_table_digest="",
        optimization_mode="modeling" if canonical_track == "target" else "simulation",
        execution_stage="after" if canonical_track == "target" else "before",
        sla=SLAContract(**case.slo.to_dict(), **boundaries),
        limits=ConcurrencyLimits(
            runtime_max_num_seqs=case.runtime.max_num_seqs,
            runtime_max_num_seqs_origin="compose_case",
            workload_requested_concurrency=(int(concurrency) if concurrency is not None else None),
        ),
        num_devices=len(case.machine.dies),
        allow_solver_pd_split=(mode == "pd_disaggregated"),
        ready_state=ready,
        pd_transfer=lowering_plan.scheduling.pd_kv_transfer if mode == "pd_disaggregated" else None,
        provenance=(("role_arg", str(norm_role or "default_colocated")),),
        speculative_policy=_build_speculative_policy(
            workload_domain, case.model, mtp_tokens, resolved_opts, lowering_plan,
        ),
    )
