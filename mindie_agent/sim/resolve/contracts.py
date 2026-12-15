# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen L2 solver output contracts and orthogonal model-trait extraction.

[Role] Hold the immutable solved sub-plan dataclasses (``ModelStructuralTraits``,
  ``SolvedParallelTopology``, ``SolvedBlockGeometry``, ``SolvedQuantBinding``,
  ``SolvedSpeculationGeometry``, ``SolvedCapturePlan``, ``SolvedMoeCommPlan``)
  and trait extraction from ``ModelSpec``.
[Invariants] Zero model-name branching (AG014); pure frozen dataclasses.
[Timeouts & Locks] Pure frozen value definitions; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir.feature_plan import ForceEplbMode
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import is_set, resolve_or
from mindie_agent.sim.spec.receipt import NormalizationEntry, ResolvedFieldEntry
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    GraphCaptureMode,
    HcclExpansionMode,
    MoeCommModeKind,
    OptimizationSpec,
    SpeculationMethod,
    WorkloadSpec,
)

DeploymentRoleKind = Literal["colocated", "pd_prefill", "pd_decode", "pd_disaggregated", "diffusion"]
_RECURRENT_ATTN_KINDS: Final[frozenset[str]] = frozenset({"gdn", "kda", "mamba"})
_TOKEN_KV_ATTN_KINDS: Final[frozenset[str]] = frozenset({"gqa", "mha", "mla"})
_A5_ONLY_COMPOSITE_QUANTS: Final[frozenset[str]] = frozenset({
    "mxfp8_mxfp4", "fp8_dynamic", "fp8_dynamic+mxfp4_experts", "mxfp4_routed_only",
})
_CACHE_DTYPE_BYTES_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "c8": "int8",
    "kv_c8": "int8",
    "fp8_e4m3fn": "fp8_e4m3",
    "mx_fp8": "mxfp8",
    "mxfp8_e4m3": "mxfp8",
    "turboquant_4bit_nc": "int4",
})
# (weight_dtype, activation_dtype, expert_weight_dtype, weight_bpe, expert_bpe)
_QUANT_PROTOCOL_SPECS: Final[Mapping[str, tuple[str, str, str, float, float]]] = MappingProxyType({
    "bf16": ("bf16", "bf16", "bf16", 2.0, 2.0),
    "bfloat16": ("bf16", "bf16", "bf16", 2.0, 2.0),
    "fp16": ("fp16", "fp16", "fp16", 2.0, 2.0),
    "float16": ("fp16", "fp16", "fp16", 2.0, 2.0),
    "w8a8": ("int8", "int8", "int8", 1.0, 1.0),
    "w8a8_dynamic": ("int8", "int8", "int8", 1.0, 1.0),
    "w8a8_static": ("int8", "int8", "int8", 1.0, 1.0),
    "w8a16": ("int8", "bf16", "int8", 1.0, 1.0),
    "w4a8": ("int4", "int8", "int4", 0.5, 0.5),
    "w4a8_dynamic": ("int4", "int8", "int4", 0.5, 0.5),
    "w4a16": ("int4", "bf16", "int4", 0.5, 0.5),
    "w4a4": ("int4", "int4", "int4", 0.5, 0.5),
    "int8": ("int8", "int8", "int8", 1.0, 1.0),
    "int4": ("int4", "bf16", "int4", 0.5, 0.5),
    "fp8": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "fp8_e4m3": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "fp8_e4m3fn": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "fp8_dynamic": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "hf_fp8_block": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "mxfp8": ("mxfp8", "mxfp8", "mxfp8", 1.0, 1.0),
    "mxfp4": ("mxfp4", "mxfp4", "mxfp4", 0.5, 0.5),
    "mxfp8_mxfp4": ("fp8_e4m3", "fp8_e4m3", "mxfp4", 1.0, 0.5),
    "fp8_dynamic+mxfp4_experts": ("fp8_e4m3", "fp8_e4m3", "mxfp4", 1.0, 0.5),
    "mxfp4_routed_only": ("bf16", "bf16", "mxfp4", 2.0, 0.5),
    "compressed_tensors_w4a16": ("int4", "bf16", "int4", 0.5, 0.5),
})


def layer_owns_token_kv(plan: LayerPlan) -> bool:
    """Return True when ``plan`` owns a paged per-token KV cache buffer."""
    if plan.attention in _RECURRENT_ATTN_KINDS:
        return False
    if plan.kv_owner_layer_id >= 0:
        return plan.kv_owner_layer_id == plan.index and (
            plan.kv_cache_elements > 0
            or plan.owns_long_kv
            or plan.attention in _TOKEN_KV_ATTN_KINDS
        )
    return plan.owns_long_kv or plan.kv_cache_elements > 0 or plan.attention in _TOKEN_KV_ATTN_KINDS


@dataclass(frozen=True, slots=True)
class ModelStructuralTraits:
    """Orthogonal architectural traits derived solely from ``ModelSpec`` (AG014-safe)."""

    is_moe: bool
    has_mla: bool
    has_gqa: bool
    has_gdn: bool
    has_kda: bool
    has_recurrent: bool
    has_dsa_indexer: bool
    has_shared_expert: bool
    has_gated_shared_expert: bool
    has_latent_moe: bool
    cache_allocator: str
    kv_owner_layers: int
    recurrent_layers: int
    index_topk: int
    is_diffusion: bool = False
    has_vision: bool = False
    has_engram: bool = False
    has_hyper_connections: bool = False
    has_ngram_embedding: bool = False
    has_companion_draft: bool = False
    is_standalone_draft: bool = False


@dataclass(frozen=True, slots=True)
class SolvedParallelTopology:
    """Resolved and validated multi-axis parallel deployment topology."""

    tp: int
    dp: int
    ep: int
    pp: int
    pcp: int
    dcp: int
    etp: int
    sp: bool
    world_size: int
    pp_layer_partition: tuple[int, ...]
    local_query_heads: int
    local_kv_heads: int
    scoped_tp: tuple[tuple[str, int], ...]
    shared_expert_dp: bool
    redundant_experts_per_rank: int
    linear_sharding: tuple[tuple[str, int], ...]
    pcp_o_proj_weight_sharding: bool
    dcp_q_replicate: bool


@dataclass(frozen=True, slots=True)
class SolvedBlockGeometry:
    """Resolved paged KV allocator block size separated from backend index kernel block size."""

    allocator_block_size: int
    kernel_block_size: int
    sub_blocks_per_manager_block: int
    cache_allocator: str
    has_indexer: bool


@dataclass(frozen=True, slots=True)
class SolvedQuantBinding:
    """Resolved weight, activation, KV cache, and indexer precision bindings."""

    quant_method: str
    weight_dtype: str
    activation_dtype: str
    kv_cache_dtype: str
    indexer_kv_dtype: str
    weight_bytes_per_elem: float
    kv_bytes_per_elem: float
    indexer_bytes_per_elem: float
    expert_weight_dtype: str = ""
    expert_weight_bytes_per_elem: float = 0.0
    quant_activation_dtype: str = ""


@dataclass(frozen=True, slots=True)
class SolvedServingPolicy:
    """Resolved PD deployment role, SLO targets, and serving scheduler policy."""

    requested_role: str = "colocated"
    deployment_role: DeploymentRoleKind = "colocated"
    pd_kv_transfer: str = ""
    ttft_slo_ms: float | None = None
    tpot_slo_ms: float | None = None
    chunked_prefill: bool = True
    async_scheduling: bool = False
    prefix_cache: bool = False


@dataclass(frozen=True, slots=True)
class SolvedDiffusionPlan:
    """Resolved DiT / diffusion denoising schedule, CFG geometry, and options."""

    is_diffusion: bool = False
    infer_steps: int = 0
    cfg_branches: int = 1
    cfg_parallel: int = 1
    dit_cache_method: str = ""
    sparse_attention_op: str = ""
    latent_tokens_hint: int = 0
    options: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SolvedSpeculationGeometry:
    """Resolved speculative decoding / MTP verify width and SSM rollback plan."""

    method: SpeculationMethod
    proposal_tokens: int
    verify_width: int
    expected_acceptance_length: float
    draft_model: str
    draft_enforce_eager: bool
    recover_ssm: bool


@dataclass(frozen=True, slots=True)
class SolvedCapturePlan:
    """Resolved ACLGraph / compilation capture buckets accounting for ``verify_width``."""

    capture_mode: GraphCaptureMode
    torch_compile: bool
    npugraph_ex: bool
    verify_stride: int
    decode_capture_buckets: tuple[int, ...]
    piecewise_capture_buckets: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SolvedMoeCommPlan:
    """Resolved MoE communication, MegaMoe shared-expert fusion, MSO overlap, EPLB, and HCCL plan."""

    moe_comm_mode: MoeCommModeKind
    requested_fused_mc2: int
    effective_fused_mc2: int
    megamoe_supported: bool
    megamoe_shared_expert_fusion: bool
    prefill_mc2: bool
    multistream_shared_expert: bool
    force_eplb_mode: ForceEplbMode
    mlapo_enabled: bool
    flashcomm1_enabled: bool
    sfa_dcp_sharded_indexer: bool
    hccl_op_expansion_mode: HcclExpansionMode


def extract_model_traits(model: ModelSpec) -> ModelStructuralTraits:
    """Extract orthogonal structural traits from ``ModelSpec`` without inspecting model names."""
    plans = model.layer_plans
    attn_kinds = {p.attention for p in plans} if plans else {model.attention}
    has_mla = model.mla.present or ("mla" in attn_kinds)
    has_gqa = "gqa" in attn_kinds or "mha" in attn_kinds
    has_gdn = "gdn" in attn_kinds
    has_kda = "kda" in attn_kinds
    has_recurrent = bool(attn_kinds & _RECURRENT_ATTN_KINDS)
    has_dsa_indexer = any(bool(p.indexer or p.owns_index_k) for p in plans)
    is_moe = model.ffn == "moe" or model.num_experts > 0 or any(p.num_experts > 0 for p in plans)
    has_shared_expert = model.num_shared_experts > 0 or any(
        p.num_shared_experts > 0 or p.shared_intermediate_size > 0 for p in plans
    )
    has_gated_shared_expert = any(p.shared_expert_gate for p in plans)
    has_latent_moe = any(p.expert_latent_size > 0 for p in plans)
    is_diffusion = model.lowering_hints.dit_config.present
    kv_owner_layers = (
        0 if is_diffusion else (sum(1 for p in plans if layer_owns_token_kv(p)) if plans else model.layers)
    )
    recurrent_layers = sum(1 for p in plans if p.attention in _RECURRENT_ATTN_KINDS)
    index_topk = max((p.index_topk for p in plans), default=0)
    if index_topk == 0 and model.mla.present:
        index_topk = model.mla.value.index_topk
    has_vision = model.vision.present
    has_engram = model.engram.present
    has_hyper_connections = any(p.hyper_connections or bool(p.hc_final_collapse) for p in plans)
    has_ngram_embedding = model.lowering_hints.ngram_embedding.present
    has_companion_draft = bool(
        model.auxiliary.present and (model.auxiliary.value.mtp.present or model.auxiliary.value.dspark.present)
    )
    return ModelStructuralTraits(
        is_moe=is_moe,
        has_mla=has_mla,
        has_gqa=has_gqa,
        has_gdn=has_gdn,
        has_kda=has_kda,
        has_recurrent=has_recurrent,
        has_dsa_indexer=has_dsa_indexer,
        has_shared_expert=has_shared_expert,
        has_gated_shared_expert=has_gated_shared_expert,
        has_latent_moe=has_latent_moe,
        cache_allocator=model.cache_policy.cache_allocator,
        kv_owner_layers=kv_owner_layers,
        recurrent_layers=recurrent_layers,
        index_topk=index_topk,
        is_diffusion=is_diffusion,
        has_vision=has_vision,
        has_engram=has_engram,
        has_hyper_connections=has_hyper_connections,
        has_ngram_embedding=has_ngram_embedding,
        has_companion_draft=has_companion_draft,
        is_standalone_draft=model.is_standalone_draft,
    )


def refine_quant_binding(
    model: ModelSpec,
    opt: OptimizationSpec,
    base: SolvedQuantBinding,
    arch_family: str,
) -> SolvedQuantBinding:
    """Refine weight, activation, and routed-expert precision across all quant protocols."""
    method = base.quant_method.strip().lower()
    if is_set(opt.quant) and method in _A5_ONLY_COMPOSITE_QUANTS and arch_family != "A5":
        raise invalid_value_error(
            "opt.quant",
            method,
            reason=f"Quantization recipe {method!r} requires Ascend A5 (got {arch_family}).",
            suggested_fix="Use bf16/fp16/w8a8/w8a8_dynamic/w4a8/w4a8_dynamic on A2/A3 or target an A5 SKU.",
            code="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED",
        )
    proto = _QUANT_PROTOCOL_SPECS.get(method)
    if proto is not None:
        w_dt, q_act_dt, exp_dt, w_bpe, exp_bpe = proto
    elif not is_set(opt.quant) and model.quant.present:
        mq = model.quant.value
        w_dt = (mq.weight_format or model.weight_dtype or base.weight_dtype).strip().lower()
        q_act_dt = (mq.activation_format or model.activation_dtype or base.activation_dtype).strip().lower()
        exp_dt = (mq.expert_weight_format or w_dt).strip().lower()
        w_bpe = float(dtype_bytes(w_dt))
        exp_bpe = float(dtype_bytes(exp_dt))
    else:
        w_dt = base.weight_dtype
        q_act_dt = base.activation_dtype
        exp_dt = base.weight_dtype
        w_bpe = base.weight_bytes_per_elem
        exp_bpe = base.weight_bytes_per_elem
    # Keep ``activation_dtype`` as the residual-stream dtype (bf16/fp16) expected by frontend
    # exit/ledger contracts while exposing the quantized GEMM operand dtype separately.
    kv_dt = base.kv_cache_dtype
    if method in {"fp16", "float16"}:
        res_act_dt = "fp16"
        if not is_set(opt.kv_cache_dtype) and kv_dt.strip().lower() in {"bf16", "bfloat16"}:
            kv_dt = "fp16"
    elif method in {"bf16", "bfloat16"}:
        res_act_dt = "bf16"
        if not is_set(opt.kv_cache_dtype) and kv_dt.strip().lower() in {"fp16", "float16"}:
            kv_dt = "bf16"
    else:
        res_act_dt = base.activation_dtype
    kv_alias = _CACHE_DTYPE_BYTES_ALIASES.get(kv_dt.strip().lower())
    kv_bpe_dt = kv_alias if kv_alias is not None else kv_dt
    idx_alias = _CACHE_DTYPE_BYTES_ALIASES.get(base.indexer_kv_dtype.strip().lower())
    idx_bpe_dt = idx_alias if idx_alias is not None else base.indexer_kv_dtype
    kv_bpe = float(dtype_bytes(kv_bpe_dt)) if kv_bpe_dt else base.kv_bytes_per_elem
    idx_bpe = float(dtype_bytes(idx_bpe_dt)) if idx_bpe_dt else base.indexer_bytes_per_elem
    return SolvedQuantBinding(
        quant_method=base.quant_method,
        weight_dtype=w_dt,
        activation_dtype=res_act_dt,
        kv_cache_dtype=kv_dt,
        indexer_kv_dtype=base.indexer_kv_dtype,
        weight_bytes_per_elem=w_bpe,
        kv_bytes_per_elem=kv_bpe,
        indexer_bytes_per_elem=idx_bpe,
        expert_weight_dtype=exp_dt,
        expert_weight_bytes_per_elem=exp_bpe,
        quant_activation_dtype=q_act_dt,
    )


def solve_serving_policy(
    traits: ModelStructuralTraits,
    workload: WorkloadSpec,
) -> tuple[SolvedServingPolicy, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Resolve PD separation role, SLO bounds, and serving scheduler switches."""
    resolved: list[ResolvedFieldEntry] = []
    norms: list[NormalizationEntry] = []
    default_role: DeploymentRoleKind = "diffusion" if traits.is_diffusion else "colocated"
    requested = default_role if not is_set(workload.role) else workload.role
    role_map: Mapping[str, DeploymentRoleKind] = {
        "colocated": "colocated",
        "unified": "colocated",
        "prefill": "pd_prefill",
        "pd_prefill": "pd_prefill",
        "decode": "pd_decode",
        "pd_decode": "pd_decode",
        "pd_disaggregated": "pd_disaggregated",
        "diffusion": "diffusion",
    }
    deployment_role = role_map[requested]
    if is_set(workload.role) and requested != deployment_role:
        norms.append(
            NormalizationEntry(
                field_path="workload.role",
                requested_value=requested,
                effective_value=deployment_role,
                reason=f"Canonicalized PD workload role {requested!r} -> {deployment_role!r}.",
                rule_id="WORKLOAD_ROLE_CANONICALIZE",
            )
        )
    resolved.append(
        ResolvedFieldEntry(
            "workload.role",
            deployment_role,
            "explicit_caller" if is_set(workload.role) else ("model_catalog" if traits.is_diffusion else "default"),
            raw_value=requested if is_set(workload.role) else "",
        )
    )
    ttft = float(workload.ttft_slo_ms) if is_set(workload.ttft_slo_ms) else None
    tpot = float(workload.tpot_slo_ms) if is_set(workload.tpot_slo_ms) else None
    pd_kv = workload.pd_kv_transfer if is_set(workload.pd_kv_transfer) else ""
    chunked = resolve_or(workload.chunked_prefill, deployment_role != "diffusion")
    async_sched = resolve_or(workload.async_scheduling, False)
    prefix_cache = resolve_or(workload.prefix_cache, False)
    if ttft is not None:
        resolved.append(ResolvedFieldEntry("workload.ttft_slo_ms", str(ttft), "explicit_caller"))
    if tpot is not None:
        resolved.append(ResolvedFieldEntry("workload.tpot_slo_ms", str(tpot), "explicit_caller"))
    if pd_kv:
        resolved.append(ResolvedFieldEntry("workload.pd_kv_transfer", pd_kv, "explicit_caller"))
    return (
        SolvedServingPolicy(
            requested_role=requested,
            deployment_role=deployment_role,
            pd_kv_transfer=pd_kv,
            ttft_slo_ms=ttft,
            tpot_slo_ms=tpot,
            chunked_prefill=chunked,
            async_scheduling=async_sched,
            prefix_cache=prefix_cache,
        ),
        tuple(resolved),
        tuple(norms),
    )


def _parse_pos_opt_int(raw: str, key: str) -> int:
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise invalid_value_error(
            f"expert.diffusion_options.{key}", raw,
            reason=f"Expected positive integer for diffusion option {key!r}.",
            suggested_fix=f"Pass a positive integer string for expert.diffusion_options[{key!r}].",
        ) from exc
    if val < 1:
        raise invalid_value_error(
            f"expert.diffusion_options.{key}", val,
            reason=f"Diffusion option {key!r} must be >= 1.",
            suggested_fix=f"Pass an integer >= 1 for expert.diffusion_options[{key!r}].",
        )
    return val


def solve_diffusion_plan(
    model: ModelSpec,
    traits: ModelStructuralTraits,
    expert: ExpertOverrides,
) -> tuple[SolvedDiffusionPlan, tuple[ResolvedFieldEntry, ...]]:
    """Resolve DiT / diffusion denoising geometry overlaid with ``expert.diffusion_options``."""
    resolved: list[ResolvedFieldEntry] = []
    infer_steps = 0
    cfg_branches = 1
    cfg_parallel = 1
    cache_method = ""
    sparse_op = ""
    latent_hint = 0
    if model.lowering_hints.dit_config.present:
        dit = model.lowering_hints.dit_config.value
        infer_steps = dit.infer_steps
        cfg_branches = max(1, dit.cfg_branches)
        cfg_parallel = max(1, dit.cfg_parallel)
        cache_method = dit.dit_cache_method
        sparse_op = dit.sparse_attention_op
        if dit.video_height > 0 and dit.video_width > 0 and dit.vae_spatial_stride > 0:
            t_lat = (
                ((dit.video_frames - 1) // max(1, dit.vae_temporal_stride)) + 1
                if dit.video_frames > 0
                else 1
            )
            h_lat = max(1, dit.video_height // dit.vae_spatial_stride)
            w_lat = max(1, dit.video_width // dit.vae_spatial_stride)
            patch = dit.patch_size.value if dit.patch_size.present else (1, 2, 2)
            p_t = patch[0] if len(patch) >= 3 else 1
            p_h = patch[-2] if len(patch) >= 2 else patch[0]
            p_w = patch[-1] if len(patch) >= 1 else 1
            latent_hint = max(1, (t_lat // max(1, p_t)) * (h_lat // max(1, p_h)) * (w_lat // max(1, p_w)))
        else:
            latent_hint = max(1, dit.latent_width())

    opts = expert.diffusion_options if is_set(expert.diffusion_options) else ()
    for k, v in opts:
        key = k.strip().lower()
        if key == "infer_steps":
            infer_steps = _parse_pos_opt_int(v, key)
        elif key == "cfg_branches":
            cfg_branches = _parse_pos_opt_int(v, key)
        elif key == "cfg_parallel":
            cfg_parallel = _parse_pos_opt_int(v, key)
        elif key == "latent_tokens":
            latent_hint = _parse_pos_opt_int(v, key)
        elif key == "dit_cache_method":
            cache_method = v.strip()
        elif key == "sparse_attention_op":
            sparse_op = v.strip()
        resolved.append(ResolvedFieldEntry(f"expert.diffusion_options.{k}", v, "explicit_caller"))
    if traits.is_diffusion:
        resolved.append(ResolvedFieldEntry("diffusion.infer_steps", str(infer_steps), "explicit_caller" if any(k == "infer_steps" for k, _ in opts) else "model_catalog"))
        resolved.append(ResolvedFieldEntry("diffusion.cfg_branches", str(cfg_branches), "explicit_caller" if any(k == "cfg_branches" for k, _ in opts) else "model_catalog"))
    return (
        SolvedDiffusionPlan(
            is_diffusion=traits.is_diffusion,
            infer_steps=infer_steps,
            cfg_branches=cfg_branches,
            cfg_parallel=cfg_parallel,
            dit_cache_method=cache_method,
            sparse_attention_op=sparse_op,
            latent_tokens_hint=latent_hint,
            options=opts,
        ),
        tuple(resolved),
    )


__all__ = [
    "DeploymentRoleKind",
    "ModelStructuralTraits",
    "SolvedBlockGeometry",
    "SolvedCapturePlan",
    "SolvedDiffusionPlan",
    "SolvedMoeCommPlan",
    "SolvedParallelTopology",
    "SolvedQuantBinding",
    "SolvedServingPolicy",
    "SolvedSpeculationGeometry",
    "extract_model_traits",
    "layer_owns_token_kv",
    "refine_quant_binding",
    "solve_diffusion_plan",
    "solve_serving_policy",
]
