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

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.feature_plan import ForceEplbMode
from mindie_agent.sim.ir.linear_sharding import EMPTY_LINEAR_SHARDING, LinearShardingPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonValue, wire_mapping
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.runtime_evidence import ScopedTpOverride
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

from . import modes
from .stack_rules_matrix import (
    ASCEND_FORWARD_CONTEXT_BLOB,
    ArchFamilyId,
    PolicyMechanismKind,
)


@dataclass(frozen=True, slots=True)
class AscendProfileFields:
    """Typed fields shared by hardware resolution and the public catalog."""

    architecture: modes.AscendFamily
    memory_bytes: Slot[int]

    @classmethod
    def decode(cls, profile: Mapping[str, JsonValue], sku: str) -> AscendProfileFields:
        raw = str(profile["architecture"]) if "architecture" in profile else ""
        try:
            architecture = modes.AscendFamily(raw.strip().upper())
        except ValueError as exc:
            raise invalid_value_error(
                "hardware.sku", sku,
                reason=f"Unsupported Ascend architecture family {raw!r} for SKU {sku!r}.",
                suggested_fix="Select an A2, A3, or A5 Ascend SKU.", code="SIM_RESOLVE_ARCH_UNSUPPORTED",
            ) from exc
        device = wire_mapping(profile["device"], "invalid_hardware_device") if "device" in profile else {}
        if "memory_bytes" in device and type(size := device["memory_bytes"]) is int:
            return cls(architecture, Slot.of(size))
        return cls(architecture, EMPTY_SLOT)


class QuantRequestKind(StrEnum):
    UNSET = "unset"
    AUTO = "auto"
    ASCEND = "ascend"
    NONE = "none"
    FLOAT = "float"
    PRESET = "preset"


_FLOAT_OVERRIDES = {
    "bf16": DTypeCode.BF16, "bfloat16": DTypeCode.BF16,
    "fp16": DTypeCode.FP16, "float16": DTypeCode.FP16,
    "fp32": DTypeCode.FP32, "float32": DTypeCode.FP32,
}
_QUANT_SELECTORS = {
    member.value: member for member in (QuantRequestKind.AUTO, QuantRequestKind.ASCEND, QuantRequestKind.NONE)
}


@dataclass(frozen=True, slots=True)
class QuantRequest:
    """Discriminate loader selectors, explicit floats and catalog recipe identifiers."""

    kind: QuantRequestKind
    key: str

    @classmethod
    def from_options(cls, opt: OptimizationSpec) -> QuantRequest:
        if not is_set(opt.quant):
            return cls(QuantRequestKind.UNSET, QuantRequestKind.UNSET.value)
        key = opt.quant.strip().lower()
        if key in _FLOAT_OVERRIDES:
            return cls(QuantRequestKind.FLOAT, _FLOAT_OVERRIDES[key].value)
        if key in _QUANT_SELECTORS:
            return cls(_QUANT_SELECTORS[key], key)
        return cls(QuantRequestKind.PRESET, key)

    @property
    def selects_loader(self) -> bool:
        return self.kind in (QuantRequestKind.AUTO, QuantRequestKind.ASCEND)

    def selects_checkpoint(self, recipe: str) -> bool:
        return self.kind is QuantRequestKind.UNSET or self.selects_loader or self.key == recipe


def has_checkpoint_quantization(model: ModelSpec) -> bool:
    return model.quant.present and any(
        key in {"pattern_entries", "linear_tag"} for key, _ in model.quant.value.source
    )


DeploymentRoleKind = Literal["colocated", "pd_prefill", "pd_decode", "pd_disaggregated", "diffusion"]
_RECURRENT_ATTN_KINDS: Final[frozenset[str]] = frozenset({"gdn", "kda", "mamba"})
_TOKEN_KV_ATTN_KINDS: Final[frozenset[str]] = frozenset({"gqa", "mha", "mla"})
_A5_ONLY_COMPOSITE_QUANTS: Final[frozenset[str]] = frozenset({
    "mxfp8_mxfp4", "fp8_dynamic", "fp8_dynamic+mxfp4_experts", "mxfp4_routed_only",
    "w8a8_mxfp8", "mxfp8_w8a8", "w4a8_mxfp", "w4a8_mxfp4", "w4a4_mxfp4",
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
    "w8a8c8": ("int8", "int8", "int8", 1.0, 1.0),
    "w8a16": ("int8", "bf16", "int8", 1.0, 1.0),
    "w4a8": ("int4", "int8", "int4", 0.5, 0.5),
    "w4a8_dynamic": ("int4", "int8", "int4", 0.5, 0.5),
    "w4a8c8": ("int4", "int8", "int4", 0.5, 0.5),
    "w4a16": ("int4", "bf16", "int4", 0.5, 0.5),
    "w4a4": ("int4", "int4", "int4", 0.5, 0.5),
    "w4a4_dynamic": ("int4", "int4", "int4", 0.5, 0.5),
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
    "w8a8_mxfp8": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "mxfp8_w8a8": ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 1.0, 1.0),
    "w4a8_mxfp": ("fp8_e4m3", "fp8_e4m3", "mxfp4", 1.0, 0.5),
    "w4a8_mxfp4": ("fp8_e4m3", "fp8_e4m3", "mxfp4", 1.0, 0.5),
    "w4a4_mxfp4": ("mxfp4", "fp4_e2m1", "mxfp4", 0.5, 0.5),
    "fp8_dynamic+mxfp4_experts": ("fp8_e4m3", "fp8_e4m3", "mxfp4", 1.0, 0.5),
    "mxfp4_routed_only": ("bf16", "bf16", "mxfp4", 2.0, 0.5),
    "compressed_tensors_w4a16": ("int4", "bf16", "int4", 0.5, 0.5),
})


QUANT_PROTOCOL_PRESETS: Final[frozenset[str]] = frozenset(_QUANT_PROTOCOL_SPECS)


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


_SCOPED_LINEAR_ROLES: Final[Mapping[str, tuple[LinearShardingRole, ...]]] = MappingProxyType({
    "attention_input": (LinearShardingRole.ATTENTION_INPUT,), "qkv_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv_iproj_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv_iproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "g_proj_tp": (LinearShardingRole.ATTENTION_INPUT,), "gproj_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "gproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "gate_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "gate_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "attention_output": (LinearShardingRole.ATTENTION_OUTPUT,),
    "o_proj_tp": (LinearShardingRole.ATTENTION_OUTPUT,), "o_proj": (LinearShardingRole.ATTENTION_OUTPUT,),
    "oproj_tp": (LinearShardingRole.ATTENTION_OUTPUT,),
    "oproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_OUTPUT,),
    "o_proj_tensor_parallel_size": (LinearShardingRole.ATTENTION_OUTPUT,),
    "attention": (LinearShardingRole.ATTENTION_INPUT, LinearShardingRole.ATTENTION_OUTPUT),
    "attn": (LinearShardingRole.ATTENTION_INPUT, LinearShardingRole.ATTENTION_OUTPUT),
    "dense_mlp": (LinearShardingRole.DENSE_MLP,), "mlp": (LinearShardingRole.DENSE_MLP,),
    "mlp_tp": (LinearShardingRole.DENSE_MLP,), "mlp_tensor_parallel_size": (LinearShardingRole.DENSE_MLP,),
    "ffn": (LinearShardingRole.DENSE_MLP,),
    "shared_expert": (LinearShardingRole.SHARED_EXPERT,), "shared_expert_tp": (LinearShardingRole.SHARED_EXPERT,),
    "shared_expert_tensor_parallel_size": (LinearShardingRole.SHARED_EXPERT,),
    "linear_attention": (LinearShardingRole.LINEAR_ATTENTION,), "gdn": (LinearShardingRole.LINEAR_ATTENTION,),
    "kda": (LinearShardingRole.LINEAR_ATTENTION,), "logits": (LinearShardingRole.LOGITS,),
})
_EMBED_TP_KEYS: Final[frozenset[str]] = frozenset({
    "embedding_tp", "embed_tp", "embed_tp_size", "embedding",
    "embedding_tensor_parallel_size", "embed_tensor_parallel_size",
})
_LMHEAD_TP_KEYS: Final[frozenset[str]] = frozenset({
    "lmhead_tp", "lm_head_tp", "lmhead_tp_size", "lm_head", "lmhead",
    "lmhead_tensor_parallel_size", "lm_head_tensor_parallel_size",
})
_OPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({
    "o_proj_tp", "o_proj", "oproj_tp", "oproj_tensor_parallel_size", "o_proj_tensor_parallel_size", "attention_output",
})
_MLP_TP_KEYS: Final[frozenset[str]] = frozenset({
    "mlp_tp", "mlp", "mlp_tensor_parallel_size", "dense_mlp", "ffn",
})
_GPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({
    "g_proj_tp", "gproj_tp", "gproj_tensor_parallel_size", "gate_tp", "gate_tensor_parallel_size",
})
_QKV_IPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({"qkv_iproj_tp", "qkv_iproj_tensor_parallel_size"})
_SHARED_EXPERT_TP_KEYS: Final[frozenset[str]] = frozenset({
    "shared_expert_tp", "shared_expert_tensor_parallel_size", "shared_expert",
})


def _resolve_scoped_sharding(
    scoped_tp: tuple[tuple[str, int], ...],
    linear_sharding: tuple[tuple[str, int], ...],
) -> tuple[LinearShardingPlan, ScopedTpOverride, bool]:
    placements: dict[LinearShardingRole, int] = {}
    embed_tp = lmhead_tp = o_proj_tp = mlp_tp = qkv_iproj_tp = g_proj_tp = shared_expert_tp = 0
    for raw_key, width in (*linear_sharding, *scoped_tp):
        key = raw_key.strip().lower()
        if key in _EMBED_TP_KEYS:
            embed_tp = width
        elif key in _LMHEAD_TP_KEYS:
            lmhead_tp = width
        else:
            scoped_roles = _SCOPED_LINEAR_ROLES.get(key)
            for role in (scoped_roles if scoped_roles is not None else ()):
                placements[role] = width
            if key in _OPROJ_TP_KEYS:
                o_proj_tp = width
            elif key in _MLP_TP_KEYS:
                mlp_tp = width
            elif key in _GPROJ_TP_KEYS:
                g_proj_tp = width
            elif key in _QKV_IPROJ_TP_KEYS:
                qkv_iproj_tp = width
            elif key in _SHARED_EXPERT_TP_KEYS:
                shared_expert_tp = width
    plan = LinearShardingPlan(tuple(placements.items())) if placements else EMPTY_LINEAR_SHARDING
    override = ScopedTpOverride(
        o_proj_tp_size=o_proj_tp, mlp_tp_size=mlp_tp, lmhead_tp_size=lmhead_tp, embed_tp_size=embed_tp,
        qkv_iproj_tp_size=qkv_iproj_tp, g_proj_tp_size=g_proj_tp, shared_expert_tp_size=shared_expert_tp,
    )
    has_scoped = bool(scoped_tp) and any((
        o_proj_tp, mlp_tp, lmhead_tp, embed_tp, qkv_iproj_tp, g_proj_tp, shared_expert_tp,
    ))
    return plan, override, has_scoped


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
    sfa_dcp_force_tmajor_restore: bool = False

    def runtime_placement(self) -> tuple[SchemaParallelSpec, ScopedTpOverride, bool]:
        """Use the same per-linear TP plan for admission and deployed weight placement."""
        sharding, scoped, has_scoped = _resolve_scoped_sharding(self.scoped_tp, self.linear_sharding)
        placement = SchemaParallelSpec(
            tp=self.tp, dp=self.dp, ep=self.ep, pp=self.pp, pcp=self.pcp, dcp=self.dcp,
            expert_tp=Slot.of(self.etp) if self.ep > 1 else EMPTY_SLOT,
            redundant_experts_per_rank=self.redundant_experts_per_rank, linear_sharding=sharding,
        )
        return placement, scoped, has_scoped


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
    super_kernel: bool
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


MoeCommSelectedType = Literal["local", "allgather", "mc2", "alltoall"]
MoeCommPredicateBranch = Literal[
    "ep_disabled_local",
    "lora_ep_alltoall",
    "cli_override_mc2",
    "cli_override_allgather",
    "cli_override_alltoall",
    "a5_within_capacity_mc2",
    "a5_over_capacity_ep_le_topk_allgather",
    "a5_over_capacity_ep_gt_topk_alltoall",
    "a3_within_capacity_mc2",
    "a3_over_capacity_alltoall",
    "a2_within_capacity_mc2",
    "a2_dp_gt1_allgather",
    "a2_fallback_alltoall",
]
QkvNormRopeMode = Literal["unfused_triton", "fused_1d", "fused_simt", "fused_mrope"]
MlaPrologModeKind = Literal["mlapo", "prolog_v3", "prolog_v4", "decomposed"]
SharedSwigluAlignmentPolicy = Literal["strict_reject_unaligned", "disable_on_unaligned", "allow_unaligned"]
SharedSituFusionFlavor = Literal["none", "int_dynamic", "mxfp8"]
RoutedSituFusionFlavor = Literal["none", "w4a8_dynamic", "mxfp8"]
GdnPrefillStrategy = Literal["chunked_5stage", "packed_head_first", "packed"]
UnitOffsetNormAction = Literal["gamma_shift", "gemma_native", "preserve_offset"]
NATIVE_UNIT_OFFSET: Final[UnitOffsetNormAction] = "gemma_native"
KvDtypeKind = Literal["bf16", "int8", "fp8_e4m3", "other"]


@dataclass(frozen=True, slots=True)
class MoeCommSelectorInputs:
    """Explicit calibrated inputs for offline MoE communication mode selection."""

    arch_family: ArchFamilyId
    world_size_across_dp: int
    pipeline_parallel_size: int
    tensor_parallel_size: int
    ep_world_size: int
    num_experts_per_tok: int
    local_physical_experts: int
    dp_valid_tokens: tuple[int, ...]
    mc2_tokens_capacity: int
    enable_expert_parallel: bool = True
    has_lora: bool = False
    dp_size: int = 1
    is_moe: bool = True
    requested_comm_mode: MoeCommModeKind | Literal["local"] = "auto"
    has_shared_expert: bool = False
    effective_fused_mc2: int = 0
    combine_quant_mode: int = 0


@dataclass(frozen=True, slots=True)
class MoeCommSelectorDecision:
    """Auditable offline decision from the calibrated MoE communication selector contract."""

    comm_type: MoeCommSelectedType
    effective_ep_world_size: int
    max_tokens_across_dp: int
    mc2_tokens_capacity: int
    predicate_branch: MoeCommPredicateBranch
    contract_source_blob: str = ASCEND_FORWARD_CONTEXT_BLOB


@dataclass(frozen=True, slots=True)
class QkvNormRopeContext:
    """Pure structural/step inputs for GQA QK-norm + RoPE fusion selection."""

    has_qk_norm: bool
    is_shared_kv_consumer: bool
    k_eq_v: bool
    has_v_norm: bool
    qk_norm_full_hidden: bool
    gemma_swigluoai_norm: bool
    mrope_qkv_kernel: bool
    pure_full_rope_gqa: bool
    torch_compile: bool


@dataclass(frozen=True, slots=True)
class MixedPhaseFiaContext:
    """Step inputs for deciding whether mixed-phase FIA splits prefill/decode buckets."""

    deployment_role: DeploymentRoleKind
    cache_kind: modes.CacheKind
    uses_gbsa: bool
    fa_quant_mode: modes.AttentionQuant
    capture_scope_mixed: modes.CaptureMode
    distinct_phase_count: int


@dataclass(frozen=True, slots=True)
class AttentionMechanismPolicy:
    """Typed Attention/GQA policy and mechanism implementation functions."""

    allows_optional_fusions: bool
    supports_block_msa_prepare: bool
    supports_native_region_csa_score: bool
    supports_qsa_split_kv_store: bool
    unfused_full_rope_qk_norm: bool
    clone_triton_rope_inputs: bool
    split_qkv_rope_flavor: Literal["1d", "simt"]
    splits_mixed_phase_fia: bool
    supports_rainfusion_ada_bsa: bool
    select_qkv_norm_rope_mode: Callable[[AttentionMechanismPolicy, QkvNormRopeContext], QkvNormRopeMode]
    select_mixed_phase_fia_split: Callable[[AttentionMechanismPolicy, MixedPhaseFiaContext], bool]
    source_ref: str


@dataclass(frozen=True, slots=True)
class MlaPrologContext:
    """Pure structural/step inputs for MLA prolog mode selection (zero arch/track checks)."""

    explicit_mlapo_opt: bool | None
    mlapo_enabled: bool
    is_latent_dense_mla: bool
    is_turboquant: bool
    mla_qkv_a_gate_fused: bool
    shape_eligible: bool
    act_dtype_bf16: bool
    active_tokens: int
    is_decode_like: bool
    is_sparse: bool
    mla_do_rope: bool
    is_fp8_block: bool
    is_mxfp8: bool
    is_static_w8a8: bool
    is_dynamic_w8a8: bool
    is_w4a8_or_w4a16: bool
    weight_quant_int8: bool
    can_bf16_prolog: bool
    kv_dtype_kind: KvDtypeKind
    pcp: int
    deployment_role: DeploymentRoleKind


@dataclass(frozen=True, slots=True)
class MlaMechanismPolicy:
    """Typed MLA / DSA / Prolog mechanism policy and implementation selector."""

    supports_mlapo: bool
    supports_fused_sparse_projections: bool
    supports_static_sparse_w8a8_prolog: bool
    allows_nope_decode_prolog_v4: bool
    supports_prolog_v4_mxfp8: bool
    int8_kv_requires_kv_view_split: bool
    supports_nope_smla_metadata: bool
    prefers_mqsmla_weighted_pool_fallback: bool
    supports_sfa_dcp_sharded_indexer: bool
    supports_paired_sfa_qkv_iproj_tp: bool
    select_prolog_mode: Callable[[MlaMechanismPolicy, MlaPrologContext], MlaPrologModeKind]
    source_ref: str


@dataclass(frozen=True, slots=True)
class DraftMc2Context:
    """Step/draft inputs for speculative draft FFN MC2 transport qualification."""

    is_raw_eager: bool
    explicit_comm_mode: str
    mc_comm_mode: str
    runtime_moe_recipe: str
    sharding_comm_mode: str
    dynamic_comm_disabled: bool
    dp: int
    ep: int
    tp: int
    num_experts: int
    draft_tokens: int


@dataclass(frozen=True, slots=True)
class MoeMechanismPolicy:
    """Typed MoE communication, MegaMoE, GMM SwiGLU, and draft MC2 policy."""

    supports_optional_fusions: bool
    supports_megamoe_shared_fusion: bool
    supports_multistream_shared_expert: bool
    supports_force_eplb: bool
    shared_swiglu_alignment_policy: SharedSwigluAlignmentPolicy
    routed_gmm_swiglu_v2_always: bool
    shared_situ_fusion_flavor: SharedSituFusionFlavor
    mc2_split_before_pad: bool
    mc2_staged_needs_ep_count_padding: bool
    a3_w4a8_msd_grouped_down_eligible: bool
    draft_mc2_emits_a5_dynamic_scales: bool
    routed_situ_fusion_flavor: RoutedSituFusionFlavor
    supports_fp8_block_quant: bool
    supports_mxfp_quant: bool
    supports_bf16_int8_weight_scale: bool
    supports_routed_int32_dequant_swiglu: bool
    supports_shared_int32_dequant_swiglu: bool
    shared_int32_excludes_swigluoai: bool
    supports_routed_gmm_swiglu_quant_w4a8: bool
    supports_megamoe: bool
    supports_megamoe_level1_bf16: bool
    supports_megamoe_int8_l3: bool
    mc2_local_routing_v2: bool
    mc2_staged_uses_v3: bool
    hardware_tier_id: ArchFamilyId
    select_moe_comm_mode: Callable[[MoeMechanismPolicy, MoeCommSelectorInputs], MoeCommSelectorDecision]
    select_shared_swiglu_fused: Callable[[MoeMechanismPolicy, int], bool]
    select_draft_mc2_eligible: Callable[[MoeMechanismPolicy, DraftMc2Context], bool]
    source_ref: str

    def build_comm_selector_inputs(
        self,
        *,
        world_size_across_dp: int,
        pipeline_parallel_size: int,
        tensor_parallel_size: int,
        ep_world_size: int,
        num_experts_per_tok: int,
        local_physical_experts: int,
        dp_valid_tokens: tuple[int, ...],
        mc2_tokens_capacity: int,
        enable_expert_parallel: bool = True,
        dp_size: int = 1,
        is_moe: bool = True,
    ) -> MoeCommSelectorInputs:
        """Build ``MoeCommSelectorInputs`` using this policy's resolved hardware tier."""
        return MoeCommSelectorInputs(
            arch_family=self.hardware_tier_id, world_size_across_dp=world_size_across_dp,
            pipeline_parallel_size=pipeline_parallel_size, tensor_parallel_size=tensor_parallel_size,
            ep_world_size=ep_world_size, num_experts_per_tok=num_experts_per_tok,
            local_physical_experts=local_physical_experts, dp_valid_tokens=dp_valid_tokens,
            mc2_tokens_capacity=mc2_tokens_capacity, enable_expert_parallel=enable_expert_parallel,
            dp_size=dp_size, is_moe=is_moe,
        )


@dataclass(frozen=True, slots=True)
class GdnPrefillContext:
    """Step inputs for GDN prefill strategy selection."""

    is_prefill: bool
    verify_rollback: bool
    pcp: int
    ssm_dtype_fp32: bool
    act_dtype_bf16: bool


@dataclass(frozen=True, slots=True)
class LinearMechanismPolicy:
    """Typed Linear/Recurrent attention (GDN/KDA/CausalConv1d) policy."""

    supports_gdn_fla_decode: bool
    supports_fused_gdn_prepare: bool
    gdn_prefill_strategy: GdnPrefillStrategy
    causal_conv_prefill_uses_fn_abi: bool
    kda_accepts_strided_matmul: bool
    kda_cache_decay_and_normalized_key: bool
    unprefixed_recurrent_embedding: bool
    select_gdn_prefill_strategy: Callable[[LinearMechanismPolicy, GdnPrefillContext], GdnPrefillStrategy]
    source_ref: str


@dataclass(frozen=True, slots=True)
class UnitOffsetNormContext:
    """Structural/node context for unit-offset RMSNorm lowering."""

    has_residual: bool
    is_layer0_first_attn: bool
    is_gemma_native: bool
    standalone_gemma_rmsnorm: bool
    fp32_residual: bool


@dataclass(frozen=True, slots=True)
class SpNormMechanismPolicy:
    """Typed SP / FlashComm1 / Norm-Residual lowering policy."""

    allows_optional_fusions: bool
    supports_static_act_quant_a3_pass: bool
    mrope_qk_gamma_shift_always: bool
    prefers_gamma_shift_standalone_unit_offset: bool
    allows_gemma_native_override_on_unit_offset: bool
    expands_clipped_swiglu: bool
    aligns_superkernel_moe_entry: bool
    supports_moe_default_sp: bool
    select_unit_offset_action: Callable[[SpNormMechanismPolicy, UnitOffsetNormContext], UnitOffsetNormAction]
    source_ref: str


@dataclass(frozen=True, slots=True)
class SpeculationContext:
    """Scenario inputs for SSM rollback / speculative decode behavior."""

    has_recurrent: bool
    method: SpeculationMethod
    proposal_tokens: int
    explicit_recover_ssm: bool | None


@dataclass(frozen=True, slots=True)
class SpeculationMechanismPolicy:
    """Typed speculative decoding & recover-SSM policy."""

    supports_gdn_mtp_recover_ssm: bool
    supports_dflash_dspark: bool
    draft_supports_a5_dynamic_scales: bool
    draft_flash_mla_heads: tuple[int, ...]
    resolve_recover_ssm: Callable[[SpeculationMechanismPolicy, SpeculationContext], bool]
    source_ref: str


@dataclass(frozen=True, slots=True)
class CaptureBucketContext:
    """Step inputs for capture bucket selection."""

    capture_mode: GraphCaptureMode
    phase: str
    active_tokens: int
    decode_capture_buckets: tuple[int, ...]
    piecewise_capture_buckets: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CaptureMechanismPolicy:
    """Typed ACLGraph / torch.compile / npugraph_ex / SuperKernel capture policy."""

    default_graph_capture: GraphCaptureMode
    allows_graph_capture: bool
    supports_torch_compile: bool
    supports_npugraph_ex: bool
    supports_super_kernel: bool
    supports_kv_trace: bool
    select_capture_bucket: Callable[[CaptureBucketContext], tuple[int, int]]
    source_ref: str


@dataclass(frozen=True, slots=True)
class QuantCachePolicy:
    """Typed static quantization, block sizing, and HCCL default policy."""

    default_block_size: int
    default_index_kernel_block_size: int
    default_hccl_mode: HcclExpansionMode
    supports_sparse_kv_offload: bool
    supports_a5_mxfp_composite: bool
    prefers_weight_nz_on_int: bool
    auto_fp8_kv_for_v41_latent_mqa: bool
    supports_fp8_kv_and_compute: bool
    source_ref: str


@dataclass(frozen=True, slots=True)
class StackPolicyDelta:
    """One field-level difference between two ``StackPolicyBundle`` versions."""

    mechanism: PolicyMechanismKind
    field_name: str
    lhs_value: str
    rhs_value: str


_A2_MC2_MIN_EP_WORLD_SIZE: Final[int] = 16
_A2_SELECTOR_MAX_EXPERTS_PER_RANK: Final[int] = 24
_MLAPO_MAX_TOKENS: Final[int] = 1024
_SHARED_SWIGLU_ALIGN: Final[int] = 64
_SHARED_SWIGLU_MIN_GATE: Final[int] = 128
_DRAFT_MC2_TOKENS_PER_RANK: Final[int] = 512
_DRAFT_A2_MAX_LOCAL_EXPERTS: Final[int] = 8
_DRAFT_A2_MIN_EP: Final[int] = 8
_RC1_PIN_LABEL: Final[str] = "v0.34.0rc1@f76408ca"


def impl_select_qkv_norm_rope_mode(
    policy: AttentionMechanismPolicy,
    ctx: QkvNormRopeContext,
) -> QkvNormRopeMode:
    if (
        not policy.allows_optional_fusions
        or not ctx.torch_compile
        or not ctx.has_qk_norm
        or ctx.is_shared_kv_consumer
        or ctx.k_eq_v
        or ctx.has_v_norm
        or ctx.qk_norm_full_hidden
        or ctx.gemma_swigluoai_norm
    ):
        return "unfused_triton"
    if ctx.mrope_qkv_kernel:
        return "fused_mrope"
    if policy.unfused_full_rope_qk_norm and ctx.pure_full_rope_gqa:
        return "unfused_triton"
    return "fused_simt" if policy.split_qkv_rope_flavor == modes.RopeFlavor.SIMT.value else "fused_1d"


def impl_select_mixed_phase_fia_split(
    policy: AttentionMechanismPolicy,
    ctx: MixedPhaseFiaContext,
) -> bool:
    return (
        policy.splits_mixed_phase_fia
        and ctx.deployment_role == modes.DeploymentRole.COLOCATED.value
        and ctx.cache_kind != modes.CacheKind.NONE
        # A pooled indexer may supply selected rows to ordinary FIA. Only
        # a block-sparse dispatch or a QFA call owns the mixed batch itself.
        and not ctx.uses_gbsa
        and ctx.fa_quant_mode != modes.AttentionQuant.MXFP8_QFA
        and ctx.capture_scope_mixed == modes.CaptureMode.NONE
        and ctx.distinct_phase_count > 1
    )


def _mla_prolog_common_ineligible(policy: MlaMechanismPolicy, ctx: MlaPrologContext) -> bool:
    if ctx.explicit_mlapo_opt is False:
        return True
    auto_on = (ctx.explicit_mlapo_opt is None) and policy.supports_mlapo
    if not (ctx.mlapo_enabled or auto_on):
        return True
    return (
        not ctx.is_latent_dense_mla
        or ctx.is_turboquant
        or ctx.mla_qkv_a_gate_fused
        or not ctx.shape_eligible
        or not ctx.act_dtype_bf16
        or ctx.active_tokens <= 0
    )


def impl_select_mla_prolog_a3(
    policy: MlaMechanismPolicy,
    ctx: MlaPrologContext,
) -> MlaPrologModeKind:
    if _mla_prolog_common_ineligible(policy, ctx):
        return "decomposed"
    if not ctx.mla_do_rope or ctx.is_fp8_block or ctx.pcp > 1:
        return "decomposed"
    if ctx.is_sparse and ctx.is_w4a8_or_w4a16 and ctx.kv_dtype_kind != DTypeCode.INT8.value:
        return "decomposed"
    if ctx.is_sparse and ctx.kv_dtype_kind == DTypeCode.INT8.value and not ctx.is_w4a8_or_w4a16:
        return "decomposed"
    within_mlapo_cap = ctx.active_tokens <= _MLAPO_MAX_TOKENS
    if ctx.is_static_w8a8 and within_mlapo_cap and ctx.kv_dtype_kind == DTypeCode.BF16.value and (ctx.is_sparse or ctx.is_decode_like):
        return "mlapo"
    auto_on = (ctx.explicit_mlapo_opt is None) and policy.supports_mlapo
    if (
        not ctx.is_sparse
        and ctx.is_decode_like
        and within_mlapo_cap
        and ctx.kv_dtype_kind in {DTypeCode.BF16, DTypeCode.INT8}
        and (
            (ctx.kv_dtype_kind == DTypeCode.INT8.value and (ctx.is_static_w8a8 or ctx.is_dynamic_w8a8 or ctx.can_bf16_prolog))
            or (ctx.mlapo_enabled and (ctx.can_bf16_prolog or ctx.is_dynamic_w8a8))
            or (auto_on and ctx.is_dynamic_w8a8)
        )
    ):
        return "mlapo"
    if ctx.is_dynamic_w8a8 and ctx.kv_dtype_kind in {DTypeCode.BF16, DTypeCode.INT8} and (ctx.is_sparse or ctx.is_decode_like):
        return "prolog_v3"
    if ctx.can_bf16_prolog and ctx.is_decode_like and (not ctx.is_sparse or ctx.deployment_role == modes.DeploymentRole.PD_DECODE.value):
        return "prolog_v3"
    return "decomposed"


def impl_select_mla_prolog_a5(
    policy: MlaMechanismPolicy,
    ctx: MlaPrologContext,
) -> MlaPrologModeKind:
    if _mla_prolog_common_ineligible(policy, ctx):
        return "decomposed"
    if policy.supports_prolog_v4_mxfp8 and ctx.is_mxfp8 and ctx.kv_dtype_kind in {DTypeCode.BF16, DTypeCode.FP8_E4M3} and (ctx.is_decode_like or ctx.is_sparse):
        return "prolog_v4"
    if policy.allows_nope_decode_prolog_v4 and ctx.mlapo_enabled and ctx.is_decode_like and not ctx.mla_do_rope:
        return "prolog_v4"
    if ctx.mla_do_rope and not ctx.is_fp8_block:
        if ctx.can_bf16_prolog and ctx.is_decode_like:
            return "prolog_v3"
        if ctx.weight_quant_int8 and ctx.kv_dtype_kind in {DTypeCode.BF16, DTypeCode.INT8} and (ctx.is_decode_like or ctx.is_sparse):
            return "prolog_v3"
    return "decomposed"


def impl_select_mla_prolog_disabled(
    _policy: MlaMechanismPolicy,
    _ctx: MlaPrologContext,
) -> MlaPrologModeKind:
    return "decomposed"


def check_moe_comm_inputs(
    inputs: MoeCommSelectorInputs,
) -> tuple[int, int, int, MoeCommSelectorDecision | None, str | None]:
    """Validate selector topology and bounds without raising, returning early decision or rejection reason."""
    if inputs.pipeline_parallel_size < 1 or inputs.world_size_across_dp < 1 or inputs.world_size_across_dp % inputs.pipeline_parallel_size != 0:
        return (
            0,
            0,
            inputs.mc2_tokens_capacity,
            None,
            f"moe_comm_selector_invalid_pp_world:{inputs.world_size_across_dp}:{inputs.pipeline_parallel_size}",
        )
    if inputs.tensor_parallel_size < 1 or inputs.ep_world_size < 1 or inputs.num_experts_per_tok < 1 or inputs.dp_size < 1:
        return 0, 0, inputs.mc2_tokens_capacity, None, "moe_comm_selector_invalid_topology"
    if inputs.mc2_tokens_capacity < 0 or any(t < 0 for t in inputs.dp_valid_tokens):
        return 0, 0, inputs.mc2_tokens_capacity, None, "moe_comm_selector_invalid_token_bounds"
    effective_ep = inputs.world_size_across_dp // inputs.pipeline_parallel_size
    max_tokens = max(inputs.dp_valid_tokens) if inputs.dp_valid_tokens else 0
    cap = inputs.mc2_tokens_capacity
    req = inputs.requested_comm_mode
    if not inputs.is_moe or not inputs.enable_expert_parallel or inputs.ep_world_size <= 1 or effective_ep <= 1:
        if req not in {modes.Communication.AUTO, modes.Communication.LOCAL_ONLY}:
            return effective_ep, max_tokens, cap, None, f"moe_comm_unsupported_cli_override:{req}:requires_moe_ep_gt_1"
        return effective_ep, max_tokens, cap, MoeCommSelectorDecision("local", effective_ep, max_tokens, cap, "ep_disabled_local"), None
    if req == modes.Communication.LOCAL_ONLY.value:
        return effective_ep, max_tokens, cap, None, "moe_comm_unsupported_cli_override:local:forbids_active_ep_gt_1"
    if inputs.has_lora:
        if req == modes.Communication.MC2.value:
            return effective_ep, max_tokens, cap, None, "moe_comm_unsupported_combination:lora_forbids_mc2"
        if req not in {modes.Communication.AUTO, modes.Communication.ALLTOALL, modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL}:
            return effective_ep, max_tokens, cap, None, f"moe_comm_unsupported_combination:lora_requires_alltoall:{req}"
        return effective_ep, max_tokens, cap, MoeCommSelectorDecision("alltoall", effective_ep, max_tokens, cap, "lora_ep_alltoall"), None
    if inputs.combine_quant_mode != 0 and inputs.arch_family != modes.AscendFamily.A5:
        return effective_ep, max_tokens, cap, None, f"moe_comm_unsupported_combination:combine_quant_mode_requires_a5:{inputs.arch_family}"
    return effective_ep, max_tokens, cap, None, None


def validate_and_prepare_moe_comm(
    inputs: MoeCommSelectorInputs,
) -> tuple[int, int, int, MoeCommSelectorDecision | None]:
    effective_ep, max_tokens, cap, early, rejection = check_moe_comm_inputs(inputs)
    if rejection is not None:
        raise ModelingError(rejection)
    return effective_ep, max_tokens, cap, early


def check_cli_moe_comm_override(
    inputs: MoeCommSelectorInputs,
    effective_ep: int,
    max_tokens: int,
    cap: int,
) -> tuple[MoeCommSelectorDecision | None, str | None]:
    req = inputs.requested_comm_mode
    if req == modes.Communication.AUTO.value:
        return None, None
    if req == modes.Communication.MC2.value:
        if inputs.arch_family == modes.AscendFamily.A2 and (
            inputs.local_physical_experts > _A2_SELECTOR_MAX_EXPERTS_PER_RANK or effective_ep < _A2_MC2_MIN_EP_WORLD_SIZE
        ):
            return None, "moe_comm_unsupported_combination:a2_mc2_hardware_guard"
        return MoeCommSelectorDecision("mc2", effective_ep, max_tokens, cap, "cli_override_mc2"), None
    if req == modes.Communication.ALLGATHER.value:
        return MoeCommSelectorDecision("allgather", effective_ep, max_tokens, cap, "cli_override_allgather"), None
    if req in {modes.Communication.ALLTOALL, modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL}:
        return MoeCommSelectorDecision("alltoall", effective_ep, max_tokens, cap, "cli_override_alltoall"), None
    return None, f"moe_comm_unsupported_cli_override:{req}"


def _resolve_cli_moe_comm_override(
    inputs: MoeCommSelectorInputs,
    effective_ep: int,
    max_tokens: int,
    cap: int,
) -> MoeCommSelectorDecision | None:
    decision, rejection = check_cli_moe_comm_override(inputs, effective_ep, max_tokens, cap)
    if rejection is not None:
        raise ModelingError(rejection)
    return decision


def impl_select_moe_comm_a5(
    _policy: MoeMechanismPolicy,
    inputs: MoeCommSelectorInputs,
) -> MoeCommSelectorDecision:
    effective_ep, max_tokens, cap, early = validate_and_prepare_moe_comm(inputs)
    if early is not None:
        return early
    cli_dec = _resolve_cli_moe_comm_override(inputs, effective_ep, max_tokens, cap)
    if cli_dec is not None:
        return cli_dec
    if max_tokens <= cap and effective_ep > 1:
        return MoeCommSelectorDecision("mc2", effective_ep, max_tokens, cap, "a5_within_capacity_mc2")
    if effective_ep <= inputs.num_experts_per_tok:
        return MoeCommSelectorDecision("allgather", effective_ep, max_tokens, cap, "a5_over_capacity_ep_le_topk_allgather")
    return MoeCommSelectorDecision("alltoall", effective_ep, max_tokens, cap, "a5_over_capacity_ep_gt_topk_alltoall")


def impl_select_moe_comm_a3(
    _policy: MoeMechanismPolicy,
    inputs: MoeCommSelectorInputs,
) -> MoeCommSelectorDecision:
    effective_ep, max_tokens, cap, early = validate_and_prepare_moe_comm(inputs)
    if early is not None:
        return early
    cli_dec = _resolve_cli_moe_comm_override(inputs, effective_ep, max_tokens, cap)
    if cli_dec is not None:
        return cli_dec
    if max_tokens <= cap and effective_ep > 1:
        return MoeCommSelectorDecision("mc2", effective_ep, max_tokens, cap, "a3_within_capacity_mc2")
    return MoeCommSelectorDecision("alltoall", effective_ep, max_tokens, cap, "a3_over_capacity_alltoall")


def impl_select_moe_comm_a2(
    _policy: MoeMechanismPolicy,
    inputs: MoeCommSelectorInputs,
) -> MoeCommSelectorDecision:
    effective_ep, max_tokens, cap, early = validate_and_prepare_moe_comm(inputs)
    if early is not None:
        return early
    cli_dec = _resolve_cli_moe_comm_override(inputs, effective_ep, max_tokens, cap)
    if cli_dec is not None:
        return cli_dec
    if (
        inputs.local_physical_experts <= _A2_SELECTOR_MAX_EXPERTS_PER_RANK
        and effective_ep >= _A2_MC2_MIN_EP_WORLD_SIZE
        and max_tokens <= cap
    ):
        return MoeCommSelectorDecision("mc2", effective_ep, max_tokens, cap, "a2_within_capacity_mc2")
    if inputs.dp_size > 1:
        return MoeCommSelectorDecision("allgather", effective_ep, max_tokens, cap, "a2_dp_gt1_allgather")
    return MoeCommSelectorDecision("alltoall", effective_ep, max_tokens, cap, "a2_fallback_alltoall")


def impl_select_shared_swiglu_rc1(_policy: MoeMechanismPolicy, width: int) -> bool:
    gate_width = 2 * width
    if gate_width % _SHARED_SWIGLU_ALIGN:
        raise ModelingError(
            f"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:{_RC1_PIN_LABEL}:"
            f"lastdim={gate_width}:requires_multiple_of_{_SHARED_SWIGLU_ALIGN}"
        )
    return True


def impl_select_shared_swiglu_nightly(_policy: MoeMechanismPolicy, width: int) -> bool:
    gate_width = 2 * width
    return gate_width >= _SHARED_SWIGLU_MIN_GATE and gate_width % _SHARED_SWIGLU_ALIGN == 0


def impl_select_shared_swiglu_allow_all(_policy: MoeMechanismPolicy, _width: int) -> bool:
    return True


def impl_select_draft_mc2_a3_a5(_policy: MoeMechanismPolicy, ctx: DraftMc2Context) -> bool:
    if (
        ctx.is_raw_eager
        or ctx.explicit_comm_mode in {modes.Communication.ALLTOALL, modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL, modes.Communication.ALLGATHER}
        or ctx.mc_comm_mode in {modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL, modes.Communication.ALLGATHER}
        or ctx.runtime_moe_recipe == modes.Communication.ALLGATHER
        or ctx.sharding_comm_mode == modes.Communication.ALLGATHER
        or ctx.dynamic_comm_disabled
    ):
        return False
    if ctx.explicit_comm_mode == modes.Communication.MC2 or ctx.mc_comm_mode == modes.Communication.MC2:
        return True
    mc2_cap = _DRAFT_MC2_TOKENS_PER_RANK * ctx.tp
    return ctx.ep > 1 and ctx.draft_tokens <= mc2_cap


def impl_select_draft_mc2_a2(_policy: MoeMechanismPolicy, ctx: DraftMc2Context) -> bool:
    if (
        ctx.is_raw_eager
        or ctx.explicit_comm_mode in {modes.Communication.ALLTOALL, modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL, modes.Communication.ALLGATHER}
        or ctx.mc_comm_mode in {modes.Communication.ALLTOALLV, modes.Communication.EP_ALLTOALL, modes.Communication.ALLGATHER}
        or ctx.runtime_moe_recipe == modes.Communication.ALLGATHER
        or ctx.sharding_comm_mode == modes.Communication.ALLGATHER
        or ctx.dynamic_comm_disabled
    ):
        return False
    if ctx.explicit_comm_mode == modes.Communication.MC2 or ctx.mc_comm_mode == modes.Communication.MC2:
        return True
    mc2_cap = _DRAFT_MC2_TOKENS_PER_RANK * ctx.tp
    local_exp = max(1, ctx.num_experts // max(1, ctx.ep))
    return (
        ctx.dp == 1
        and local_exp <= _DRAFT_A2_MAX_LOCAL_EXPERTS
        and ctx.ep >= _DRAFT_A2_MIN_EP
        and ctx.draft_tokens <= mc2_cap
    )


def impl_select_draft_mc2_disabled(_policy: MoeMechanismPolicy, _ctx: DraftMc2Context) -> bool:
    return False


def impl_select_gdn_prefill_a3(policy: LinearMechanismPolicy, ctx: GdnPrefillContext) -> GdnPrefillStrategy:
    if ctx.is_prefill and ctx.ssm_dtype_fp32:
        return policy.gdn_prefill_strategy
    return "packed"


def impl_select_gdn_prefill_a5(policy: LinearMechanismPolicy, ctx: GdnPrefillContext) -> GdnPrefillStrategy:
    if ctx.is_prefill and not ctx.verify_rollback and ctx.pcp == 1 and ctx.ssm_dtype_fp32 and ctx.act_dtype_bf16:
        return policy.gdn_prefill_strategy
    return "packed"


def impl_select_gdn_prefill_packed(_policy: LinearMechanismPolicy, _ctx: GdnPrefillContext) -> GdnPrefillStrategy:
    return "packed"


def impl_select_unit_offset_a5(
    _policy: SpNormMechanismPolicy,
    ctx: UnitOffsetNormContext,
) -> UnitOffsetNormAction:
    if ctx.has_residual or ((ctx.is_layer0_first_attn or ctx.is_gemma_native or ctx.standalone_gemma_rmsnorm) and not ctx.fp32_residual):
        return "gamma_shift"
    if ctx.is_gemma_native:
        return NATIVE_UNIT_OFFSET
    return "preserve_offset"


def impl_select_unit_offset_a2_a3(
    _policy: SpNormMechanismPolicy,
    ctx: UnitOffsetNormContext,
) -> UnitOffsetNormAction:
    if ctx.has_residual:
        return "gamma_shift"
    if ctx.is_gemma_native or ctx.standalone_gemma_rmsnorm or ctx.is_layer0_first_attn:
        return NATIVE_UNIT_OFFSET
    return "preserve_offset"


def impl_resolve_spec_recover_ssm(
    policy: SpeculationMechanismPolicy,
    ctx: SpeculationContext,
) -> bool:
    if ctx.explicit_recover_ssm is not None:
        return ctx.explicit_recover_ssm and policy.supports_gdn_mtp_recover_ssm
    return bool(ctx.has_recurrent and ctx.method == modes.Speculator.MTP.value and ctx.proposal_tokens > 0 and policy.supports_gdn_mtp_recover_ssm)


def impl_select_capture_bucket(ctx: CaptureBucketContext) -> tuple[int, int]:
    if ctx.capture_mode == modes.CaptureMode.EAGER.value:
        return ctx.active_tokens, 0
    if ctx.phase in {modes.ExecutionPhase.DECODE, modes.ExecutionPhase.VERIFY}:
        for bucket in ctx.decode_capture_buckets:
            if bucket >= ctx.active_tokens:
                return bucket, bucket
        if ctx.capture_mode == modes.CaptureMode.PIECEWISE.value:
            for bucket in ctx.piecewise_capture_buckets:
                if bucket >= ctx.active_tokens:
                    return bucket, bucket
        return ctx.active_tokens, 0
    if ctx.capture_mode in {modes.CaptureMode.PIECEWISE, modes.CaptureMode.FULL_AND_PIECEWISE}:
        for bucket in ctx.piecewise_capture_buckets:
            if bucket >= ctx.active_tokens:
                return bucket, bucket
    elif ctx.capture_mode == modes.CaptureMode.FULL.value:
        for bucket in ctx.decode_capture_buckets:
            if bucket >= ctx.active_tokens:
                return bucket, bucket
    return ctx.active_tokens, 0


def _diff_fields(
    mechanism: PolicyMechanismKind,
    pairs: tuple[tuple[str, str, str], ...],
    out: list[StackPolicyDelta],
) -> None:
    for field_name, lhs_val, rhs_val in pairs:
        if lhs_val != rhs_val:
            out.append(StackPolicyDelta(mechanism, field_name, lhs_val, rhs_val))


def diff_attention_policies(lhs: AttentionMechanismPolicy, rhs: AttentionMechanismPolicy, out: list[StackPolicyDelta]) -> None:
    _diff_fields(
        "attention",
        (
            ("allows_optional_fusions", str(lhs.allows_optional_fusions), str(rhs.allows_optional_fusions)),
            ("supports_block_msa_prepare", str(lhs.supports_block_msa_prepare), str(rhs.supports_block_msa_prepare)),
            ("supports_native_region_csa_score", str(lhs.supports_native_region_csa_score), str(rhs.supports_native_region_csa_score)),
            ("supports_qsa_split_kv_store", str(lhs.supports_qsa_split_kv_store), str(rhs.supports_qsa_split_kv_store)),
            ("unfused_full_rope_qk_norm", str(lhs.unfused_full_rope_qk_norm), str(rhs.unfused_full_rope_qk_norm)),
            ("clone_triton_rope_inputs", str(lhs.clone_triton_rope_inputs), str(rhs.clone_triton_rope_inputs)),
            ("split_qkv_rope_flavor", lhs.split_qkv_rope_flavor, rhs.split_qkv_rope_flavor),
            ("splits_mixed_phase_fia", str(lhs.splits_mixed_phase_fia), str(rhs.splits_mixed_phase_fia)),
            ("supports_rainfusion_ada_bsa", str(lhs.supports_rainfusion_ada_bsa), str(rhs.supports_rainfusion_ada_bsa)),
            ("select_qkv_norm_rope_mode", lhs.select_qkv_norm_rope_mode.__name__, rhs.select_qkv_norm_rope_mode.__name__),
            ("select_mixed_phase_fia_split", lhs.select_mixed_phase_fia_split.__name__, rhs.select_mixed_phase_fia_split.__name__),
        ),
        out,
    )


def diff_mla_policies(lhs: MlaMechanismPolicy, rhs: MlaMechanismPolicy, out: list[StackPolicyDelta]) -> None:
    _diff_fields(
        "mla",
        (
            ("supports_mlapo", str(lhs.supports_mlapo), str(rhs.supports_mlapo)),
            ("supports_fused_sparse_projections", str(lhs.supports_fused_sparse_projections), str(rhs.supports_fused_sparse_projections)),
            ("supports_static_sparse_w8a8_prolog", str(lhs.supports_static_sparse_w8a8_prolog), str(rhs.supports_static_sparse_w8a8_prolog)),
            ("allows_nope_decode_prolog_v4", str(lhs.allows_nope_decode_prolog_v4), str(rhs.allows_nope_decode_prolog_v4)),
            ("supports_prolog_v4_mxfp8", str(lhs.supports_prolog_v4_mxfp8), str(rhs.supports_prolog_v4_mxfp8)),
            ("int8_kv_requires_kv_view_split", str(lhs.int8_kv_requires_kv_view_split), str(rhs.int8_kv_requires_kv_view_split)),
            ("supports_nope_smla_metadata", str(lhs.supports_nope_smla_metadata), str(rhs.supports_nope_smla_metadata)),
            ("prefers_mqsmla_weighted_pool_fallback", str(lhs.prefers_mqsmla_weighted_pool_fallback), str(rhs.prefers_mqsmla_weighted_pool_fallback)),
            ("supports_sfa_dcp_sharded_indexer", str(lhs.supports_sfa_dcp_sharded_indexer), str(rhs.supports_sfa_dcp_sharded_indexer)),
            ("supports_paired_sfa_qkv_iproj_tp", str(lhs.supports_paired_sfa_qkv_iproj_tp), str(rhs.supports_paired_sfa_qkv_iproj_tp)),
            ("select_prolog_mode", lhs.select_prolog_mode.__name__, rhs.select_prolog_mode.__name__),
        ),
        out,
    )


def diff_moe_policies(lhs: MoeMechanismPolicy, rhs: MoeMechanismPolicy, out: list[StackPolicyDelta]) -> None:
    _diff_fields(
        "moe",
        (
            ("supports_optional_fusions", str(lhs.supports_optional_fusions), str(rhs.supports_optional_fusions)),
            ("supports_megamoe_shared_fusion", str(lhs.supports_megamoe_shared_fusion), str(rhs.supports_megamoe_shared_fusion)),
            ("supports_multistream_shared_expert", str(lhs.supports_multistream_shared_expert), str(rhs.supports_multistream_shared_expert)),
            ("supports_force_eplb", str(lhs.supports_force_eplb), str(rhs.supports_force_eplb)),
            ("shared_swiglu_alignment_policy", lhs.shared_swiglu_alignment_policy, rhs.shared_swiglu_alignment_policy),
            ("routed_gmm_swiglu_v2_always", str(lhs.routed_gmm_swiglu_v2_always), str(rhs.routed_gmm_swiglu_v2_always)),
            ("shared_situ_fusion_flavor", lhs.shared_situ_fusion_flavor, rhs.shared_situ_fusion_flavor),
            ("mc2_staged_needs_ep_count_padding", str(lhs.mc2_staged_needs_ep_count_padding), str(rhs.mc2_staged_needs_ep_count_padding)),
            ("a3_w4a8_msd_grouped_down_eligible", str(lhs.a3_w4a8_msd_grouped_down_eligible), str(rhs.a3_w4a8_msd_grouped_down_eligible)),
            ("draft_mc2_emits_a5_dynamic_scales", str(lhs.draft_mc2_emits_a5_dynamic_scales), str(rhs.draft_mc2_emits_a5_dynamic_scales)),
            ("routed_situ_fusion_flavor", lhs.routed_situ_fusion_flavor, rhs.routed_situ_fusion_flavor),
            ("supports_fp8_block_quant", str(lhs.supports_fp8_block_quant), str(rhs.supports_fp8_block_quant)),
            ("supports_mxfp_quant", str(lhs.supports_mxfp_quant), str(rhs.supports_mxfp_quant)),
            ("supports_bf16_int8_weight_scale", str(lhs.supports_bf16_int8_weight_scale), str(rhs.supports_bf16_int8_weight_scale)),
            ("supports_routed_int32_dequant_swiglu", str(lhs.supports_routed_int32_dequant_swiglu), str(rhs.supports_routed_int32_dequant_swiglu)),
            ("supports_shared_int32_dequant_swiglu", str(lhs.supports_shared_int32_dequant_swiglu), str(rhs.supports_shared_int32_dequant_swiglu)),
            ("shared_int32_excludes_swigluoai", str(lhs.shared_int32_excludes_swigluoai), str(rhs.shared_int32_excludes_swigluoai)),
            ("supports_routed_gmm_swiglu_quant_w4a8", str(lhs.supports_routed_gmm_swiglu_quant_w4a8), str(rhs.supports_routed_gmm_swiglu_quant_w4a8)),
            ("supports_megamoe", str(lhs.supports_megamoe), str(rhs.supports_megamoe)),
            ("supports_megamoe_level1_bf16", str(lhs.supports_megamoe_level1_bf16), str(rhs.supports_megamoe_level1_bf16)),
            ("supports_megamoe_int8_l3", str(lhs.supports_megamoe_int8_l3), str(rhs.supports_megamoe_int8_l3)),
            ("mc2_local_routing_v2", str(lhs.mc2_local_routing_v2), str(rhs.mc2_local_routing_v2)),
            ("mc2_staged_uses_v3", str(lhs.mc2_staged_uses_v3), str(rhs.mc2_staged_uses_v3)),
            ("hardware_tier_id", lhs.hardware_tier_id, rhs.hardware_tier_id),
            ("select_moe_comm_mode", lhs.select_moe_comm_mode.__name__, rhs.select_moe_comm_mode.__name__),
            ("select_shared_swiglu_fused", lhs.select_shared_swiglu_fused.__name__, rhs.select_shared_swiglu_fused.__name__),
            ("select_draft_mc2_eligible", lhs.select_draft_mc2_eligible.__name__, rhs.select_draft_mc2_eligible.__name__),
        ),
        out,
    )


def diff_remaining_policies(
    lhs_linear: LinearMechanismPolicy,
    rhs_linear: LinearMechanismPolicy,
    lhs_sp: SpNormMechanismPolicy,
    rhs_sp: SpNormMechanismPolicy,
    lhs_spec: SpeculationMechanismPolicy,
    rhs_spec: SpeculationMechanismPolicy,
    lhs_cap: CaptureMechanismPolicy,
    rhs_cap: CaptureMechanismPolicy,
    lhs_qc: QuantCachePolicy,
    rhs_qc: QuantCachePolicy,
    out: list[StackPolicyDelta],
) -> None:
    _diff_fields(
        "linear",
        (
            ("supports_gdn_fla_decode", str(lhs_linear.supports_gdn_fla_decode), str(rhs_linear.supports_gdn_fla_decode)),
            ("supports_fused_gdn_prepare", str(lhs_linear.supports_fused_gdn_prepare), str(rhs_linear.supports_fused_gdn_prepare)),
            ("gdn_prefill_strategy", lhs_linear.gdn_prefill_strategy, rhs_linear.gdn_prefill_strategy),
            ("causal_conv_prefill_uses_fn_abi", str(lhs_linear.causal_conv_prefill_uses_fn_abi), str(rhs_linear.causal_conv_prefill_uses_fn_abi)),
            ("kda_accepts_strided_matmul", str(lhs_linear.kda_accepts_strided_matmul), str(rhs_linear.kda_accepts_strided_matmul)),
            ("kda_cache_decay_and_normalized_key", str(lhs_linear.kda_cache_decay_and_normalized_key),
             str(rhs_linear.kda_cache_decay_and_normalized_key)),
            ("unprefixed_recurrent_embedding", str(lhs_linear.unprefixed_recurrent_embedding), str(rhs_linear.unprefixed_recurrent_embedding)),
            ("select_gdn_prefill_strategy", lhs_linear.select_gdn_prefill_strategy.__name__, rhs_linear.select_gdn_prefill_strategy.__name__),
        ),
        out,
    )
    _diff_fields(
        "sp_norm",
        (
            ("allows_optional_fusions", str(lhs_sp.allows_optional_fusions), str(rhs_sp.allows_optional_fusions)),
            ("supports_static_act_quant_a3_pass", str(lhs_sp.supports_static_act_quant_a3_pass), str(rhs_sp.supports_static_act_quant_a3_pass)),
            ("mrope_qk_gamma_shift_always", str(lhs_sp.mrope_qk_gamma_shift_always), str(rhs_sp.mrope_qk_gamma_shift_always)),
            ("prefers_gamma_shift_standalone_unit_offset", str(lhs_sp.prefers_gamma_shift_standalone_unit_offset), str(rhs_sp.prefers_gamma_shift_standalone_unit_offset)),
            ("allows_gemma_native_override_on_unit_offset", str(lhs_sp.allows_gemma_native_override_on_unit_offset), str(rhs_sp.allows_gemma_native_override_on_unit_offset)),
            ("expands_clipped_swiglu", str(lhs_sp.expands_clipped_swiglu), str(rhs_sp.expands_clipped_swiglu)),
            ("aligns_superkernel_moe_entry", str(lhs_sp.aligns_superkernel_moe_entry), str(rhs_sp.aligns_superkernel_moe_entry)),
            ("supports_moe_default_sp", str(lhs_sp.supports_moe_default_sp), str(rhs_sp.supports_moe_default_sp)),
            ("select_unit_offset_action", lhs_sp.select_unit_offset_action.__name__, rhs_sp.select_unit_offset_action.__name__),
        ),
        out,
    )
    _diff_fields(
        "speculation",
        (
            ("supports_gdn_mtp_recover_ssm", str(lhs_spec.supports_gdn_mtp_recover_ssm), str(rhs_spec.supports_gdn_mtp_recover_ssm)),
            ("supports_dflash_dspark", str(lhs_spec.supports_dflash_dspark), str(rhs_spec.supports_dflash_dspark)),
            ("draft_supports_a5_dynamic_scales", str(lhs_spec.draft_supports_a5_dynamic_scales), str(rhs_spec.draft_supports_a5_dynamic_scales)),
            ("draft_flash_mla_heads", str(lhs_spec.draft_flash_mla_heads), str(rhs_spec.draft_flash_mla_heads)),
            ("resolve_recover_ssm", lhs_spec.resolve_recover_ssm.__name__, rhs_spec.resolve_recover_ssm.__name__),
        ),
        out,
    )
    _diff_fields(
        "capture",
        (
            ("default_graph_capture", lhs_cap.default_graph_capture, rhs_cap.default_graph_capture),
            ("allows_graph_capture", str(lhs_cap.allows_graph_capture), str(rhs_cap.allows_graph_capture)),
            ("supports_torch_compile", str(lhs_cap.supports_torch_compile), str(rhs_cap.supports_torch_compile)),
            ("supports_npugraph_ex", str(lhs_cap.supports_npugraph_ex), str(rhs_cap.supports_npugraph_ex)),
            ("supports_super_kernel", str(lhs_cap.supports_super_kernel), str(rhs_cap.supports_super_kernel)),
            ("supports_kv_trace", str(lhs_cap.supports_kv_trace), str(rhs_cap.supports_kv_trace)),
            ("select_capture_bucket", lhs_cap.select_capture_bucket.__name__, rhs_cap.select_capture_bucket.__name__),
        ),
        out,
    )
    _diff_fields(
        "quant_cache",
        (
            ("default_block_size", str(lhs_qc.default_block_size), str(rhs_qc.default_block_size)),
            ("default_index_kernel_block_size", str(lhs_qc.default_index_kernel_block_size), str(rhs_qc.default_index_kernel_block_size)),
            ("default_hccl_mode", lhs_qc.default_hccl_mode, rhs_qc.default_hccl_mode),
            ("supports_sparse_kv_offload", str(lhs_qc.supports_sparse_kv_offload), str(rhs_qc.supports_sparse_kv_offload)),
            ("supports_a5_mxfp_composite", str(lhs_qc.supports_a5_mxfp_composite), str(rhs_qc.supports_a5_mxfp_composite)),
            ("prefers_weight_nz_on_int", str(lhs_qc.prefers_weight_nz_on_int), str(rhs_qc.prefers_weight_nz_on_int)),
            ("auto_fp8_kv_for_v41_latent_mqa", str(lhs_qc.auto_fp8_kv_for_v41_latent_mqa), str(rhs_qc.auto_fp8_kv_for_v41_latent_mqa)),
            ("supports_fp8_kv_and_compute", str(lhs_qc.supports_fp8_kv_and_compute), str(rhs_qc.supports_fp8_kv_and_compute)),
        ),
        out,
    )


def uses_gated_ring_indexer(model: ModelSpec) -> bool:
    """Identify the shared compressed index input independently of checkpoint precision."""
    return any(
        plan.mla_variant == modes.MlaVariant.LATENT_MQA and plan.cache_kind == modes.CacheKind.WINDOW_COMPRESSED
        and plan.compressor_kind == modes.Compressor.GATED_RING and plan.index_input == modes.IndexInput.COMPRESSED
        and plan.indexer and plan.owns_index_k
        for plan in model.layer_plans
    )


def uses_weighted_pool_indexer(model: ModelSpec) -> bool:
    """The compressed MQA indexer owns a device-specific quantized key cache."""
    return any(
        plan.mla_variant == modes.MlaVariant.LATENT_MQA and plan.cache_kind == modes.CacheKind.WINDOW_COMPRESSED
        and plan.compressor_kind == modes.Compressor.WEIGHTED_POOL and plan.index_input == modes.IndexInput.HIDDEN
        and plan.indexer and plan.compress_ratio > 1
        for plan in model.layer_plans
    )


def extract_model_traits(model: ModelSpec) -> ModelStructuralTraits:
    """Extract orthogonal structural traits from ``ModelSpec`` without inspecting model names."""
    plans = model.layer_plans
    attn_kinds = {p.attention for p in plans} if plans else {model.attention}
    has_mla = model.mla.present or (modes.LayerAttention.MLA in attn_kinds)
    has_gqa = modes.LayerAttention.GQA in attn_kinds or modes.LayerAttention.MHA in attn_kinds
    has_gdn = modes.LayerAttention.GDN in attn_kinds
    has_kda = modes.LayerAttention.KDA in attn_kinds
    has_recurrent = bool(attn_kinds & _RECURRENT_ATTN_KINDS)
    has_dsa_indexer = any(bool(p.indexer or p.owns_index_k) for p in plans)
    is_moe = model.ffn == modes.Ffn.MOE or model.num_experts > 0 or any(p.num_experts > 0 for p in plans)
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
    if is_set(opt.quant) and method in _A5_ONLY_COMPOSITE_QUANTS and arch_family != modes.AscendFamily.A5:
        raise invalid_value_error(
            "opt.quant",
            method,
            reason=f"Quantization recipe {method!r} requires Ascend A5 (got {arch_family}).",
            suggested_fix="Use bf16/fp16/w8a8/w8a8_dynamic/w4a8/w4a8_dynamic on A2/A3 or target an A5 SKU.",
            code="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED",
        )
    proto = _QUANT_PROTOCOL_SPECS.get(method)
    if proto is not None and (is_set(opt.quant) or not has_checkpoint_quantization(model)):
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
    if method in {DTypeCode.FP16, modes.FloatAlias.FP16}:
        res_act_dt = "fp16"
        if not is_set(opt.kv_cache_dtype) and kv_dt.strip().lower() in {DTypeCode.BF16, modes.FloatAlias.BF16}:
            kv_dt = "fp16"
    elif method in {DTypeCode.BF16, modes.FloatAlias.BF16}:
        res_act_dt = "bf16"
        if not is_set(opt.kv_cache_dtype) and kv_dt.strip().lower() in {DTypeCode.FP16, modes.FloatAlias.FP16}:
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
    chunked = resolve_or(workload.chunked_prefill, deployment_role != modes.DeploymentRole.DIFFUSION.value)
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
    "AttentionMechanismPolicy",
    "CaptureBucketContext",
    "CaptureMechanismPolicy",
    "DeploymentRoleKind",
    "DraftMc2Context",
    "GdnPrefillContext",
    "GdnPrefillStrategy",
    "KvDtypeKind",
    "LinearMechanismPolicy",
    "MixedPhaseFiaContext",
    "MlaMechanismPolicy",
    "MlaPrologContext",
    "MlaPrologModeKind",
    "ModelStructuralTraits",
    "MoeCommPredicateBranch",
    "MoeCommSelectedType",
    "MoeCommSelectorDecision",
    "MoeCommSelectorInputs",
    "MoeMechanismPolicy",
    "QkvNormRopeContext",
    "QkvNormRopeMode",
    "QUANT_PROTOCOL_PRESETS",
    "QuantCachePolicy",
    "RoutedSituFusionFlavor",
    "SharedSituFusionFlavor",
    "SharedSwigluAlignmentPolicy",
    "SolvedBlockGeometry",
    "SolvedCapturePlan",
    "SolvedDiffusionPlan",
    "SolvedMoeCommPlan",
    "SolvedParallelTopology",
    "SolvedQuantBinding",
    "SolvedServingPolicy",
    "SolvedSpeculationGeometry",
    "SpNormMechanismPolicy",
    "SpeculationContext",
    "SpeculationMechanismPolicy",
    "StackPolicyDelta",
    "UnitOffsetNormAction",
    "UnitOffsetNormContext",
    "check_cli_moe_comm_override",
    "check_moe_comm_inputs",
    "extract_model_traits",
    "impl_select_capture_bucket",
    "layer_owns_token_kv",
    "refine_quant_binding",
    "solve_diffusion_plan",
    "solve_serving_policy",
]
