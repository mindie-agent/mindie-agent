# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-way read-only post-witness ABI engineering attribution and conservation.

[Role] Attribute Engine-verified fused witness latency gains strictly post-hoc
  against shipping ``KernelBinding``s and the sealed version-locked
  ``ProbedAbiRegistry`` across the 5 canonical engineering categories (``tune``,
  ``framework_integration``, ``extend_abi``, ``new_op``, ``unresolved``), while
  enforcing exact single-billing ordered-telescope conservation and providing
  the single-source multi-operand ``AbiQueryKey`` port projector shared with
  ``framework_solver``.
[Invariants] Strictly one-way post-hoc firewall: zero imports of
  ``fusion_witness`` or ``rewrite.algebra``; never mutates witness candidates,
  plans, or ``ProbedAbiRegistry``. Ordered marginal gains are billed strictly
  once so ``sum(r.attributed_gain_ns for r in records) == T_sim - U_fused``
  unconditionally (``conservation_delta_ns == 0``). Zero model-name or SKU
  literals (AG013/AG014).
[Timeouts & Locks] Pure in-memory read-only lookup and arithmetic; no locks,
  network calls, or device contexts.
[Side-Effect Policy] Read-only evaluation returning frozen L0 attribution records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from mindie_agent.sim.backends.abi_registry import (
    ProbedAbiRegistry,
    default_sku_for_arch,
    equivalent_skus_for_arch,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.rewrite.schema import (
    CollectiveTransform,
    Edit,
    FuseRegion,
    HoistOrDeduplicate,
    OpRef,
    PipelineTiles,
    QuantizeContract,
    RewritePlan,
    SelectTemplate,
    StreamSchedule,
    WeightPrefetch,
)
from mindie_agent.sim.schema.abi import (
    OPERAND_LAYOUTS,
    SOC_ARCHS,
    AbiQueryKey,
    AbiSupportVerdict,
    MlaVariantKind,
    ModelScope,
    OperandLayout,
    OperandPortSig,
    RankPlacement,
    SocArch,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec
from mindie_agent.sim.schema.scenario import (
    EngineeringAttributionCategory,
    EngineeringAttributionRecord,
    ResolvedLayerGeometry,
    resolve_layer_geometry,
)
from mindie_agent.sim.schema.stack import STACK_TRACKS, ManifestBinding, StackTrack
from mindie_agent.sim.schema.step import StepEvaluation

_LINEAR_ABI_OPERATIONS = CanonicalOriginSpine.ABI_OPERATIONS
_CANN_GDN_ABI = CanonicalOriginSpine.CANN_GDN_ABI
_NATIVE_CHUNK_GDN_ABIS = CanonicalOriginSpine.NATIVE_CHUNK_GDN_ABIS
_NATIVE_GDN_ABIS = CanonicalOriginSpine.NATIVE_GDN_ABIS
LinearAttentionContract = CanonicalOriginSpine.LinearAttentionContract
project_native_gdn_ports = CanonicalOriginSpine.project_native_gdn_ports
project_native_dispatch_ports = CanonicalOriginSpine.project_native_dispatch_ports

UNRESOLVED_LADDER_TAIL_REGION_ID = "ladder_unattributed_tail"
DEFAULT_FALLBACK_DTYPE = "bf16"
DEFAULT_FALLBACK_LAYOUT: OperandLayout = "ND"
DEFAULT_FALLBACK_QUANT_MODE = "dense"
DEFAULT_FALLBACK_SCALE_DTYPE = "none"
DEFAULT_DISPATCH_QUANT_UNSET = -1
UNKNOWN_SNAPSHOT_VERSION = "unknown_snapshot"

_MX_GROUP_SIZE = 32
_FP8_BLOCK_SIZE = 128
_MEGAMOE_MX_SCALE_ALIGN = 64
_MEGAMOE_MX_SCALE_TRAILING = 2
_MEGAMOE_DISPATCH_PASSTHROUGH = 0
_MEGAMOE_DISPATCH_INT8 = 2
_MEGAMOE_DISPATCH_MXFP = 4
_DEFAULT_DIES_PER_NODE = 8
_DEFAULT_MOE_INTER = 256
_DEFAULT_LINEAR_HEAD_DIM = 64
_GATED_DIVISOR = 2
_RANK_3D = 3
_RANK_2D = 2

_UNRESOLVED_REJECTION_PREFIXES = ("rejected_build_revision_mismatch:", "rejected_sku_mismatch:")
_FRAMEWORK_INTEGRATION_REJECTION_PREFIXES = ("rejected_missing_pass:", "rejected_unmerged_pr:", "rejected_eager_track:")
_EXTEND_ABI_REJECTION_PREFIXES = (
    "rejected_shape_or_align:", "rejected_dtype:", "rejected_activation:",
    "rejected_rank_domain:", "rejected_arch:model_scope=",
)
_NEW_OP_REJECTION_PREFIXES = ("rejected_unprobed:", "rejected_arch:")
_SHIPPING_TUNE_OPCODES = (
    PipelineTiles, StreamSchedule, WeightPrefetch, CollectiveTransform, HoistOrDeduplicate, QuantizeContract,
)
_DTYPE_NORM_MAP: dict[str, str] = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float": "fp32",
    "fp8_e4m3": "fp8_e4m3fn", "float8_e4m3fn": "fp8_e4m3fn",
    "hifp8": "hifloat8", "hif8": "hifloat8", "fp4": "fp4_e2m1", "mxfp4": "fp4_e2m1",
}
_ORDERED_SOC_ARCHS: tuple[SocArch, ...] = ("A2", "A3", "A5")

# Declarative quant-method port profile: (x_quant, w_quant, group_size, scale_dtype, w_layout)
_METHOD_QUANT_PROFILES: dict[str, tuple[str, str, int, str, OperandLayout]] = {
    "w8a8": ("per_token_int8", "per_channel_int8", 0, "fp32", "FRACTAL_NZ"),
    "w4a8": ("per_token_int8", "w4a8_int", 0, "fp32", "FRACTAL_NZ"),
    "mx_fp8": ("mx_fp8", "mx_fp8", _MX_GROUP_SIZE, "fp8_e8m0", "FRACTAL_NZ"),
    "mx_fp4": ("mx_fp4", "mx_fp4", _MX_GROUP_SIZE, "fp8_e8m0", "FRACTAL_NZ"),
    "fp8": ("per_block_128", "per_block_128", _FP8_BLOCK_SIZE, "fp32", "FRACTAL_NZ"),
    "dense": ("dense", "dense", 0, "none", "ND"),
    "none": ("dense", "dense", 0, "none", "ND"),
}
_FP_DENSE_DTYPES = frozenset({"bf16", "fp16", "fp32"})
_MXFP_DTYPES = frozenset({"fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
_INT_WEIGHT_DTYPES = frozenset({"int8", "int4"})

_AGMM_ABIS = frozenset({"aclnnAllGatherMatmulV2", "aclnnAllGatherMatmul"})
_MMRS_ABIS = frozenset({"aclnnMatmulReduceScatterV2", "aclnnMatmulReduceScatter"})
_DENSE_MM_ABIS = frozenset({"aclnnMatmul", "aclnnQuantMatmulV4", "aclnnQuantMatmulV5"})
_GROUPED_MM_ABIS = frozenset({"aclnnGroupedMatmul", "torch_npu.npu_grouped_matmul"})
_GMM_SWIGLU_V2_ABIS = frozenset({"aclnnGroupedMatmulSwigluQuantV2", "aclnnGroupedMatmulSwigluMxQuant"})
_EP_COMM_ABIS = frozenset({"aclnnMegaMoe", "aclnnMoeDistributeDispatchV2", "aclnnMoeDistributeCombineV2", "dispatch_ffn_combine"})
_TP_COMM_ABIS = _AGMM_ABIS | _MMRS_ABIS
_STANDALONE_COMM_ABIS = frozenset({"hcom_allGather", "hcom_reduceScatter", "hcom_allReduce", "hcom_alltoall", "hcom_alltoallv"})
_MLA_PROLOG_ABIS = frozenset({"aclnnMlaPrologV3WeightNz", "aclnnMlaPrologV4WeightNz"})
_SPARSE_MLA_ABIS = frozenset({"SparseFlashMla", "aclnnSparseFlashMla"})
_MATMUL_OP_FAMILIES = frozenset({"gemm", "matmul", "grouped_gemm", "grouped_moe", "mc2"})
_EP_OP_FAMILIES = frozenset({"alltoall", "alltoallv", "moe_dispatch", "moe_combine", "mc2"})
_DISPATCH_OP_FAMILIES = frozenset({"moe_dispatch", "alltoall", "alltoallv", "mc2"})
_GDN_OP_FAMILIES = frozenset({"linear_attention", "gdn", "kda"})
_DISPATCH_V2_ABI = "aclnnMoeDistributeDispatchV2"
_MOE_META_ABIS = _EP_COMM_ABIS | _GROUPED_MM_ABIS | _GMM_SWIGLU_V2_ABIS | frozenset({
    "aclnnGroupedMatmulSwigluQuant", "aclnnMoeGatingTopK", "torch_npu.npu_moe_gating_top_k",
})

# Declarative multi-operand shipping ABI table:
#   abi_id -> (in_specs, out_specs, activation_kind, is_act_and_mul, mla_variant)
#   in_spec: (role, dtype_key, shape_key, qmode_key, layout_key)
#   out_spec: (role, dtype_key, shape_key)
_DECLARATIVE_PORT_SPECS: dict[str, tuple[tuple[tuple[str, str, str, str, str], ...], tuple[tuple[str, str, str], ...], str, bool, MlaVariantKind]] = {
    "aclnnAddRmsNormDynamicQuant": (
        (("x1", "x", "mh", "dense", "ND"), ("x2", "x", "mh", "dense", "ND"), ("gamma", "x", "h", "dense", "ND")),
        (("y1", "int8", "mh"), ("y2", "int8", "mh"), ("x", "x", "mh"), ("scale1", "fp32", "m"), ("scale2", "fp32", "m")),
        "none", False, "none",
    ),
    "aclnnAddRmsNormDynamicMxQuant": (
        (("x1", "x", "mh", "dense", "ND"), ("x2", "x", "mh", "dense", "ND"), ("gamma", "x", "h", "dense", "ND")),
        (("y", "fp8_e4m3fn", "mh"), ("x_out", "x", "mh"), ("scale", "fp8_e8m0", "m")),
        "none", False, "none",
    ),
    "torch_npu.npu_rms_norm": (
        (("self", "x", "mh", "dense", "ND"), ("gamma", "x", "h", "dense", "ND")),
        (("y", "x", "mh"), ("rstd", "fp32", "m")),
        "none", False, "none",
    ),
    "aclnnDequantSwigluQuant": (
        (("x", "x", "mh", "x_q", "ND"),), (("y", "int8", "m_half"), ("scale", "fp32", "m")),
        "swiglu", True, "none",
    ),
    "aclnnDequantSituQuant": (
        (("x", "x", "mh", "x_q", "ND"),), (("y", "int8", "m_half"), ("y_scale", "fp32", "m")),
        "situglu", True, "none",
    ),
    "aclnnSwiGlu": ((("x", "x", "mh", "dense", "ND"),), (("y", "x", "m_half"),), "swiglu", True, "none"),
    "aclnnMoeGatingTopK": (
        (("x", "x", "m_e", "dense", "ND"),), (("y", "x", "m_k"), ("expert_idx", "int32", "m_k"), ("out", "fp32", "m_k")),
        "none", False, "none",
    ),
    "torch_npu.npu_moe_gating_top_k": (
        (("x", "x", "m_e", "dense", "ND"),), (("y", "x", "m_k"), ("expert_idx", "int32", "m_k"), ("out", "fp32", "m_k")),
        "none", False, "none",
    ),
    "aclnnMoeTokenPermute": (
        (("x", "x", "mh", "dense", "ND"), ("idx", "int32", "m_k", "none", "ND")),
        (("permute_tokens", "x", "mk_h"), ("sorted_indices", "int32", "mk")),
        "none", False, "none",
    ),
    "aclnnMoeDistributeCombineV2": (
        (("expand_x", "x", "cap_h", "dense", "ND"), ("expert_ids", "int32", "m_k", "none", "ND"),
         ("assist_info_for_combine", "int32", "cap", "none", "ND"), ("ep_send_counts", "int32", "ws", "none", "ND"),
         ("expert_scales", "fp32", "m_k", "dense", "ND")),
        (("x_out", "y", "m_hid"),),
        "none", False, "none",
    ),
    "aclnnFlashMla": (
        (("q", "x", "mla_q", "dense", "ND"), ("k_cache", "kv", "mla_kv", "dense", "ND"), ("block_table", "int32", "bt", "none", "ND")),
        (("attn_out", "y", "mla_q"),),
        "none", False, "latent_mla",
    ),
    "SparseFlashMla": (
        (("q", "x", "mla_q", "dense", "ND"), ("ori_kv", "kv", "mla_kv", "dense", "ND")),
        (("attn_out", "y", "mla_q"),),
        "none", False, "latent_mla",
    ),
    "aclnnSparseFlashMla": (
        (("q", "x", "mla_q", "dense", "ND"), ("ori_kv", "kv", "mla_kv", "dense", "ND")),
        (("attn_out", "y", "mla_q"),),
        "none", False, "latent_mla",
    ),
}
_MLA_PROLOG_SPEC = (
    (("token_x", "x", "m_hid", "x_q", "ND"), ("weight_dq", "w", "mp_dq", "w_q", "FRACTAL_NZ"),
     ("weight_uq_qr", "w", "mp_uq", "w_q", "FRACTAL_NZ"), ("weight_uk", "bf16", "mp_uk", "dense", "ND"),
     ("weight_dkv_kr", "w", "mp_dkv", "w_q", "FRACTAL_NZ"), ("rmsnorm_gamma_cq", "bf16", "ql", "dense", "ND"),
     ("rmsnorm_gamma_ckv", "bf16", "kvl", "dense", "ND"), ("rope_sin", "bf16", "m_rp", "dense", "ND"),
     ("rope_cos", "bf16", "m_rp", "dense", "ND"), ("kv_cache_ref", "bf16", "mp_kvc", "dense", "ND"),
     ("kr_cache_ref", "bf16", "mp_krc", "dense", "ND")),
    (("query_out", "bf16", "mp_qo"), ("query_rope_out", "bf16", "mp_qro"),
     ("query_norm_out", "q_norm", "m_ql"), ("dequant_scale_q_norm_out", "mp_sc", "m")),
    "none", False, "latent_mla",
)
for _mla_prolog_id in _MLA_PROLOG_ABIS:
    _DECLARATIVE_PORT_SPECS[_mla_prolog_id] = _MLA_PROLOG_SPEC  # type: ignore[assignment]

_ACT_NORM_MAP: dict[str, str] = {
    "silu": "swiglu", "swiglu": "swiglu", "gelu": "gelu", "gelu_pytorch_tanh": "gelu",
    "geglu": "gelu", "situ": "situglu", "situglu": "situglu", "swiglustep": "swiglustep", "swigluoai": "swigluoai",
}

AttributionStepKind = Literal["abi_verify", "shipping_schedule_tune"]
_ATTRIBUTION_STEP_KINDS = frozenset({"abi_verify", "shipping_schedule_tune"})

__all__ = (
    "UNRESOLVED_LADDER_TAIL_REGION_ID", "AttributionStepKind", "StageTransitionProvenance",
    "TelescopeStepProtocol", "WitnessAttributionStep", "attribute_ladder_witness_gains",
    "attribute_witness_gains", "build_abi_query_key_for_boundary", "classify_abi_query",
    "compute_unmapped_global_residual_ns", "verify_attribution_conservation",
)


class TelescopeStepProtocol(Protocol):
    """Minimal read-only ordered telescope step interface."""

    stage_id: str
    before_ns: int
    after_ns: int


@dataclass(frozen=True, slots=True)
class StageTransitionProvenance:
    """Direct per-stage winning provenance recorded by framework/unified-region solvers."""

    stage_id: str
    before_ns: int
    after_ns: int
    before_plan_sha256: str
    after_plan_sha256: str
    transition_kind: str = ""
    winning_edits: tuple[Edit, ...] = ()
    winning_op_ids: tuple[str, ...] = ()
    winning_occurrence: str = ""
    winning_abi_id: str = ""


def _require_nonneg_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class WitnessAttributionStep:
    """One verified post-hoc ordered witness transition for read-only ABI attribution."""

    region_id: str
    before_ns: int
    after_ns: int
    abi_query: AbiQueryKey
    step_kind: AttributionStepKind = "abi_verify"
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ModelingError("witness_attribution_step_region_id_required")
        object.__setattr__(self, "region_id", self.region_id.strip())
        object.__setattr__(self, "before_ns", _require_nonneg_int(self.before_ns, "witness_attribution_before_ns_invalid"))
        object.__setattr__(self, "after_ns", _require_nonneg_int(self.after_ns, "witness_attribution_after_ns_invalid"))
        if not isinstance(self.abi_query, AbiQueryKey):
            raise ModelingError("witness_attribution_step_abi_query_invalid")
        if self.step_kind not in _ATTRIBUTION_STEP_KINDS:
            raise ModelingError(f"witness_attribution_step_kind_invalid:{self.step_kind!r}")
        if not isinstance(self.detail, str):
            raise ModelingError("witness_attribution_step_detail_invalid")


def _canonical_query_key_text(query: AbiQueryKey) -> str:
    return f"{query.soc_arch}:{query.sku_id}:{query.stack_or_cann_version}:{query.abi_id}:{query.canonical_digest()}"


def _extract_shipping_symbols(shipping_bindings: Sequence[KernelBinding]) -> frozenset[str]:
    symbols: set[str] = set()
    for binding in shipping_bindings:
        if not isinstance(binding, KernelBinding):
            raise ModelingError(f"attribution_shipping_binding_invalid:{type(binding).__name__}")
        for token in (binding.kernel_id, binding.recipe_id, binding.template_id):
            if token.strip():
                symbols.add(token.strip())
    return frozenset(symbols)


def _query_symbol_is_shipping_bound(query: AbiQueryKey, verdict: AbiSupportVerdict, shipping_symbols: frozenset[str]) -> bool:
    return bool({tok for tok in (query.abi_id, verdict.symbol_or_kernel, verdict.matched_entry_id) if tok} & shipping_symbols)


def _classify_rejected_verdict(verdict: AbiSupportVerdict, query_key_text: str) -> tuple[EngineeringAttributionCategory, str, str]:
    reason = verdict.rejection_reason
    if reason.startswith(_UNRESOLVED_REJECTION_PREFIXES):
        return "unresolved", query_key_text, reason
    if reason.startswith(_FRAMEWORK_INTEGRATION_REJECTION_PREFIXES):
        return "framework_integration", query_key_text, reason
    if reason.startswith(_EXTEND_ABI_REJECTION_PREFIXES):
        return "extend_abi", query_key_text, reason
    if reason.startswith(_NEW_OP_REJECTION_PREFIXES):
        return "new_op", query_key_text, reason
    return "unresolved", query_key_text, reason or "rejected_abi_unknown"


def classify_abi_query(
    query: AbiQueryKey,
    *,
    abi_registry: ProbedAbiRegistry,
    shipping_bindings: Sequence[KernelBinding],
    manifest_bindings: Sequence[ManifestBinding] = (),
) -> tuple[EngineeringAttributionCategory, str, str]:
    """Read-only 5-category classification of one ``AbiQueryKey`` against ``ProbedAbiRegistry``."""
    if not isinstance(query, AbiQueryKey):
        raise ModelingError("classify_abi_query_invalid_query")
    if not isinstance(abi_registry, ProbedAbiRegistry):
        raise ModelingError("classify_abi_query_invalid_registry")
    query_key_text = _canonical_query_key_text(query)
    shipping_symbols = _extract_shipping_symbols(tuple(shipping_bindings))
    if query.soc_arch not in abi_registry.archs:
        return "unresolved", query_key_text, f"catalog_snapshot_missing:{query.soc_arch}"

    verdict = abi_registry.verify(
        query,
        manifest_bindings=tuple(manifest_bindings),
        installed_providers=frozenset({"cann_ops_transformer"}) if query.abi_id == "aclnnMegaMoe" else frozenset(),
    )
    if verdict.status == "admitted_shipping":
        if _query_symbol_is_shipping_bound(query, verdict, shipping_symbols):
            return "tune", query_key_text, f"admitted_shipping_bound:{verdict.matched_entry_id}:{verdict.symbol_or_kernel}"
        return "framework_integration", query_key_text, f"admitted_shipping_unbound:{verdict.matched_entry_id}:{verdict.symbol_or_kernel}"
    if verdict.status == "admitted_proposed_pr":
        return "framework_integration", query_key_text, f"admitted_proposed_pr:{verdict.matched_entry_id}:{verdict.proposed_pr_ref}"
    if verdict.status == "custom_synthesis":
        return "new_op", query_key_text, f"custom_synthesis:{query.abi_id}"
    return _classify_rejected_verdict(verdict, query_key_text)


def _classify_step(
    step: WitnessAttributionStep,
    *,
    abi_registry: ProbedAbiRegistry,
    shipping_bindings: tuple[KernelBinding, ...],
    shipping_symbols: frozenset[str],
    manifest_bindings: tuple[ManifestBinding, ...],
) -> tuple[EngineeringAttributionCategory, str, str]:
    category, query_key_text, detail = classify_abi_query(
        step.abi_query, abi_registry=abi_registry, shipping_bindings=shipping_bindings, manifest_bindings=manifest_bindings,
    )
    if step.step_kind == "shipping_schedule_tune" and category != "unresolved" and step.abi_query.abi_id in shipping_symbols:
        tune_detail = f"shipping_schedule_tune:{step.abi_query.abi_id}" + (f":{step.detail}" if step.detail else "")
        return "tune", query_key_text, tune_detail
    return category, query_key_text, (f"{detail}|{step.detail}" if step.detail else detail)


def verify_attribution_conservation(
    records: Sequence[EngineeringAttributionRecord], *, t_sim_ns: int, u_fused_ns: int,
) -> int:
    """Return exact integer conservation delta: ``sum(attributed_gain_ns) - (t_sim_ns - u_fused_ns)``."""
    t_val = _require_nonneg_int(t_sim_ns, "attribution_t_sim_ns_invalid")
    u_val = _require_nonneg_int(u_fused_ns, "attribution_u_fused_ns_invalid")
    if u_val > t_val:
        raise ModelingError(f"attribution_bounds_inverted:u_fused_ns={u_val}>t_sim_ns={t_val}")
    total = 0
    for record in records:
        if not isinstance(record, EngineeringAttributionRecord):
            raise ModelingError(f"attribution_record_invalid:{type(record).__name__}")
        total += record.attributed_gain_ns
    return total - (t_val - u_val)


def compute_unmapped_global_residual_ns(*, u_fused_ns: int, l_global_ns: int) -> int:
    """Return diagnostic Gap 1 headroom ``U_fused - L_global`` separate from witness attributions."""
    u_val = _require_nonneg_int(u_fused_ns, "attribution_u_fused_ns_invalid")
    l_val = _require_nonneg_int(l_global_ns, "attribution_l_global_ns_invalid")
    if l_val > u_val:
        raise ModelingError(f"attribution_l_global_exceeds_u_fused:l_global_ns={l_val}>u_fused_ns={u_val}")
    return u_val - l_val


def attribute_witness_gains(
    steps: Sequence[WitnessAttributionStep],
    *,
    t_sim_ns: int,
    u_fused_ns: int,
    shipping_bindings: Sequence[KernelBinding],
    abi_registry: ProbedAbiRegistry,
    manifest_bindings: Sequence[ManifestBinding] = (),
) -> tuple[EngineeringAttributionRecord, ...]:
    """Post-hoc read-only attribution of ordered witness gains with exact conservation ``sum == T_sim - U_fused``."""
    t_val = _require_nonneg_int(t_sim_ns, "attribution_t_sim_ns_invalid")
    u_val = _require_nonneg_int(u_fused_ns, "attribution_u_fused_ns_invalid")
    if u_val > t_val:
        raise ModelingError(f"attribution_bounds_inverted:u_fused_ns={u_val}>t_sim_ns={t_val}")
    if not isinstance(abi_registry, ProbedAbiRegistry):
        raise ModelingError("attribution_registry_invalid")

    frozen_steps = tuple(steps)
    for item in frozen_steps:
        if not isinstance(item, WitnessAttributionStep):
            raise ModelingError(f"attribution_step_invalid:{type(item).__name__}")
        _require_nonneg_int(item.before_ns, "witness_attribution_before_ns_invalid")
        after_ns = _require_nonneg_int(item.after_ns, "witness_attribution_after_ns_invalid")
        if after_ns < u_val:
            raise ModelingError(f"attribution_step_below_u_fused:{item.region_id}:after={after_ns}<u_fused={u_val}")
    frozen_shipping = tuple(shipping_bindings)
    shipping_symbols = _extract_shipping_symbols(frozen_shipping)
    frozen_manifests = tuple(manifest_bindings)

    witness_records: list[EngineeringAttributionRecord] = []
    if t_val - u_val > 0:
        if not frozen_steps:
            raise ModelingError("attribution_steps_required_for_positive_gain")
        waterline_ns = t_val
        for step in frozen_steps:
            marginal_ns = max(0, waterline_ns - step.after_ns)
            waterline_ns = min(waterline_ns, step.after_ns)
            if marginal_ns == 0:
                continue
            category, query_key_text, detail = _classify_step(
                step, abi_registry=abi_registry, shipping_bindings=frozen_shipping,
                shipping_symbols=shipping_symbols, manifest_bindings=frozen_manifests,
            )
            witness_records.append(EngineeringAttributionRecord(step.region_id, category, marginal_ns, query_key_text, detail))
        if waterline_ns != u_val:
            raise ModelingError(f"attribution_telescope_incomplete:waterline={waterline_ns}:u_fused={u_val}")

    delta_ns = verify_attribution_conservation(witness_records, t_sim_ns=t_val, u_fused_ns=u_val)
    if delta_ns != 0:
        raise ModelingError(f"attribution_conservation_violated:delta_ns={delta_ns}")
    return tuple(witness_records)


def _norm_dtype_token(raw: str) -> str:
    cleaned = str(raw or "").strip().lower()
    return _DTYPE_NORM_MAP.get(cleaned, cleaned) if cleaned else DEFAULT_FALLBACK_DTYPE


def _norm_layout_token(raw: str) -> OperandLayout:
    cleaned = str(raw or "").strip().upper()
    return cleaned if cleaned in OPERAND_LAYOUTS else DEFAULT_FALLBACK_LAYOUT  # type: ignore[return-value]


def _resolve_soc_arch_and_sku(scenario: Any) -> tuple[SocArch | None, str]:
    machine = getattr(getattr(scenario, "case", None), "machine", None)
    sku_low = str(getattr(machine, "sku", "") or getattr(machine, "name", "") or "").strip().lower()
    for arch in _ORDERED_SOC_ARCHS:
        if sku_low and sku_low in equivalent_skus_for_arch(arch):
            return arch, sku_low
    raw_arch = str(getattr(machine, "arch_family", "") or "").strip().upper()
    if raw_arch in SOC_ARCHS:
        return raw_arch, sku_low or default_sku_for_arch(raw_arch)  # type: ignore[return-value]
    for die in getattr(machine, "dies", ()) or ():
        die_arch = str(getattr(die, "arch_family", "") or "").strip().upper()
        if die_arch in SOC_ARCHS:
            return die_arch, sku_low or default_sku_for_arch(die_arch)  # type: ignore[return-value]
    return None, sku_low or "unknown"


def _collect_scenario_ops(scenario: Any) -> tuple[OpSpec, ...]:
    graph = getattr(getattr(scenario, "atomic_step", None), "graph", None)
    seen: dict[str, OpSpec] = {}
    for rank_ops in getattr(graph, "ranks", ()) or ():
        for op in getattr(rank_ops, "ops", ()) or ():
            if isinstance(op, OpSpec) and op.op_id not in seen:
                seen[op.op_id] = op
    return tuple(seen.values())


def _collect_shipping_bindings(mainline_step: StepEvaluation, ship_ops: Sequence[OpSpec]) -> tuple[KernelBinding, ...]:
    bindings: list[KernelBinding] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for kb in (*(getattr(r, "kernel_binding", None) for r in mainline_step.operators), *(op.kernel_binding for op in ship_ops)):
        if isinstance(kb, KernelBinding):
            key = (kb.kernel_id, kb.backend, kb.arch_family, kb.recipe_id, kb.template_id)
            if key not in seen:
                seen.add(key)
                bindings.append(kb)
    return tuple(bindings)


def _extract_lowering_context(scenario: Any) -> tuple[StackTrack, frozenset[str], tuple[ManifestBinding, ...]]:
    for owner in (scenario, getattr(scenario, "mainline_step", None), getattr(scenario, "atomic_step", None)):
        plan = getattr(owner, "stack_lowering_plan", None)
        if plan is None:
            continue
        track_spec = getattr(plan, "track_spec", None)
        raw_track = getattr(track_spec, "track", None) or getattr(plan, "track", "shipping")
        eff_track: StackTrack = raw_track if raw_track in STACK_TRACKS else "shipping"
        passes = frozenset(str(p) for p in (getattr(plan, "lowering_passes", ()) or ()) if str(p).strip())
        manifests = tuple(getattr(track_spec, "active_bindings", ()) or ()) if track_spec is not None else ()
        return eff_track, passes, manifests
    return "shipping", frozenset(), ()


def _op_ids_from_edit(edit: Edit) -> tuple[str, ...]:
    op = edit.operation
    if isinstance(op, FuseRegion):
        return tuple(ref.id for ref in op.members if isinstance(ref, OpRef) and ref.kind == "atom")
    if isinstance(op, (SelectTemplate, PipelineTiles, CollectiveTransform)):
        return (op.target.id,) if op.target.kind == "atom" else ()
    if isinstance(op, WeightPrefetch):
        return (op.target_port.op.id,) if op.target_port.op.kind == "atom" else ()
    if isinstance(op, StreamSchedule):
        return tuple(ref.id for ref, _ in op.assignments if ref.kind == "atom")
    if isinstance(op, HoistOrDeduplicate):
        return tuple(ref.id for ref in op.targets if ref.kind == "atom")
    if isinstance(op, QuantizeContract):
        return tuple(op.scope)
    return ()


def _primary_shipping_symbol(ops: Sequence[OpSpec]) -> str:
    for op in ops:
        if op.kernel_binding is not None and op.kernel_binding.kernel_id:
            return op.kernel_binding.kernel_id
    return next((op.recipe for op in ops if op.recipe), next((op.family for op in ops if op.family), ""))


def _build_port_sig(op: OpSpec, *, role: str) -> OperandPortSig:
    meta, pabi = dict(op.metadata), op.precision_abi
    pabi_dt = ((pabi.output_dtype or pabi.input_dtype) if role in {"y", "out", "output"} else (pabi.input_dtype or pabi.output_dtype)) if pabi is not None else ""
    dtype = _norm_dtype_token(pabi_dt or op.dtype or DEFAULT_FALLBACK_DTYPE)
    layout = _norm_layout_token(str(meta.get("layout") or op.layout or DEFAULT_FALLBACK_LAYOUT))
    raw_shape = op.local_shape or op.semantic_shape
    shape = tuple(max(0, int(d)) for d in raw_shape) if raw_shape else (1,)
    qmode = str(meta.get("quant_mode") or DEFAULT_FALLBACK_QUANT_MODE).strip().lower() or DEFAULT_FALLBACK_QUANT_MODE
    raw_gs = meta.get("group_size")
    gs = (int(raw_gs),) if isinstance(raw_gs, int) and not isinstance(raw_gs, bool) and raw_gs >= 1 else ()
    sc_dt = str(meta.get("scale_dtype") or DEFAULT_FALLBACK_SCALE_DTYPE).strip().lower() or DEFAULT_FALLBACK_SCALE_DTYPE
    return OperandPortSig(role, dtype, layout, False, shape, qmode, gs, sc_dt, ())


def _port(
    role: str, dtype: str, shape: tuple[int, ...], *, layout: OperandLayout = "ND",
    quant_mode: str = "dense", group_shape: tuple[int, ...] = (),
    scale_dtype: str = "none", scale_shape: tuple[int, ...] = (),
) -> OperandPortSig:
    return OperandPortSig(role, _norm_dtype_token(dtype), layout, False, shape, quant_mode, group_shape, scale_dtype, scale_shape)


@dataclass(frozen=True, slots=True)
class _QuantProfile:
    x_dtype: str; w_dtype: str; y_dtype: str
    x_qmode: str; w_qmode: str; w_layout: OperandLayout
    x_group: tuple[int, ...]; w_group: tuple[int, ...]
    x_scale: str; w_scale: str


def _resolve_quant_profile(op: OpSpec | None) -> _QuantProfile:
    if op is None:
        return _QuantProfile("bf16", "bf16", "bf16", "dense", "dense", "ND", (), (), "none", "none")
    pabi, meta = op.precision_abi, dict(op.metadata)
    method = str(pabi.linear_method if pabi is not None else meta.get("linear_method") or "dense").strip().lower()
    x_dt = _norm_dtype_token((pabi.input_dtype if pabi is not None else "") or op.dtype or DEFAULT_FALLBACK_DTYPE)
    w_dt = _norm_dtype_token((pabi.weight_dtype if pabi is not None else "") or x_dt)
    y_dt = _norm_dtype_token((pabi.output_dtype if pabi is not None else "") or op.dtype or DEFAULT_FALLBACK_DTYPE)

    x_q, w_q, def_gs, def_sc, def_wlay = _METHOD_QUANT_PROFILES.get(method, ("dense", "dense", 0, "none", "ND"))
    if method == "fp8":
        raw_blk = pabi.weight_block[0] if (pabi is not None and pabi.weight_block) else (pabi.act_group_size if pabi is not None else 0)
        raw_sc = _norm_dtype_token(pabi.act_scale_dtype) if (pabi is not None and pabi.act_scale_dtype) else ""
        if raw_blk == _MX_GROUP_SIZE or raw_sc == "fp8_e8m0":
            x_q, w_q, def_gs, def_sc = "mx_fp8", "mx_fp8", _MX_GROUP_SIZE, "fp8_e8m0"
    if x_dt == "hifloat8" or w_dt == "hifloat8":
        x_q, w_q, def_gs, def_sc, def_wlay = "hif8_mx", "hif8_mx", _MX_GROUP_SIZE, "fp8_e8m0", "FRACTAL_NZ"
    if meta.get("quant_mode"):
        ov = str(meta["quant_mode"]).strip().lower()
        x_q, w_q = ov, ov
    gs_val = int(meta.get("group_size") or 0)
    if gs_val <= 0 and pabi is not None:
        gs_val = int(pabi.act_group_size or (pabi.weight_block[0] if pabi.weight_block else 0) or def_gs)
    gs_val = gs_val if gs_val > 0 else def_gs
    gs_tuple = (gs_val,) if gs_val >= 1 and w_q not in {"dense", "per_token_int8", "per_channel_int8", "w4a8_int"} else ()
    w_sc = _norm_dtype_token(str(meta.get("scale_dtype") or (pabi.weight_scale_dtype if pabi is not None else "") or def_sc)) if w_q != "dense" else "none"
    x_sc = _norm_dtype_token(str(meta.get("scale_dtype") or (pabi.act_scale_dtype if pabi is not None else "") or def_sc)) if x_q != "dense" else "none"
    if x_dt in _FP_DENSE_DTYPES and w_q != "dense":
        x_q, x_gs, x_sc = "dense", (), "none"
    else:
        x_gs = gs_tuple if x_q != "dense" else ()
    raw_wlay = str((pabi.weight_layout if pabi is not None else "") or meta.get("layout") or op.layout or "").strip().upper()
    w_lay: OperandLayout = raw_wlay if raw_wlay in OPERAND_LAYOUTS else def_wlay  # type: ignore[assignment]
    return _QuantProfile(x_dt, w_dt, y_dt, x_q, w_q, w_lay, x_gs, gs_tuple, x_sc, w_sc)


def _resolve_boundary_geometry(primary: OpSpec | None, scenario: Any) -> ResolvedLayerGeometry:
    case = getattr(scenario, "case", None)
    model = getattr(case, "model", None)
    runtime = getattr(case, "runtime", None)
    parallel = getattr(runtime, "parallel", None)
    if model is None or parallel is None:
        raise ModelingError("abi_boundary_requires_model_and_parallel")
    raw_layer = int(primary.layer) if primary is not None else 0
    if raw_layer < 0:
        plans = getattr(model, "layer_plans", ()) or ()
        native_layer = int(plans[0].index) if plans else 0
    else:
        native_layer = raw_layer
    return resolve_layer_geometry(model, parallel, native_layer)


def _op_mnk(primary: OpSpec | None, geom: ResolvedLayerGeometry) -> tuple[int, int, int]:
    raw_shape = (primary.local_shape or primary.semantic_shape) if primary is not None else ()
    hidden = geom.hidden_size or 1
    moe_inter = geom.moe_intermediate_size or geom.intermediate_size or hidden
    if len(raw_shape) >= _RANK_3D:
        return max(1, int(raw_shape[-3])), max(1, int(raw_shape[-2])), max(1, int(raw_shape[-1]))
    if len(raw_shape) == _RANK_2D:
        return max(1, int(raw_shape[0])), moe_inter, max(1, int(raw_shape[1]))
    return (max(1, int(raw_shape[0])) if raw_shape else 1), moe_inter, hidden


def _dies_per_node(scenario: Any) -> int:
    machine = getattr(getattr(scenario, "case", None), "machine", None)
    raw_dpn = getattr(machine, "dies_per_node", None)
    if isinstance(raw_dpn, int) and not isinstance(raw_dpn, bool) and raw_dpn > 0:
        return raw_dpn
    raw_rpn = getattr(machine, "ranks_per_node", None)
    if isinstance(raw_rpn, int) and not isinstance(raw_rpn, bool) and raw_rpn > 1:
        return raw_rpn
    return _DEFAULT_DIES_PER_NODE


def _layer_plan_for(scenario: Any, layer_index: int) -> Any:
    model = getattr(getattr(scenario, "case", None), "model", None)
    for lp in getattr(model, "layer_plans", ()) or ():
        if int(getattr(lp, "index", -1)) == layer_index:
            return lp
    return None


def _layer_activation(scenario: Any, layer_index: int) -> str:
    lp = _layer_plan_for(scenario, layer_index)
    model = getattr(getattr(scenario, "case", None), "model", None)
    raw = (getattr(lp, "ffn_activation", "") if lp is not None else "") or getattr(model, "hidden_act", "") or "silu"
    return str(raw).strip().lower() or "silu"


def _plane_dtype_from_cache_abis(abis: Sequence[Any], layer_index: int) -> str:
    for abi in abis:
        if int(getattr(abi, "native_layer", -1)) != layer_index:
            continue
        planes = getattr(abi, "planes", ()) or ()
        payload = next((p for p in planes if getattr(p, "plane_kind", "") == "payload"), planes[0] if planes else None)
        if payload is not None and getattr(payload, "dtype", ""):
            return _norm_dtype_token(str(payload.dtype))
    return ""


def _resolve_kv_cache_dtype(scenario: Any, layer_index: int) -> str:
    qplan = getattr(scenario, "runtime_quant_plan", None)
    if qplan is not None:
        bound = _plane_dtype_from_cache_abis(getattr(qplan, "kv_cache_abi", ()) or (), layer_index)
        if bound:
            return bound
    case = getattr(scenario, "case", None)
    runtime, model = getattr(case, "runtime", None), getattr(case, "model", None)
    raw = (
        getattr(runtime, "kv_cache_dtype", "")
        or getattr(runtime, "cache_dtype", "")
        or getattr(model, "kv_dtype", "")
        or DEFAULT_FALLBACK_DTYPE
    )
    return _norm_dtype_token(str(raw))


def _resolve_gdn_state_dtype(
    abi_id: str,
    meta: Mapping[str, Any],
    scenario: Any,
    layer_index: int,
    soc_arch: SocArch,
) -> str:
    if meta.get("state_dtype"):
        return _norm_dtype_token(str(meta["state_dtype"]))
    qplan = getattr(scenario, "runtime_quant_plan", None)
    if qplan is not None:
        bound = _plane_dtype_from_cache_abis(getattr(qplan, "recurrent_state_abi", ()) or (), layer_index)
        if bound:
            return bound
    lp = _layer_plan_for(scenario, layer_index)
    if lp is not None and str(getattr(lp, "attention", "")).strip().lower() in {"gdn", "kda"}:
        if getattr(lp, "recurrent_state_dtype", ""):
            return _norm_dtype_token(str(lp.recurrent_state_dtype))
    return "bf16" if (soc_arch in {"A2", "A3"} and abi_id == _CANN_GDN_ABI) else "fp32"


def _build_native_gdn_contract(
    abi_id: str,
    primary: OpSpec | None,
    geom: ResolvedLayerGeometry,
    scenario: Any,
    soc_arch: SocArch,
) -> LinearAttentionContract:
    meta = dict(primary.metadata) if primary is not None else {}
    raw_lengths = meta.get("lengths", meta.get("sequence_lengths", meta.get("sequence_tokens", ())))
    lengths = tuple(int(v) for v in raw_lengths if int(v) > 0) if isinstance(raw_lengths, (tuple, list)) else ()
    if not lengths:
        raw_shape = (primary.local_shape or primary.semantic_shape) if primary is not None else ()
        lengths = (max(1, int(raw_shape[0])),) if raw_shape else (1,)
    tp_div = max(1, geom.tp)
    geom_hv = max(1, geom.linear_num_value_heads // tp_div) if geom.linear_num_value_heads > 0 else 1
    geom_hk = max(1, geom.linear_num_key_heads // tp_div) if geom.linear_num_key_heads > 0 else geom_hv
    if geom_hv % geom_hk != 0:
        geom_hk = geom_hv
    geom_dk = geom.linear_key_head_dim or geom.head_dim or _DEFAULT_LINEAR_HEAD_DIM
    geom_dv = geom.linear_value_head_dim or geom_dk
    hv = int(meta.get("hv", meta.get("heads", geom_hv)))
    hk = int(next(
        (meta[key] for key in ("key_heads", "hk", "num_k_heads", "q_heads") if key in meta),
        geom_hk if ("hv" not in meta and "heads" not in meta) else hv,
    ))
    hq = int(meta.get("hq", meta.get("q_heads", hk)))
    dk = int(meta.get("dk", meta.get("head_dim", geom_dk)))
    dv = int(meta.get("dv", meta.get("value_dim", geom_dv if ("dk" not in meta and "head_dim" not in meta) else dk)))
    pabi_in = primary.precision_abi.input_dtype if (primary is not None and primary.precision_abi is not None) else ""
    dtype = _norm_dtype_token(str(meta.get("dtype") or pabi_in or (primary.dtype if primary is not None else "") or DEFAULT_FALLBACK_DTYPE))
    beta_dtype = _norm_dtype_token(str(meta.get("beta_dtype") or dtype))
    gate_dtype = _norm_dtype_token(str(meta.get("gate_dtype") or "fp32"))
    state_dtype = _resolve_gdn_state_dtype(abi_id, meta, scenario, geom.layer_index, soc_arch)
    operation = "gdn_prefill" if abi_id in _NATIVE_CHUNK_GDN_ABIS else "gdn_recurrent"
    return LinearAttentionContract(
        operation=operation,
        lengths=lengths,
        hq=hq,
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        dtype=dtype,
        state_dtype=state_dtype,
        gate_dtype=gate_dtype,
        beta_dtype=beta_dtype,
        abi=abi_id if abi_id in _LINEAR_ABI_OPERATIONS else "",
        metadata=meta,
    )


def _resolve_comm_domain(
    abi_id: str,
    target_ops: Sequence[OpSpec],
    geom: ResolvedLayerGeometry,
    dies_per_node: int,
    soc_arch: SocArch,
) -> tuple[str, int, RankPlacement]:
    ws_by_domain = {"tp": geom.tp, "ep": geom.ep, "dp": geom.dp, "pcp": geom.pcp, "dcp": geom.dcp}
    explicit = next(
        (str(dict(op.metadata).get(k) or "").strip().lower() for op in target_ops for k in ("comm_group", "parallel_group", "comm_domain") if dict(op.metadata).get(k)),
        "",
    )
    if explicit in ws_by_domain:
        domain, ws = explicit, ws_by_domain[explicit]
    elif abi_id in _EP_COMM_ABIS or abi_id in {"hcom_alltoall", "hcom_alltoallv"} or any(op.family in _EP_OP_FAMILIES for op in target_ops):
        domain, ws = "ep", geom.ep
    elif abi_id in _TP_COMM_ABIS:
        domain, ws = "tp", geom.tp
    elif abi_id in _STANDALONE_COMM_ABIS or any(op.link_bytes > 0 for op in target_ops):
        joined = " ".join(f"{op.op_id} {op.family}" for op in target_ops).lower()
        domain = next((d for d in ("dcp", "pcp", "ep", "dp") if f".{d}" in joined or f"_{d}" in joined), "tp")
        ws = ws_by_domain[domain]
    else:
        return "local", 1, "local"
    if ws <= 1:
        return "local", 1, "local"
    if soc_arch == "A5":
        placement: RankPlacement = "ub_ccu_intramachine" if ws <= dies_per_node else ("urma_cross_supernode" if abi_id == "aclnnMegaMoe" else "ub_aicpu_supernode")
    elif soc_arch == "A3":
        placement = "hccs_single_node" if ws <= dies_per_node else "hccs_supernode_a3"
    else:
        placement = "hccs_single_node" if ws <= dies_per_node else "a2_switched_multinode"
    return domain, ws, placement


def _project_megamoe_ports(
    soc_arch: SocArch, qp: _QuantProfile, geom: ResolvedLayerGeometry, m: int, ws: int, act_kind: str,
) -> tuple[tuple[OperandPortSig, ...], tuple[OperandPortSig, ...], int]:
    experts = max(1, geom.num_routed_experts)
    per_rank = max(1, experts // max(1, ws))
    h_dim = geom.hidden_size
    e_inter = geom.moe_intermediate_size or geom.intermediate_size or _DEFAULT_MOE_INTER
    top_k = max(1, geom.num_experts_per_tok)
    w1_hidden = e_inter * (1 if act_kind == "gelu" else _GATED_DIVISOR)
    x_dt = (qp.y_dtype if qp.y_dtype in _FP_DENSE_DTYPES else "bf16") if qp.x_dtype in _INT_WEIGHT_DTYPES else qp.x_dtype
    x_q = "dense" if x_dt in _FP_DENSE_DTYPES else qp.x_qmode
    x_gs, x_sc = (() if x_q == "dense" else qp.x_group), ("none" if x_q == "dense" else qp.x_scale)
    w1_s, w2_s = (), ()
    if soc_arch == "A5":
        w1_sh: tuple[int, ...] = (per_rank, w1_hidden, h_dim)
        w2_sh: tuple[int, ...] = (per_rank, h_dim, e_inter)
        if qp.w_dtype in _MXFP_DTYPES:
            dqm = _MEGAMOE_DISPATCH_MXFP if x_dt == "bf16" else _MEGAMOE_DISPATCH_PASSTHROUGH
            w1_s = (per_rank, w1_hidden, (h_dim + _MEGAMOE_MX_SCALE_ALIGN - 1) // _MEGAMOE_MX_SCALE_ALIGN, _MEGAMOE_MX_SCALE_TRAILING)
            w2_s = (per_rank, h_dim, (e_inter + _MEGAMOE_MX_SCALE_ALIGN - 1) // _MEGAMOE_MX_SCALE_ALIGN, _MEGAMOE_MX_SCALE_TRAILING)
        else:
            dqm = _MEGAMOE_DISPATCH_PASSTHROUGH
    else:
        w1_sh, w2_sh = (h_dim, w1_hidden), (e_inter, h_dim)
        dqm = _MEGAMOE_DISPATCH_INT8 if qp.w_dtype in _INT_WEIGHT_DTYPES else _MEGAMOE_DISPATCH_PASSTHROUGH
    operands = (
        _port("context", "int32", (1,), quant_mode="none"),
        _port("x", x_dt, (m, h_dim), quant_mode=x_q, group_shape=x_gs, scale_dtype=x_sc),
        _port("topk_ids", "int32", (m, top_k), quant_mode="none"),
        _port("topk_weights", "fp32", (m, top_k)),
        _port("weight1", qp.w_dtype, w1_sh, layout=qp.w_layout, quant_mode=qp.w_qmode, group_shape=qp.w_group, scale_dtype=qp.w_scale, scale_shape=w1_s),
        _port("weight2", qp.w_dtype, w2_sh, layout=qp.w_layout, quant_mode=qp.w_qmode, group_shape=qp.w_group, scale_dtype=qp.w_scale, scale_shape=w2_s),
    )
    outputs = (
        _port("y", qp.y_dtype if qp.y_dtype in _FP_DENSE_DTYPES else x_dt, (m, h_dim)),
        _port("expert_token_nums", "int32", (per_rank,), quant_mode="none"),
    )
    return operands, outputs, dqm


def _materialize_declarative_ports(
    abi_id: str,
    primary: OpSpec | None,
    qp: _QuantProfile,
    geom: ResolvedLayerGeometry,
    m: int,
    k: int,
    ws: int,
    kv_cache_dtype: str,
) -> tuple[tuple[OperandPortSig, ...], tuple[OperandPortSig, ...], str, bool, MlaVariantKind]:
    in_specs, out_specs, spec_act, spec_mul, mla_var = _DECLARATIVE_PORT_SPECS[abi_id]
    hidden = geom.hidden_size or k
    h = k if primary is not None and len(primary.local_shape or ()) == _RANK_2D else hidden
    experts = max(1, geom.num_routed_experts)
    top_k = max(1, geom.num_experts_per_tok)
    per_r = max(1, experts // max(1, ws))
    cap = m * max(1, ws) * min(per_r, top_k)
    q_heads = max(1, geom.local_q_heads or geom.num_heads)
    kv_heads = max(1, geom.local_kv_heads or geom.num_kv_heads)
    head_dim = geom.head_dim or _DEFAULT_LINEAR_HEAD_DIM
    d_mla = geom.kv_lora_rank or head_dim
    ql, kvl = geom.q_lora_rank or head_dim, geom.kv_lora_rank or head_dim
    nope, rope = geom.qk_nope_head_dim or head_dim, geom.qk_rope_head_dim or _DEFAULT_LINEAR_HEAD_DIM
    shapes: dict[str, tuple[int, ...]] = {
        "mh": (m, h), "h": (h,), "m": (m,), "m_half": (m, max(1, h // _GATED_DIVISOR)),
        "m_e": (m, experts), "m_k": (m, top_k),
        "mk_h": (m * top_k, h), "mk": (m * top_k,),
        "m_hid": (m, hidden), "cap_h": (cap, hidden), "cap": (cap,),
        "per_r": (per_r,), "ws": (ws,), "one": (1,), "bt": (1, 1),
        "mla_q": (m, q_heads, d_mla), "mla_kv": (1, kv_heads, d_mla),
        "mp_dq": (hidden, ql), "mp_uq": (ql, q_heads * (nope + rope)),
        "mp_uk": (q_heads, nope, kvl), "mp_dkv": (hidden, kvl + rope),
        "ql": (ql,), "kvl": (kvl,), "m_ql": (m, ql), "m_rp": (m, rope),
        "mp_kvc": (1, 1, 1, kvl), "mp_krc": (1, 1, 1, rope),
        "mp_qo": (m, q_heads, kvl), "mp_qro": (m, q_heads, rope),
    }
    dtypes = {
        "x": qp.x_dtype, "w": qp.w_dtype, "y": qp.y_dtype, "kv": kv_cache_dtype,
        "q_norm": qp.x_dtype if qp.x_qmode != "dense" else "bf16",
        "mp_sc": "fp8_e8m0" if qp.x_qmode == "mx_fp8" else "fp32",
    }
    qmap = {"x_q": (qp.x_qmode, qp.x_group, qp.x_scale), "w_q": (qp.w_qmode, qp.w_group, qp.w_scale)}
    ins = tuple(
        _port(
            role, dtypes.get(dt_k, dt_k), shapes[sh_k], layout=lay_k,  # type: ignore[arg-type]
            quant_mode=qmap[qm_k][0] if qm_k in qmap else qm_k,
            group_shape=qmap[qm_k][1] if qm_k in qmap else (),
            scale_dtype=qmap[qm_k][2] if qm_k in qmap else "none",
        )
        for role, dt_k, sh_k, qm_k, lay_k in in_specs
    )
    outs = tuple(_port(role, dtypes.get(dt_k, dt_k), shapes[sh_k]) for role, dt_k, sh_k in out_specs)
    eff_mla: MlaVariantKind = mla_var if (mla_var == "none" or geom.kv_lora_rank > 0 or abi_id in _MLA_PROLOG_ABIS) else "none"
    return ins, outs, spec_act, spec_mul, eff_mla


def _project_boundary_ports(
    abi_id: str,
    *,
    soc_arch: SocArch,
    primary: OpSpec | None,
    target_ops: Sequence[OpSpec],
    qp: _QuantProfile,
    geom: ResolvedLayerGeometry,
    mnk: tuple[int, int, int],
    ws: int,
    has_bias: bool,
    act_kind: str,
    hidden_act: str,
    kv_cache_dtype: str,
    scenario: Any,
) -> tuple[str, tuple[OperandPortSig, ...], tuple[OperandPortSig, ...], str, bool, int, MlaVariantKind]:
    """Declarative multi-operand/output port projection grounded in ``TensorPrecisionABI`` & geometry."""
    m, n, k = mnk
    dqm = DEFAULT_DISPATCH_QUANT_UNSET
    if abi_id in (_AGMM_ABIS | _MMRS_ABIS | _DENSE_MM_ABIS | _GROUPED_MM_ABIS):
        r_a, r_b = ("x", "w") if abi_id in _GROUPED_MM_ABIS else ("x1", "x2")
        if abi_id in _AGMM_ABIS:
            m_in = m // ws if (ws > 1 and m % ws == 0) else m
            m_out = m_in * ws
        elif abi_id in _MMRS_ABIS:
            m_in, m_out = m, (max(1, m // ws) if ws > 1 else m)
        else:
            m_in, m_out = m, m
        ins = (
            _port(r_a, qp.x_dtype, (m_in, k), quant_mode=qp.x_qmode, group_shape=qp.x_group, scale_dtype=qp.x_scale),
            _port(r_b, qp.w_dtype, (k, n), layout=qp.w_layout, quant_mode=qp.w_qmode, group_shape=qp.w_group, scale_dtype=qp.w_scale),
        )
        return abi_id, ins, (_port("y", qp.y_dtype, (m_out, n)),), act_kind, False, dqm, "none"

    if abi_id in _GMM_SWIGLU_V2_ABIS or abi_id == "aclnnGroupedMatmulSwigluQuant":
        is_mx = qp.w_qmode in {"mx_fp8", "mx_fp4"}
        y_dt, ys_dt = ("fp8_e4m3fn", "fp8_e8m0") if is_mx else ("int8", "fp32")
        in_list = [
            _port("x", qp.x_dtype, (m, k), quant_mode=qp.x_qmode, group_shape=qp.x_group, scale_dtype=qp.x_scale),
            _port("w" if abi_id in _GMM_SWIGLU_V2_ABIS else "weight", qp.w_dtype, (k, n), layout=qp.w_layout, quant_mode=qp.w_qmode, group_shape=qp.w_group, scale_dtype=qp.w_scale),
        ]
        if abi_id == "aclnnGroupedMatmulSwigluQuant":
            if has_bias:
                in_list.append(_port("bias", "fp32", (n,)))
            ws_dt, ws_qm = ("uint64", "none") if qp.w_dtype == "int4" else ("fp32", "dense")
            in_list.extend((
                _port("weight_scale", ws_dt, (n,), quant_mode=ws_qm),
                _port("x_scale", "fp32", (m,)),
                _port("group_list", "int64", (max(1, max(1, geom.num_routed_experts) // max(1, geom.ep)),), quant_mode="none"),
            ))
        outs = (_port("y", y_dt, (m, max(1, n // _GATED_DIVISOR))), _port("y_scale", ys_dt, (m,)))
        return abi_id, tuple(in_list), outs, "swiglu", True, dqm, "none"

    if abi_id == "aclnnSwiGluQuant":
        in_p = [_port("x", qp.x_dtype, (m, k))]
        if any(bool(dict(op.metadata).get("group_index")) for op in target_ops):
            in_p.append(_port("group_index", "int32", (m,), quant_mode="none"))
        return abi_id, tuple(in_p), (_port("y", "int8", (m, max(1, k // _GATED_DIVISOR))), _port("scale", "fp32", (m,))), "swiglu", True, dqm, "none"

    if abi_id == "aclnnMegaMoe":
        eff_act = _ACT_NORM_MAP.get(act_kind if act_kind != "none" else hidden_act, "swiglu")
        ins, outs, dqm = _project_megamoe_ports(soc_arch, qp, geom, m, ws, eff_act)
        return abi_id, ins, outs, eff_act, (eff_act != "gelu"), dqm, "none"

    if abi_id == _DISPATCH_V2_ABI:
        if primary is None:
            raise ModelingError("abi_dispatch_v2_requires_target_op")
        ins, outs, dqm = project_native_dispatch_ports(primary, geom=geom, world_size=ws, soc_arch=soc_arch)
        return "moe_decode_dispatch", ins, outs, "none", False, dqm, "none"

    if abi_id in _NATIVE_GDN_ABIS:
        contract = _build_native_gdn_contract(abi_id, primary, geom, scenario, soc_arch)
        gdn_motif, ins, outs = project_native_gdn_ports(contract, abi_id=abi_id)
        return gdn_motif, ins, outs, "none", False, dqm, "none"

    if abi_id in _DECLARATIVE_PORT_SPECS:
        ins, outs, spec_act, spec_mul, mla_var = _materialize_declarative_ports(abi_id, primary, qp, geom, m, k, ws, kv_cache_dtype)
        return abi_id, ins, outs, spec_act, spec_mul, dqm, mla_var

    if abi_id in _STANDALONE_COMM_ABIS:
        in_sh = (m, k)
        if abi_id == "hcom_allGather":
            out_sh = (m * ws, k)
        elif abi_id == "hcom_reduceScatter":
            in_sh = (m * ws if m % ws != 0 else m, k)
            out_sh = (in_sh[0] // ws, k)
        else:
            out_sh = in_sh
        return abi_id, (_port("x", qp.x_dtype, in_sh),), (_port("y", qp.x_dtype, out_sh),), "none", False, dqm, "none"

    if primary is not None:
        return abi_id, (_build_port_sig(primary, role="x"),), (_build_port_sig(target_ops[-1] if target_ops else primary, role="y"),), act_kind, (act_kind != "none"), dqm, "none"
    return abi_id, (_port("x", "bf16", (1,)),), (_port("y", "bf16", (1,)),), "none", False, dqm, "none"


def build_abi_query_key_for_boundary(
    *, soc_arch: SocArch, sku_id: str, stack_version: str, abi_id: str,
    target_ops: Sequence[OpSpec], scenario: Any, pr_track: StackTrack, enabled_passes: frozenset[str],
) -> AbiQueryKey:
    """Single-source multi-operand ``AbiQueryKey`` projector shared by attribution and framework admission."""
    primary: OpSpec | None = None
    if target_ops:
        if abi_id in (_AGMM_ABIS | _MMRS_ABIS | _DENSE_MM_ABIS | _GROUPED_MM_ABIS | _GMM_SWIGLU_V2_ABIS | {"aclnnGroupedMatmulSwigluQuant", "aclnnMegaMoe"}):
            primary = next((op for op in target_ops if op.family in _MATMUL_OP_FAMILIES), target_ops[0])
        elif abi_id == _DISPATCH_V2_ABI:
            primary = next(
                (
                    op for op in target_ops
                    if op.family in _DISPATCH_OP_FAMILIES
                    or bool(dict(op.metadata).get("mc2_phase"))
                    or bool(dict(op.metadata).get("row_layout"))
                    or "moe_dispatch" in (dict(op.metadata).get("semantic_effects") or ())
                ),
                target_ops[0],
            )
        elif abi_id in _NATIVE_GDN_ABIS:
            primary = next(
                (
                    op for op in target_ops
                    if op.family in _GDN_OP_FAMILIES
                    or str(dict(op.metadata).get("operation") or "").startswith("gdn_")
                ),
                target_ops[0],
            )
        else:
            primary = target_ops[0]

    qp = _resolve_quant_profile(primary)
    geom = _resolve_boundary_geometry(primary, scenario)
    mnk = _op_mnk(primary, geom)
    comm_group_id, ws, placement = _resolve_comm_domain(abi_id, target_ops, geom, _dies_per_node(scenario), soc_arch)
    raw_scope = str(dict(primary.metadata).get("model_scope") or "").strip().lower() if primary is not None else ""
    model_scope: ModelScope = "draft" if (primary is not None and (raw_scope == "draft" or ".draft." in primary.op_id)) else "target"
    has_bias = any(bool(dict(op.metadata).get("has_bias")) for op in target_ops)
    has_active_mask = any(bool(dict(op.metadata).get("has_active_mask")) for op in target_ops)
    raw_act = next((str(dict(op.metadata).get("activation") or "").strip().lower() for op in target_ops if dict(op.metadata).get("activation")), "none") or "none"
    kv_cache_dtype = _resolve_kv_cache_dtype(scenario, geom.layer_index)
    hidden_act = _layer_activation(scenario, geom.layer_index)

    graph_motif, operands, outputs, eff_act, is_act_and_mul, dqm, mla_var = _project_boundary_ports(
        abi_id,
        soc_arch=soc_arch,
        primary=primary,
        target_ops=target_ops,
        qp=qp,
        geom=geom,
        mnk=mnk,
        ws=ws,
        has_bias=has_bias,
        act_kind=raw_act,
        hidden_act=hidden_act,
        kv_cache_dtype=kv_cache_dtype,
        scenario=scenario,
    )
    is_moe, is_mla = abi_id in _MOE_META_ABIS, (mla_var != "none" or abi_id == "aclnnFlashMla")
    return AbiQueryKey(
        soc_arch=soc_arch, sku_id=sku_id, abi_id=abi_id, graph_motif=graph_motif, model_scope=model_scope,
        draft_quant_mode="none", pr_track=pr_track, operands=operands, outputs=outputs,
        rank_placement=placement, world_size=ws, comm_group_id=comm_group_id, comm_domain_width=ws,
        comm_dtype=operands[0].dtype if ws > 1 and operands else "none", reduction_kind="none",
        activation_kind=eff_act, activation_params=(), has_bias=has_bias, has_active_mask=has_active_mask,
        dispatch_quant_mode=dqm, shared_experts_per_rank=geom.num_shared_experts if is_moe else 0,
        top_k=geom.num_experts_per_tok if is_moe else 0, moe_expert_num=geom.num_routed_experts if is_moe else 0,
        qk_rope_head_dim=geom.qk_rope_head_dim if is_mla else 0, mla_variant=mla_var, sfa_dcp_active=False,
        pcp_size=geom.pcp, kv_cache_dtype=kv_cache_dtype if is_mla else "none",
        has_kpool_indexer=False, dcp_size=geom.dcp, is_act_and_mul=is_act_and_mul,
        enabled_stack_passes=enabled_passes, stack_or_cann_version=stack_version,
    )


def _edit_symbol_and_kind(stage_id: str, edit: Edit, target_ops: Sequence[OpSpec]) -> tuple[str, AttributionStepKind, str]:
    op = edit.operation
    if isinstance(op, FuseRegion):
        abi_id = op.kernel_boundaries[0].abi_id if op.kernel_boundaries else (op.lowering_id or "fused_region")
        return abi_id, "abi_verify", f"stage={stage_id}:edit={edit.edit_id}:tier={op.fusion_tier}"
    if isinstance(op, SelectTemplate):
        return op.template_id, "abi_verify", f"stage={stage_id}:edit={edit.edit_id}:tier={op.tier}"
    if isinstance(op, _SHIPPING_TUNE_OPCODES):
        return (_primary_shipping_symbol(target_ops) or type(op).__name__), "shipping_schedule_tune", f"stage={stage_id}:edit={edit.edit_id}:opcode={type(op).__name__}"
    return (_primary_shipping_symbol(target_ops) or edit.edit_id), "shipping_schedule_tune", f"stage={stage_id}:edit={edit.edit_id}"


def _split_gain_conservatively(total_ns: int, weights: Sequence[float]) -> tuple[int, ...]:
    """Deterministically partition ``total_ns`` across ``len(weights)`` edits summing exactly to ``total_ns``."""
    count = len(weights)
    if count <= 1:
        return (total_ns,) if count == 1 else ()
    clean_w = [max(0.0, float(w)) for w in weights]
    sum_w = sum(clean_w)
    eff_w = clean_w if sum_w > 0.0 else [1.0] * count
    if sum_w > 0.0 and any(w == 0.0 for w in eff_w):
        floor_w = min(w for w in eff_w if w > 0.0)
        eff_w = [w if w > 0.0 else floor_w for w in eff_w]
    denom = sum(eff_w)
    raw = [total_ns * (w / denom) for w in eff_w]
    shares = [int(v) for v in raw]
    for idx in sorted(range(count), key=lambda i: (-(raw[i] - shares[i]), -eff_w[i], i))[: total_ns - sum(shares)]:
        shares[idx] += 1
    return tuple(shares)


def _attribute_single_provenance_step(
    *, tstep: TelescopeStepProtocol, marginal_ns: int, step_before_ns: int, soc_arch: SocArch,
    sku_id: str, stack_version: str, ship_scenario: Any, ops_by_id: Mapping[str, OpSpec],
    isolated_ms_by_op: Mapping[str, float], shipping_bindings: tuple[KernelBinding, ...],
    shipping_symbols: frozenset[str], eff_track: StackTrack, enabled_passes: frozenset[str],
    manifest_bindings: tuple[ManifestBinding, ...], abi_registry: ProbedAbiRegistry,
) -> list[EngineeringAttributionRecord]:
    """Attribute one positive-gain telescope step strictly from its direct provenance (zero ``ship_ops[:1]``)."""
    stage_id = str(tstep.stage_id)
    winning_edits: tuple[Edit, ...] = tuple(getattr(tstep, "winning_edits", ()) or ())
    winning_op_ids: tuple[str, ...] = tuple(str(x) for x in (getattr(tstep, "winning_op_ids", ()) or ()) if str(x))
    winning_occ = str(getattr(tstep, "winning_occurrence", "") or "").strip()
    winning_abi_id = str(getattr(tstep, "winning_abi_id", "") or "").strip()
    transition_kind = str(getattr(tstep, "transition_kind", "") or "").strip()

    def _emit(rid: str, gain_ns: int, after_ns: int, abi_id: str, skind: AttributionStepKind, ops: tuple[OpSpec, ...], det: str) -> EngineeringAttributionRecord:
        query = build_abi_query_key_for_boundary(
            soc_arch=soc_arch, sku_id=sku_id, stack_version=stack_version, abi_id=abi_id,
            target_ops=ops, scenario=ship_scenario, pr_track=eff_track, enabled_passes=enabled_passes,
        )
        cat, qtext, cdet = _classify_step(
            WitnessAttributionStep(rid, after_ns + gain_ns, after_ns, query, skind, det),
            abi_registry=abi_registry, shipping_bindings=shipping_bindings,
            shipping_symbols=shipping_symbols, manifest_bindings=manifest_bindings,
        )
        return EngineeringAttributionRecord(rid, cat, gain_ns, qtext, cdet)

    if winning_edits:
        weights = [sum(isolated_ms_by_op.get(oid, 0.0) for oid in _op_ids_from_edit(e)) for e in winning_edits]
        shares = _split_gain_conservatively(marginal_ns, weights)
        cur_ns, out, multi = step_before_ns, [], len(winning_edits) > 1
        for edit, share in zip(winning_edits, shares, strict=True):
            if share <= 0:
                continue
            cur_ns -= share
            e_ops = tuple(ops_by_id[oid] for oid in _op_ids_from_edit(edit) if oid in ops_by_id)
            abi_id, skind, det = _edit_symbol_and_kind(stage_id, edit, e_ops)
            out.append(_emit(f"{stage_id}:{edit.edit_id}" if multi else stage_id, share, cur_ns, abi_id, skind, e_ops, det))
        return out

    occ_ids = winning_op_ids or ((winning_occ,) if winning_occ else ())
    direct_ops = tuple(ops_by_id[oid] for oid in occ_ids if oid in ops_by_id)
    if winning_abi_id:
        det = f"stage={stage_id}:kind={transition_kind or 'direct_abi'}:occ={winning_occ or (occ_ids[0] if occ_ids else '')}"
        return [_emit(stage_id, marginal_ns, step_before_ns - marginal_ns, winning_abi_id, "abi_verify", direct_ops, det)]
    if direct_ops:
        sym = _primary_shipping_symbol(direct_ops)
        if sym:
            det = f"stage={stage_id}:kind={transition_kind or 'direct_op'}:occ={winning_occ or direct_ops[0].op_id}"
            return [_emit(stage_id, marginal_ns, step_before_ns - marginal_ns, sym, "shipping_schedule_tune", direct_ops, det)]
    return [EngineeringAttributionRecord(stage_id, "unresolved", marginal_ns, "", f"missing_stage_provenance:stage={stage_id}:kind={transition_kind or 'none'}")]


def attribute_ladder_witness_gains(
    *, ordered_telescope: Sequence[TelescopeStepProtocol], ship_scenario: Any, resolved_scenario: Any,
    mainline_step: StepEvaluation, framework_plan: RewritePlan, dsl_plan: RewritePlan,
    t_sim_ns: int, u_fused_ns: int, abi_registry: ProbedAbiRegistry,
) -> tuple[EngineeringAttributionRecord, ...]:
    """Build post-hoc read-only ``EngineeringAttributionRecord``s for ``solve_five_level_ladder``."""
    del framework_plan, dsl_plan
    t_val = _require_nonneg_int(t_sim_ns, "ladder_attribution_t_sim_ns_invalid")
    u_val = _require_nonneg_int(u_fused_ns, "ladder_attribution_u_fused_ns_invalid")
    if u_val > t_val:
        raise ModelingError(f"attribution_bounds_inverted:u_fused_ns={u_val}>t_sim_ns={t_val}")
    if not isinstance(abi_registry, ProbedAbiRegistry):
        raise ModelingError("attribution_registry_invalid")
    frozen_telescope = tuple(ordered_telescope)
    validated_after_ns: list[int] = []
    for tstep in frozen_telescope:
        _require_nonneg_int(tstep.before_ns, "ladder_attribution_before_ns_invalid")
        after_ns = _require_nonneg_int(tstep.after_ns, "ladder_attribution_after_ns_invalid")
        if after_ns < u_val:
            raise ModelingError(f"attribution_step_below_u_fused:{tstep.stage_id}:after={after_ns}<u_fused={u_val}")
        validated_after_ns.append(after_ns)
    if t_val == u_val:
        return ()

    soc_arch, sku_id = _resolve_soc_arch_and_sku(ship_scenario)
    ops_by_id: dict[str, OpSpec] = {}
    shipping_bindings: tuple[KernelBinding, ...] = ()
    shipping_symbols: frozenset[str] = frozenset()
    eff_track: StackTrack = "shipping"
    enabled_passes: frozenset[str] = frozenset()
    manifest_bindings: tuple[ManifestBinding, ...] = ()
    stack_version = UNKNOWN_SNAPSHOT_VERSION
    isolated_ms_by_op: dict[str, float] = {}
    if soc_arch is not None:
        ship_ops, resolved_ops = _collect_scenario_ops(ship_scenario), _collect_scenario_ops(resolved_scenario)
        ops_by_id = {op.op_id: op for op in (*ship_ops, *resolved_ops)}
        shipping_bindings = _collect_shipping_bindings(mainline_step, ship_ops)
        shipping_symbols = _extract_shipping_symbols(shipping_bindings)
        eff_track, enabled_passes, manifest_bindings = _extract_lowering_context(ship_scenario)
        if soc_arch in abi_registry.archs:
            stack_version = abi_registry.get_snapshot(soc_arch).stack_or_cann_version
        for row in mainline_step.operators:
            isolated_ms_by_op[row.occurrence.op_id] = isolated_ms_by_op.get(row.occurrence.op_id, 0.0) + max(0.0, float(row.isolated_ms or 0.0))

    records: list[EngineeringAttributionRecord] = []
    waterline_ns = t_val
    for tstep, after_ns in zip(frozen_telescope, validated_after_ns, strict=True):
        prev_waterline = waterline_ns
        marginal_ns = max(0, prev_waterline - after_ns)
        waterline_ns = min(waterline_ns, after_ns)
        if marginal_ns == 0:
            continue
        if soc_arch is None:
            records.append(EngineeringAttributionRecord(str(tstep.stage_id), "unresolved", marginal_ns, "", f"non_ascend_arch_unprobed:{sku_id}"))
            continue
        records.extend(
            _attribute_single_provenance_step(
                tstep=tstep, marginal_ns=marginal_ns, step_before_ns=prev_waterline, soc_arch=soc_arch,
                sku_id=sku_id, stack_version=stack_version, ship_scenario=ship_scenario, ops_by_id=ops_by_id,
                isolated_ms_by_op=isolated_ms_by_op, shipping_bindings=shipping_bindings, shipping_symbols=shipping_symbols,
                eff_track=eff_track, enabled_passes=enabled_passes, manifest_bindings=manifest_bindings, abi_registry=abi_registry,
            )
        )

    if waterline_ns > u_val:
        tail_det = f"non_ascend_arch_unprobed_tail:{sku_id}" if soc_arch is None else f"incomplete_telescope_tail:waterline={waterline_ns}:u_fused={u_val}"
        records.append(EngineeringAttributionRecord(UNRESOLVED_LADDER_TAIL_REGION_ID, "unresolved", waterline_ns - u_val, "", tail_det))
    delta_ns = verify_attribution_conservation(records, t_sim_ns=t_val, u_fused_ns=u_val)
    if delta_ns != 0:
        raise ModelingError(f"attribution_conservation_violated:delta_ns={delta_ns}")
    return tuple(records)
