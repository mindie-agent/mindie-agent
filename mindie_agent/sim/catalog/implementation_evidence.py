# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Authoritative (family, recipe) birth-certificate registry and native counterparts.

[Role]
  Resolve every semantic operator to a typed ``OperatorRecipeSpec`` carrying its
  ``block``, ``submodule``, ``backend_stack``, ``native_kinds``, ``readiness``,
  and ``source_ref``, and expose native implementation candidates without
  fabricating execution claims or observed timings.

[Invariants]
  * Every AST-declared ``family`` in ``mindie_sim`` resolves through ONE closed
    registry with ``block`` in ``VALID_BLOCKS``, non-banned ``submodule``
    (``"Other"`` is forbidden), ``backend_stack`` in ``VALID_BACKEND_STACKS``,
    ``readiness`` in ``VALID_READINESS``, and non-empty ``source_ref``.
  * Every executed operator resolves to non-empty ``native_kinds``; pure
    zero-kernel sync/layout views are tagged ``backend_stack="view_reshape"``.
  * A counterpart is neither kernel selection nor occurrence evidence; only an
    explicit selection fact promotes a candidate to ``selected=True``.

[Timeouts & Locks]
  Constant per-operator dictionary lookup; no I/O, device access or locks.

[Side-Effect Policy]
  Pure immutable metadata; no profiler, capture or device dependency.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Protocol, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.sim.ir.bindings import is_empty_canonical_default
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_sparse_field
from mindie_agent.sim.schema.structure_contracts import predicted_contract, typed_values
from mindie_agent.sim.schema.structure_native import (
    MIXED_QUANT_NATIVE_KIND,
    Contract,
    StructureOperator,
    WireFields,
    WireMap,
    WireValue,
    shared_kv_native_name,
    wire_array,
    wire_field,
    wire_map,
    wire_text,
    wire_truth,
)
from mindie_agent.sim.schema.structure_values.layouts import EMPTY_VALUE_CONTEXT, ValueContext

VALID_BLOCKS = frozenset({"embedding", "attention", "ffn", "logits", "spec_verify"})
VALID_BACKEND_STACKS = frozenset({
    CANN_CALL_NAMESPACE, "tilelang", "triton", "torch_npu", "hccl", "mc2", "view_reshape", "unmodeled",
})
VALID_READINESS = frozenset({"existing", "framework_enable", "new_kernel_required", "unmodeled"})
BANNED_SUBMODULES = frozenset({"", "other", "unknown", "none", "n/a", "misc"})


_CONTRACT_NATIVE = frozenset({
    "native_tensor_abi", "gated_norm_active_rows", "attention_active_qkv",
    "sparse_attention_active", "kv_cache_store_active_elements",
    "dynamic_quant_active", "add_rmsnorm_dynamic_quant_active", "rmsnorm_mxquant_active",
    "layernorm_active", "transpose_batchmatmul_active",
    "attention_paged_mla_qk_rope",
})
_NATIVE_CONTRACT = frozenset({
    "ChunkGatedDeltaRuleFwdPrepare", "ChunkFwdH", "ChunkFwdO", "CausalConv1d",
    "DynamicMxQuant", "AddRmsNormDynamicMxQuant",
})
_QUANT_ACT_FORMATS = frozenset({"int8", "fp8_e4m3", "fp8_e5m2"})
_WEIGHT_ONLY_QUANT_FORMATS = frozenset({"int4", "w4a8", "mxfp4", "fp4", "fp4_e2m1", "int8"})
_ZERO_KERNEL_FAMILIES = frozenset({
    "barrier", "event", "release", "tensor_view", "attention_metadata",
})
_MATMUL_FAMILIES = frozenset({
    "gemm", "grouped_gemm", "qkv_projection", "o_projection", "output_projection",
    "gate_projection", "gate_up_projection", "down_projection", "projection",
    "index_projection", "router", "logits", "vision_projector",
})
_PRESERVE_DIGIT_SUFFIX = re.compile(
    r"(?:1d|2d|3d|fp32|fp16|bf16|int8|int4|v2|v3|v4|top2|arch35|arch22|p2p|mc2|c2|h2d|d2h|k2)$"
)
_INDEXED_SUFFIX = re.compile(r"(?:_seg\d+|_chunk\d+|_stage\d+|_t\d+|_\d+|\d+)$")
# Polymorphic umbrella families whose kernel identity is determined strictly by
# recipe (or explicit contract/attention_tensor_view): unknown recipes MUST NOT
# silently fabricate a generic family default like ``("Add", "Mul")`` or FIA.
_RECIPE_REQUIRED_FAMILIES = frozenset({"elementwise", "attention"})


@dataclass(frozen=True, slots=True)
class SourceEvidenceSpec:
    """Display citation for an upstream implementation."""

    reference: str


ASCEND_CALLER_REPOSITORY = SourceEvidenceSpec('vllm-ascend')
ASCEND_CALLER_UPSTREAM = SourceEvidenceSpec('vllm-project/vllm-ascend')
ENGINE_CALLER_UPSTREAM = SourceEvidenceSpec('vllm-project/vllm')
SOURCE_ATTENTION_ATTENTION_C8_MXFP_PY_630_688_731_903 = SourceEvidenceSpec('vllm_ascend/attention/attention_c8_mxfp.py:630,688,731,903')
SOURCE_ATTENTION_ATTENTION_V1_PY_1497_1605_1760_1840 = SourceEvidenceSpec('vllm_ascend/attention/attention_v1.py:1497,1605,1760,1840')
SOURCE_ATTENTION_CONTEXT_PARALLEL_PCP_MANAGER = SourceEvidenceSpec('vllm_ascend.attention.context_parallel.pcp_manager')
SOURCE_ATTENTION_DSA_V41_PY_692_705_802 = SourceEvidenceSpec('vllm_ascend/attention/dsa_v41.py:692-705,802')
SOURCE_ATTENTION_MLA_V1_PY_1090_1110_3021_3500 = SourceEvidenceSpec('vllm_ascend/attention/mla_v1.py:1090-1110,3021,3500')
SOURCE_MINDIE_SIM_STACKS_MANIFEST_JSON = SourceEvidenceSpec('mindie_sim/stacks/vllm_ascend/manifest.json')
SOURCE_MODELS_COMMON_OPS_SEQUENCE_PARALLEL_PY = SourceEvidenceSpec('vllm_ascend/models/common/ops/sequence_parallel.py')
SOURCE_MODELS_COMMON_OPS_SEQUENCE_PARALLEL_PY_CALLER = SourceEvidenceSpec('vllm/models/common/ops/sequence_parallel.py')
SOURCE_MODELS_DEEPSEEK_V4_MODEL_PY = SourceEvidenceSpec('vllm_ascend/models/deepseek_v4/model.py')
SOURCE_MODELS_KIMI_K3_PAIRED_SFA_CACHE_PY = SourceEvidenceSpec('vllm_ascend/models/kimi_k3/paired_sfa_cache.py')
SOURCE_MODELS_KIMI_K3_PY = SourceEvidenceSpec('vllm_ascend/models/kimi_k3.py')
SOURCE_MODEL_EXECUTOR_LAYERS_LAYERNORM_PY = SourceEvidenceSpec('vllm/model_executor/layers/layernorm.py')
SOURCE_MODEL_EXECUTOR_MODELS_QWEN3_5_PY = SourceEvidenceSpec('vllm/model_executor/models/qwen3_5.py')
SOURCE_OPS_FUSED_MOE_ROUTED_EXPERTS_PY_122_180 = SourceEvidenceSpec('vllm_ascend/ops/fused_moe/routed_experts.py:122,180')
SOURCE_OPS_FUSED_MOE_ROUTER_FUSED_TOPK_ROUTER_PY_122_224 = SourceEvidenceSpec('vllm_ascend/ops/fused_moe/router/fused_topk_router.py:122,224')
SOURCE_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY = SourceEvidenceSpec('vllm_ascend/ops/fused_moe/token_dispatcher.py')
SOURCE_OPS_GDN_PY_59_65_825_946 = SourceEvidenceSpec('vllm_ascend/ops/gdn.py:59-65,825-946')
SOURCE_OPS_KDA_PY_28_55 = SourceEvidenceSpec('vllm_ascend/ops/kda.py:28-55')
SOURCE_OPS_KIMI_KDA_PY_194_202_570_596_677_689 = SourceEvidenceSpec('vllm_ascend/ops/kimi_kda.py:194-202,570-596,677-689')
SOURCE_OPS_TRITON_QWEN4_EXP_HC_PY = SourceEvidenceSpec('vllm_ascend/ops/triton/qwen4_exp/hc.py')
SOURCE_SPEC_DECODE_MTP_PROPOSER = SourceEvidenceSpec('vllm_ascend.spec_decode.mtp_proposer')


_KV_HANDOFF_CALLER = SourceRef("vllm-ascend", "", "vllm_ascend/kv_connector/mooncake.py", "")
GAMMA_SOURCE = SourceRef(
    repository="vllm-ascend", revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="vllm_ascend/ops/layernorm.py",
    source_sha256="3782d77a4d1a5493121ee51c676b455304ccfdcd1abccbe58b45f5d4ad861a1e",
).to_declaration("gamma_shift")


@dataclass(frozen=True)
class OperatorRecipeSpec:
    """Closed birth certificate for one ``(family, recipe)`` primitive."""

    block: str
    submodule: str
    backend_stack: str
    native_kinds: tuple[str, ...]
    readiness: str
    source_ref: str
    conditions: tuple[tuple[str, WireValue], ...] = ()
    is_variant_set: bool = False

    def __post_init__(self) -> None:
        if self.block not in VALID_BLOCKS:
            raise ValueError(f"invalid_operator_block:{self.block}")
        if str(self.submodule or "").strip().lower() in BANNED_SUBMODULES:
            raise ValueError(f"banned_operator_submodule:{self.submodule}")
        if self.backend_stack not in VALID_BACKEND_STACKS:
            raise ValueError(f"invalid_backend_stack:{self.backend_stack}")
        if self.readiness not in VALID_READINESS:
            raise ValueError(f"invalid_readiness:{self.readiness}")
        if not str(self.source_ref or "").strip():
            raise ValueError("empty_source_ref")
        if self.backend_stack not in {"view_reshape", "unmodeled"} and not self.native_kinds:
            raise ValueError(f"empty_native_kinds_for_executed_op:{self.submodule}")


def _s(block: str, submodule: str, stack: str, kinds: tuple[str, ...],
       source_ref: str, readiness: str,
       conditions: tuple[tuple[str, WireValue], ...] = (),
       *, is_variant_set: bool = False) -> OperatorRecipeSpec:
    return OperatorRecipeSpec(
        block, submodule, stack, kinds, readiness, source_ref, conditions,
        is_variant_set=is_variant_set,
    )


def _expand_recipes(groups: tuple[tuple[str, tuple[str, ...], OperatorRecipeSpec], ...]) -> dict[tuple[str, str], OperatorRecipeSpec]:
    return {(family, recipe): spec for family, recipes, spec in groups for recipe in recipes}


def _expand_gemms(groups: tuple[tuple[tuple[str, ...], str, str, SourceEvidenceSpec], ...]) -> dict[str, tuple[str, str, str]]:
    return {recipe: (block, submodule, ref.reference) for recipes, block, submodule, ref in groups for recipe in recipes}


def _normalize_recipe_stem(recipe: str) -> str:
    text = str(recipe or "").strip()
    if not text or _PRESERVE_DIGIT_SUFFIX.search(text):
        return text
    return _INDEXED_SUFFIX.sub("", text) or text


# Exact ``(family, recipe)`` overrides (checked raw first, then stem-normalized).
_RECIPE_DECLARATIONS = (
    ("attention_merge", ("dcp_lse_merge",), _s("attention", "DCP Attention LSE Merge", "triton", ("_fused_dcp_lse_combine_kernel", "_fused_merge_kernel"), "vllm-ascend/vllm_ascend/ops/triton/dcp/dcp_a2a.py", "existing", is_variant_set=True)),
    ("elementwise", ("dcp_query_pack",), _s("attention", "DCP Query Head-Major Pack", "triton", ("_q_gather_prep_head_major_kernel",), "vllm-ascend/vllm_ascend/ops/triton/query_gather_prep.py", "existing")),
    ("elementwise", ("dcp_output_pack",), _s("attention", "DCP Output LSE Pack", "triton", ("_pack_dcp_output_lse_kernel", "_pack_t1_peer", "_pack_token_peer", "_pack_token_peer_tiled"), "vllm-ascend/vllm_ascend/ops/triton/dcp/dcp_a2a.py", "existing", is_variant_set=True)),
    ("elementwise", ("attention_gate", "gated_output"), _s("attention", "Attention Output Gate", "triton", ("_flash_attention_gate_kernel",), "vllm-ascend/vllm_ascend/ops/triton/flash_attention_output.py", "existing")),
    ("elementwise", ("rotary",), _s("attention", "Rotary Position Embedding", CANN_CALL_NAMESPACE, ("RotaryPositionEmbedding", "InplacePartialRotaryMul"), "cann/ops-transformer/attention/rope", "existing", is_variant_set=True)),
    ("elementwise", ("compress_pool", "index_compress_pool"), _s("attention", "KV Compression Pooling", "triton", ("_pool_kernel",), "vllm-ascend/vllm_ascend/ops/triton/compressor/compressor_triton.py", "existing")),
    ("elementwise", ("index_key_basis_scale", "index_query_basis_scale"), _s("attention", "DSA Indexer Basis Scale", CANN_CALL_NAMESPACE, ("Mul", "Muls"), "vllm-ascend/vllm_ascend/attention/sfa_v1.py", "existing", is_variant_set=True)),
    ("elementwise", ("qk_l2norm",), _s("attention", "Recurrent QK L2Norm", "triton", ("l2norm_fwd_kernel2",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", conditions=(("scope", "declared_qk_normalization; native_row_layout_not_selected"),))),
    ("elementwise", ("decode_q_l2norm", "decode_k_l2norm"), _s("attention", "Recurrent QK L2Norm", "triton", ("l2norm_fwd_kernel2", "L2Normalize"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("elementwise", ("delta_gates",), _s("attention", "Recurrent Delta Gate", "triton", ("fused_gdn_gating_kernel", "FusedKdaGating"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("elementwise", ("short_convolution",), _s("attention", "Causal Short Conv1D", CANN_CALL_NAMESPACE, ("CausalConv1d", "CausalConv1dUpdate"), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing", is_variant_set=True)),
    ("elementwise", ("linear_output_norm_gate",), _s("attention", "Gated RMSNorm", "triton", ("layer_norm_gated_fwd_kernel", "_layer_norm_fwd_1pass_kernel_npu", "FusedRMSNormGated"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("elementwise", ("linear_output_norm_pow",), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Pows",), "torch_npu/aclnn/pows", "existing")),
    ("elementwise", ("linear_output_norm_mean",), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("ReduceMean",), "torch_npu/aclnn/mean", "existing")),
    ("elementwise", ("linear_output_norm_add_eps",), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Adds", "Add"), "torch_npu/aclnn/adds", "existing", is_variant_set=True)),
    ("elementwise", ("linear_output_norm_rsqrt",), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Rsqrt",), "torch_npu/aclnn/rsqrt", "existing")),
    ("elementwise", ("linear_output_norm_mul", "linear_output_norm_weight_mul", "linear_output_gate_mul"), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Mul",), "torch_npu/aclnn/mul", "existing")),
    ("elementwise", ("linear_output_gate_sigmoid",), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Sigmoid",), "torch_npu/aclnn/sigmoid", "existing")),
    ("cast", ("linear_output_norm_cast_in", "linear_output_gate_cast_in", "linear_output_norm_cast_out"), _s("attention", "Eager Gated RMSNorm", CANN_CALL_NAMESPACE, ("Cast",), "torch_npu/aclnn/cast", "existing")),
    ("elementwise", ("kda_pcp_restore", "pcp_hidden_restore", "pcp_kv_restore", "pcp_compressed_kv_restore", "pcp_keypool_hidden_restore"), _s("attention", "PCP Sequence Reorder", CANN_CALL_NAMESPACE, ("GatherV3", "IndexSelect", "TensorMove"), "vllm-ascend/vllm_ascend/attention/context_parallel/pcp.py", "existing", is_variant_set=True)),
    ("elementwise", ("kda_pcp_scatter",), _s("attention", "PCP Sequence Scatter", CANN_CALL_NAMESPACE, ("Slice", "TensorMove"), "vllm-ascend/vllm_ascend/ops/kda_pcp.py", "existing", is_variant_set=True)),
    ("elementwise", ("pcp_c2_ring_write",), _s("attention", "PCP C2 Ring Write", CANN_CALL_NAMESPACE, ("ScatterUpdate", "TensorMove"), "vllm-ascend/vllm_ascend/attention/context_parallel/dsa_v41_cp.py", "existing", is_variant_set=True)),
    ("elementwise", ("candidate_pack", "candidate_blocks"), _s("attention", "DSA Candidate Pack", "triton", ("_pack_candidates", "_prepare_local_sort_inputs"), "vllm-ascend/vllm_ascend/ops/triton/sharded_indexer.py", "existing", is_variant_set=True)),
    ("elementwise", ("sparse_index_remap",), _s("attention", "DSA Replicated Index Remap", "triton", ("_remap_sort",), "vllm-ascend/vllm_ascend/ops/triton/sparse_index_remap.py", "existing")),
    ("copy", ("paged_mla_query_pad_nope", "paged_mla_query_pad_rope"), _s("attention", "Paged MLA Query Padding", CANN_CALL_NAMESPACE, ("PadV3", "TensorMove"), "vllm-ascend/vllm_ascend/attention/mla_v1.py", "existing", is_variant_set=True)),
    ("copy", ("cann_keypool_nonempty_inputs", "cann_keypool_state_gather"), _s("attention", "KeyPool State Gather", CANN_CALL_NAMESPACE, ("GatherV2", "TensorMove"), "vllm-ascend/vllm_ascend/attention/indexer_kpool.py", "existing", is_variant_set=True)),
    ("cache_store", ("kv_store", "compressed_store", "index_store", "cann_keypool_cache_write"), _s("attention", "KV/Index Cache Write", CANN_CALL_NAMESPACE, ("ReshapeAndCache", "ScatterPaKvCache"), "cann/ops-transformer/attention/reshape_and_cache", "existing", is_variant_set=True)),
    ("kv_compress_epilog", ("kv_store", "compressed_store"), _s("attention", "KV Compress Cache Epilog", CANN_CALL_NAMESPACE, (cann_symbols.KvCompressEpilog, "ReshapeAndCache"), "cann/ops-transformer/attention/kv_compress_epilog", "existing", is_variant_set=True)),
    ("indexer", ("index_scores",), _s("attention", "DSA Indexer Score", CANN_CALL_NAMESPACE, ("LightningIndexer", "QuantLightningIndexerV2"), "cann/ops-transformer/attention/quant_lightning_indexer_v2", "existing", is_variant_set=True)),
    ("indexer", ("index_online_topk",), _s("attention", "DSA Indexer Online TopK", "tilelang", ("QuantSparseLightningIndexer", "LightningIndexerTopK"), "vllm-ascend/vllm_ascend/attention/sfa_v1.py", "framework_enable", is_variant_set=True)),
    ("topk", ("index_topk",), _s("attention", "DSA Indexer TopK", CANN_CALL_NAMESPACE, ("TopKV2", "LightningIndexer"), "cann/ops-transformer/attention/quant_lightning_indexer_v2", "existing", is_variant_set=True)),
    ("topk", ("candidate_merge",), _s("attention", "DSA Sharded Candidate Merge", "triton", ("_merge_owner_prefix", "_merge_candidates"), "vllm-ascend/vllm_ascend/ops/triton/sharded_indexer.py", "existing", is_variant_set=True)),
    ("topk", ("sparse_index_remap",), _s("attention", "DSA Replicated Index Remap", "triton", ("_remap_sort",), "vllm-ascend/vllm_ascend/ops/triton/sparse_index_remap.py", "existing")),
    ("sigmoid", ("attention_q_gate_sigmoid", "linear_beta_sigmoid"), _s("attention", "Attention Gate Sigmoid", CANN_CALL_NAMESPACE, ("Sigmoid",), "torch_npu/aclnn/sigmoid", "existing")),
    ("elementwise", ("residual_add",), _s("ffn", "Residual Connection", CANN_CALL_NAMESPACE, ("Add",), "torch_npu/aclnn/add", "existing")),
    ("elementwise", ("expert_add",), _s("ffn", "MoE Routed-Shared Combine", CANN_CALL_NAMESPACE, ("Add",), "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py", "existing")),
    ("elementwise", ("shared_gate_apply",), _s("ffn", "Shared Expert Gate", CANN_CALL_NAMESPACE, ("Sigmoid", "Mul"), "vllm-ascend/vllm_ascend/ops/fused_moe/shared_expert.py", "existing")),
    ("elementwise", ("route_normalize", "router_correction_bias", "router_group_mask", "router_routed_scale"), _s("ffn", "MoE Router Postprocess", CANN_CALL_NAMESPACE, ("MoeGatingTopKSoftmaxV2", "MoeGatingTopK", "Mul"), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "existing", is_variant_set=True)),
    ("cast", ("router_input_cast",), _s("ffn", "MoE Router Precision Cast", CANN_CALL_NAMESPACE, ("Cast",), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "existing")),
    ("sigmoid", ("router_sigmoid_scores",), _s("ffn", "MoE Router Sigmoid", CANN_CALL_NAMESPACE, ("Sigmoid",), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "existing")),
    ("routing", ("route_pack",), _s("ffn", "MoE Token Permute", CANN_CALL_NAMESPACE, ("MoeInitRoutingV2", "MoeInitRoutingV3", "MoeTokenPermute"), "cann/ops-transformer/moe/moe_init_routing", "existing", conditions=(("scope", "declared_permutation_and_token_pack"), ("native_version_and_optional_quantization_not_selected", True)), is_variant_set=True)),
    ("routing", ("route_unpack",), _s("ffn", "MoE Token Unpermute", CANN_CALL_NAMESPACE, ("MoeTokenUnpermute", "MoeFinalizeRoutingV2"), "cann/ops-transformer/moe/moe_finalize_routing", "existing", conditions=(("scope", "declared_inverse_permutation_and_weighted_reduction"), ("optional_residual_not_included", True)), is_variant_set=True)),
    ("routing", ("router_weight_gather",), _s("ffn", "MoE Router Weight Gather", CANN_CALL_NAMESPACE, ("GatherD", "IndexSelect"), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "existing", is_variant_set=True)),
    ("topk", ("router_topk", "router_expert_topk", "router_group_topk", "router_group_score_top2"), _s("ffn", "MoE Router TopK", CANN_CALL_NAMESPACE, ("MoeGatingTopKSoftmaxV2", "MoeGatingTopK", "TopKV2"), "cann/ops-transformer/moe/moe_gating_top_k", "existing", is_variant_set=True)),
    ("topk", ("hash_routing",), _s("ffn", "MoE Hash Routing", CANN_CALL_NAMESPACE, ("MoeHashRouting", "GatherV2"), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "framework_enable", is_variant_set=True)),
    ("quantize", ("swiglu_quantize",), _s("ffn", "Fused SwiGLU Quantization", CANN_CALL_NAMESPACE, ("SwiGluQuant", "DynamicQuantV2"), "cann/ops-transformer/moe/swiglu_quant", "existing", is_variant_set=True)),
    ("quantize", ("situ_quantize", "dequant_situ_quant"), _s("ffn", "Fused Dequant SiTU Quantization", CANN_CALL_NAMESPACE, ("DequantSituQuant",), "cann/ops-nn/quant/dequant_situ_quant", "existing")),
    ("quantize", ("geglu_quantize",), _s("ffn", "Fused GeGLU Quantization", CANN_CALL_NAMESPACE, ("GeluQuant", "DynamicQuantV2"), "vllm-ascend/vllm_ascend/ops/activation.py", "existing", is_variant_set=True)),
    ("activation", ("clipped_swiglu",), _s("ffn", "Clipped SwiGLU Activation", CANN_CALL_NAMESPACE, ("ClippedSwiglu",), "cann/ops-nn/activation/clipped_swiglu", "existing")),
    ("swiglu", ("clipped_swiglu",), _s("ffn", "Clipped SwiGLU Activation", CANN_CALL_NAMESPACE, ("ClippedSwiglu",), "cann/ops-nn/activation/clipped_swiglu", "existing")),
    ("grouped_gemm", ("megamoe_arch35",), _s("ffn", "MegaMoE Fused MC2", "mc2", ("MegaMoeArch35", "MoeDistributeDispatchV3", "MoeDistributeDispatchV2"), "cann/ops-transformer/mc2/megamoe_arch35", "existing", is_variant_set=True)),
    ("activation", ("hc_silu",), _s("attention", "Hyper-Connection SiLU", "triton", ("_hc_silu_kernel",), "vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py", "existing")),
    ("cast", ("hc_values_fp32",), _s("attention", "Hyper-Connection FP32 Cast", CANN_CALL_NAMESPACE, ("Cast",), "vllm-ascend/vllm_ascend/models/deepseek_v4/mhc.py", "existing")),
    ("cast", ("index_weights_fp16", "index_weights_fp32"), _s("attention", "Indexer Head Weight Cast", CANN_CALL_NAMESPACE, ("Cast",), "vllm-ascend/vllm_ascend/attention/sfa_v1.py", "existing")),
    ("cast", ("residual_values_fp32", "attention_residual_output_cast"), _s("attention", "Attention Residual Cast", CANN_CALL_NAMESPACE, ("Cast",), "vllm-ascend/vllm_ascend/models/kimi_k3.py", "existing")),
    ("elementwise", ("attention_residual_mix",), _s("attention", "Attention Residual Mix", CANN_CALL_NAMESPACE, ("BatchMatMulV2", "Mul"), "vllm-ascend/vllm_ascend/models/kimi_k3.py", "existing", is_variant_set=True)),
    ("softmax", ("attention_residual_softmax",), _s("attention", "Attention Residual Softmax", CANN_CALL_NAMESPACE, ("SoftmaxV2",), "vllm-ascend/vllm_ascend/models/kimi_k3.py", "existing")),
    ("mhc", ("hc_pre_mix", "hc_normalize_scale_bias_gate", "hc_sinkhorn", "hc_inverse_rms"), _s("attention", "Hyper-Connection Pre-Mix", CANN_CALL_NAMESPACE, ("HcPre",), "vllm-ascend/csrc/moe/hc_pre", "existing")),
    ("mhc", ("hc_post_mix", "hc_post"), _s("attention", "Hyper-Connection Post-Mix", CANN_CALL_NAMESPACE, ("HcPost",), "vllm-ascend/csrc/moe/hc_post", "existing")),
    ("mhc", ("hc_combine", "hc_combine_rmsnorm"), _s("attention", "Hyper-Connection Low-Rank Combine", "triton", ("_hc_combine_norm_kernel", "_grouped_gemma_rmsnorm_kernel"), "vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py", "existing", is_variant_set=True)),
    ("mhc", ("hc_gate_mix",), _s("attention", "Hyper-Connection Low-Rank Mix", "triton", ("_hc_gate_mix_kernel", "_hc_silu_kernel"), "vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py", "existing", is_variant_set=True)),
    ("elementwise", ("catalog_engram_residual_add",), _s("attention", "Engram Residual Add", CANN_CALL_NAMESPACE, ("Add",), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing")),
    ("conv1d", ("ple_short_conv",), _s("attention", "PLE Depthwise Conv1D", CANN_CALL_NAMESPACE, ("CausalConv1d", "Conv1D"), "vllm-ascend/vllm_ascend/models/engram/ple.py", "existing", is_variant_set=True)),
    ("allgather", ("dcp_query_allgather",), _s("attention", "DCP Query AllGather", "hccl", ("hcom_allGather",), "cann/hccl/allgather", "existing")),
    ("allgather", ("kda_pcp_gather", "pcp_kv_gather", "pcp_compressed_kv_gather", "pcp_index_gather", "pcp_hidden_gather", "pcp_keypool_hidden_gather", "pcp_conv_tail_gather", "pcp_gdn_state_gather", "pcp_gdn_hupdate_gather", "pcp_c2_ring_tail_gather", "pcp_ple_conv_state_step"), _s("attention", "PCP Context AllGather", "hccl", ("hcom_allGather",), "cann/hccl/allgather", "existing")),
    ("allgather", ("ring_allgather",), _s("ffn", "Sequence Parallel AllGather", "hccl", ("hcom_allGather",), "cann/hccl/allgather", "existing")),
    ("reduce_scatter", ("kda_pcp_reduce_scatter",), _s("attention", "KDA PCP ReduceScatter", "hccl", ("hcom_reduceScatter",), "cann/hccl/reduce_scatter", "existing")),
    ("reduce_scatter", ("ring_reduce_scatter",), _s("ffn", "Sequence Parallel ReduceScatter", "hccl", ("hcom_reduceScatter",), "cann/hccl/reduce_scatter", "existing")),
    ("allreduce", ("kda_pcp_allreduce", "linear_reduce", "output_reduce"), _s("attention", "Attention TP AllReduce", "hccl", ("hcom_allReduce",), "cann/hccl/allreduce", "existing")),
    ("allreduce", ("catalog_tp_allreduce", "ring_allreduce", "moe_output_reduce", "expert_tensor_reduce"), _s("ffn", "TP AllReduce", "hccl", ("hcom_allReduce",), "cann/hccl/allreduce", "existing")),
    ("alltoall", ("dcp_output_alltoall",), _s("attention", "DCP Output AllToAll", "hccl", ("hcom_alltoall",), "cann/hccl/alltoall", "existing")),
    ("alltoall", ("expert_dispatch", "expert_combine"), _s("ffn", "MoE EP AllToAll", "hccl", ("hcom_alltoall", "hcom_alltoallv"), "cann/hccl/alltoall", "existing", is_variant_set=True)),
    ("pad", ("sequence_parallel_right_pad",), _s("embedding", "Sequence Parallel Input Pad", CANN_CALL_NAMESPACE, ("MemSet", "PadV3"), "vllm-ascend/vllm_ascend/models/common/ops/sequence_parallel.py", "existing")),
    ("pad", ("sequence_parallel_reduce_scatter_pad",), _s("ffn", "Sequence Parallel ReduceScatter Pad", CANN_CALL_NAMESPACE, ("MemSet", "PadV3"), "vllm-ascend/vllm_ascend/models/common/ops/sequence_parallel.py", "existing")),
    ("pad", ("sequence_parallel_cat_zeros_pad",), _s("ffn", "Sequence Parallel FlashComm1 Zero Pad", CANN_CALL_NAMESPACE, ("ZerosLike", "ConcatD"), "vllm-ascend/vllm_ascend/models/common/ops/sequence_parallel.py", "existing")),
    ("reduce_scatter", ("matmul_reduce_scatter_v2",), _s("ffn", "Fused Matmul Reduce-Scatter V2", "mc2", ("MatmulReduceScatter",), "ops-transformer/mc2/matmul_reduce_scatter_v2", "existing")),
    ("elementwise", ("clipped_swiglu_clamp",), _s("ffn", "Unfused Clipped SwiGLU Gate/Up Clamp", CANN_CALL_NAMESPACE, ("ClipByValue",), "vllm-ascend/vllm_ascend/device/device_op.py", "existing")),
    ("elementwise", ("SparseFlashMlaMetadata",), _s("attention", "AI_CPU Sparse Flash MLA Metadata", CANN_CALL_NAMESPACE, ("SparseFlashMlaMetadata",), "vllm-ascend/csrc/attention/sparse_flash_mla_metadata", "existing")),
    ("elementwise", ("GenericBlockSparseAttentionMetadata",), _s("attention", "AI_CPU Generic Block Sparse Metadata", CANN_CALL_NAMESPACE, ("GenericBlockSparseAttentionMetadata",), "vllm-ascend/csrc/attention/generic_block_sparse_attention_metadata", "existing")),
    ("elementwise", ("VllmAscendQuantLightningIndexerV2Metadata",), _s("attention", "AI_CPU Quant Lightning Indexer V2 Metadata", CANN_CALL_NAMESPACE, ("VllmAscendQuantLightningIndexerV2Metadata",), "vllm-ascend/csrc/attention/quant_lightning_indexer_v2_metadata", "existing")),
    ("elementwise", ("LightningIndexerV2Metadata",), _s("attention", "AI_CPU Lightning Indexer V2 Metadata", CANN_CALL_NAMESPACE, ("LightningIndexerV2Metadata",), "vllm-ascend/csrc/attention/lightning_indexer_v2_metadata", "existing")),
    ("elementwise", ("index_topk",), _s("attention", "DSA Indexer TopK", CANN_CALL_NAMESPACE, ("TopKV2", "LightningIndexer"), "cann/ops-transformer/attention/quant_lightning_indexer_v2", "existing", is_variant_set=True)),
    ("elementwise", ("index_weights_scale",), _s("attention", "DSA Indexer Weight Scale", CANN_CALL_NAMESPACE, ("Mul", "Muls"), "vllm-ascend/vllm_ascend/attention/sfa_v1.py", "existing", is_variant_set=True)),
    ("elementwise", ("situ_gate_div", "situ_up_div"), _s("ffn", "Eager SiTU Activation Div", CANN_CALL_NAMESPACE, ("RealDiv",), "vllm-ascend/vllm_ascend/ops/activation.py", "existing")),
    ("elementwise", ("situ_gate_tanh", "situ_up_tanh"), _s("ffn", "Eager SiTU Activation Tanh", CANN_CALL_NAMESPACE, ("Tanh",), "vllm-ascend/vllm_ascend/ops/activation.py", "existing")),
    ("elementwise", ("situ_gate_sigmoid",), _s("ffn", "Eager SiTU Activation Sigmoid", CANN_CALL_NAMESPACE, ("Sigmoid",), "vllm-ascend/vllm_ascend/ops/activation.py", "existing")),
    ("elementwise", ("situ_gate_mul", "situ_gate_scale", "situ_prod_mul", "situ_up_scale"), _s("ffn", "Eager SiTU Activation Mul", CANN_CALL_NAMESPACE, ("Mul",), "vllm-ascend/vllm_ascend/ops/activation.py", "existing")),
    ("elementwise", ("catalog_aligner_bias", "catalog_qwen_merger_bias", "catalog_vision_bias", "catalog_vision_residual", "catalog_vision_activation", "catalog_vision_norm", "catalog_vision_final_norm"), _s("embedding", "Vision Multimodal Elementwise", CANN_CALL_NAMESPACE, ("Add", "Gelu"), "vllm/model_executor/models/vision.py", "existing", is_variant_set=True)),
    ("elementwise", ("draft_feature_add", "engram_gated_add", "gemma_gamma_shift", "markov_bias", "apply_token_mask", "conv_silu", "gate_alog_exp", "gate_alog_neg", "gate_alpha_add_bias", "gate_alpha_softplus", "gate_beta_sigmoid"), _s("attention", "Model Elementwise Vector Op", CANN_CALL_NAMESPACE, ("Add", "Mul"), "torch_npu/aclnn/elementwise", "existing", is_variant_set=True)),
    ("attention", ("flash_attention", "flash_attention_decode", "gqa_decode", "gqa_prefill", "attention_core", "scaled_dot_product_attention", "dcp_mtp_current_attention"), _s("attention", "Flash/Paged Attention Core", CANN_CALL_NAMESPACE, ("FusedInferAttentionScore",), "cann/ops-transformer/attention/fused_infer_attention_score", "existing")),
    ("attention", ("latent_attention", "latent_attention_decode", "latent_attention_batch", "paged_mla_attention", "paged_mla_decode"), _s("attention", "Latent MLA Attention Core", CANN_CALL_NAMESPACE, ("FusedInferAttentionScore", "SparseFlashAttention"), "cann/ops-transformer/attention/fused_infer_attention_score", "existing", is_variant_set=True)),
    ("attention", ("sparse_flash_attention", "indexed_mla", "indexed_attention", "paired_mla_attention_analytic", "cann_mixed_quant_sparse_flash_mla"), _s("attention", "Sparse Flash MLA Attention", CANN_CALL_NAMESPACE, ("SparseFlashAttention",), "cann/ops-transformer/attention/sparse_flash_attention", "existing")),
    ("attention", ("indexed_quant_attention", "paired_fp8_qsfa_analytic"), _s("attention", "Quant Sparse Flash MLA Attention", CANN_CALL_NAMESPACE, ("KvQuantSparseFlashAttentionVllm",), "vllm-ascend/csrc/attention/kv_quant_sparse_flash_attention_vllm", "existing")),
    ("attention", ("generic_block_sparse_attention",), _s("attention", "Generic Block Sparse Attention", CANN_CALL_NAMESPACE, ("GenericBlockSparseAttention",), "cann/ops-transformer/attention/generic_block_sparse_attention", "existing")),
    ("tensor_select", ("select_hidden",), _s("logits", "Logits Token Select", CANN_CALL_NAMESPACE, ("IndexSelect", "GatherV2"), "vllm/model_executor/layers/logits_processor.py", "existing", is_variant_set=True)),
    ("quantize", ("index_key_quantize", "index_query_quantize"), _s("attention", "DSA Indexer Quantization", CANN_CALL_NAMESPACE, ("DynamicQuantV2", "DynamicMxQuant"), "cann/ops-transformer/quant/dynamic_quant", "existing", is_variant_set=True)),
    ("quantize", ("kda_pcp_gather_quant", "pcp_hidden_gather_quant", "pcp_keypool_hidden_gather_quant"), _s("attention", "PCP Gather Quantization", CANN_CALL_NAMESPACE, ("DynamicQuantV2",), "vllm-ascend/vllm_ascend/attention/context_parallel/pcp.py", "existing")),
    ("vector", ("kda_pcp_gather_dequant", "pcp_hidden_gather_dequant", "pcp_keypool_hidden_gather_dequant"), _s("attention", "PCP Gather Dequantization", CANN_CALL_NAMESPACE, ("Dequantize", "Mul"), "vllm-ascend/vllm_ascend/attention/context_parallel/pcp.py", "existing", is_variant_set=True)),
    ("recurrent_local", ("chunk_products", "wy_transform"), _s("attention", "Recurrent Chunk Local Prepare", "triton", ("ChunkGatedDeltaRuleFwdPrepare", "ChunkKdaFwdPrepare"), "fla-npu/ops/chunk.py", "existing", is_variant_set=True)),
    ("triangular_solve", ("triangular_solve",), _s("attention", "Recurrent WY Triangular Solve", "triton", ("SolveTril", "ChunkGatedDeltaRuleFwdPrepare"), "fla-npu/ops/solve_tril.py", "existing", is_variant_set=True)),
    ("recurrent_scan", ("recurrent_scan",), _s("attention", "Recurrent State Scan", "triton", ("ChunkFwdH", "RecurrentGatedDeltaRule", "RecurrentKda"), "fla-npu/ops/chunk_h.py", "existing", is_variant_set=True)),
    ("recurrent_scan", ("pcp_gdn_hupdate", "pcp_gdn_prefix_scan", "pcp_gdn_fwd_h_rerun"), _s("attention", "PCP GDN Prefix Scan", "triton", ("pcp_gdn_prefix_scan_kernel", "ChunkFwdH"), "vllm-ascend/vllm_ascend/ops/triton/fla/chunk.py", "existing", is_variant_set=True)),
    ("recurrent_output", ("recurrent_output",), _s("attention", "Recurrent Chunk Output", "triton", ("ChunkFwdO", "ChunkKdaFwdO"), "fla-npu/ops/chunk_o.py", "existing", is_variant_set=True)),
    ("short_convolution", ("ascend_causal_conv1d_update",), _s("attention", "Causal Conv1D Update", CANN_CALL_NAMESPACE, ("CausalConv1dUpdate", "CausalConv1d"), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing", is_variant_set=True)),
    ("state_gather", ("gather_recurrent_state",), _s("attention", "Recurrent State Gather", CANN_CALL_NAMESPACE, ("GatherV2", "IndexSelect"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("state_scatter", ("scatter_recurrent_state",), _s("attention", "Recurrent State Scatter", CANN_CALL_NAMESPACE, ("ScatterUpdate", "ScatterNdUpdate"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("tensor_fill", ("core_output_zero",), _s("attention", "Recurrent Output Buffer Fill", CANN_CALL_NAMESPACE, ("Fill", "ZerosLike"), "torch_npu/aclnn/fill", "existing", is_variant_set=True)),
)
_RECIPE_REGISTRY = MappingProxyType(_expand_recipes(_RECIPE_DECLARATIONS))

# Domain submodule + source_ref mapping for GEMM / projection recipes.
_GEMM_DECLARATIONS = (
    (("q_a", "q_b", "kv_a", "qkv_a", "q_proj"), "attention", "MLA Input Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/mla_v1.py")),
    (("q_absorb", "v_expand"), "attention", "MLA Latent Absorption", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/sfa_v1.py")),
    (("output", "output_gate", "attention_output"), "attention", "Attention Output Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/attention_v1.py")),
    (("grouped_output_a", "grouped_output_b"), "attention", "MLA Grouped Output Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/dsa_v41.py")),
    (("qkv_projection", "attention_q_gate_projection"), "attention", "Attention QKV Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/attention_v1.py")),
    (("linear_qkvz", "linear_beta_alpha"), "attention", "GDN Linear Input Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/gdn.py")),
    (("linear_qkvbfg_a", "linear_decay_b", "linear_gate_b"), "attention", "KDA Linear Input Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/models/kimi_k3/kda.py")),
    (("linear_output",), "attention", "Linear Attention Output Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/gdn.py")),
    (("index_q", "index_k", "index_wq", "index_wk", "index_weights", "index_k_weights", "index_pool_gate", "index_query_hadamard", "index_key_hadamard"), "attention", "DSA Indexer Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/attention/sfa_v1.py")),
    (("compress_values", "compress_gates", "index_compress_values", "index_compress_gates"), "attention", "KV Compression Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/models/deepseek_v4/compressor.py")),
    (("hc_coefficients_fused", "hc_projection", "hc_lowrank_up", "hc_lowrank_down_inject", "hc_lowrank_head_up", "hc_lowrank_head_down"), "attention", "Hyper-Connection Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/models/deepseek_v4/mhc.py")),
    (("attention_residual_scores",), "attention", "Attention Residual Score Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/models/kimi_k3.py")),
    (("engram_gate_projection", "engram_q_gate", "engram_k_gate", "ple_kv_proj"), "attention", "Engram/PLE Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py")),
    (("dense_gate_up",), "ffn", "Dense FFN Gate-Up Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/linear.py")),
    (("dense_down",), "ffn", "Dense FFN Down Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/linear.py")),
    (("latent_projection",), "ffn", "MoE Latent Projection", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py")),
    (("router", "shared_gate"), "ffn", "MoE Router Gate", SourceEvidenceSpec("vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py")),
    (("grouped_gate_up", "balanced_grouped_gate_up", "grouped_down", "balanced_grouped_down"), "ffn", "MoE Expert Grouped GEMM", SourceEvidenceSpec("cann/ops-transformer/moe/grouped_matmul")),
    (("vocab_logits", "lm_head"), "logits", "LM Head Logits", SourceEvidenceSpec("vllm/model_executor/layers/vocab_parallel_embedding.py")),
)
_GEMM_SUBMODULES = MappingProxyType(_expand_gemms(_GEMM_DECLARATIONS))

_TENSOR_VIEW = _s("attention", "Zero-Copy Tensor View", "view_reshape", (), "torch_npu/tensor_view", "existing")

# Authoritative 100%-complete fallback table covering EVERY AST family in mindie_sim.
_FAMILY_DECLARATIONS = (
    ("acceptance", _s("spec_verify", "Speculative Token Acceptance", CANN_CALL_NAMESPACE, ("RejectionSampler", "ArgMaxV2"), "vllm/v1/spec_decode/rejection_sampler.py", "existing", is_variant_set=True)),
    ("activation", _s("ffn", "Elementwise Activation", CANN_CALL_NAMESPACE, ("Silu", "Gelu"), "torch_npu/aclnn/activation", "existing", is_variant_set=True)),
    ("add", _s("ffn", "Elementwise Add", CANN_CALL_NAMESPACE, ("Add",), "torch_npu/aclnn/add", "existing")),
    ("add_rmsnorm", _s("attention", "Residual Add + RMSNorm", CANN_CALL_NAMESPACE, ("AddRmsNorm",), "cann/ops-transformer/norm/add_rms_norm", "existing")),
    ("add_rmsnorm_quant", _s("attention", "Fused Add + RMSNorm + Quant", CANN_CALL_NAMESPACE, ("AddRmsNormQuant", "AddRmsNormDynamicQuant", "AddRmsNormDynamicMxQuant"), "cann/ops-transformer/norm/add_rms_norm_quant", "existing", is_variant_set=True)),
    ("ai_cpu_metadata", _s("attention", "AI_CPU Sparse Metadata", CANN_CALL_NAMESPACE, ("SparseFlashMlaMetadata", "GenericBlockSparseAttentionMetadata", "VllmAscendQuantLightningIndexerV2Metadata", "LightningIndexerV2Metadata"), "vllm-ascend/csrc/attention/sparse_flash_mla_metadata", "existing", is_variant_set=True)),
    ("all_gather_matmul", _s("ffn", "MC2 AllGather + MatMul", "mc2", (cann_symbols.AllGatherMatmulV2,), "vllm-ascend/vllm_ascend/compilation/passes/mm_reduce_scatter_fusion_pass.py", "framework_enable")),
    ("allgather", _s("attention", "HCCL AllGather", "hccl", ("hcom_allGather",), "cann/hccl/allgather", "existing")),
    ("allreduce", _s("ffn", "HCCL AllReduce", "hccl", ("hcom_allReduce",), "cann/hccl/allreduce", "existing")),
    ("alltoall", _s("ffn", "HCCL AllToAll", "hccl", ("hcom_alltoall",), "cann/hccl/alltoall", "existing")),
    ("alltoallv", _s("ffn", "HCCL AllToAllV", "hccl", ("hcom_alltoallv",), "cann/hccl/alltoallv", "existing")),
    ("attention", _s("attention", "Flash/Paged Attention Core", CANN_CALL_NAMESPACE, ("FusedInferAttentionScore",), "cann/ops-transformer/attention/fused_infer_attention_score", "existing")),
    ("attention_merge", _s("attention", "Attention Split LSE Merge", "triton", ("_fused_dcp_lse_combine_kernel", "_fused_merge_kernel"), "vllm-ascend/vllm_ascend/ops/triton/dcp/dcp_a2a.py", "existing", is_variant_set=True)),
    ("attention_metadata", _s("attention", "Attention Slot Metadata", "view_reshape", (), "vllm-ascend/vllm_ascend/attention/attention_v1.py", "existing")),
    ("attention_pv", _s("attention", "Attention Score-Value MatMul", CANN_CALL_NAMESPACE, ("BatchMatMulV2", "FusedInferAttentionScore"), "cann/ops-transformer/attention/fused_infer_attention_score", "existing", is_variant_set=True)),
    ("attention_qk", _s("attention", "Attention Query-Key MatMul", CANN_CALL_NAMESPACE, ("BatchMatMulV2", "FusedInferAttentionScore"), "cann/ops-transformer/attention/fused_infer_attention_score", "existing", is_variant_set=True)),
    ("attention_residual", _s("attention", "Attention Residual Prefix", CANN_CALL_NAMESPACE, ("AttnResFwd",), "vllm-ascend/models/kimi_k3.py", "existing")),
    ("attention_softmax", _s("attention", "Attention Score Softmax", CANN_CALL_NAMESPACE, ("SoftmaxV2",), "cann/ops-transformer/attention/softmax", "existing")),
    ("attn_res_prefix", _s("attention", "Attention Residual Prefix", CANN_CALL_NAMESPACE, ("AttnResFwd",), "vllm-ascend/csrc/attention/attn_res_fwd", "existing")),
    ("barrier", _s("attention", "Stream Synchronization Barrier", "view_reshape", (), "torch_npu/runtime/event_sync", "existing")),
    ("cache_load", _s("attention", "KV Cache Load", CANN_CALL_NAMESPACE, ("GatherV2", "IndexSelect"), "cann/ops-transformer/attention/reshape_and_cache", "existing", is_variant_set=True)),
    ("cache_store", _s("attention", "KV/Index Cache Write", CANN_CALL_NAMESPACE, ("ReshapeAndCache", "ScatterPaKvCache"), "cann/ops-transformer/attention/reshape_and_cache", "existing", is_variant_set=True)),
    ("cache_transfer", _s("attention", "Cross-Stage Cache Transfer", "hccl", ("hcom_send", "hcom_receive"), "cann/hccl/send_recv", "existing", is_variant_set=True)),
    ("cast", _s("attention", "Dtype Precision Cast", CANN_CALL_NAMESPACE, ("Cast",), "torch_npu/aclnn/cast", "existing")),
    ("causal_conv1d", _s("attention", "Causal Conv1D", CANN_CALL_NAMESPACE, ("CausalConv1d",), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing")),
    ("causal_conv1d_fn", _s("attention", "Causal Conv1D Prefill", CANN_CALL_NAMESPACE, ("CausalConv1d",), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing")),
    ("compressed_attention", _s("attention", "Compressed KV Attention", CANN_CALL_NAMESPACE, ("SparseFlashAttention",), "vllm-ascend/vllm_ascend/attention/dsa_v41.py", "existing")),
    ("confidence", _s("spec_verify", "Speculative Draft Confidence", CANN_CALL_NAMESPACE, ("SoftmaxV2", "TopKV2"), "vllm/v1/spec_decode/eagle.py", "existing", is_variant_set=True)),
    ("conv1d", _s("attention", "Depthwise Conv1D", CANN_CALL_NAMESPACE, ("CausalConv1d", "Conv1D"), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing", is_variant_set=True)),
    ("conv_state_copy", _s("attention", "Conv1D History State Copy", CANN_CALL_NAMESPACE, ("TensorMove", "ScatterUpdate"), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing", is_variant_set=True)),
    ("copy", _s("attention", "Device Tensor Copy", CANN_CALL_NAMESPACE, ("TensorMove", "GatherV2"), "torch_npu/aclnn/copy", "existing", is_variant_set=True)),
    ("dcp_allgather", _s("attention", "DCP Query AllGather", "hccl", ("hcom_allGather",), "cann/hccl/allgather", "existing")),
    ("dequant_swiglu_quant", _s("ffn", "Dequant SwiGLU Quant", CANN_CALL_NAMESPACE, ("DequantSwigluQuant",), "cann/ops-transformer/moe/dequant_swiglu_quant", "existing")),
    ("down_projection", _s("ffn", "FFN Down Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/linear.py", "existing", is_variant_set=True)),
    ("dsa", _s("attention", "DeepSeek Sparse Attention", CANN_CALL_NAMESPACE, ("SparseFlashAttention",), "cann/ops-transformer/attention/sparse_flash_attention", "existing")),
    ("elementwise", _s("attention", "Elementwise Vector Op", CANN_CALL_NAMESPACE, ("Add", "Mul"), "torch_npu/aclnn/elementwise", "existing", is_variant_set=True)),
    ("embedding", _s("embedding", "Token Embedding Lookup", CANN_CALL_NAMESPACE, ("GatherV2", "Embedding"), "vllm/model_executor/layers/vocab_parallel_embedding.py", "existing", is_variant_set=True)),
    ("engram_apply", _s("attention", "Engram Memory Gate Apply", CANN_CALL_NAMESPACE, ("Mul", "Sigmoid"), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing")),
    ("engram_broadcast", _s("attention", "Engram TP Broadcast", "hccl", ("hcom_broadcast", "hcom_allGather"), "cann/hccl/broadcast", "existing", is_variant_set=True)),
    ("engram_gather", _s("attention", "Engram Table Gather", CANN_CALL_NAMESPACE, ("GatherV2", "IndexSelect"), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing", is_variant_set=True)),
    ("engram_ids", _s("attention", "Engram N-Gram ID Exchange", "hccl", ("hcom_allGather",), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing")),
    ("engram_query", _s("attention", "Engram N-Gram Hash Query", CANN_CALL_NAMESPACE, ("GatherV2", "Mod"), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing", is_variant_set=True)),
    ("engram_rh2d", _s("attention", "Engram Host-to-Device Fetch", "torch_npu", ("aclrtMemcpyAsync",), "vllm-ascend/vllm_ascend/models/deepseek_v4/engram.py", "existing")),
    ("event", _s("attention", "Stream Event Marker", "view_reshape", (), "torch_npu/runtime/event_sync", "existing")),
    ("fill", _s("attention", "Tensor Fill", CANN_CALL_NAMESPACE, ("Fill",), "torch_npu/aclnn/fill", "existing")),
    ("gate_projection", _s("attention", "Gated Linear Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/linear.py", "existing", is_variant_set=True)),
    ("gate_up_projection", _s("ffn", "FFN Gate-Up Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/linear.py", "existing", is_variant_set=True)),
    ("gdn", _s("attention", "Gated DeltaNet Core", "triton", ("ChunkGatedDeltaRuleFwd", "RecurrentGatedDeltaRule"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("gdn_gating", _s("attention", "GDN Delta Gating", "triton", ("fused_gdn_gating_kernel",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("gdn_output", _s("attention", "GDN Chunk Output", "triton", ("ChunkFwdO",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("gdn_prepare", _s("attention", "GDN Chunk Prepare", "triton", ("ChunkGatedDeltaRuleFwdPrepare",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("gdn_state", _s("attention", "GDN Chunk State Scan", "triton", ("ChunkFwdH",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("geglu", _s("ffn", "FFN GeGLU Activation", CANN_CALL_NAMESPACE, ("Gelu", "Mul"), "torch_npu/aclnn/gelu", "existing")),
    ("gelu", _s("ffn", "FFN GELU Activation", CANN_CALL_NAMESPACE, ("Gelu",), "torch_npu/aclnn/gelu", "existing")),
    ("gemm", _s("attention", "Dense Linear Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "cann/ops-nn/matmul", "existing", is_variant_set=True)),
    ("grouped_gemm", _s("ffn", "MoE Grouped Expert GEMM", CANN_CALL_NAMESPACE, ("GroupedMatmul",), "cann/ops-transformer/moe/grouped_matmul", "existing")),
    ("hbm_load", _s("attention", "Device HBM Load", CANN_CALL_NAMESPACE, ("TensorMove",), "torch_npu/aclnn/copy", "existing")),
    ("hccl_boundary", _s("ffn", "HCCL Collective Boundary", "hccl", ("hcom_allReduce",), "cann/hccl/collective", "existing")),
    ("hccl_local", _s("ffn", "HCCL Local Collective", "hccl", ("hcom_allReduce",), "cann/hccl/collective", "existing")),
    ("hccl_signal", _s("ffn", "HCCL Collective Signal", "hccl", ("hcom_barrier",), "cann/hccl/collective", "existing")),
    ("histogram", _s("ffn", "MoE Expert Token Histogram", CANN_CALL_NAMESPACE, ("Histogram", "MoeInitRoutingV3"), "cann/ops-transformer/moe/moe_init_routing", "existing", is_variant_set=True)),
    ("index_pool", _s("attention", "DSA KeyPool Compression", "triton", ("PoolKeyCompress", "KeyPoolCompress"), "vllm-ascend/vllm_ascend/attention/indexer_kpool.py", "existing", is_variant_set=True)),
    ("index_projection", _s("attention", "DSA Indexer Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/attention/sfa_v1.py", "existing", is_variant_set=True)),
    ("indexer", _s("attention", "DSA Lightning Indexer", CANN_CALL_NAMESPACE, ("LightningIndexer", "QuantLightningIndexerV2"), "cann/ops-transformer/attention/quant_lightning_indexer_v2", "existing", is_variant_set=True)),
    ("indexer_quant_cache", _s("attention", "DSA Indexer Quant Cache", CANN_CALL_NAMESPACE, (cann_symbols.IndexerQuantCache,), "cann/ops-transformer/attention/indexer_quant_cache", "existing")),
    ("indexer_slot_manage", _s("attention", "DSA Offload Slot Manager", CANN_CALL_NAMESPACE, ("FusedLightningIndexerManage",), "vllm-ascend/vllm_ascend/attention/offload.py", "framework_enable")),
    ("kda", _s("attention", "Kimi Delta Attention Core", "triton", ("ChunkKdaFwd", "RecurrentKda"), "vllm-ascend/vllm_ascend/ops/kimi_kda.py", "existing", is_variant_set=True)),
    ("key_pool", _s("attention", "DSA KeyPool Producer", "triton", ("PoolKeyCompress",), "vllm-ascend/vllm_ascend/attention/indexer_kpool.py", "existing")),
    ("kv_cache_write", _s("attention", "Paged KV Cache Scatter", CANN_CALL_NAMESPACE, (cann_symbols.ScatterPaKvCache, "ReshapeAndCache"), "cann/ops-transformer/attention/scatter_pa_kv_cache", "existing", is_variant_set=True)),
    ("kv_cast", _s("attention", "KV Cache Precision Cast", CANN_CALL_NAMESPACE, ("Cast",), "torch_npu/aclnn/cast", "existing")),
    ("kv_compress_epilog", _s("attention", "KV Compress Cache Epilog", CANN_CALL_NAMESPACE, (cann_symbols.KvCompressEpilog,), "cann/ops-transformer/attention/kv_compress_epilog", "existing")),
    ("kv_offload_d2h", _s("attention", "KV Offload D2H Transfer", "torch_npu", ("aclrtMemcpyAsync",), "vllm-ascend/vllm_ascend/kv_connector/memfabric.py", "existing")),
    ("kv_offload_exchange", _s("attention", "KV Offload Exchange", "torch_npu", ("aclrtMemcpyAsync",), "vllm-ascend/vllm_ascend/kv_connector/memfabric.py", "existing")),
    ("kv_offload_h2d", _s("attention", "KV Offload H2D Transfer", "torch_npu", ("aclrtMemcpyAsync",), "vllm-ascend/vllm_ascend/kv_connector/memfabric.py", "existing")),
    ("kv_transfer", _s("attention", "PD KV Handoff Transfer", "hccl", ("hcom_send", "hcom_receive"), f"{_KV_HANDOFF_CALLER.repository}/{_KV_HANDOFF_CALLER.relative_path}", "existing", is_variant_set=True)),
    ("latent_projection", _s("ffn", "MoE Latent Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py", "existing", is_variant_set=True)),
    ("layernorm", _s("attention", "LayerNorm", CANN_CALL_NAMESPACE, ("LayerNormV3", cann_symbols.LayerNorm), "cann/ops-nn/layer_norm_v3", "existing", is_variant_set=True)),
    ("lightning_indexer", _s("attention", "DSA Lightning Indexer", CANN_CALL_NAMESPACE, ("LightningIndexer", "QuantLightningIndexerV2"), "cann/ops-transformer/attention/quant_lightning_indexer_v2", "existing", is_variant_set=True)),
    ("lm_head", _s("logits", "LM Head Logits", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm/model_executor/layers/vocab_parallel_embedding.py", "existing", is_variant_set=True)),
    ("logits", _s("logits", "LM Head Logits", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm/model_executor/layers/vocab_parallel_embedding.py", "existing", is_variant_set=True)),
    ("matmul_reduce_scatter", _s("ffn", "MC2 MatMul + ReduceScatter", "mc2", (cann_symbols.MatmulReduceScatterV2,), "vllm-ascend/vllm_ascend/compilation/passes/mm_reduce_scatter_fusion_pass.py", "framework_enable")),
    ("mc2_protocol", _s("ffn", "MC2 Fused Dispatch/Combine", "mc2", ("MoeDistributeDispatchV2", "MoeDistributeDispatchV3", "MoeDistributeCombineV2", "MoeDistributeCombineV3"), "cann/ops-transformer/mc2", "existing", is_variant_set=True)),
    ("mhc", _s("attention", "Hyper-Connection Residual Mix", CANN_CALL_NAMESPACE, ("HcPre", "HcPost"), "vllm-ascend/csrc/moe/hc_pre", "existing", is_variant_set=True)),
    ("mla", _s("attention", "MLA Prolog / Latent Attention", CANN_CALL_NAMESPACE, ("MlaPrologV3", cann_symbols.MlaPrologV4WeightNz), "cann/ops-transformer/attention/mla_prolog_v3", "existing", is_variant_set=True)),
    ("mla_decode", _s("attention", "MLA Decode Attention", CANN_CALL_NAMESPACE, ("FusedInferAttentionScore", "SparseFlashAttention"), "cann/ops-transformer/attention/fused_infer_attention_score", "existing", is_variant_set=True)),
    ("moe", _s("ffn", "MoE Expert Block", CANN_CALL_NAMESPACE, ("GroupedMatmul",), "cann/ops-transformer/moe/grouped_matmul", "existing")),
    ("moe_align", _s("ffn", "MoE Block Token Align", CANN_CALL_NAMESPACE, ("MoeInitRoutingV3", "MoeTokenPermute"), "cann/ops-transformer/moe/moe_init_routing", "existing", is_variant_set=True)),
    ("moe_combine", _s("ffn", "MoE Expert Combine", "mc2", ("MoeDistributeCombineV2", "MoeDistributeCombineV3", "MoeFinalizeRoutingV2"), "cann/ops-transformer/mc2", "existing", is_variant_set=True)),
    ("moe_init_routing", _s("ffn", "MoE Init Routing & Permute", CANN_CALL_NAMESPACE, ("MoeInitRoutingV3", "MoeInitRoutingV2"), "cann/ops-transformer/moe/moe_init_routing", "existing", is_variant_set=True)),
    ("multiply", _s("attention", "Elementwise Multiply", CANN_CALL_NAMESPACE, ("Mul",), "torch_npu/aclnn/mul", "existing")),
    ("mxfp4_weight_supply", _s("ffn", "MXFP4 Expert Weight Supply", CANN_CALL_NAMESPACE, ("GroupedMatmulSituQuant", "GroupedMatmul"), "vllm-ascend/csrc/moe/grouped_matmul_situ_quant", "new_kernel_required", is_variant_set=True)),
    ("native_fusion", _s("attention", "Native Fused Region", CANN_CALL_NAMESPACE, ("MlaPrologV3", "HcPre", "HcPost"), "vllm-ascend/csrc/fusion", "existing", is_variant_set=True)),
    ("norm_gate", _s("attention", "Gated RMSNorm", "triton", ("layer_norm_gated_fwd_kernel", "_layer_norm_fwd_1pass_kernel_npu"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("o_projection", _s("attention", "Attention Output Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/attention/attention_v1.py", "existing", is_variant_set=True)),
    ("offload", _s("attention", "Host Offload Transfer", "torch_npu", ("aclrtMemcpyAsync",), "vllm-ascend/vllm_ascend/kv_connector/memfabric.py", "existing")),
    ("output_projection", _s("attention", "Attention Output Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/attention/attention_v1.py", "existing", is_variant_set=True)),
    ("pad", _s("ffn", "Sequence Parallel Tensor Pad", CANN_CALL_NAMESPACE, ("MemSet", "PadV3"), "vllm-ascend/vllm_ascend/models/common/ops/sequence_parallel.py", "existing")),
    ("ple_projection", _s("attention", "PLE Linear Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/models/engram/ple.py", "existing", is_variant_set=True)),
    ("pooled_indexer", _s("attention", "DSA Pooled Key Indexer", "triton", ("PoolKeyIndexer",), "vllm-ascend/vllm_ascend/attention/indexer_kpool.py", "existing")),
    ("pp_p2p", _s("ffn", "Pipeline Parallel P2P Send/Recv", "hccl", ("hcom_send", "hcom_receive"), "cann/hccl/send_recv", "existing", is_variant_set=True)),
    ("prefetch", _s("ffn", "Weight Prefetch", "torch_npu", ("CmoPrefetch",), "vllm-ascend/vllm_ascend/ops/prefetch.py", "existing")),
    ("prefix_sum", _s("ffn", "Expert Group Prefix Sum", CANN_CALL_NAMESPACE, ("Cumsum",), "torch_npu/aclnn/cumsum", "existing")),
    ("projection", _s("ffn", "Linear Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/linear.py", "existing", is_variant_set=True)),
    ("qkv_preprocess", _s("attention", "QKV Norm + RoPE Preprocess", CANN_CALL_NAMESPACE, ("QkvRmsNormRopeCache",), "cann/ops-transformer/attention/qkv_norm_rope", "existing")),
    ("qkv_projection", _s("attention", "Attention QKV Projection", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/attention/attention_v1.py", "existing", is_variant_set=True)),
    ("quantize", _s("ffn", "Dynamic Activation Quantization", CANN_CALL_NAMESPACE, ("DynamicQuantV2", "DynamicMxQuant"), "cann/ops-transformer/quant/dynamic_quant", "existing", is_variant_set=True)),
    ("recover_ssm", _s("attention", "Speculative SSM State Commit", "triton", ("RecoverSsmStateCommit", "RecurrentGatedDeltaRule"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("recurrent_local", _s("attention", "Recurrent Chunk Local Prepare", "triton", ("ChunkGatedDeltaRuleFwdPrepare", "ChunkKdaFwdPrepare"), "fla-npu/ops/chunk.py", "existing", is_variant_set=True)),
    ("recurrent_output", _s("attention", "Recurrent Chunk Output", "triton", ("ChunkFwdO", "ChunkKdaFwdO"), "fla-npu/ops/chunk_o.py", "existing", is_variant_set=True)),
    ("recurrent_scan", _s("attention", "Recurrent State Scan", "triton", ("ChunkFwdH", "RecurrentGatedDeltaRule", "RecurrentKda"), "fla-npu/ops/chunk_h.py", "existing", is_variant_set=True)),
    ("recurrent_vector", _s("attention", "Recurrent Decode Vector Scan", "triton", ("RecurrentGatedDeltaRule",), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("reduce", _s("attention", "Vector Reduction", CANN_CALL_NAMESPACE, ("ReduceMean", "ReduceSum"), "torch_npu/aclnn/reduce", "existing", is_variant_set=True)),
    ("reduce_scatter", _s("ffn", "HCCL ReduceScatter", "hccl", ("hcom_reduceScatter",), "cann/hccl/reduce_scatter", "existing")),
    ("release", _s("attention", "Buffer Release Marker", "view_reshape", (), "torch_npu/runtime/memory_release", "existing")),
    ("relu", _s("ffn", "ReLU Activation", CANN_CALL_NAMESPACE, ("Relu",), "torch_npu/aclnn/relu", "existing")),
    ("rewrite_fused", _s("attention", "TileLang Fused Region", "tilelang", ("TileLangFusedKernel",), "tilelang-ascend/kernels/fused_regions", "framework_enable")),
    ("rmsnorm", _s("attention", "RMSNorm", CANN_CALL_NAMESPACE, ("RmsNorm",), "cann/ops-transformer/norm/rms_norm", "existing")),
    ("rmsnorm_quant", _s("attention", "Fused RMSNorm + Dynamic Quant", CANN_CALL_NAMESPACE, ("RmsNormQuant", "AddRmsNormQuant"), "cann/ops-transformer/norm/rms_norm_quant", "existing", is_variant_set=True)),
    ("rotary", _s("attention", "Rotary Position Embedding", CANN_CALL_NAMESPACE, ("InplacePartialRotaryMul", "_triton_rope_siso"), "cann/ops-transformer/attention/rope", "existing", conditions=(("native_layout_and_rotary_partition_not_selected", True),), is_variant_set=True)),
    ("router", _s("ffn", "MoE Router Gate", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm-ascend/vllm_ascend/ops/fused_moe/moe_router.py", "existing", is_variant_set=True)),
    ("routing", _s("ffn", "MoE Token Routing", CANN_CALL_NAMESPACE, ("MoeInitRoutingV3", "MoeTokenPermute"), "cann/ops-transformer/moe/moe_init_routing", "existing", is_variant_set=True)),
    ("sampling", _s("logits", "Token Sampling", CANN_CALL_NAMESPACE, ("TopKTopP", "ArgMaxV2"), "vllm/v1/sample/sampler.py", "existing", is_variant_set=True)),
    ("short_convolution", _s("attention", "Causal Short Conv1D", CANN_CALL_NAMESPACE, ("CausalConv1dUpdate", "CausalConv1d"), "vllm-ascend/vllm_ascend/ops/causal_conv1d.py", "existing", is_variant_set=True)),
    ("sigmoid", _s("attention", "Elementwise Sigmoid", CANN_CALL_NAMESPACE, ("Sigmoid",), "torch_npu/aclnn/sigmoid", "existing")),
    ("silu", _s("ffn", "SiLU Activation", CANN_CALL_NAMESPACE, ("Silu",), "torch_npu/aclnn/silu", "existing")),
    ("situ", _s("ffn", "MoE SiTU Activation", CANN_CALL_NAMESPACE, ("SituMxQuant", "Silu"), "vllm-ascend/csrc/moe/situ_mx_quant", "new_kernel_required", is_variant_set=True)),
    ("situ_mx_quant", _s("ffn", "Fused SiTU MX Quantization", CANN_CALL_NAMESPACE, ("SituMxQuant",), "vllm-ascend/csrc/moe/situ_mx_quant", "new_kernel_required")),
    ("softmax", _s("attention", "Softmax", CANN_CALL_NAMESPACE, ("SoftmaxV2",), "torch_npu/aclnn/softmax", "existing")),
    ("state_gather", _s("attention", "Recurrent State Gather", CANN_CALL_NAMESPACE, ("GatherV2", "IndexSelect"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("state_publication", _s("attention", "State Publication Barrier", "view_reshape", (), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("state_publish", _s("attention", "State Publish Barrier", "view_reshape", (), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing")),
    ("state_scatter", _s("attention", "Recurrent State Scatter", CANN_CALL_NAMESPACE, ("ScatterUpdate", "ScatterNdUpdate"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("state_transfer", _s("attention", "Cross-Rank Recurrent State Transfer", "hccl", ("hcom_send", "hcom_receive"), "vllm-ascend/vllm_ascend/ops/gdn.py", "existing", is_variant_set=True)),
    ("swiglu", _s("ffn", "FFN SwiGLU Activation", CANN_CALL_NAMESPACE, ("SwiGlu", "Swiglu", "SwiGLU"), "cann/ops-transformer/activation/swiglu", "existing", is_variant_set=True)),
    ("tensor_copy", _s("attention", "Device Tensor Copy / Concat", CANN_CALL_NAMESPACE, ("TensorMove", "ConcatD"), "torch_npu/aclnn/copy", "existing", is_variant_set=True)),
    ("tensor_fill", _s("attention", "Device Tensor Fill", CANN_CALL_NAMESPACE, ("Fill", "ZerosLike"), "torch_npu/aclnn/fill", "existing", is_variant_set=True)),
    ("tensor_materialization", _s("attention", "Tensor Contiguous Materialization", CANN_CALL_NAMESPACE, ("TensorMove", "Transpose"), "torch_npu/aclnn/contiguous", "existing", is_variant_set=True)),
    ("tensor_select", _s("logits", "Tensor Index Select", CANN_CALL_NAMESPACE, ("IndexSelect", "GatherV2"), "torch_npu/aclnn/index_select", "existing", is_variant_set=True)),
    ("tensor_view", _TENSOR_VIEW),
    ("token_commit", _s("spec_verify", "Speculative Token Commit", CANN_CALL_NAMESPACE, ("ScatterUpdate", "IndexPut"), "vllm/v1/spec_decode/rejection_sampler.py", "existing", is_variant_set=True)),
    ("topk", _s("ffn", "TopK Selection", CANN_CALL_NAMESPACE, ("TopKV2", "MoeGatingTopK"), "torch_npu/aclnn/topk", "existing", is_variant_set=True)),
    ("tp_allreduce", _s("attention", "TP AllReduce", "hccl", ("hcom_allReduce",), "cann/hccl/allreduce", "existing")),
    ("transfer", _s("attention", "Device Data Transfer", "torch_npu", ("aclrtMemcpyAsync",), "torch_npu/runtime/memcpy", "existing")),
    ("triangular_solve", _s("attention", "Recurrent WY Triangular Solve", "triton", ("SolveTril", "ChunkGatedDeltaRuleFwdPrepare"), "fla-npu/ops/solve_tril.py", "existing", is_variant_set=True)),
    ("vector", _s("attention", "Vector Pointwise Kernel", CANN_CALL_NAMESPACE, ("Mul", "Add"), "torch_npu/aclnn/vector", "existing", is_variant_set=True)),
    ("vision_merge", _s("embedding", "Vision Token Merge", CANN_CALL_NAMESPACE, ("ConcatD", "Reshape"), "vllm/model_executor/models/vision.py", "existing", is_variant_set=True)),
    ("vision_patch_embed", _s("embedding", "Vision Patch Embedding", CANN_CALL_NAMESPACE, ("Conv3D", "Conv2D"), "vllm/model_executor/models/vision.py", "existing", is_variant_set=True)),
    ("vision_projector", _s("embedding", "Vision Multimodal Projector", CANN_CALL_NAMESPACE, ("MatMulV2", "MatMulV3"), "vllm/model_executor/models/vision.py", "existing", is_variant_set=True)),
    ("view", _TENSOR_VIEW),
    ("zero_fill", _s("attention", "Zero Buffer Fill", CANN_CALL_NAMESPACE, ("ZerosLike", "Fill"), "torch_npu/aclnn/fill", "existing", is_variant_set=True)),
)
_FAMILY_REGISTRY = MappingProxyType(dict(_FAMILY_DECLARATIONS))


def _lookup_registry_spec(
    family: str, recipe: str, *, strict: bool = False,
) -> Slot[OperatorRecipeSpec]:
    exact = _RECIPE_REGISTRY.get((family, recipe))
    if exact is not None:
        return Slot.of(exact)
    stem = _normalize_recipe_stem(recipe)
    if stem != recipe:
        by_stem = _RECIPE_REGISTRY.get((family, stem))
        if by_stem is not None:
            return Slot.of(by_stem)
    if recipe and recipe != family:
        if family in _RECIPE_REQUIRED_FAMILIES:
            return EMPTY_SLOT
        if strict and recipe not in _GEMM_SUBMODULES and stem not in _GEMM_SUBMODULES:
            return EMPTY_SLOT
    return Slot.of(spec) if (spec := _FAMILY_REGISTRY.get(family)) is not None else EMPTY_SLOT


def _infer_backend_stack(kinds: tuple[str, ...], default_stack: str) -> str:
    if not kinds:
        return default_stack
    first = kinds[0]
    lower = first.lower()
    if lower.startswith("hcom_"):
        return "hccl"
    if any(tok in lower for tok in ("moedistribute", "megamoe")):
        return "mc2"
    if lower.startswith(("dsl.", "tilelang.")) or first in {"QuantSparseLightningIndexer", "TileLangFusedKernel"}:
        return "tilelang"
    if (lower.endswith("_kernel") or "_kernel" in lower
            or first in {"_remap_sort", "_pack_candidates", "_prepare_local_sort_inputs",
                         "_merge_owner_prefix", "_merge_candidates", "_pack_t1_peer",
                         "_pack_token_peer", "_pack_token_peer_tiled", "_triton_rope_siso", "_triton_rope"}
            or first.startswith(("ChunkGatedDeltaRule", "ChunkFwd", "ChunkKda", "RecurrentKda",
                                 "RecurrentGatedDeltaRule", "PoolKey", "SolveTril"))):
        return "triton"
    if lower.startswith("aclrt") or first in {"CmoPrefetch"}:
        return "torch_npu"
    return CANN_CALL_NAMESPACE if default_stack == "view_reshape" else default_stack


class _ContractCarrier(Protocol):
    @property
    def ports(self) -> OpPortContract: ...
    @property
    def quant(self) -> OpQuantContract: ...
    @property
    def sharding(self) -> OpShardingContract: ...
    @property
    def execution(self) -> OpExecutionContract: ...
    @property
    def capture(self) -> Slot[PhysicalCaptureDeclaration]: ...


def operator_contract_wire(op: _ContractCarrier | None) -> WireFields:
    """Project typed operator declarations into the structure and export vocabulary."""
    if op is None:
        return {}
    execution = op.execution
    declarations = (
        op.ports, op.quant, op.sharding, execution.attention, execution.moe, execution.recurrent, execution.speculation,
        execution.fusion, execution.memory, execution.lowering, execution.pointwise, execution.runtime, execution.token_work,
    )
    result: WireFields = {}
    for declaration in declarations:
        if is_empty_canonical_default(declaration):
            continue
        for key, value in declaration.canonical_fields(project_sparse_field).items():
            if value is not JsonNull.NULL and value != []:
                result[key] = value
    for extended in (execution.matrix, execution.transport, execution.kernels, execution.operands, execution.rewrite):
        if extended.present:
            for key, value in extended.value.canonical_fields(project_sparse_field).items():
                if value is not JsonNull.NULL and value != []:
                    result.setdefault(key, value)
    for label, field in (
        ("group_axis", op.sharding.group_axis), ("comm_axis", op.sharding.comm_axis),
        ("aclnn_symbol", execution.lowering.aclnn_symbol), ("kernel", execution.lowering.kernel),
        ("native_kind", execution.lowering.native_kind),
    ):
        if field.present:
            result[label] = field.value.value
    if execution.lowering.native_kinds:
        result["native_kinds"] = tuple(kind.value for kind in execution.lowering.native_kinds)
    if execution.fusion.member_recipes:
        result["fused_from"] = execution.fusion.member_recipes
    if op.capture.present:
        capture = op.capture.value
        for key, capture_field in (
            ("graph_captured", capture.graph_captured), ("capture_mode", capture.mode),
            ("capture_layer", capture.layer), ("capture_segment_key", capture.segment),
            ("capture_epoch", capture.epoch), ("graph_segment", capture.segment_ordinal),
            ("graph_bucket", capture.bucket), ("producer_scope", capture.producer_scope),
        ):
            projected = project_sparse_field(capture_field)
            if projected is not JsonNull.NULL:
                result[key] = projected
    return result


def _operator_declarations(operator: WireMap) -> WireFields:
    # Historical structure documents carry declaration fields in this wire object.
    fields = wire_map(wire_field(operator, "metadata"))
    semantic_fields = wire_map(wire_field(fields, "semantic_metadata"))
    declarations: WireFields = {**semantic_fields, **fields}
    execution = wire_map(wire_field(operator, "execution"))
    for contract in (
        wire_map(wire_field(operator, "ports")), wire_map(wire_field(operator, "quant")),
        wire_map(wire_field(operator, "sharding")), *(wire_map(value) for value in execution.values()),
    ):
        declarations.update((key, value) for key, value in contract.items()
                            if value is not JsonNull.NULL and value != [])
    return declarations


def _structure_operator(operator: WireMap) -> StructureOperator:
    return StructureOperator.from_wire({**operator, "metadata": _operator_declarations(operator)})


def _matmul_kinds_and_conditions(op: WireMap, meta: WireMap) -> tuple[tuple[str, ...], WireFields]:
    if op["family"] == "grouped_gemm":
        return ("GroupedMatmul",), {
            "optional_bias": wire_truth(wire_field(meta, "bias")),
            "epilogue_scope": "declared_matrix_and_dequantization_only",
        }
    ntv = wire_field(meta, "native_tensor_view")
    if wire_field(wire_map(ntv), "kind") == "transpose_batchmatmul":
        return ("TransposeBatchMatMul",), {"optional_bias": wire_truth(wire_field(meta, "bias"))}
    act_fmt, wt_fmt = wire_field(meta, "activation_format"), wire_field(meta, "weight_format")
    operand_fmts = {k: wire_field(meta, k) for k in ("activation_format", "weight_format", "output_format") if k in meta}
    if wire_text(act_fmt) in _QUANT_ACT_FORMATS:
        return ("QuantBatchMatmulV3", "QuantBatchMatmulV4"), {
            "native_version_not_selected": True, "optional_bias": wire_truth(wire_field(meta, "bias")),
            "operand_formats": operand_fmts,
        }
    if wire_text(wt_fmt) in _WEIGHT_ONLY_QUANT_FORMATS:
        return ("WeightQuantBatchMatmulV2",), {"optional_bias": wire_truth(wire_field(meta, "bias")), "operand_formats": operand_fmts}
    groups = wire_field(meta, "matrix_groups", 1)
    if isinstance(groups, (int, float, str)) and int(groups) > 1:
        return ("BatchMatMulV2", "TransposeBatchMatMul"), {"optional_bias": wire_truth(wire_field(meta, "bias"))}
    return ("MatMulV2", "MatMulV3"), {"optional_bias": wire_truth(wire_field(meta, "bias"))}


def _is_matmul_op(op: WireMap, meta: WireMap) -> bool:
    return wire_field(meta, "program_kind") == "matmul" or wire_text(wire_field(op, "family")) in _MATMUL_FAMILIES


def _contract_kinds(contract: Slot[Contract]) -> tuple[str, ...]:
    if not contract.present or not contract.value:
        return ()
    fields = contract.value
    if wire_text(fields[0]) in _CONTRACT_NATIVE:
        return (wire_text(fields[1]),)
    if wire_text(fields[0]) in _NATIVE_CONTRACT:
        return (wire_text(fields[0]),)
    return ()


_KV_QUANT_DTYPES = frozenset({"int8", "fp8", "fp8_e4m3", "fp8_e4m3fn", "hif8", "hifloat8"})


def _attention_kinds(meta: WireMap) -> tuple[tuple[str, ...], WireFields]:
    view = wire_map(wire_field(meta, "attention_tensor_view"))
    kind = view.get("kind")
    if kind == "indexed_latent" or wire_field(meta, "program_kind") == "indexed_attention":
        geom = wire_field(meta, "indexed_attention_geometry")
        kv_dt = str(geom.get("cache_dtype") or "").strip().lower() if isinstance(geom, dict) else ""
        kinds = (
            ("KvQuantSparseFlashAttentionVllm",)
            if kv_dt in _KV_QUANT_DTYPES
            else ("SparseFlashAttention",)
        )
    elif kind == "mixed_quant_shared_kv":
        kinds = (MIXED_QUANT_NATIVE_KIND,)
    elif kind == "shared_kv":
        kinds = (shared_kv_native_name(
            compressor_kind=wire_text(wire_field(view, "compressor_kind")),
            arch_family=wire_text(wire_field(view, "arch_family")),
            cache_dtype=wire_text(wire_field(view, "cache_dtype")),
        ),)
    else:
        kinds = ("FusedInferAttentionScore",)
    return kinds, {"native_layout_dispatch_and_auxiliary_outputs_not_selected": True}


def native_implementation(op: WireMap, contract: Slot[Contract]) -> Slot[WireValue]:
    meta = _operator_declarations(op)
    explicit = wire_field(meta, "native_implementation")
    if wire_truth(explicit):
        return Slot.of(explicit)
    if op.get("source_boundary") == "call" or op["family"] == "barrier":
        return EMPTY_SLOT
    if op.get("source_boundary") == "kernel" and isinstance(wire_field(meta, "native_kind"), str):
        return Slot.of({
            "native_kinds": (wire_field(meta, "native_kind"),),
            "selection": "declared_source_kernel_boundary",
            "basis": "implementation_binding",
            "conditions": {},
        })
    native_names = wire_field(meta, "native_kinds")
    native_kinds = (native_names,) if isinstance(native_names, str) else wire_array(native_names)
    native_kind = wire_text(wire_field(meta, "native_kind"))
    if not native_kinds and native_kind:
        native_kinds = (native_kind,)
    if native_kinds:
        kinds = tuple(str(kind) for kind in native_kinds if str(kind).strip())
        if kinds:
            return Slot.of({
                "native_kinds": kinds,
                "selection": "compatible_semantic_boundary; runtime_selection_not_implied",
                "basis": "explicit_native_identity",
                "conditions": {"native_identity_not_selected": True},
            })
    family, recipe = str(op.get("family") or ""), str(op.get("recipe") or "")
    stem = _normalize_recipe_stem(recipe)
    exact = _RECIPE_REGISTRY.get((family, recipe)) or (
        _RECIPE_REGISTRY.get((family, stem)) if stem != recipe else None
    )
    unknown_required_recipe = bool(
        family in _RECIPE_REQUIRED_FAMILIES and recipe and recipe != family and exact is None
    )
    kinds = _contract_kinds(contract)
    conditions: WireFields = {}
    if not kinds and family == "attention" and (
        wire_truth(wire_field(meta, "attention_tensor_view")) or wire_field(meta, "program_kind") == "indexed_attention"
    ):
        kinds, conditions = _attention_kinds(meta)
    if not kinds and exact is not None:
        kinds, conditions = exact.native_kinds, dict(exact.conditions)
    if not kinds and family == "attention" and not unknown_required_recipe:
        kinds, conditions = _attention_kinds(meta)
    if not kinds and _is_matmul_op(op, meta):
        kinds, conditions = _matmul_kinds_and_conditions(op, meta)
    if not kinds and not unknown_required_recipe:
        spec = _FAMILY_REGISTRY.get(family)
        if spec is not None:
            kinds, conditions = spec.native_kinds, dict(spec.conditions)
    if not kinds:
        return EMPTY_SLOT
    return Slot.of({
        "native_kinds": kinds,
        "selection": "compatible_semantic_boundary; runtime_selection_not_implied",
        "basis": "declared_semantics_and_tensor_boundary",
        "conditions": conditions,
    })


_NATIVE_FUSION_ROLE_KINDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "mla_prolog": ("MlaPrologV3",),
    "hc_post": ("HcPost",),
    "hc_pre": ("HcPre",),
})


def _operator_contract(operator: WireMap, contract: Slot[Contract]) -> Slot[Contract]:
    return contract if contract.present else predicted_contract(_structure_operator(operator))


def operator_birth_certificate(
    operator: WireMap,
    contract: Slot[Contract] = EMPTY_SLOT,
    *,
    block: str = "",
    resolved_kinds: Slot[tuple[str, ...]] = EMPTY_SLOT,
    strict: bool = False,
) -> OperatorRecipeSpec:
    """Resolve the closed ``OperatorRecipeSpec`` birth certificate for one node."""
    contract = _operator_contract(operator, contract)
    meta = _operator_declarations(operator)
    family = str(operator.get("family") or "")
    recipe = str(operator.get("recipe") or "")
    stem = _normalize_recipe_stem(recipe)
    registered = _lookup_registry_spec(family, recipe, strict=strict)
    if registered.present:
        base = registered.value
    else:
        if strict:
            raise ModelingError(f"unregistered_operator_taxonomy:{family}:{recipe}")
        base = _s(
            "attention", f"Unmodeled {family or 'op'}", "unmodeled", (),
            "mindie-sim/structure_implementations:unmodeled",
            readiness="unmodeled",
        )
    if _is_matmul_op(operator, meta) and (family, recipe) not in _RECIPE_REGISTRY:
        gemm_info = _GEMM_SUBMODULES.get(recipe) or _GEMM_SUBMODULES.get(stem)
        if gemm_info is not None:
            base = replace(base, block=gemm_info[0], submodule=gemm_info[1], source_ref=gemm_info[2])
    structure_block = wire_text(wire_field(meta, "structure_block"))
    resolved_block = (
        block if block in VALID_BLOCKS
        else structure_block if structure_block in VALID_BLOCKS
        else "logits" if (str(operator.get("op_id") or "").endswith(".final_norm") or recipe == "final_norm")
        else base.block
    )
    if operator.get("source_boundary") == "call" or family in _ZERO_KERNEL_FAMILIES:
        return replace(base, block=resolved_block, backend_stack="view_reshape", native_kinds=())
    has_explicit_kinds = wire_truth(wire_field(meta, "native_kinds")) or wire_truth(wire_field(meta, "native_kind"))
    if family == "native_fusion" and not resolved_kinds.present and not has_explicit_kinds:
        fusion_role = (wire_text(wire_field(meta, "fusion_role")) or wire_text(wire_field(meta, "fusion_kind")) or recipe).strip().lower()
        declared = _NATIVE_FUSION_ROLE_KINDS.get(fusion_role)
        if declared is not None:
            resolved_kinds = Slot.of(declared)
    kinds = (resolved_kinds.value if resolved_kinds.present
             else tuple(_implementation_kinds(native_implementation(operator, contract).value_or(JsonNull.NULL)))) or base.native_kinds
    if base.backend_stack == "unmodeled" and not kinds:
        return replace(base, block=resolved_block, backend_stack="unmodeled", native_kinds=(), readiness="unmodeled")
    stack = _infer_backend_stack(kinds, base.backend_stack)
    variant_set = (
        False if (has_explicit_kinds or len(kinds) <= 1)
        else True if (_is_matmul_op(operator, meta) and (family, recipe) not in _RECIPE_REGISTRY)
        else base.is_variant_set
    )
    return replace(
        base, block=resolved_block, backend_stack=stack, native_kinds=kinds,
        is_variant_set=variant_set,
    )


_STATUS_COMPATIBLE = "compatible_not_selected"
_STATUS_DECLARED = "declared_native_implementation"
_NOT_SELECTED = ("not_selected", "unselected", "compatible", "unresolved",
                 "undefined", "none", "candidate", "alternative")


def _implementation_kinds(implementation: WireValue) -> tuple[str, ...]:
    """Return declared native names without treating them as selected."""
    if isinstance(implementation, str):
        return (implementation,)
    fields = wire_map(implementation)
    names = wire_field(fields, "native_kinds")
    if isinstance(names, str):
        return (names,) if names else ()
    if names is JsonNull.NULL:
        name = wire_text(wire_field(fields, "native_kind"))
        return (name,) if name else ()
    return tuple(name for name in wire_array(names) if isinstance(name, str) and name)


def _first_native(implementation: WireValue) -> WireValue:
    kinds = _implementation_kinds(implementation)
    return kinds[0] if len(kinds) == 1 else JsonNull.NULL


def _selection_fact(implementation: WireValue, *, source: str) -> Slot[WireFields]:
    """Interpret a declared selection without inferring it from a name count."""
    fields = wire_map(implementation)
    if wire_field(fields, "selected") is False:
        return EMPTY_SLOT
    selection = wire_field(fields, "selection")
    if selection is JsonNull.NULL:
        return EMPTY_SLOT
    native = _first_native(implementation)
    if isinstance(selection, Mapping):
        if wire_field(selection, "selected") is False:
            return EMPTY_SLOT
        basis = wire_text(wire_field(selection, "basis")) or wire_text(wire_field(selection, "kind"))
        declared = wire_text(wire_field(selection, "native"))
        if wire_field(selection, "selected") is True or declared or basis in {
            "selected_software_plan", "declared_selection",
        }:
            if native is JsonNull.NULL:
                native = declared or wire_text(wire_field(selection, "implementation")) or JsonNull.NULL
            return Slot.of({"native": native, "selected_by": source,
                            "evidence": basis or "declared_selection", "plan": selection})
        return EMPTY_SLOT
    if isinstance(selection, str):
        text = selection.strip()
        if not text or any(token in text.lower() for token in _NOT_SELECTED):
            return EMPTY_SLOT
        return Slot.of({"native": text if native is JsonNull.NULL else native,
                        "selected_by": source, "evidence": text, "plan": {"selection": text}})
    if selection is True or wire_field(fields, "selected") is True:
        return Slot.of({"native": native, "selected_by": source,
                        "evidence": "declared_selection", "plan": JsonNull.NULL})
    return EMPTY_SLOT


def _fusion_boundary(fields: WireMap) -> WireMap:
    return wire_map(wire_field(fields, "fusion_boundary"))


def _fusion_selection(fields: WireMap) -> Slot[WireFields]:
    boundary = _fusion_boundary(fields)
    if not boundary:
        return EMPTY_SLOT
    native = _first_native(wire_field(boundary, "native"))
    plan = {key: bound for key in (
        "implementation", "program_profile", "submitted_kernels", "semantic_phase_count", "timing_basis",
    ) if (bound := wire_field(boundary, key)) is not JsonNull.NULL}
    return Slot.of({"native": native, "selected_by": "operator.metadata.fusion_boundary",
                    "evidence": "selected_software_plan", "plan": plan})


def _selection(native: WireValue, source: str, evidence: str) -> Slot[WireFields]:
    return Slot.of({"native": str(native), "selected_by": source,
                    "evidence": evidence, "plan": JsonNull.NULL})


def _selected_native(operator: WireMap) -> Slot[WireFields]:
    """Find a declared selection without implying an observed execution."""
    fields = _operator_declarations(operator)
    native_call = wire_map(wire_field(fields, "native_call"))
    api = wire_map(wire_field(native_call, "api"))
    for record in (api, native_call):
        for key in ("entry", "aclnn_symbol", "abi_id"):
            native = wire_field(record, key)
            if wire_truth(native):
                return _selection(native, "operator.metadata.native_call", "declared_native_call_boundary")
    symbol = wire_field(fields, "aclnn_symbol")
    if wire_truth(symbol):
        return _selection(symbol, "operator.metadata.aclnn_symbol", "declared_native_call_boundary")
    binding = wire_map(wire_field(fields, "implementation_binding"))
    native = wire_field(binding, "implementation")
    if wire_truth(native):
        return _selection(native, "operator.metadata.implementation_binding", "declared_selected_implementation")
    fact = _selection_fact(wire_field(fields, "native_implementation"),
                           source="operator.metadata.native_implementation")
    return fact if fact.present else _fusion_selection(fields)


def _mark_selected(candidates: Sequence[WireFields], selected: Slot[WireFields]) -> None:
    if not selected.present:
        return
    native = wire_field(selected.value, "native")
    for candidate in candidates:
        if wire_truth(native) and candidate["native"] == native:
            candidate["selected"] = True
            candidate["status"] = "selected_declared"


def _candidate(owner_id: str, kind: str, implementation: WireValue, *, explicit: bool, index: int) -> WireFields:
    fields = wire_map(implementation)
    return {
        "candidate_id": f"{owner_id}/native:{kind or index}",
        "native": kind,
        "status": _STATUS_DECLARED if explicit else _STATUS_COMPATIBLE,
        "selected": False, "observed": False,
        "basis": wire_text(wire_field(fields, "basis")) or "declared_semantics_and_tensor_boundary",
        "conditions": wire_map(wire_field(fields, "conditions")),
        "gaps": [] if kind else [{"code": "native_name_unresolved", "detail": {"owner": owner_id}}],
    }


def _execution(operator: WireMap, candidates: Sequence[WireFields], selected: Slot[WireFields]) -> WireFields:
    if selected.present:
        native = wire_text(wire_field(selected.value, "native"))
        match = next((row for row in candidates if native and row["native"] == native), {})
        return {
            "kind": "source_selected_native" if native else "source_selected_plan",
            "selection_state": "selected_declared",
            "selected": {**selected.value, "candidate_id": wire_field(match, "candidate_id")},
            "observed": False,
            "reason": ("declared_software_selection; not a captured occurrence"
                       if native else "a software plan is selected but no unique native API is named"),
        }
    if operator.get("source_boundary") == "call":
        return {"kind": "expanded_source_call", "selection_state": "expanded",
                "selected": JsonNull.NULL, "observed": False,
                "reason": "children carry the native boundaries; the call is not a kernel"}
    if not candidates:
        return {"kind": "unresolved_native_boundary", "selection_state": "unresolved",
                "selected": JsonNull.NULL, "observed": False,
                "reason": "no declared native candidate; see representation gaps"}
    state = "single_compatible_unselected" if len(candidates) == 1 else "multiple_compatible_unselected"
    return {"kind": "candidate_set_only", "selection_state": state,
            "selected": JsonNull.NULL, "observed": False,
            "reason": "declared compatible alternatives are not a runtime selection"}


def native_candidates(
    operator: WireMap, contract: Slot[Contract] = EMPTY_SLOT, *, owner_id: str = "",
) -> tuple[list[WireFields], WireFields, list[WireFields]]:
    """Return candidates, execution, and gaps for one semantic operator."""
    contract = _operator_contract(operator, contract)
    implementation = native_implementation(operator, contract).value_or(JsonNull.NULL)
    fields = wire_map(wire_field(operator, "metadata"))
    explicit = wire_truth(wire_field(fields, "native_implementation"))
    kinds = _implementation_kinds(implementation)
    fusion = _fusion_boundary(fields)
    if not kinds and fusion:
        implementation = wire_field(fusion, "native")
        explicit = False
        kinds = _implementation_kinds(implementation)
    owner = owner_id or wire_text(wire_field(operator, "op_id")) or "operator"
    candidates = [_candidate(owner, kind, implementation, explicit=explicit, index=index)
                  for index, kind in enumerate(kinds)]
    selected = _selected_native(operator)
    _mark_selected(candidates, selected)
    execution = _execution(operator, candidates, selected)
    gaps: list[WireFields] = []
    if not kinds:
        gaps.append({
            "code": "native_candidate_unmodeled",
            "detail": {"family": wire_field(operator, "family"), "recipe": wire_field(operator, "recipe"),
                       "native_tensor_abi": "declared" if contract.present else "unavailable"},
        })
    if selected.present and wire_truth(wire_field(selected.value, "native")) and not any(
        candidate["selected"] for candidate in candidates
    ):
        gaps.append({"code": "selected_native_not_in_candidates",
                     "detail": {"selected": selected.value["native"],
                                "candidates": [candidate["native"] for candidate in candidates]}})
    return candidates, execution, gaps


class OperatorStructure(TypedDict):
    contract: WireValue
    values: WireFields
    semantic_refs: WireValue
    native_candidates: list[WireFields]
    native_execution: WireFields
    birth_certificate: OperatorRecipeSpec
    gaps: list[WireValue]


def operator_structure(
    operator: WireMap, contract: Slot[Contract] = EMPTY_SLOT, *, semantic_refs: Sequence[WireValue] = (),
    owner_id: str = "", context: ValueContext = EMPTY_VALUE_CONTEXT,
) -> OperatorStructure:
    """Recognize one operator's values, birth certificate and native candidates."""
    contract = _operator_contract(operator, contract)
    values = typed_values(_structure_operator(operator), contract, context=context)
    candidates, execution, gaps = native_candidates(operator, contract, owner_id=owner_id)
    kinds = tuple(wire_text(wire_field(candidate, "native")) for candidate in candidates)
    cert = operator_birth_certificate(operator, contract, resolved_kinds=Slot.of(kinds))
    selection = wire_field(values, "selection")
    if wire_truth(selection) and not wire_truth(wire_field(execution, "plan_selection")):
        execution["plan_selection"] = selection
    unique: list[WireValue] = []
    for gap in (*wire_array(values["gaps"]), *gaps):
        if gap not in unique:
            unique.append(gap)
    return {
        "contract": contract.value if contract.present else JsonNull.NULL, "values": values,
        "semantic_refs": list(semantic_refs) if semantic_refs else JsonNull.NULL,
        "native_candidates": candidates, "native_execution": execution,
        "birth_certificate": cert, "gaps": unique,
    }


def region_structure(
    implementation: WireValue, *, region_id: str, semantic_refs: Sequence[WireValue] = (),
) -> WireFields:
    """Describe one declared fused or cross-layer region and its native boundary."""
    kinds = _implementation_kinds(implementation)
    candidates = [_candidate(region_id, kind, implementation, explicit=True, index=index)
                  for index, kind in enumerate(kinds)]
    selected = _selection_fact(implementation, source="subgraph.declared_implementation")
    _mark_selected(candidates, selected)
    execution: WireFields
    if selected.present:
        native = wire_truth(wire_field(selected.value, "native"))
        candidate_id = next((c["candidate_id"] for c in candidates if c["selected"]), JsonNull.NULL)
        execution = {
            "kind": "declared_native_region" if native else "declared_region_plan",
            "selection_state": "selected_declared",
            "selected": {**selected.value, "candidate_id": candidate_id},
            "observed": False,
            "reason": ("declared region implementation; not a captured occurrence"
                       if native else "a region plan is selected without a unique native API"),
        }
    elif candidates:
        state = "single_compatible_unselected" if len(candidates) == 1 else "multiple_compatible_unselected"
        execution = {"kind": "candidate_set_only", "selection_state": state,
                     "selected": JsonNull.NULL, "observed": False,
                     "reason": "declared native names are correspondences, not a selection"}
    else:
        execution = {"kind": "semantic_region_only", "selection_state": "unresolved",
                     "selected": JsonNull.NULL, "observed": False,
                     "reason": "no declared native region implementation"}
    return {"semantic_refs": list(semantic_refs) if semantic_refs else JsonNull.NULL,
            "native_candidates": candidates, "native_execution": execution}
