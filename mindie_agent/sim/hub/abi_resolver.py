# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve caller and provider ABI eligibility without building an operator program.

Logical node attributes supply ABI facts that are specific to the call: cache
format, local head geometry, optional providers, and MoE transport geometry.
Implementation IDs distinguish caller contracts with different physical ports
or preparation, even when they share a binary entry point. Provider symbols
are checked against the injected snapshot; resolution itself performs no I/O.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from typing import Literal

from mindie_agent.contracts.cann_abi import CannVersionSpec, parse_cann_version
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import (
    AbiCapabilityResolver,
    AbiEntryRecord,
    CannAbiSnapshot,
    LayerQuantBinding,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.leaf_specs import KdaCallerAbi, SpecializedVectorAbi
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.schema.abi import AbiQueryKey, ProbedAbiEntry
from mindie_agent.sim.schema.stack import ManifestBinding, StackTrack

_Soc = Literal["A2", "A3", "A5"]
_Launch = Literal[
    "aclnn", "catlass", "triton", "fla_npu", "hccl", "shmem", "megamoe", "torch_composite",
    "ascendc", "tilelang", "third_party_wheel",
]
_Origin = Literal["caller", "stack_policy", "auto_default"]
_ARCH22 = frozenset({"A2", "A3"})
_FLOAT16 = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_MXFP4 = frozenset({"mxfp4", "mx_fp4", "fp4_e2m1", "float4_e2m1fn_x2"})
_DECODE_ROLES = frozenset({"decode", "draft", "verify"})
_MXFP8 = frozenset({"mxfp8", "mx_fp8"})
_QFA_PROVIDER = "cann_ops_transformer.ops.quant_flash_attn"


@lru_cache(maxsize=64)
def load_cann_abi_snapshot(
    soc_arch: _Soc,
    cann_version: str | CannVersionSpec = "9.3",
    *,
    installed_providers: frozenset[str] = frozenset(),
) -> CannAbiSnapshot:
    """Project the sealed matrix at one release and provider installation."""
    selected = default_abi_registry().snapshot_for(
        soc_arch, cann_version, installed_providers=installed_providers,
    )
    seal = selected.catalog.payload_sha256
    index: dict[str, list[str]] = {}
    records = []
    for row in selected.entries:
        for symbol in sorted({row.abi_id, row.symbol_or_kernel}):
            index.setdefault(symbol, []).append(row.entry_id)
        records.append(AbiEntryRecord(
            row.entry_id, row.abi_id, row.symbol_or_kernel, row.min_cann_version,
            row.max_cann_version, row.optional_provider_pkg, row.device_kernel_expansion,
            _source_ref(row),
        ))
    return CannAbiSnapshot(
        selected.cann_version, soc_arch, frozenset(index),
        f"sim/_data/abi/cann_abi_matrix_{soc_arch.lower()}.json#sha256={seal}",
        tuple((symbol, tuple(ids)) for symbol, ids in index.items()), seal, tuple(records),
    )


def _source_ref(row: ProbedAbiEntry) -> str:
    ref = row.source_ref
    return f"{ref.repository}@{ref.revision}:{ref.relative_path}"


def mqsmla_heads_supported(heads: int) -> bool:
    """Accept the padded eight-head shard and complete sixteen-head faces."""
    return heads == 8 or (heads >= 16 and heads % 16 == 0)


def gdn_chunk64_supported(keys: int, values: int, key_dim: int, value_dim: int) -> bool:
    """Check the BF16/FP32 stack wrapper's local GDN geometry."""
    return (
        keys > 0
        and values in {keys, 2 * keys, 3 * keys, 4 * keys}
        and (key_dim, value_dim) == (128, 128)
    )


@dataclass(frozen=True, slots=True)
class _Abi:
    implementation: str
    symbol: str
    launch: _Launch = "aclnn"
    source: str = ""
    aclnn_entry: str = ""

    def binding(
        self,
        origin: _Origin,
        reason: str | None,
        snapshot: CannAbiSnapshot,
        row: ProbedAbiEntry | None = None,
        *,
        verified_ports: bool = False,
    ) -> ResolvedAbiCapability:
        symbol = row.symbol_or_kernel if row is not None else self.symbol
        basis = "caller_unverified" if origin == "caller" else "composite_fallback"
        if row is not None:
            if row.vllm_ascend_track == "unmerged_pr":
                basis = "proposed_pr"
            else:
                basis = row.verification_basis(_release(snapshot)) if verified_ports else "range_inferred_shipping"
        return ResolvedAbiCapability(
            self.implementation,
            self.aclnn_entry or (symbol if symbol.startswith("aclnn") else ""),
            row is not None,
            reason,
            self.launch,
            origin,
            None,
            upstream_source_ref=_source_ref(row) if row is not None else self.source or snapshot.source_ref,
            abi_id=row.abi_id if row is not None else self.symbol,
            abi_verification_basis=basis,
            device_kernel_expansion=row.device_kernel_expansion if row is not None else (),
        )


_FIA = _Abi("fused_infer_attention_score", "aclnnFusedInferAttentionScore")
_DENSE_C8 = replace(
    _FIA,
    implementation="gqa_int8_nz_gather_bf16_fia",
    source="vllm_ascend/attention/attention_v1.py:1497,1605,1760,1840",
)
_MQSMLA = _Abi(
    "aclnn_mixed_quant_sparse_flash_mla",
    "aclnnMixedQuantSparseFlashMla",
    source="vllm_ascend/attention/dsa_v41.py:692-705,802",
)
_FLASH_MLA = _Abi(
    "flash_mla_tnd_pa_bbnd_ntd",
    "aclnnFlashMla",
    source="vllm_ascend/attention/mla_v1.py:1090-1110,3021,3500",
)
_DSA = _Abi("sparse_flash_mla", "aclnnSparseFlashMla")
_QFA_TND = _Abi(
    "qfa_mxfp8_tnd",
    _QFA_PROVIDER,
    source="vllm_ascend/attention/attention_c8_mxfp.py:630,688,731,903",
)
_QFA_N2TGD = replace(_QFA_TND, implementation="qfa_mxfp8_n2tgd")
_GDN_ARCH22 = _Abi(
    "gdn_prefill_fla_chunk64_external_qk_kv",
    "aclnnChunkGatedDeltaRuleArch22",
    "fla_npu",
    "vllm_ascend/ops/gdn.py:59-65,825-946",
)
_GDN_ARCH35 = _Abi("gdn_prefill_arch35", "aclnnChunkGatedDeltaRuleArch35")
_GDN_DECODE = _Abi("vllm_ascend_gdn_decode", "aclnnRecurrentGatedDeltaRule")
_KDA = _Abi("kda_recurrent_raw_beta", "aclnnRecurrentKda", source="vllm_ascend/ops/kda.py:28-55")
_KIMI_KDA = replace(
    _KDA,
    implementation="kda_recurrent_fp32_preprocessed_beta",
    source="vllm_ascend/ops/kimi_kda.py:194-202,570-596,677-689",
)
_KDA_PREFILL = _Abi("kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd", "fla_npu")
_MEGA = _Abi(
    "cann_megamoe_fusion",
    "cann_ops_transformer.ops.mega_moe",
    "megamoe",
    "vllm_ascend/ops/fused_moe/routed_experts.py:122,180",
    "aclnnMegaMoe",
)
_FUSED_MC2 = _Abi("dispatch_ffn_combine", "_C_ascend.dispatch_ffn_combine", "torch_composite")
_ALL_TO_ALL_V = _Abi("alltoallv", "HcclAlltoAllV", "hccl")
_ALL_TO_ALL = _Abi("alltoall", "HcclAlltoAll", "hccl")
_ALL_GATHER = _Abi("allgather", "HcclAllGather", "hccl")
_REDUCE_SCATTER = _Abi("reduce_scatter", "HcclReduceScatter", "hccl")
_MOE_ALLGATHER = {
    (combine, sp): replace(abi, implementation=f"moe_{abi.implementation}_{group}")
    for combine, abi in ((False, _ALL_GATHER), (True, _REDUCE_SCATTER))
    for sp, group in ((False, "dp_pcp"), (True, "ep_sp"))
}
_MC2 = {
    (arch, stage): _Abi(f"mc2_{stage}_arch{family}", f"aclnnMoeDistribute{stage.title()}V{version}")
    for arch, family, version in (("A2", 22, 2), ("A3", 22, 2), ("A5", 35, 3))
    for stage in ("dispatch", "combine")
}
_GROUPED_GEMM = _Abi("grouped_gemm", "aclnnGroupedMatmulV4")
_GROUPED_SWIGLU = _Abi("grouped_matmul_swiglu_quant_v2", "aclnnGroupedMatmulSwigluQuantV2")
_GROUPED_SWIGLU_A5 = replace(_GROUPED_SWIGLU, symbol="aclnnGroupedMatmulSwigluQuantWeightNzV2")
_GROUPED_CAT = _Abi("catlass_grouped_gemm_bf16", "catlass::gemm::BlockMmad", "catlass")
_STATIC_ABIS = {
    "mla_prolog": _Abi("vllm_ascend_mla_prolog_v3", "aclnnMlaPrologV3WeightNz"),
    "quant_four_over_six_a5": _Abi("mindie_sd_quant_four_over_six_a5", "aclnnQuantFourOverSixA5V2"),
    "inplace_partial_rotary_mul": _Abi(
        "inplace_partial_rotary_mul", "aclnnInplacePartialRotaryMul"
    ),
    "swiglu": _Abi("swiglu", "aclnnSwiGlu"),
    "moe_gating_topk": _Abi(
        "moe_gating_topk",
        "aclnnMoeGatingTopK",
        source="vllm_ascend/ops/fused_moe/router/fused_topk_router.py:122,224",
    ),
    "adalayernorm": _Abi("mindie_sd_adalayernorm", "aclnnAdaLayerNormV2"),
    "norm_rope_concat": _Abi("mindie_sd_norm_rope_concat", "aclnnNormRopeConcat"),
    "eagle_ffn": _Abi("mindie_sd_eagle_ffn", "aclnnEagleFfnV2", "catlass"),
    "eagle_bsa": _Abi("mindie_sd_eagle_bsa", "aclnnEagleBlockSparseAttention"),
    "eagle_qbsa": _Abi("mindie_sd_eagle_qbsa", "aclnnEagleQuantBlockSparseAttention"),
    "ring_attention_update": _Abi("ring_attention_update", "aclnnRingAttentionUpdate"),
    SpecializedVectorAbi.UNIT_OFFSET_RMS: _Abi("gemma_rmsnorm", "aclnnGemmaRmsNorm"),
    "add_rmsnorm": _Abi("add_rmsnorm", "_C_ascend.add_rms_norm_bias", "torch_composite"),
    "allreduce": _Abi("allreduce", "HcclAllreduce", "hccl"),
    "alltoallv": _ALL_TO_ALL_V,
    "alltoall": _ALL_TO_ALL,
    "allgather": _ALL_GATHER,
    "reduce_scatter": _REDUCE_SCATTER,
}
_KIND_ALIASES = {
    "gqa": "attention",
    "gqa_attention": "attention",
    "paged_mla_attention": "paged_mla",
    "mqsmla_attention": "dsa",
    "sparse_flash_attention": "dsa",
    "dit_attention": "attention",
    "grouped_gemm": "grouped_moe",
    "moe_routing": "moe_gating_topk",
    "moe_mc2": "moe_transport",
    "mc2": "moe_transport",
    "mc2_dispatch": "moe_transport",
    "mc2_combine": "moe_transport",
    "megamoe": "moe_transport",
    "moe_alltoallv": "alltoallv",
    "moe_router": "moe_gating_topk",
    "sparse_flash_mla": "dsa",
    "kda_decode": "kda",
    "kda_prefill": "kda",
}
_KNOWN_ABIS = (
    _FIA,
    _DENSE_C8,
    _MQSMLA,
    _FLASH_MLA,
    _DSA,
    _QFA_N2TGD,
    _QFA_TND,
    _GDN_ARCH22,
    _GDN_ARCH35,
    _GDN_DECODE,
    _KDA,
    _KIMI_KDA,
    _KDA_PREFILL,
    _MEGA,
    _FUSED_MC2,
    _GROUPED_GEMM,
    _GROUPED_SWIGLU,
    _GROUPED_SWIGLU_A5,
    _GROUPED_CAT,
    *_STATIC_ABIS.values(),
    *_MC2.values(),
    *_MOE_ALLGATHER.values(),
)


@dataclass(frozen=True, slots=True)
class _Call:
    op: LogicalOpNode
    arch: _Soc
    quant: LayerQuantBinding
    layout: str
    policy: StackBindingPolicy
    attrs: Mapping[str, str | int | float | bool | Enum | None]
    feature_plan: ResolvedFeaturePlan | None
    providers: frozenset[str]

    @property
    def fused_mode(self) -> int:
        if self.feature_plan is not None:
            return self.feature_plan.moe.enable_fused_mc2
        return self.number("enable_fused_mc2", 2 if self.op.semantic_kind == "megamoe" else 0)

    @property
    def moe_comm_method(self) -> str:
        if self.feature_plan is not None:
            return self.feature_plan.moe.moe_comm_policy
        return self.text("moe_comm_method")

    @property
    def mc2_comm_alg(self) -> str:
        if self.feature_plan is not None:
            return self.feature_plan.moe.mc2_comm_alg
        return self.text("mc2_comm_alg", "default")

    def text(self, key: str, default: str = "") -> str:
        value = self.attrs.get(key, default)
        return str(value.value if isinstance(value, Enum) else value)

    def number(self, key: str, default: int = 0) -> int:
        value = self.attrs.get(key)
        return value if type(value) is int else default

    def flag(self, key: str, default: bool = False) -> bool:
        return self.attrs.get(key, default) is True

    @property
    def decode(self) -> bool:
        return self.op.role in _DECODE_ROLES or (
            self.op.role == "mixed" and self.policy.role == "pd_decode"
        )

    @property
    def combine(self) -> bool:
        return self.op.semantic_kind == "mc2_combine" or self.text("comm_stage") == "combine"


def _attention(call: _Call) -> tuple[tuple[_Abi, ...], str | None]:
    cache_quant = call.text("fa_quant_mode")
    if cache_quant == "mxfp8_qfa":
        budget = call.number("local_gqa_ratio") * call.number("max_query_tokens")
        qfa = _QFA_N2TGD if 0 < budget <= 80 else _QFA_TND
        if call.arch == "A5":
            return (qfa,), None
        return (), f"{qfa.implementation}:requires_a5"
    if (
        cache_quant == "int8_c8"
        and call.op.role in {"prefill", "mixed"}
        and not call.decode
        and call.number("prefix_tokens") > 0
        and call.layout in {"NZ", "PA_NZ", "FRACTAL_NZ"}
    ):
        return (_DENSE_C8,), None
    return (_FIA,), None


def _mla(call: _Call, kind: str) -> tuple[tuple[_Abi, ...], str | None]:
    if call.layout == "PACKED_LATENT" or call.op.semantic_kind == "mqsmla_attention":
        if (
            call.arch == "A5"
            and call.layout == "PACKED_LATENT"
            and call.quant.activation_dtype in {"bf16", "bfloat16"}
            and call.number("kv_heads", 1) == 1
            and call.number("head_dim", 512) == 512
            and call.number("rope_dim", 64) == 64
            and mqsmla_heads_supported(call.number("local_q_heads", 8))
        ):
            return (_MQSMLA,), None
        return (), f"{_MQSMLA.implementation}:requires_a5_packed_latent_geometry"
    if kind == "dsa":
        return (_DSA,), None
    if call.decode and call.flag("mrv2"):
        heads = call.number("local_q_heads")
        counts = {8, 12, 64, 96}
        if (
            call.arch == "A5"
            and call.layout in {"PA_BBND", "PA_BSND", "ND", "TND"}
            and call.quant.activation_dtype in _FLOAT16
            and call.text("kv_dtype", "bf16") in _FLOAT16
            and call.number("pcp", 1) == 1
            and heads in counts
            and heads * call.number("dcp", 1) in counts
            and call.number("kv_lora_rank", 512) == 512
            and call.number("rope_dim", 64) == 64
            and call.number("page_size", 128) == 128
            and not call.flag("windowed")
            and not call.flag("noncausal")
        ):
            return (_FLASH_MLA, _FIA), None
        return (_FIA,), f"{_FLASH_MLA.implementation}:ineligible_arch_layout_or_geometry"
    return (_FIA,), None


def _recurrent(call: _Call, kind: str) -> tuple[tuple[_Abi, ...], str | None]:
    if kind == "kda":
        if not call.decode:
            return (_KDA_PREFILL,), None
        return ((_KIMI_KDA if call.text("kda_caller") == KdaCallerAbi.PREPROCESSED_FP32 else _KDA),), None
    if call.decode or kind == "gdn_decode":
        return (_GDN_DECODE,), None
    gdn = _GDN_ARCH22 if call.arch in _ARCH22 else _GDN_ARCH35
    if not (
        call.quant.activation_dtype in {"bf16", "bfloat16"}
        and call.text("state_dtype", "fp32") == "fp32"
        and gdn_chunk64_supported(
            call.number("local_k_heads", 1),
            call.number("local_v_heads", 1),
            call.number("key_dim", 128),
            call.number("value_dim", 128),
        )
    ):
        return (), f"{gdn.implementation}:ineligible_chunk64_geometry_or_dtype"
    if call.arch in _ARCH22 and not call.flag("fla_npu_available", True):
        return (), f"{gdn.implementation}:fla_npu_unavailable"
    return (gdn,), None


def _ordinary_moe(call: _Call) -> tuple[_Abi, ...]:
    ep = call.number("ep", 1)
    gather = _MOE_ALLGATHER[call.combine, (call.feature_plan.parallel.sp_enabled if call.feature_plan else call.flag("sp"))]
    if call.moe_comm_method == "allgather" or ep <= 1:
        return (gather,)
    if call.moe_comm_method == "alltoallv":
        return (_ALL_TO_ALL_V, _ALL_TO_ALL)
    fallback = _ALL_TO_ALL
    if call.arch == "A2" or (call.arch == "A5" and ep <= call.number("top_k", 1)):
        fallback = gather
    if call.flag("lora") or call.moe_comm_method == "alltoall":
        return (_ALL_TO_ALL,)
    capacity_ok = call.number("num_tokens") <= call.number("mc2_capacity", 256)
    density_ok = call.arch != "A2" or (ep >= 16 and call.number("num_experts") <= 24 * ep)
    if call.moe_comm_method in {"mc2", "always_mc2"} or (capacity_ok and density_ok):
        stage = "combine" if call.combine else "dispatch"
        return (_MC2[call.arch, stage], fallback)
    return (fallback,)


def _fused_moe(call: _Call, abi: _Abi, mode: int) -> str | None:
    ep = call.number("ep", 1)
    if mode == 1:
        if call.arch == "A3" and 1 < ep <= 32 and not call.flag("lora"):
            return None
        return f"{abi.implementation}:ineligible_arch_or_geometry"
    if mode not in {2, 3}:
        return f"{abi.implementation}:unsupported_fused_mc2_mode:{mode}"
    if "cann_ops_transformer" not in call.providers:
        return f"{abi.implementation}:optional_package_unavailable"
    if (
        call.arch == "A2"
        or (mode == 3 and not (
            (call.arch == "A3" and call.quant.activation_dtype == "int8")
            or (call.arch == "A5" and call.quant.activation_dtype in _MXFP4 | _MXFP8)
        ))
        or ep <= 1
        or ep > 64
        or call.mc2_comm_alg == "hierarchy"
        or not call.flag("megamoe_geometry_eligible")
        or call.flag("lora")
        or (call.op.role == "draft" and not call.flag("draft_quant_supported", True))
    ):
        return f"{abi.implementation}:ineligible_arch_or_geometry"
    return None


def _moe(call: _Call) -> tuple[tuple[_Abi, ...], str | None]:
    ordinary = _ordinary_moe(call)
    mode = call.fused_mode
    if not mode or call.moe_comm_method in {
        "allgather",
        "alltoall",
        "alltoallv",
        "mc2",
        "always_mc2",
    }:
        return ordinary, None
    fused = _FUSED_MC2 if mode == 1 else _MEGA
    reason = _fused_moe(call, fused, mode)
    return (ordinary, reason) if reason else ((fused, *ordinary), None)


def _grouped_moe(call: _Call) -> tuple[tuple[_Abi, ...], str | None]:
    activation = call.quant.activation_dtype
    weight = call.quant.ffn_routed_weight
    if (call.feature_plan.fusions.gmm_swiglu_quant if call.feature_plan else call.flag("fuse_swiglu_quant")):
        fused = _GROUPED_SWIGLU_A5 if call.arch == "A5" else _GROUPED_SWIGLU
        int8 = activation == "int8" and weight in (
            {"int8"} if call.arch == "A5" else {"int4", "int8"}
        )
        mx = call.arch == "A5" and any(
            activation in group and weight in group for group in (_MXFP4, _MXFP8)
        )
        if (int8 or mx) and call.layout in {"NZ", "FRACTAL_NZ"}:
            return (fused, _GROUPED_GEMM), None
        return (_GROUPED_GEMM,), f"{fused.implementation}:ineligible_dtype_or_layout"
    if (
        call.flag("catlass_grouped_gemm")
        and activation == weight == "bf16"
        and call.layout in {"NZ", "FRACTAL_NZ"}
    ):
        return (_GROUPED_CAT, _GROUPED_GEMM), None
    return (_GROUPED_GEMM,), None


def _candidates(call: _Call) -> tuple[tuple[_Abi, ...], str | None]:
    kind = _KIND_ALIASES.get(call.op.semantic_kind, call.op.semantic_kind).removeprefix(
        "mindie_sd_"
    )
    if kind == "attention":
        return _attention(call)
    if kind in {"mla", "paged_mla", "dsa"}:
        return _mla(call, kind)
    if kind in {"gdn", "gdn_prefill", "gdn_decode", "kda"}:
        return _recurrent(call, kind)
    if kind == "moe_transport":
        return _moe(call)
    if kind == "grouped_moe":
        return _grouped_moe(call)
    if kind in _STATIC_ABIS:
        return (_STATIC_ABIS[kind],), None
    return (), None


def _comm_modes(call: _Call, binding: ResolvedAbiCapability) -> ResolvedAbiCapability:
    name = binding.implementation_id
    if name in {_MEGA.implementation, _FUSED_MC2.implementation}:
        return replace(
            binding,
            fused_mc2_mode=call.fused_mode,
        )
    if not name.startswith("mc2_") and name != "alltoallv":
        return binding
    activation = call.text("gate_up_activation", call.quant.activation_dtype)
    model_mode = call.number("model_comm_quant_mode")
    is_mx = activation in _MXFP4 | _MXFP8
    if not call.combine and name.startswith("mc2_"):
        quantize = call.flag("dispatch_with_quant", activation not in _FLOAT16)
        model_mode = (4 if call.arch == "A5" and is_mx else 2) if quantize else 0
    elif call.combine and name.startswith("mc2_") and "model_comm_quant_mode" not in call.attrs:
        model_mode = (
            4
            if call.arch == "A5" and activation in _MXFP8 and call.text("mx_scale_alg") != "ceil"
            else 0
        )
    mode = call.number("comm_quant_mode_override", call.number("comm_quant_mode", model_mode))
    algorithm = call.mc2_comm_alg if name.startswith("mc2_") else "default"
    return replace(binding, comm_quant_mode=mode, mc2_comm_alg=algorithm)


def _release(snapshot: CannAbiSnapshot) -> CannVersionSpec:
    version = snapshot.cann_version
    if isinstance(version, str):
        return parse_cann_version(version.removeprefix("cann-").partition("+")[0])
    return version


_LAUNCH_BY_BACKEND: Mapping[str, _Launch] = {
    "cann_aclnn": "aclnn", "hccl_mc2": "hccl", "triton": "triton", "catlass": "catlass",
    "ascendc": "ascendc", "tilelang": "tilelang", "third_party_wheel": "third_party_wheel",
}
_NATIVE_MX = _MXFP4 | _MXFP8 | frozenset({
    "fp8", "fp8_e4m3fn", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2", "hifloat8",
})
_FEATURE_BY_IMPLEMENTATION = {
    "vllm_ascend_mla_prolog_v3": "mla_prolog_fusion",
    "cann_megamoe_fusion": "cann_megamoe_fusion",
    "grouped_matmul_swiglu_quant_v2": "gmm_swiglu_quant_fusion",
    "gdn_prefill_arch35": "gdn_chunk32_prefill",
    "gdn_prefill_fla_chunk64_external_qk_kv": "gdn_chunk64_prefill",
    "kda_recurrent_raw_beta": "recurrent_decode_native_kernels",
    "kda_recurrent_fp32_preprocessed_beta": "recurrent_decode_native_kernels",
}


def _binding_for(entries: tuple[tuple[str, str], ...], op: LogicalOpNode) -> str | None:
    pins = dict(entries)
    return pins.get(op.op_id, pins.get(op.semantic_kind, pins.get(f"lowerings.{op.semantic_kind}")))


def _matches_pin(abi: _Abi, pin: str, rows: tuple[ProbedAbiEntry, ...]) -> bool:
    return pin in {abi.implementation, abi.symbol, abi.aclnn_entry} or any(
        pin in (row.abi_id, row.symbol_or_kernel) for row in rows
    )


def _catalog_candidate(symbol: str, rows: tuple[ProbedAbiEntry, ...]) -> _Abi:
    if rows:
        row = rows[0]
        launch = _LAUNCH_BY_BACKEND.get(row.backend_kind, "torch_composite")
        return _Abi(row.abi_id, symbol, launch)
    launch = "aclnn" if symbol.startswith("aclnn") else "torch_composite"
    return _Abi(symbol, symbol, launch)


class DefaultAbiCapabilityResolver(AbiCapabilityResolver):
    """Resolve caller pins, stack bindings and native candidates against one matrix."""

    def resolve_abi(
        self,
        *,
        logical_op: LogicalOpNode,
        hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding,
        requested_layout: str,
        feature_plan: ResolvedFeaturePlan | None = None,
        abi_query: AbiQueryKey | None = None,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        """Use the typed query's ordered input/output descriptors when supplied."""
        snapshot = cann_abi_snapshot
        env = hw.runtime_env
        reasons: list[str] = []
        if hw.soc_arch != snapshot.soc_arch:
            reasons.append(f"snapshot_arch_mismatch:{snapshot.soc_arch}!={hw.soc_arch}")
            snapshot = replace(snapshot, available_symbols=frozenset(), entries=())
        elif env is not None:
            snapshot = load_cann_abi_snapshot(
                hw.soc_arch, env.cann_version, installed_providers=env.installed_providers,
            )
        providers = frozenset(row.optional_provider_pkg for row in snapshot.entries if row.optional_provider_pkg)
        call = _Call(
            logical_op, hw.soc_arch, quant_binding, requested_layout.upper(), stack_policy,
            dict(logical_op.attrs), feature_plan, providers,
        )
        registry = default_abi_registry()
        release = _release(snapshot)
        track: StackTrack = feature_plan.feature_track if feature_plan else "shipping"
        enabled_ids = feature_plan.enabled_feature_ids if feature_plan else frozenset()
        enabled_passes = frozenset(feature_plan.fusions.enabled_passes) if feature_plan else frozenset()
        candidates, rejection = _candidates(call)

        def rows_for(symbol: str) -> tuple[ProbedAbiEntry, ...]:
            if symbol not in snapshot.available_symbols:
                return ()
            return tuple(
                row for row in registry.lookup(symbol, hw.soc_arch)
                if row.supports_cann_version(release)
                and row.optional_provider_pkg in providers | {None}
                and (row.vllm_ascend_track == "merged" or (
                    track in {"proposed", "target"} and row.required_mechanism_id in enabled_ids
                ))
            )

        def bind(abi: _Abi, origin: _Origin) -> ResolvedAbiCapability:
            rows = rows_for(abi.symbol)
            reason = f"symbol_unavailable:{abi.symbol}"
            dtypes = {call.quant.activation_dtype, call.quant.ffn_routed_weight, call.text("kv_dtype")}
            if abi_query is not None:
                dtypes.update(port.dtype for port in (*abi_query.operands, *abi_query.outputs))
            if hw.soc_arch != "A5" and (dtypes & _NATIVE_MX or abi.symbol == _QFA_PROVIDER):
                rows, reason = (), "unsupported_hardware_precision"
            if rows and abi_query is not None:
                query = replace(
                    abi_query, abi_id=abi.symbol, soc_arch=hw.soc_arch, sku_id=hw.canonical_sku,
                    stack_or_cann_version=release.raw_version,
                    pr_track="shipping" if origin == "caller" and track == "eager" else track,
                    enabled_stack_passes=enabled_passes if feature_plan else abi_query.enabled_stack_passes,
                )
                verdict = registry.verify(
                    query, installed_providers=providers, manifest_bindings=manifest_bindings,
                )
                rows = tuple(row for row in rows if row.entry_id == verdict.matched_entry_id) if verdict.status in {
                    "admitted_shipping", "admitted_proposed_pr",
                } else ()
                reason = verdict.rejection_reason or "entry_outside_snapshot"
            if rows:
                binding = abi.binding(origin, " -> ".join(reasons) or None, snapshot, rows[0], verified_ports=abi_query is not None)
                feature_id = _FEATURE_BY_IMPLEMENTATION.get(abi.implementation)
                flags = enabled_ids & {feature_id, rows[0].required_mechanism_id}
                binding = replace(binding, active_feature_flags=flags)
                binding = _comm_modes(call, binding)
                if env is not None and (abi.launch == "hccl" or binding.comm_quant_mode is not None or binding.fused_mc2_mode):
                    binding = replace(binding, hccl_expansion_mode=env.hccl_op_expansion_mode)
                return binding
            if abi.implementation != "analytical":
                detail = "caller_pin_unverified:" if origin == "caller" else ""
                reasons.append(f"{abi.implementation}:{detail}{reason}")
            return abi.binding(origin, " -> ".join(reasons) or None, snapshot)

        caller_pin = _binding_for(stack_policy.caller_pins, logical_op)
        if caller_pin is not None:
            abi = next((item for item in (*candidates, *_KNOWN_ABIS)
                        if _matches_pin(item, caller_pin, rows_for(item.symbol))), None)
            return bind(abi or _catalog_candidate(caller_pin, rows_for(caller_pin)), "caller")
        if stack_policy.stack_id == "raw-eager" or track == "eager":
            reasons.append("raw-eager:stack_defaults_disabled")
        else:
            pins = feature_plan.resolved_abi_pins if feature_plan else stack_policy.stack_bindings
            stack_pin = _binding_for(pins, logical_op)
            if stack_pin is not None:
                abi = next((item for item in candidates if _matches_pin(item, stack_pin, rows_for(item.symbol))), None)
                if stack_pin == "analytical":
                    return bind(_Abi("analytical", "", "torch_composite"), "stack_policy")
                if abi is None and not candidates and rows_for(stack_pin):
                    abi = _catalog_candidate(stack_pin, rows_for(stack_pin))
                if abi is not None:
                    binding = bind(abi, "stack_policy")
                    if binding.abi_available:
                        return binding
                    reasons.pop()
                reasons.append(f"{stack_pin}:stack_binding_unavailable_or_ineligible")
            if rejection:
                reasons.append(rejection)
            if not candidates and not rejection and rows_for(logical_op.semantic_kind):
                candidates = (_catalog_candidate(logical_op.semantic_kind, rows_for(logical_op.semantic_kind)),)
            for abi in candidates:
                binding = bind(abi, "auto_default")
                if binding.abi_available:
                    if reasons:
                        binding = replace(binding, fallback_reason=" -> ".join((*reasons, abi.implementation)))
                    return binding
        implementation = f"{logical_op.semantic_kind}_composite"
        return _Abi(implementation, "", "torch_composite").binding(
            "auto_default", " -> ".join((*(reasons or ["no_native_binding"]), implementation)), snapshot,
        )
