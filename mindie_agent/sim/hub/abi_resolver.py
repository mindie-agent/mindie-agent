# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve operator ABI eligibility and binary symbol bindings without executing kernels.

[Role]
  Match logical operators and caller contracts against the injected Ascend CANN
  and runtime ABI snapshot, resolving executable symbols, layouts, and capability
  gaps before leaf lowering.
[Invariants]
  Pure lookup against declared logical-node attributes, quant bindings, and the
  provided ABI snapshot; unsupported shapes or symbols fail closed as typed
  CapabilityGap records rather than falling back silently.
[Timeouts & Locks]
  In-memory table lookup and LRU-cached resolution only; no I/O, subprocesses,
  or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input graphs, global registries, or disk.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, isfinite, prod
from re import error as RegexError
from re import fullmatch
from types import MappingProxyType
from typing import Literal, NoReturn, Protocol, TypeAlias

from mindie_agent.contracts.abi_invocation import AbiEcosystem, L1BackendKind
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_CALL_NAMESPACE,
    CannCallNamespace,
)
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
    SCATTER_PA_KV_CACHE,
)
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.cann_abi import CannVersionSpec, parse_cann_version
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry as ProbedAbiRegistry
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.backends.abi_registry import mqsmla_heads_supported as mqsmla_heads_supported
from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.expert_slots import NGP18_REASON
from mindie_agent.sim.catalog.paired_sfa import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    OpFamilyId,
    SortedLabels,
    domain_id_text,
)
from mindie_agent.sim.ir.domain_types import (
    AbiPinBinding,
    CannSymbolEntry,
    KernelId,
    StackBindingEntry,
    SymbolName,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import (
    NO_FEATURE_PLAN,
    AbiCapabilityResolver,
    AbiEntryRecord,
    CannAbiSnapshot,
    LayerQuantBinding,
    LeafFamilyRegistry,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    StackBindingPolicy,
    validate_executable_abi,
)
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    TRITON_QK_NORM_ROPE_CACHE_ABI,
    KdaCallerAbi,
    SpecializedVectorAbi,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    SuperKernelRegionSpec,
    TensorSpec,
    routed_activation_dtype,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.op_semantics import (
    CollectiveSemantics,
    NormPointwiseSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.abi import (
    AbiBackendKind,
    AbiQueryKey,
    OperandPortSig,
    ProbedAbiEntry,
    SocArch,
    resolve_l1_backend_kind,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.stack import ManifestBinding, StackTrack

_Soc = SocArch
_Launch = Literal[
    CannCallNamespace, "catlass", "triton", "fla_npu", "hccl", "shmem", "megamoe",
    "ascendc", "tilelang", "pto", "third_party_wheel", "ascend_custom_ops", "torch_npu",
]
_Origin = Literal["caller", "stack_policy", "auto_default"]
_ABI_BACKEND_BY_LAUNCH: Mapping[_Launch, AbiBackendKind] = MappingProxyType({
    CANN_CALL_NAMESPACE: CANN_API_BACKEND,
    "catlass": "catlass",
    "triton": "triton",
    "fla_npu": "third_party_wheel",
    "hccl": "hccl_mc2",
    "shmem": "hccl_mc2",
    "megamoe": "hccl_mc2",
    "ascendc": "ascendc",
    "tilelang": "tilelang",
    "pto": L1BackendKind.TILELANG_PTO.value,
    "third_party_wheel": "third_party_wheel",
    "ascend_custom_ops": "ascend_custom_ops",
    "torch_npu": "torch_npu",
})
_ARCH22 = frozenset({"A2", "A3"})
_FLOAT16 = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_MXFP4 = frozenset({"mxfp4", "mx_fp4", "fp4_e2m1", "float4_e2m1fn_x2"})
_DECODE_ROLES = frozenset({"decode", "draft", "verify"})
_MXFP8 = frozenset({"mxfp8", "mx_fp8"})
_INDEX_SCALE_BYTE_DTYPES = frozenset({"uint8", "fp8_e8m0"})
_QFA_PROVIDER = "cann_ops_transformer.ops.quant_flash_attn"
_FOLDED_INDEX_ROWS = 8
_FOLDED_INDEX_KEY_BYTES = 64
_FOLDED_INDEX_SCALE_BYTES = 4
_FOLDED_INDEX_RECORD_BYTES = _FOLDED_INDEX_ROWS * (_FOLDED_INDEX_KEY_BYTES + _FOLDED_INDEX_SCALE_BYTES)


def resolve_abi_registry() -> ProbedAbiRegistry:
    """Return the sealed ProbedAbiRegistry via the authorized Hub L2 resolver boundary."""
    return default_abi_registry()


def is_shipping_abi_available(symbol: str, soc_arch: str) -> bool:
    """Return True iff ``symbol`` is shipping-available on ``soc_arch`` via the Hub L2 boundary."""
    return default_abi_registry().is_shipping_available(symbol, soc_arch)


def load_cann_abi_snapshot(
    soc_arch: _Soc,
    cann_version: str | CannVersionSpec = "9.3",
    *,
    installed_providers: tuple[str, ...] | frozenset[str] = (),
) -> CannAbiSnapshot:
    """Project one immutable registry revision at a release and provider installation."""
    return _load_cann_abi_snapshot(default_abi_registry(), soc_arch, cann_version, frozenset(installed_providers))


class _SnapshotLoader(Protocol):
    def __call__(
        self, registry: ProbedAbiRegistry, soc_arch: _Soc, cann_version: str | CannVersionSpec,
        installed_providers: frozenset[str],
    ) -> CannAbiSnapshot: ...


_snapshot_cache: Callable[[_SnapshotLoader], _SnapshotLoader] = lru_cache(maxsize=64)


@_snapshot_cache
def _load_cann_abi_snapshot(
    registry: ProbedAbiRegistry, soc_arch: _Soc, cann_version: str | CannVersionSpec,
    installed_providers: frozenset[str],
) -> CannAbiSnapshot:
    # Registry identity binds the cache key to precisely the revision being read.
    selected = registry.snapshot_for(soc_arch, cann_version, installed_providers=installed_providers)
    soc_arch = selected.catalog.device_arch
    seal = selected.catalog.payload_sha256
    index: dict[str, list[str]] = {}
    records = []
    for row in selected.entries:
        for symbol in sorted({row.abi_id, row.symbol_or_kernel}):
            index.setdefault(symbol, []).append(row.entry_id)
        records.append(AbiEntryRecord(
            row.entry_id, row.abi_id, row.symbol_or_kernel,
            row.min_cann_version,
            row.max_cann_version,
            row.optional_provider_pkg.value_or(""), row.device_kernel_expansion,
            _source_ref(row),
            graph_motif=row.graph_motif,
        ))
    return CannAbiSnapshot(
        selected.cann_version, soc_arch, tuple(index),
        registry.catalog_source_ref(soc_arch),
        tuple(CannSymbolEntry(SymbolName(symbol), tuple(map(KernelId, ids))) for symbol, ids in index.items()), seal, tuple(records),
    )


def _source_ref(row: ProbedAbiEntry) -> str:
    ref = row.source_ref
    return f"{ref.repository}@{ref.revision}:{ref.relative_path}"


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
    launch: _Launch = CANN_CALL_NAMESPACE
    source: str = ""
    cann_entry: str = ""

    def binding(
        self,
        origin: _Origin,
        reason: Slot[str],
        snapshot: CannAbiSnapshot,
        row: ProbedAbiEntry,
        *,
        verified_ports: bool = False,
    ) -> ResolvedAbiCapability:
        basis: Literal["verified_shipping", "range_inferred_shipping", "proposed_pr", "caller_unverified", "composite_fallback"]
        basis = "range_inferred_shipping"
        if row.upstream_track == "unmerged_pr":
            basis = "proposed_pr"
        elif verified_ports:
            basis = row.verification_basis(_release(snapshot)).value
        expansion = row.device_kernel_expansion
        if row.symbol_or_kernel == SCATTER_PA_KV_CACHE and snapshot.soc_arch == "A2" and "ScatterPaKvCache" not in expansion:
            expansion = ("ScatterPaKvCache", *expansion)
        elif self == _INDEX_SCALE_SCATTER:
            expansion = ("ScatterNdUpdate",)
        return ResolvedAbiCapability(
            self.implementation, self.cann_entry or row.symbol_or_kernel, True, reason,
            self.launch, origin, Slot(), upstream_source_ref=_source_ref(row), abi_id=row.abi_id,
            abi_verification_basis=basis, device_kernel_expansion=expansion,
            l1_backend=resolve_l1_backend_kind(
                row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=row.symbol_or_kernel,
            ),
        )


_AFFINE_SLICE = _Abi(cann_symbols.InplaceCopy, "aclnnSlice")
_AFFINE_CONTIGUOUS = _Abi(cann_symbols.InplaceCopy, "aclnnContiguous")
_EMBEDDING = _Abi("embedding", "aclnnEmbedding")
_KV_RMS_ROPE_CACHE = _Abi(cann_symbols.KvRmsNormRopeCacheV2, cann_symbols.KvRmsNormRopeCacheV2)
_EMBEDDING_SIMT_ROW_BYTES = 2048
_EMBEDDING_GATHER_MIN_INDICES = 32
_EMBEDDING_MAX_ELEMENTS = (1 << 31) - 1


_FIA = _Abi("fused_infer_attention_score", cann_symbols.FusedInferAttentionScore)
_GELU = _Abi(
    cann_symbols.Gelu, cann_symbols.Gelu,
    source="cann/ops-nn@c38129ea1e58d3c1a035f83f14a8589f288e529e:activation/gelu/README.md",
)
_GELU_MIN_CANN = parse_cann_version("9.3.0")
_SOURCE_VECTOR_MIN_CANN = _GELU_MIN_CANN
_ROUTER_MATH_SOURCE = "cann/ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:math/"
_ROUTER_NN_SOURCE = "cann/ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
_ROUTER_SOURCE_ABIS = MappingProxyType({
    "router_softmax": _Abi(
        "declared_sampling", cann_symbols.Softmax, source=_ROUTER_NN_SOURCE + "activation/softmax_v2/README.md",
    ),
    "router_onehot": _Abi(
        "declared_sampling", cann_symbols.OneHot, source=_ROUTER_MATH_SOURCE + "one_hot/README.md",
    ),
    **dict.fromkeys(("router_mask_sum", "router_prob_sum"), _Abi(
        "declared_sampling", cann_symbols.ReduceSum, source=_ROUTER_MATH_SOURCE + "reduce_sum/README.md",
    )),
    "router_prob_positive": _Abi(
        "declared_sampling", cann_symbols.GtScalar, source=_ROUTER_MATH_SOURCE + "greater/README.md",
    ),
    "router_prob_divisor": _Abi(
        "declared_sampling", cann_symbols.SWhere, source=_ROUTER_MATH_SOURCE + "select/README.md",
    ),
    "router_gather_expert_scale": _Abi(
        "declared_sampling", cann_symbols.Index, source=_ROUTER_NN_SOURCE + "index/index/README.md",
    ),
})
_PAGED_MLA_FIA = replace(_FIA, implementation="paged_mla_attention")
_DYNAMIC_MX_QUANT = _Abi(cann_symbols.DynamicMxQuant, cann_symbols.DynamicMxQuant)
_DENSE_C8 = replace(
    _FIA,
    implementation="gqa_int8_nz_gather_bf16_fia",
    source=evidence.SOURCE_ATTENTION_ATTENTION_V1_PY_1497_1605_1760_1840.reference,
)
_MQSMLA = _Abi(
    "cann_mixed_quant_sparse_flash_mla",
    cann_symbols.MixedQuantSparseFlashMla,
    source=evidence.SOURCE_ATTENTION_DSA_V41_PY_692_705_802.reference,
)
_MQSMLA_DSL_SYMBOL = "tilelang_dsl.mixed_quant_sparse_flash_mla"
_MQSMLA_DSL = _Abi(
    _MQSMLA_DSL_SYMBOL,
    _MQSMLA_DSL_SYMBOL,
    "third_party_wheel",
    source=evidence.SOURCE_ATTENTION_DSA_V41_PY_692_705_802.reference,
)
_NEG_SIG = lookup_abi_signature("Neg")
NEG_ABI_ID: str = _NEG_SIG.abi_id if _NEG_SIG is not None else "Neg"
_NEG = _Abi("ssa_vector", NEG_ABI_ID)
_FLASH_MLA = _Abi(
    "flash_mla_tnd_pa_bbnd_ntd",
    cann_symbols.FlashMla,
    source=evidence.SOURCE_ATTENTION_MLA_V1_PY_1090_1110_3021_3500.reference,
)
_DSA = _Abi("sparse_flash_mla", cann_symbols.SparseFlashMla)
_QFA_TND = _Abi(
    "qfa_mxfp8_tnd",
    _QFA_PROVIDER,
    source=evidence.SOURCE_ATTENTION_ATTENTION_C8_MXFP_PY_630_688_731_903.reference,
)
_QFA_N2TGD = replace(_QFA_TND, implementation="qfa_mxfp8_n2tgd")
_QFA_NATIVE = "aclnnQuantFlashAttn"
_FILL_SCALAR = "aclnnInplaceFillScalar"
_SOFTPLUS = "aclnnSoftplus"
_QSA_MASK_PREP = "_prepare_qsa_mask_words_kernel"
_QSA_OUTPUT_COPY = "_copy_qsa_fia_output_kernel"
_GDN_ARCH22 = _Abi(
    "gdn_prefill_fla_chunk64_external_qk_kv",
    cann_symbols.ChunkGatedDeltaRuleArch22,
    "fla_npu",
    evidence.SOURCE_OPS_GDN_PY_59_65_825_946.reference,
)
_GDN_A3 = replace(_GDN_ARCH22, symbol=cann_symbols.ChunkGatedDeltaRule, launch=CANN_CALL_NAMESPACE)
_GDN_A5 = _Abi("gdn_prefill_arch35", cann_symbols.ChunkGatedDeltaRule)
_GDN_PREFILL_BY_ARCH: Mapping[_Soc, _Abi] = MappingProxyType({
    "A2": _GDN_ARCH22, "A3": _GDN_A3, "A5": _GDN_A5,
})
_GDN_DECODE = _Abi("ascend_gdn_decode", cann_symbols.RecurrentGatedDeltaRule)
_GDN_OUTPUT = _Abi("gdn_recurrent_output", "chunk_fwd_kernel_o", "triton")
# The registered cache-transfer leaf models the same directional byte flow
# for every catalog entry. The binding retains each entry's own ABI ID.
_OFFLOAD_TRANSFER_LEAF = "OffloadKVExchangeKernel"
_OFFLOAD_EXCHANGE = _Abi(_OFFLOAD_TRANSFER_LEAF, _OFFLOAD_TRANSFER_LEAF, "third_party_wheel")
_OFFLOAD_GATHER = _Abi(_OFFLOAD_TRANSFER_LEAF, "OffloadEntryGatherKernel", "third_party_wheel")
_OFFLOAD_SPARSE_KV = _Abi(_OFFLOAD_TRANSFER_LEAF, "OffloadKVSparseCopyKernel", "third_party_wheel")
_OFFLOAD_SPARSE_MOE = _Abi(_OFFLOAD_TRANSFER_LEAF, "OffloadMoeSparseCopyKernel", "third_party_wheel")
_SWAP_BLOCKS = _Abi(_OFFLOAD_TRANSFER_LEAF, "_C_ascend.swap_blocks_batch", "ascend_custom_ops")
_OFFLOAD_ABIS = frozenset({_OFFLOAD_EXCHANGE, _OFFLOAD_GATHER, _OFFLOAD_SPARSE_KV, _OFFLOAD_SPARSE_MOE, _SWAP_BLOCKS})
_KDA = _Abi("kda_recurrent_raw_beta", cann_symbols.RecurrentKda, source=evidence.SOURCE_OPS_KDA_PY_28_55.reference)
_KIMI_KDA = replace(
    _KDA,
    implementation="kda_recurrent_fp32_preprocessed_beta",
    source=evidence.SOURCE_OPS_KIMI_KDA_PY_194_202_570_596_677_689.reference,
)
_KDA_VERIFY = _Abi("_kda_recoverssm_verify_kernel", "_kda_recoverssm_verify_kernel", "triton")
_KDA_PREFILL = _Abi("kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd", "fla_npu")
_MEGA = _Abi(
    "cann_megamoe_fusion",
    "cann_ops_transformer.ops.mega_moe",
    "megamoe",
    evidence.SOURCE_OPS_FUSED_MOE_ROUTED_EXPERTS_PY_122_180.reference,
    cann_symbols.MegaMoe,
)
_FUSED_MC2 = _Abi("dispatch_ffn_combine", "_C_ascend.dispatch_ffn_combine", "ascend_custom_ops")
_ALL_TO_ALL_V = _Abi("alltoallv", "HcclAlltoAllV", "hccl")
_ALL_TO_ALL = _Abi("alltoall", "HcclAlltoAll", "hccl")
_ALL_GATHER = _Abi("allgather", "HcclAllGather", "hccl")
_REDUCE_SCATTER = _Abi("reduce_scatter", "HcclReduceScatter", "hccl")
_ROUTE_NORMALIZE = _Abi(cann_symbols.Div, cann_symbols.Div)
_HCCL_SEND = _Abi("hcom_send_", "HcclSend", "hccl")
_COMPRESSOR_RING_UPDATE = _Abi("_cache_update_kernel", "_cache_update_kernel", "triton")
_DCP_FP32_INDEXER = _Abi(
    "VllmAscendQuantLightningIndexerV2", "VllmAscendQuantLightningIndexerV2", "ascend_custom_ops",
)
_CANDIDATE_BLOCKS = _Abi("_pack_indices_kernel", "_prepare_indexer_indices_kernel", "triton")
_CANDIDATE_GATHER = _Abi(cann_symbols.Gather, cann_symbols.Gather)
# These index preparation calls share the declared-work sparse indexer leaf.
_INDEX_CACHE_FOLD = _Abi("_pack_indices_kernel", "_fold_indexer_rows", "triton")
_KEYPOOL_PACK = _Abi("_pack_indices_kernel", "_pack_indices_kernel", "triton")
_CANDIDATE_PACK_ABIS = MappingProxyType({
    symbol: _Abi(symbol, symbol, "triton") for symbol in ("_pack_candidates", "_pack_sorted_candidates")
})
_CANDIDATE_MERGE_ABIS = MappingProxyType({
    symbol: _Abi(symbol, symbol, "triton") for symbol in ("_merge_owner_prefix", "_merge_candidates")
})
_MXFP4_INDEX_QUERY = _Abi("_quantize_mxfp4_indexer_kernel", "_quantize_mxfp4_indexer_kernel", "triton")
_MXFP4_INDEX_STORE = _Abi("_write_mxfp4_indexer_cache_kernel", "_write_mxfp4_indexer_cache_kernel", "triton")
_MXFP4_QLI = _Abi(PACKAGED_QUANT_LIGHTNING_INDEXER, PACKAGED_QUANT_LIGHTNING_INDEXER, "ascend_custom_ops")
_REGION_SCORE = _Abi("npu_indexer_region_score", cann_symbols.IndexerRegionScore, "ascend_custom_ops")
_REGION_SUMMARY_ABIS = MappingProxyType({
    phase: _Abi(symbol, symbol, "triton")
    for phase, symbol in (("decode", "_update_decode"), ("prefill", "_update_prefill"), ("verify", "_update_verify"))
})
_MOE_ALLGATHER = MappingProxyType({
    (combine, sp): replace(abi, implementation=f"moe_{abi.implementation}_{group}")
    for combine, abi in ((False, _ALL_GATHER), (True, _REDUCE_SCATTER))
    for sp, group in ((False, "dp_pcp"), (True, "ep_sp"))
})
_MC2_DISPATCH_ARCH22 = _Abi("mc2_dispatch_arch22", cann_symbols.MoeDistributeDispatchV2)
_MC2_COMBINE_ARCH22 = _Abi("mc2_combine_arch22", cann_symbols.MoeDistributeCombineV2)
_MC2 = MappingProxyType({
    ("A2", "dispatch"): _MC2_DISPATCH_ARCH22,
    ("A2", "combine"): _MC2_COMBINE_ARCH22,
    ("A3", "dispatch"): _MC2_DISPATCH_ARCH22,
    ("A3", "combine"): _MC2_COMBINE_ARCH22,
    ("A5", "dispatch"): _Abi("mc2_dispatch_arch35", cann_symbols.MoeDistributeDispatchV3),
    ("A5", "combine"): _Abi("mc2_combine_arch35", cann_symbols.MoeDistributeCombineV3),
})
_GROUPED_GEMM = _Abi("grouped_gemm", cann_symbols.GroupedMatmulV4)
_GROUPED_SWIGLU = _Abi("grouped_matmul_swiglu_quant_v2", cann_symbols.GroupedMatmulSwigluQuantV2)
_GROUPED_SWIGLU_A5 = replace(_GROUPED_SWIGLU, symbol=cann_symbols.GroupedMatmulSwigluQuantWeightNzV2)
_GROUPED_SWIGLU_A3 = replace(_GROUPED_SWIGLU, symbol=cann_symbols.GroupedMatmulSwigluQuant)
_GROUPED_SWIGLU_RECIPE = "grouped_gate_up_swiglu_quant"
SHARED_SWIGLU_RECIPE = "ascend_shared_dequant_swiglu_quant"
SHARED_SWIGLU_GATE_RECIPE = "shared_gate_up_int32"
SwiGluBoundary: TypeAlias = Literal["shared_dequant", "shared_accumulator", "grouped_epilogue"]
_LEGACY_GROUPED_SWIGLU_BOUNDARY: Mapping[str, Slot[SwiGluBoundary]] = MappingProxyType({
    _GROUPED_SWIGLU_RECIPE: Slot.of("grouped_epilogue"),
})
_SHARED_SWIGLU = _Abi(cann_symbols.DequantSwigluQuant, cann_symbols.DequantSwigluQuant)
_SWIGLU_GROUP_QUANT = _Abi(cann_symbols.SwiGluQuant, "_C_ascend.npu_swiglu_group_quant", "ascend_custom_ops")
_SHARED_SWIGLU_ALIGNMENT = 64
_SHARED_SWIGLU_MIN_GATE_WIDTH = 128
_GROUPED_CAT = _Abi("catlass_grouped_gemm_bf16", "catlass::gemm::BlockMmad", "catlass")
_ADD_NORM_QUANT = _Abi(cann_symbols.AddRmsNormDynamicQuant, cann_symbols.AddRmsNormDynamicQuant)
_ADD_NORM_MX = _Abi(cann_symbols.AddRmsNormDynamicMxQuant, cann_symbols.AddRmsNormDynamicMxQuant)
_BLOCK_QUANT = _Abi(cann_symbols.DynamicBlockQuantV2, cann_symbols.DynamicBlockQuantV2)
_RMS_NORM_MX = replace(_BLOCK_QUANT, symbol=cann_symbols.RmsNormDynamicMxQuant)
_NORM_QUANT_KINDS = frozenset({"add_rmsnorm_quant", "rmsnorm_quant", "ascend_native_norm_quant"})
_L2NORM = _Abi("l2norm_fwd_kernel2_loop", "l2norm_fwd_kernel2_loop", "triton")
_PAGED_CACHE_SCATTER = _Abi(SCATTER_PA_KV_CACHE, SCATTER_PA_KV_CACHE, "ascend_custom_ops")
_TORCH_CACHE_SCATTER = replace(_PAGED_CACHE_SCATTER, launch="torch_npu")
_SCATTER_PA_CACHE = _Abi("ScatterPaCache", "ScatterPaCache")
_SCATTER_ND_SK = _Abi("ScatterNdUpdateSk", "_C_ascend.npu_scatter_nd_update_sk", "ascend_custom_ops")
_KV_COMPRESS_EPILOG_V2 = _Abi(cann_symbols.KvCompressEpilog, "KvCompressEpilogV2", "ascend_custom_ops")
_GATING_TOPK_MAX_SCORE_OPERANDS = 2
_INDEX_SCALE_SCATTER = _Abi("index_scale_scatter", cann_symbols.ScatterNdUpdate)
_GBSA = _Abi(GBSA_GQA_IMPLEMENTATION, cann_symbols.BlockSparseAttention)
_MINIMAX_QK_CACHE = _Abi(TRITON_QK_NORM_ROPE_CACHE_ABI, TRITON_QK_NORM_ROPE_CACHE_ABI, "triton")
_GEMMA_RMS_NORM = _Abi("torch_npu.npu_rms_norm", cann_symbols.GemmaRmsNorm)
_GEMMA_RMS_KERNEL = cann_symbols.GemmaRmsNorm.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_SPARSE_FLOAT_ATTENTION = _Abi(
    "SparseFlashAttentionVllm", cann_symbols.SparseFlashAttentionVllm, "ascend_custom_ops",
)
_PAIRED_FLOAT_ATTENTION = replace(_SPARSE_FLOAT_ATTENTION, implementation=PAIRED_SFA_FLOAT_RECIPE)
_PAIRED_QUANT_ATTENTION = _Abi(
    cann_symbols.KvQuantSparseFlashAttention, cann_symbols.KvQuantSparseFlashAttentionVllm, "ascend_custom_ops",
)
_PACKED_SFA_CALLER = "npu_kv_quant_sparse_flash_attention_vllm"
_PACKED_SFA_DTYPES = frozenset({"int8", "fp8_e4m3fn", "fp8_e5m2"})
_SPARSE_PREFILL = _Abi("pcp_sparse_mla_prefill", cann_symbols.SparseFlashAttention)
_PAGED_CACHE_SCATTER_NZ = _Abi(cann_symbols.ScatterPaKvCache, cann_symbols.ScatterPaKvCache)
_C8_ROUND = _Abi(cann_symbols.Clamp, cann_symbols.Round)
_TRANSPOSE_BATCHMATMUL = _Abi("torch_npu.npu_transpose_batchmatmul", "torch_npu.npu_transpose_batchmatmul", "torch_npu")
_MATRIX_NZ = _Abi(cann_symbols.MatmulWeightNz, cann_symbols.MatmulWeightNz)
_DCP_BATCHED_PACK_MAX_HEAD_DIM = 2048
_DCP_BATCHED_PACK_ROWS_PER_CORE = 8
_DCP_HEAD_SCATTER_MAX_HEAD_DIM = 512
_DCP_PACK_TENSOR_RANK = 3
_DCP_VECTOR_CORES_BY_ARCH: Mapping[str, int] = MappingProxyType({"A2": 48, "A3": 48, "A5": 64})
_DCP_OUTPUT_PACK_BATCHED = _Abi(
    "_pack_dcp_output_lse_batched_kernel", "_pack_dcp_output_lse_batched_kernel", "triton",
)
_DCP_LSE_MERGE_HEAD_SCATTER = _Abi(
    "_fused_dcp_lse_combine_head_scatter_kernel", "_fused_dcp_lse_combine_head_scatter_kernel", "triton",
)
_TRITON_INDEXER_QUANT_CACHE_INT8 = _Abi(
    "_indexer_quant_cache_int8_kernel", "_indexer_quant_cache_int8_kernel", "triton",
)
_FUSED_EH_NORM = _Abi("_fused_eh_norm_kernel", "_fused_eh_norm_kernel", "triton")
_STATIC_ABIS = MappingProxyType({
    "pad": _Abi("constant_pad_nd", cann_symbols.ConstantPadNd),
    "add": _Abi(cann_symbols.Add, cann_symbols.Add),
    "neg": _NEG,
    "scalar_add": _Abi(cann_symbols.Adds, cann_symbols.Adds),
    "mul": _Abi(cann_symbols.Mul, cann_symbols.Mul),
    "argmax": _Abi(cann_symbols.ArgMax, cann_symbols.ArgMax),
    "not_equal": _Abi(cann_symbols.NeTensor, cann_symbols.NeTensor),
    "inplace_index_copy": _Abi(cann_symbols.InplaceIndexCopy, cann_symbols.InplaceIndexCopy),
    "dcp_query_pack": _Abi("_q_gather_prep_head_major_kernel", "_q_gather_prep_head_major_kernel", "triton"),
    "dcp_output_pack": _Abi("_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_kernel", "triton"),
    "dcp_lse_merge": _Abi("_fused_dcp_lse_combine_kernel", "_fused_dcp_lse_combine_kernel", "triton"),
    "sigmoid": _Abi(cann_symbols.Sigmoid, cann_symbols.Sigmoid),
    "geglu": _Abi(cann_symbols.GeGlu, cann_symbols.GeGlu),
    "topk": _Abi(cann_symbols.Topk, cann_symbols.Topk),
    "gather": _Abi(cann_symbols.GatherV2, cann_symbols.GatherV2),
    "tensor_select": _Abi(cann_symbols.IndexSelect, cann_symbols.IndexSelect),
    "state_scatter": _Abi(cann_symbols.ScatterNdUpdate, cann_symbols.ScatterNdUpdate),
    "routing": _Abi(cann_symbols.MoeInitRoutingV3, cann_symbols.MoeInitRoutingV3),
    "mean": _Abi(cann_symbols.Mean, cann_symbols.Mean),
    "triangular_solve": _Abi(cann_symbols.TriangularSolve, cann_symbols.TriangularSolve),
    "embedding": _EMBEDDING,
    "tensor_fill": _Abi("tensor_fill", cann_symbols.InplaceZero),
    "fill": _Abi("tensor_fill", _FILL_SCALAR),
    "softplus": _Abi(_SOFTPLUS, _SOFTPLUS),
    "masked_fill": _Abi(cann_symbols.InplaceMaskedFillScalar, cann_symbols.InplaceMaskedFillScalar),
    "tensor_copy": _Abi(cann_symbols.InplaceCopy, cann_symbols.InplaceCopy),
    "cast": _Abi(cann_symbols.Cast, cann_symbols.Cast),
    "layernorm": _Abi(cann_symbols.LayerNorm, cann_symbols.LayerNorm),
    "silu": _Abi(cann_symbols.Silu, cann_symbols.Silu),
    "l2norm": _L2NORM,
    "paged_cache_scatter": _PAGED_CACHE_SCATTER,
    "hc_pre": _Abi("hc_pre_sinkhorn", "_C_ascend.npu_hc_pre_v2", "ascend_custom_ops"),
    "hc_post": _Abi("hc_post", "_C_ascend.npu_hc_post", "ascend_custom_ops"),
    "add_rms_norm_bias": _Abi("AddRmsNormBias", "_C_ascend.add_rms_norm_bias", "ascend_custom_ops"),
    "mla_prolog": _Abi("ascend_mla_prolog_v3", cann_symbols.MlaPrologV3WeightNz),
    "quant_four_over_six_a5": _Abi("mindie_sd_quant_four_over_six_a5", cann_symbols.QuantFourOverSixA5V2),
    "inplace_partial_rotary_mul": _Abi(
        "inplace_partial_rotary_mul", cann_symbols.InplacePartialRotaryMul
    ),
    "swiglu": _Abi("swiglu", cann_symbols.SwiGlu),
    "moe_gating_topk": _Abi(
        "moe_gating_topk",
        cann_symbols.MoeGatingTopK,
        source=evidence.SOURCE_OPS_FUSED_MOE_ROUTER_FUSED_TOPK_ROUTER_PY_122_224.reference,
    ),
    "adalayernorm": _Abi("mindie_sd_adalayernorm", cann_symbols.AdaLayerNormV2),
    "norm_rope_concat": _Abi("mindie_sd_norm_rope_concat", cann_symbols.NormRopeConcat),
    "eagle_ffn": _Abi("mindie_sd_eagle_ffn", cann_symbols.EagleFfnV2, "catlass"),
    "eagle_bsa": _Abi("mindie_sd_eagle_bsa", cann_symbols.EagleBlockSparseAttention),
    "eagle_qbsa": _Abi("mindie_sd_eagle_qbsa", cann_symbols.EagleQuantBlockSparseAttention),
    "ring_attention_update": _Abi("ring_attention_update", cann_symbols.RingAttentionUpdate),
    SpecializedVectorAbi.UNIT_OFFSET_RMS: _Abi("add_rmsnorm", cann_symbols.AddRmsNorm, cann_entry=cann_symbols.AddRmsNorm),
    "add_rmsnorm": _Abi("add_rmsnorm", "torch_npu.npu_add_rms_norm", "torch_npu"),
    "rmsnorm": _Abi("torch_npu.npu_rms_norm", "torch_npu.npu_rms_norm", "torch_npu"),
    "quantize": _Abi("torch_npu.npu_dynamic_quant", "torch_npu.npu_dynamic_quant", "torch_npu"),
    "rotary": _Abi("torch_npu.npu_rotary_mul", "torch_npu.npu_rotary_mul", "torch_npu"),
    "moe_gating_topk_hash": _Abi("moe_gating_topk_hash", cann_symbols.MoeGatingTopKHash),
    "kv_compress_epilog": _Abi(cann_symbols.KvCompressEpilog, cann_symbols.KvCompressEpilog),
    "mc2_all_gather_matmul": _Abi("mc2_all_gather_matmul", cann_symbols.AllGatherMatmulV2),
    "mc2_matmul_reduce_scatter": _Abi("mc2_matmul_reduce_scatter", cann_symbols.MatmulReduceScatterV2),
    "allreduce": _Abi("allreduce", "HcclAllreduce", "hccl"),
    "alltoallv": _ALL_TO_ALL_V,
    "alltoall": _ALL_TO_ALL,
    "allgather": _ALL_GATHER,
    "reduce_scatter": _REDUCE_SCATTER,
    "pp_p2p": _HCCL_SEND,
})
_KIND_ALIASES = MappingProxyType({
    "copy": "tensor_copy",
    "state_gather": "gather",
    "q_norm": "rmsnorm",
    "k_norm": "rmsnorm",
    "kv_norm": "rmsnorm",
    "v_norm": "rmsnorm",
    "compress_norm": "rmsnorm",
    "final_norm": "rmsnorm",
    "activation": "silu",
    "hc_silu": "silu",
    "silu_mul": "silu",
    "cache_store": "paged_cache_scatter",
    "kv_store": "paged_cache_scatter",
    "kv_compress": "kv_compress_epilog",
    "qf": "attention",
    "kv_cache_write": "paged_cache_scatter",
    "gqa": "attention",
    "gqa_attention": "attention",
    "latent_attention": "mla",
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
    "matmul_reduce_scatter": "mc2_matmul_reduce_scatter",
    "all_gather_matmul": "mc2_all_gather_matmul",
    "moe_alltoallv": "alltoallv",
    "moe_router": "moe_gating_topk",
    "sparse_flash_mla": "dsa",
    "kda_decode": "kda",
    "kda_prefill": "kda",
})
_MATRIX = _Abi(cann_symbols.Matmul, cann_symbols.Matmul)
_MATRIX_FP32_OUTPUT = replace(_MATRIX, symbol=cann_symbols.Mm)
_QUANT_MATRIX = _Abi(cann_symbols.QuantMatmulV5, cann_symbols.QuantMatmulV5)
_WEIGHT_ONLY_INT4 = _Abi(cann_symbols.Matmul, cann_symbols.WeightQuantBatchMatmulV2)
_GDN_COMMIT = _Abi("gdn_recoverssm_commit", "_commit_gdn_state_kernel", "triton")
_GDN_GROUPED_COMMIT = replace(_GDN_COMMIT, symbol="_commit_gdn_state_grouped_kernel")
_GBSA_METADATA = _Abi("gbsa_metadata", cann_symbols.GenericBlockSparseAttentionMetadata, "ascend_custom_ops")
_CAUSAL_CONV_FN = _Abi(cann_symbols.CausalConv1dFn, cann_symbols.CausalConv1dFn)
_SWIGLUSTEP = _Abi("swiglustep", "_swiglustep_kernel", "triton")
_ENGRAM_INDEX = _Abi("_engram_req_index_kernel", "_engram_req_index_kernel", "triton")
_ENGRAM_HASH = _Abi("_hash_ids_kernel", "_hash_ids_kernel", "triton")
_ENGRAM_GATE = _Abi("_engram_gate_kernel", "_engram_gate_kernel", "triton")
_ENGRAM_GATE_A3 = replace(_ENGRAM_GATE, symbol="_engram_gate_a3_kernel")
_ENGRAM_BROADCAST = _Abi("engram_broadcast", "HcclBroadcast", "hccl")
_INDEX_LIGHTNING = _Abi(cann_symbols.LightningIndexer, cann_symbols.LightningIndexer)
_INDEX_QUANT_LIGHTNING = _Abi(cann_symbols.InnerQuantLightningIndexer, cann_symbols.InnerQuantLightningIndexer)
_INDEX_SCORES = _Abi("index_scores", "_glm5_next_lightning_indexer_score_kernel", "triton")
_ATTENTION_GATE = _Abi("_flash_attention_gate_kernel", "_flash_attention_gate_kernel", "triton")
_KDA_SCAN = _Abi("chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda",
                 "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda", "triton")
_BASE_SOURCE_ABIS = MappingProxyType({
    "draft_context_mla_prolog_v3": _STATIC_ABIS["mla_prolog"],
    "markov_bias": _STATIC_ABIS["add"],
    "ngram_gpu_scan": _Abi("ngram_gpu_scan", "_ngram_scan_kernel", "triton"),
    "ngram_gpu_propose": _Abi("ngram_gpu_propose", "_ngram_finalize_kernel", "triton"),
    "attention_metadata": _GBSA_METADATA,
    "gbsa_metadata": _GBSA_METADATA,
    "generic_block_sparse_attention_metadata": _GBSA_METADATA,
    "conv1d": _CAUSAL_CONV_FN,
    "ple_short_conv": _CAUSAL_CONV_FN,
    "compress_pool": _Abi("_pool_kernel", "_pool_kernel", "triton"),
    "output_inverse_rotary": _STATIC_ABIS["inplace_partial_rotary_mul"],
    "situ": _SWIGLUSTEP,
    "_swiglustep_kernel": _SWIGLUSTEP,
    "situ_gate_div": _Abi(cann_symbols.Divs, cann_symbols.Divs),
    "situ_up_div": _Abi(cann_symbols.Divs, cann_symbols.Divs),
    "situ_gate_tanh": _Abi(cann_symbols.Tanh, cann_symbols.Tanh),
    "situ_up_tanh": _Abi(cann_symbols.Tanh, cann_symbols.Tanh),
    "situ_gate_sigmoid": _STATIC_ABIS["sigmoid"],
    "clipped_swiglu_sigmoid": _STATIC_ABIS["sigmoid"],
    "situ_gate_scale": _STATIC_ABIS["mul"],
    "situ_up_scale": _STATIC_ABIS["mul"],
    "clipped_swiglu_clamp": _Abi(cann_symbols.Clamp, cann_symbols.Clamp),
    "acceptance": _Abi("_probabilistic_rejection_kernel", "_probabilistic_rejection_kernel", "triton"),
    "decode_recurrent_scan": _GDN_DECODE,
    "situ_gate_mul": _STATIC_ABIS["mul"],
    "situ_prod_mul": _STATIC_ABIS["mul"],
    "geglu_product": _STATIC_ABIS["mul"],
    "layer_scalar": _STATIC_ABIS["mul"],
    "router_scalar": _STATIC_ABIS["mul"],
    "router_dim_scale": _STATIC_ABIS["mul"],
    "router_mask_apply": _STATIC_ABIS["mul"],
    "router_scale_weights": _STATIC_ABIS["mul"],
    "router_prob_divide": _ROUTE_NORMALIZE,
    "router_gather_weights": _CANDIDATE_GATHER,
    "engram_broadcast": _ENGRAM_BROADCAST,
    "catalog_vision_pos_embed": _STATIC_ABIS["tensor_select"],
    "catalog_vision_attention": _FIA,
    "catalog_engram_tp_broadcast": _ENGRAM_BROADCAST,
    "engram_ids": _ENGRAM_INDEX,
    "catalog_engram_node_exchange": _ALL_GATHER,
    "engram_query": _ENGRAM_HASH,
    "catalog_engram_query": _ENGRAM_HASH,
    "ple_ngram_ids": _ENGRAM_HASH,
    "tp_allreduce": _STATIC_ABIS["allreduce"],
    "ple_allreduce": _STATIC_ABIS["allreduce"],
    "gdn_prepare": _Abi("gdn_prepare", "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd", "third_party_wheel"),
    "gdn_state": _Abi("chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
                      "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "triton"),
    "gdn_output": _Abi("chunk_fwd_kernel_o", "chunk_fwd_kernel_o", "triton"),
    "indexer": _INDEX_LIGHTNING,
    "index_scores": _INDEX_SCORES,
    "index_lightning": _INDEX_LIGHTNING,
    "bf16_lightning_indexer_v2": _INDEX_LIGHTNING,
    "sparse_lightning_indexer": _Abi(PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
                                     PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER, "ascend_custom_ops"),
    "cann_pool_key_indexer": _Abi(cann_symbols.PoolKeyIndexer, cann_symbols.PoolKeyIndexer),
    "indexer_quant_cache": _PAGED_CACHE_SCATTER,
    "triton_indexer_quant_cache_int8": _TRITON_INDEXER_QUANT_CACHE_INT8,
    "_indexer_quant_cache_int8_kernel": _TRITON_INDEXER_QUANT_CACHE_INT8,
    "draft_eh_norm": _FUSED_EH_NORM,
    "_fused_eh_norm_kernel": _FUSED_EH_NORM,
    "kda_spec_output_scatter": _STATIC_ABIS["inplace_index_copy"],
    "cann_indexer_quant_cache_c8": _Abi("cann_indexer_quant_cache_c8", cann_symbols.IndexerQuantCache),
    "hc_inv_rms": _Abi("hc_inv_rms", "hc_inv_rms", "triton"),
    "hc_affine": _Abi("hc_affine", "hc_affine", "triton"),
    "hc_sinkhorn": _Abi("hc_sinkhorn", "hc_sinkhorn", "triton"),

    "residual_add": _STATIC_ABIS["add"],
    "router_correction_bias": _STATIC_ABIS["add"],
    "router_bias": _STATIC_ABIS["add"],
    "router_group_mask": _STATIC_ABIS["masked_fill"],
    "vocab_embedding_mask": _STATIC_ABIS["masked_fill"],
    "index_key_basis_scale": _STATIC_ABIS["mul"],
    "index_query_basis_scale": _STATIC_ABIS["mul"],
    "index_weights_scale": _STATIC_ABIS["mul"],
    "candidate_blocks": _CANDIDATE_BLOCKS,
    "candidate_sort_prepare": _Abi("_prepare_local_sort_inputs", "_prepare_local_sort_inputs", "triton"),
    "candidate_sort": _Abi(cann_symbols.Sort, cann_symbols.Sort),
    "candidate_gather_scores": _CANDIDATE_GATHER,
    "candidate_gather_ids": _CANDIDATE_GATHER,
    "expert_add": _STATIC_ABIS["add"],
    "catalog_engram_residual_add": _STATIC_ABIS["add"],
    "shared_gate_apply": _STATIC_ABIS["mul"],
    "router_routed_scale": _STATIC_ABIS["mul"],
    "dcp_query_pack": _STATIC_ABIS["dcp_query_pack"],
    "dcp_output_pack": _STATIC_ABIS["dcp_output_pack"],
    "dcp_output_alltoall": _ALL_TO_ALL,
    "dcp_lse_merge": _STATIC_ABIS["dcp_lse_merge"],
    "linear_beta_sigmoid": _STATIC_ABIS["sigmoid"],
    "router_sigmoid_scores": _STATIC_ABIS["sigmoid"],
    "hc_final_collapse_sigmoid": _STATIC_ABIS["sigmoid"],
    "geglu": _STATIC_ABIS["geglu"],
    "index_topk": _STATIC_ABIS["topk"],
    "router_group_topk": _STATIC_ABIS["topk"],
    "router_group_score_top2": _STATIC_ABIS["topk"],
    "router_expert_topk": _STATIC_ABIS["topk"],
    "index_pack": _Abi("_pack_indices_kernel", "_pack_indices_kernel", "triton"),
    "gather_recurrent_state": _STATIC_ABIS["gather"],
    "router_weight_gather": _CANDIDATE_GATHER,
    "catalog_engram_device_gather": _STATIC_ABIS["gather"],
    "select_hidden": _STATIC_ABIS["tensor_select"],
    "scatter_recurrent_state": _STATIC_ABIS["state_scatter"],
    "moe_init_routing_v3": _STATIC_ABIS["routing"],
    "route_pack": _STATIC_ABIS["routing"],
    "route_unpack": _Abi(cann_symbols.MoeTokenUnpermute, cann_symbols.MoeTokenUnpermute),
    "moe_receive_reorder": _Abi(cann_symbols.MoeTokenPermute, cann_symbols.MoeTokenPermute),
    "moe_combine_unorder": _STATIC_ABIS["gather"],
    "hc_final_collapse_mean": _STATIC_ABIS["mean"],
    "rotary": _STATIC_ABIS["rotary"],
    "compress_ring_cache_update": _STATIC_ABIS["paged_cache_scatter"],
    "index_store": _STATIC_ABIS["paged_cache_scatter"],
    "kv_store": _STATIC_ABIS["paged_cache_scatter"],
    "scatter_pa_kv_cache": _SCATTER_PA_CACHE,
    "q_norm": _STATIC_ABIS["rmsnorm"],
    "k_norm": _STATIC_ABIS["rmsnorm"],
    "kv_norm": _STATIC_ABIS["rmsnorm"],
    "v_norm": _STATIC_ABIS["rmsnorm"],
    "compress_norm": _STATIC_ABIS["rmsnorm"],
    "final_norm": _STATIC_ABIS["rmsnorm"],
    "gate_alpha_softplus": _STATIC_ABIS["softplus"],
    "index_query_quantize": _STATIC_ABIS["quantize"],
    "linear_output_norm_gate": _Abi("_layer_norm_fwd_1pass_kernel_npu", "_layer_norm_fwd_1pass_kernel_npu", "triton"),
    "delta_gates": _Abi("kda_gate_fwd_kernel", "kda_gate_fwd_kernel", "triton"),
    "hc_combine": _Abi("_hc_combine_kernel", "_hc_combine_kernel", "triton"),
    "hc_final_collapse_mix": _Abi("_hc_combine_final_kernel", "_hc_combine_final_kernel", "triton"),
    "engram_req_index": _ENGRAM_INDEX,
    "engram_request_index": _ENGRAM_INDEX,
    "engram_cpu_decode_pinned_staging_h2d": _Abi("_engram_host_uva_gather_dequant_kernel", "_engram_host_uva_gather_dequant_kernel", "triton"),
    "engram_host_uva_lookup": _Abi("_engram_host_uva_gather_dequant_kernel", "_engram_host_uva_gather_dequant_kernel", "triton"),
    "engram_host_uva_gather_dequant": _Abi("_engram_host_uva_gather_dequant_kernel", "_engram_host_uva_gather_dequant_kernel", "triton"),
    "ple_host_uva_lookup": _Abi("_lookup", "_lookup", "triton"),
    "pack_indices": _Abi("_pack_indices_kernel", "_pack_indices_kernel", "triton"),
    "qkv_concatenate": _Abi(cann_symbols.Cat, cann_symbols.Cat),
    "hc_gate_mix": _Abi("_hc_gate_mix_kernel", "_hc_gate_mix_kernel", "triton"),
    "l2norm": _L2NORM,
    "qk_l2norm": _L2NORM,
    "decode_q_l2norm": _L2NORM,
    "decode_k_l2norm": _L2NORM,
    "hc_pre": _STATIC_ABIS["hc_pre"],
    "hc_post": _STATIC_ABIS["hc_post"],
    "AddRmsNormBias": _STATIC_ABIS["add_rms_norm_bias"],
    "split_qkv_rmsnorm_mrope_fused": _Abi("split_qkv_rmsnorm_mrope_kernel", "split_qkv_rmsnorm_mrope_kernel", "triton"),
    "quant_lightning_indexer": _Abi(cann_symbols.QuantLightningIndexerV2, cann_symbols.QuantLightningIndexerV2),
    "quant_lightning_indexer_v2": _DCP_FP32_INDEXER,
    cann_symbols.SparseFlashMlaMetadata: _Abi(cann_symbols.SparseFlashMlaMetadata, cann_symbols.SparseFlashMlaMetadata),
    "SparseFlashMlaMetadata": _Abi(cann_symbols.SparseFlashMlaMetadata, cann_symbols.SparseFlashMlaMetadata),
    "causal_conv1d_arch35_fn": _Abi("causal_conv1d_arch35_fn", cann_symbols.CausalConv1d),
    "ascend_causal_conv1d_update": _Abi("ascend_causal_conv1d_update", cann_symbols.CausalConv1d),
    "ascend_gdn_decode_gating": _Abi("fused_gdn_gating_kernel", "fused_gdn_gating_kernel", "triton"),
    "fused_gdn_gating_fp32_call": _Abi("fused_gdn_gating_kernel", "fused_gdn_gating_kernel", "triton"),
    "ascend_recurrent_gdn_fp32_state": _GDN_DECODE,
    "ascend_recurrent_kda_arch22": _KDA,
    "ascend_recurrent_kda_arch35": _KIMI_KDA,
    "attn_res_fwd": _Abi("attn_res_fwd", "_C_ascend.attn_res_fwd", "ascend_custom_ops"),
    "swiglu_quantize": _Abi(cann_symbols.SwiGluQuant, cann_symbols.SwiGluQuant),
    "clipped_swiglu": _Abi(cann_symbols.ClippedSwiglu, cann_symbols.ClippedSwiglu),
})
_SOURCE_ABIS = MappingProxyType({
    **_BASE_SOURCE_ABIS,
    "attention_gate": _ATTENTION_GATE,
    "gated_output": _ATTENTION_GATE,
    "index_compress_pool": _BASE_SOURCE_ABIS["compress_pool"],
    "hc_inverse_rms": _BASE_SOURCE_ABIS["hc_inv_rms"],
    "hc_normalize_scale_bias_gate": _BASE_SOURCE_ABIS["hc_affine"],
    "hc_mix": _BASE_SOURCE_ABIS["hc_combine"],
    "hc_pre_mix": _BASE_SOURCE_ABIS["hc_combine"],
    "hc_post_mix": _STATIC_ABIS["hc_post"],
    "hc_head_mix": _BASE_SOURCE_ABIS["hc_final_collapse_mix"],
})
_RECURRENT_ABIS = MappingProxyType({
    "chunk_products": (
        "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra", "chunk_scaled_dot_kkt_fwd_kernel",
    ),
    "wy_transform": ("recompute_w_u_fwd_kernel",),
    "triangular_solve": (
        "merge_16x16_to_64x64_inverse_kernel_kda", "merge_16x16_to_64x64_inverse_kernel",
    ),
    "recurrent_scan": (
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    ),
    "recurrent_output": ("chunk_gla_fwd_kernel_o", "chunk_fwd_kernel_o"),
})
_KNOWN_ABIS = (
    _FIA,
    _DENSE_C8,
    _MQSMLA,
    _MQSMLA_DSL,
    _FLASH_MLA,
    _DSA,
    _QFA_N2TGD,
    _QFA_TND,
    _GDN_ARCH22,
    _GDN_A3,
    _GDN_A5,
    _GDN_DECODE,
    _GDN_OUTPUT,
    _KDA,
    _KIMI_KDA,
    _KDA_PREFILL,
    _ENGRAM_GATE,
    _ENGRAM_GATE_A3,
    _MEGA,
    _FUSED_MC2,
    _GROUPED_GEMM,
    _GROUPED_SWIGLU,
    _GROUPED_SWIGLU_A5,
    _SWIGLU_GROUP_QUANT,
    _GROUPED_CAT,
    _ADD_NORM_QUANT,
    _ADD_NORM_MX,
    _BLOCK_QUANT,
    *_STATIC_ABIS.values(),
    *_SOURCE_ABIS.values(),
    *_REGION_SUMMARY_ABIS.values(),
    *_CANDIDATE_PACK_ABIS.values(),
    *_CANDIDATE_MERGE_ABIS.values(),
    _MXFP4_INDEX_QUERY,
    _MXFP4_INDEX_STORE,
    _MXFP4_QLI,
    _SCATTER_ND_SK,
    _KV_COMPRESS_EPILOG_V2,
    _INDEX_SCALE_SCATTER,
    _MINIMAX_QK_CACHE,
    _REGION_SCORE,
    _MATRIX,
    _MATRIX_NZ,
    _TRANSPOSE_BATCHMATMUL,
    *(_Abi(symbol, symbol, "triton") for symbols in _RECURRENT_ABIS.values() for symbol in symbols),
    _QUANT_MATRIX,
    *_MC2.values(),
    *_MOE_ALLGATHER.values(),
)


@dataclass(frozen=True, slots=True)
class SourceLogicalAbi(LogicalAbiDeclaration):
    """Caller geometry and execution facts needed by the ABI resolver."""

    moe_comm_method: Slot[str] = EMPTY_SLOT
    kv_heads: Slot[int] = EMPTY_SLOT
    pcp: Slot[int] = EMPTY_SLOT
    dcp: Slot[int] = EMPTY_SLOT
    kv_lora_rank: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    state_dtype: Slot[str] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    lora: Slot[bool] = EMPTY_SLOT
    semantic_family: Slot[OpFamilyId] = EMPTY_SLOT
    kernel: Slot[str] = EMPTY_SLOT
    output_format: Slot[str] = EMPTY_SLOT
    activation_group_size: Slot[int] = EMPTY_SLOT
    linear_method: Slot[str] = EMPTY_SLOT
    reduction_width: Slot[int] = EMPTY_SLOT
    norm_has_bias: Slot[bool] = EMPTY_SLOT
    value_head_dim: Slot[int] = EMPTY_SLOT
    scale_count: Slot[int] = EMPTY_SLOT
    metadata_batch: Slot[int] = EMPTY_SLOT
    swiglu_boundary: Slot[SwiGluBoundary] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **LogicalAbiDeclaration.canonical_fields(self, encode),
            "moe_comm_method": encode(self.moe_comm_method),
            "kv_heads": encode(self.kv_heads),
            "pcp": encode(self.pcp),
            "dcp": encode(self.dcp),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "page_size": encode(self.page_size),
            "state_dtype": encode(self.state_dtype),
            "sp": encode(self.sp),
            "lora": encode(self.lora),
            "semantic_family": encode(self.semantic_family),
            "kernel": encode(self.kernel),
            "output_format": encode(self.output_format),
            "activation_group_size": encode(self.activation_group_size),
            "linear_method": encode(self.linear_method),
            "reduction_width": encode(self.reduction_width),
            "norm_has_bias": encode(self.norm_has_bias),
            "value_head_dim": encode(self.value_head_dim),
            "scale_count": encode(self.scale_count),
            "metadata_batch": encode(self.metadata_batch),
            "swiglu_boundary": encode(self.swiglu_boundary),
        }


_EMPTY_LOGICAL_ABI = LogicalAbiDeclaration()
_EMPTY_SOURCE_ABI = SourceLogicalAbi()


@dataclass(frozen=True, slots=True)
class _Call:
    op: LogicalOpNode
    arch: _Soc
    quant: LayerQuantBinding
    layout: str
    policy: StackBindingPolicy
    feature_plan: Slot[ResolvedFeaturePlan]
    providers: frozenset[str]

    @property
    def fused_mode(self) -> int:
        mode = self.op.logical_attrs.enable_fused_mc2
        if self.op.semantic_kind == "megamoe" and mode.present:
            return mode.value
        if self.feature_plan.present:
            return self.feature_plan.value.moe.enable_fused_mc2
        return mode.value_or(2 if self.op.semantic_kind == "megamoe" else 0)

    @property
    def moe_comm_method(self) -> str:
        if self.feature_plan.present and self.feature_plan.value.moe.moe_comm_policy != "auto":
            return self.feature_plan.value.moe.moe_comm_policy
        return self.source.moe_comm_method.value_or("")

    @property
    def mc2_comm_alg(self) -> str:
        if self.feature_plan.present:
            return self.feature_plan.value.moe.mc2_comm_alg
        return self.abi.mc2_comm_alg.value_or("default")

    @property
    def abi(self) -> LogicalAbiDeclaration:
        return self.op.logical_attrs.abi.value_or(_EMPTY_LOGICAL_ABI)

    @property
    def source(self) -> SourceLogicalAbi:
        abi = self.abi
        return abi if isinstance(abi, SourceLogicalAbi) else _EMPTY_SOURCE_ABI

    @property
    def source_recipe(self) -> str:
        return self.op.logical_attrs.source_recipe.value_or("")

    @property
    def swiglu_boundary(self) -> Slot[SwiGluBoundary]:
        """Decode older logical graphs that used a grouped epilogue recipe."""
        typed = self.source.swiglu_boundary
        if self.source_recipe not in _LEGACY_GROUPED_SWIGLU_BOUNDARY:
            return typed
        declared = _LEGACY_GROUPED_SWIGLU_BOUNDARY[self.source_recipe]
        if typed.present and typed != declared:
            raise ModelingError(f"swiglu_boundary_conflict:{self.op.op_id}")
        return declared

    @property
    def native_kind(self) -> str:
        return domain_id_text(self.op.logical_attrs.native_kind)

    @property
    def group_axis(self) -> str:
        axis = self.op.logical_attrs.group_axis
        return axis.value.value if axis.present else ""

    @property
    def norm_weight_offset(self) -> float:
        offset = self.op.logical_attrs.norm_weight_offset
        semantics = self.op.semantics.value if self.op.semantics.present else None
        return offset.value_or(semantics.gamma_offset if isinstance(semantics, NormPointwiseSemantics) else 0.0)

    @property
    def norm_caller_weight_offset(self) -> float:
        return self.op.logical_attrs.norm_caller_weight_offset.value_or(0.0)

    @property
    def decode(self) -> bool:
        return self.op.role in _DECODE_ROLES or (
            self.op.role == "mixed" and self.policy.role == "pd_decode"
        )

    @property
    def combine(self) -> bool:
        return self.op.semantic_kind == "mc2_combine" or self.abi.comm_stage.text_or("") == "combine"


def _mla_fia(call: _Call) -> _Abi:
    return replace(_FIA, implementation="mla_decode" if call.decode else "mla_prefill")


def _attention(call: _Call, query_binding: Slot[AbiQueryKey]) -> tuple[tuple[_Abi, ...], str]:
    query = query_binding.value if query_binding.present else None
    if (call.abi.mla_variant.text_or("") == "latent_mla" or call.abi.is_mla.value_or(False)
            or call.source_recipe == "latent_attention0"
            or (query is not None and query.mla_variant == "latent_mla")):
        return (_mla_fia(call),), ""
    cache_quant = call.op.logical_attrs.fa_quant_mode.text_or("")
    if cache_quant == "mxfp8_qfa" or (query is not None and query.abi_id in {_QFA_PROVIDER, _QFA_NATIVE}):
        budget = call.abi.local_gqa_ratio.value_or(0) * call.abi.max_query_tokens.value_or(0)
        scale = next((port for port in query.operands if port.role == "q_descale"), None) if query else None
        n2tgd = scale.layout == "N2TGD" if scale else 0 < budget <= 80
        qfa = _QFA_N2TGD if n2tgd else _QFA_TND
        if call.arch not in _ARCH22:
            explicit_wrapper = query is not None and query.abi_id == _QFA_PROVIDER
            if explicit_wrapper or "cann_ops_transformer" in call.providers:
                return (qfa,), ""
            return (replace(qfa, symbol=_QFA_NATIVE),), ""
        return (), f"{qfa.implementation}:requires_a5"
    if (
        cache_quant == "int8_c8"
        and call.op.role in {"prefill", "mixed"}
        and not call.decode
        and call.abi.prefix_tokens.value_or(0) > 0
        and call.layout in {"NZ", "PA_NZ", "FRACTAL_NZ"}
    ):
        return (_DENSE_C8,), ""
    return (_FIA,), ""


def _sparse_mla_caller(call: _Call, query: AbiQueryKey | None) -> _Abi | None:
    caller = call.source.kernel.value_or("")
    if caller == _PACKED_SFA_CALLER or (query is not None and query.abi_id == _PAIRED_QUANT_ATTENTION.symbol):
        return _PAIRED_QUANT_ATTENTION
    if call.abi.paired_float_sfa.value_or(False):
        if call.arch in {"A3", "A5"} and (caller == "mla_attention" or call.native_kind == _SPARSE_FLOAT_ATTENTION.symbol):
            return _PAIRED_FLOAT_ATTENTION
        return _Abi(PAIRED_SFA_FLOAT_RECIPE, cann_symbols.SparseFlashAttention)
    if query is not None and query.abi_id == _SPARSE_FLOAT_ATTENTION.symbol:
        return _SPARSE_FLOAT_ATTENTION
    return None


def _is_vector_neg(call: _Call) -> bool:
    if call.native_kind in {NEG_ABI_ID, "Neg"}:
        return True
    if call.op.semantic_kind not in {"elementwise", "neg"}:
        return False
    semantics = call.op.semantics
    if semantics.present and isinstance(vector := semantics.value, VectorSemantics):
        return len(vector.terms) == 1 and vector.terms[0].operation == "neg"
    return False


def _mla(call: _Call, kind: str, query_binding: Slot[AbiQueryKey]) -> tuple[tuple[_Abi, ...], str]:
    query = query_binding.value if query_binding.present else None
    if call.op.logical_attrs.program_kind.text_or("") == "dense_latent_attention_generic":
        return (_mla_fia(call),), ""
    is_dsl_mqsmla = (
        (query is not None and query.abi_id == _MQSMLA_DSL.symbol)
        or call.native_kind == _MQSMLA_DSL.symbol
        or call.layout == "MIXED_FP8_FP4_544_320"
    )
    # The generic MLA cache plan uses PACKED_LATENT on every architecture.
    # An explicit sparse packed request still requires the A5 kernel.
    requires_mqsmla = is_dsl_mqsmla or call.op.semantic_kind == "mqsmla_attention" or (
        kind == "dsa" and call.layout == "PACKED_LATENT"
    )
    packed_payload = query is None or any(
        port.role in {"k", "ori_kv"} and port.dtype in {"fp8_e4m3", "fp8_e4m3fn"}
        for port in query.operands
    )
    if requires_mqsmla or (call.arch == "A5" and call.layout == "PACKED_LATENT" and packed_payload):
        target_abi = _MQSMLA_DSL if is_dsl_mqsmla else _MQSMLA
        heads = call.op.logical_attrs.local_q_heads.value_or(0)
        if not heads and query is not None and query.operands and len(query.operands[0].shape) >= 3:
            heads = query.operands[0].shape[-2]
        if requires_mqsmla and call.arch == "A5" and not mqsmla_heads_supported(heads):
            return (), f"{target_abi.implementation}:mqsmla_local_q_heads={heads}:requires_n1_ge_64_aligned_16"
        valid_layout = (
            call.layout in {"PA_BBND", "MIXED_FP8_FP4_544_320", "PACKED_LATENT", "ND"}
            if is_dsl_mqsmla else call.layout == "PACKED_LATENT"
        )
        if (
            call.arch == "A5"
            and valid_layout
            and call.quant.activation_dtype in {"bf16", "bfloat16"}
            and call.source.kv_heads.value_or(1) == 1
            and call.op.logical_attrs.head_dim.value_or(512) == 512
            and call.abi.rope_dim.value_or(64) == 64
            and mqsmla_heads_supported(heads)
        ):
            return (target_abi,), ""
        if requires_mqsmla:
            return (), f"{target_abi.implementation}:requires_a5_packed_latent_geometry"
    if kind == "dsa":
        return (_DSA,), ""
    fia = _mla_fia(call) if kind == "mla" else _PAGED_MLA_FIA
    if call.decode and call.abi.mrv2.value_or(False):
        heads = call.op.logical_attrs.local_q_heads.value_or(0)
        counts = {8, 12, 64, 96}
        if (
            call.arch == "A5"
            and call.layout in {"PA_BBND", "PA_BSND", "ND", "TND"}
            and call.quant.activation_dtype in _FLOAT16
            and call.op.logical_attrs.kv_dtype.value_or(DTypeCode.BF16).value in _FLOAT16
            and call.source.pcp.value_or(1) == 1
            and heads in counts
            and heads * call.source.dcp.value_or(1) in counts
            and call.source.kv_lora_rank.value_or(512) == 512
            and call.abi.rope_dim.value_or(64) == 64
            and call.source.page_size.value_or(128) == 128
            and not call.abi.windowed.value_or(False)
            and not call.abi.noncausal.value_or(False)
        ):
            return (_FLASH_MLA, fia), ""
        return (fia,), f"{_FLASH_MLA.implementation}:ineligible_arch_layout_or_geometry"
    return (fia,), ""


def _recurrent(call: _Call, kind: str, query: Slot[AbiQueryKey]) -> tuple[tuple[_Abi, ...], str]:
    if kind == "kda":
        if not call.decode:
            return (_KDA_PREFILL,), ""
        native = _KIMI_KDA if call.abi.kda_caller == Slot.of(KdaCallerAbi.PREPROCESSED_FP32) else _KDA
        return (native, _KDA_SCAN), ""
    if call.decode or kind == "gdn_decode":
        return (_GDN_DECODE,), ""
    gdn = _GDN_PREFILL_BY_ARCH[call.arch]
    # The packed recurrent call consumes the ABI's Q slice. A layer-wide
    # activation binding can describe the quantized expert projections.
    activation_dtype = call.quant.activation_dtype
    state_dtype = call.source.state_dtype.value_or("")
    if query.present:
        activation_dtype = next((port.dtype for port in query.value.operands if port.role == "query"), activation_dtype)
        state_dtype = next((port.dtype for port in query.value.operands if port.role == "initial_state"), state_dtype)
    if not (
        activation_dtype in {"bf16", "bfloat16"}
        and state_dtype in {"", "bf16", "bfloat16", "fp32"}
        and gdn_chunk64_supported(
            call.abi.local_k_heads.value_or(1),
            call.abi.local_v_heads.value_or(1),
            call.abi.key_dim.value_or(128),
            call.abi.value_dim.value_or(128),
        )
    ):
        return (), f"{gdn.implementation}:ineligible_chunk64_geometry_or_dtype"
    if (call.arch == "A3" and state_dtype == "fp32"
            and call.policy.stack_id != StackReleasePin.IDEAL_TARGET.value):
        return (), f"{gdn.implementation}:canonical_chunk_requires_bf16_state"
    if call.arch == "A2" and not call.abi.fla_npu_available.value_or(True):
        return (), f"{gdn.implementation}:fla_npu_unavailable"
    return (gdn,), ""


def _ordinary_moe(call: _Call) -> tuple[_Abi, ...]:
    ep = call.op.logical_attrs.ep.value_or(1)
    method = call.moe_comm_method
    gather = _MOE_ALLGATHER[call.combine, (call.feature_plan.value.parallel.sp_enabled if call.feature_plan.present else call.source.sp.value_or(False))]
    if method == "allgather" or ep <= 1:
        return (gather,)
    if method == "alltoallv":
        return (_ALL_TO_ALL_V, _ALL_TO_ALL)
    if call.source.lora.value_or(False) or method == "alltoall":
        return (_ALL_TO_ALL,)
    capacity_ok = call.op.logical_attrs.num_tokens.value_or(0) <= call.abi.mc2_capacity.value_or(256)
    density_ok = call.arch != "A2" or (ep >= 16 and call.op.logical_attrs.num_experts.value_or(0) <= 24 * ep)
    if method in {"mc2", "always_mc2"} or (capacity_ok and density_ok):
        stage = "combine" if call.combine else "dispatch"
        native = _MC2.get((call.arch, stage))
        transport = (native,) if native is not None else (_MC2["A3", stage], _MC2["A5", stage])
        return transport if call.arch == "A5" else (*transport, gather if call.arch == "A2" else _ALL_TO_ALL)
    if call.arch == "A2" or (call.arch == "A5" and ep <= call.op.logical_attrs.top_k.value_or(1)):
        return (gather,)
    return (_ALL_TO_ALL,)


def _fused_moe(call: _Call, abi: _Abi, mode: int) -> str:
    ep = call.op.logical_attrs.ep.value_or(1)
    if mode == 1:
        if (call.arch == "A3" and 1 < ep <= 32 and not call.source.lora.value_or(False)
                and (call.op.semantic_kind != "megamoe"
                     or call.op.logical_attrs.megamoe_geometry_eligible.value_or(False))):
            return ""
        return f"{abi.implementation}:ineligible_arch_or_geometry"
    if mode not in {2, 3}:
        return f"{abi.implementation}:unsupported_fused_mc2_mode:{mode}"
    if "cann_ops_transformer" not in call.providers:
        return f"{abi.implementation}:optional_package_unavailable"
    if (
        call.arch == "A2"
        or (mode == 3 and not (
            (call.arch == "A3" and routed_activation_dtype(call.quant) == "int8")
            or (call.arch == "A5" and (
                routed_activation_dtype(call.quant) in _MXFP4 | _MXFP8
                or (call.op.semantic_kind == "megamoe"
                    and call.quant.ffn_routed_weight in _NATIVE_MX)
            ))
        ))
        or ep <= 1
        or ep > 64
        or call.mc2_comm_alg == "hierarchy"
        or not call.op.logical_attrs.megamoe_geometry_eligible.value_or(False)
        or call.source.lora.value_or(False)
        or (call.op.role == "draft" and not call.abi.draft_quant_supported.value_or(True))
    ):
        return f"{abi.implementation}:ineligible_arch_or_geometry"
    return ""


def _moe(call: _Call) -> tuple[tuple[_Abi, ...], str]:
    mode = call.fused_mode
    fused = _FUSED_MC2 if mode == 1 else _MEGA
    if call.op.semantic_kind == "megamoe":
        reason = _fused_moe(call, fused, mode)
        return ((), reason) if reason else ((fused,), "")
    return _ordinary_moe(call), ""


def grouped_swiglu_abi(arch: str, *, weight_dtype: str = "") -> _Abi | None:
    if arch in _ARCH22:
        return _GROUPED_SWIGLU if weight_dtype == "int4" else _GROUPED_SWIGLU_A3
    return _GROUPED_SWIGLU_A5 if arch == "A5" else None


def shared_swiglu_fused_width(revision: str, width: int) -> bool:
    """Apply the selected shared caller's local-width contract."""
    release, _, commit = revision.strip().lower().partition("+")[0].partition("@")
    rc1, _, rc1_commit = StackReleasePin.ASCEND_V0340RC1.value.partition("@")
    nightly, _, nightly_commit = StackReleasePin.ASCEND_NIGHTLY.value.partition("@")
    gate_width = 2 * width
    if gate_width % _SHARED_SWIGLU_ALIGNMENT and (
        release in {rc1, rc1.removeprefix("v"), "rc1"}
        or commit.startswith(rc1_commit) or release.startswith(rc1_commit)
    ):
        raise ModelingError(
            f"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:{rc1}:"
            f"lastdim={gate_width}:requires_multiple_of_{_SHARED_SWIGLU_ALIGNMENT}"
        )
    if release in {"nightly", nightly} or commit.startswith(nightly_commit) or release.startswith(nightly_commit):
        return gate_width >= _SHARED_SWIGLU_MIN_GATE_WIDTH and gate_width % _SHARED_SWIGLU_ALIGNMENT == 0
    return True


def _grouped_moe(call: _Call, query: Slot[AbiQueryKey]) -> tuple[tuple[_Abi, ...], str]:
    activation = routed_activation_dtype(call.quant)
    weight = call.quant.ffn_routed_weight
    contracted = call.swiglu_boundary.text_or() == "grouped_epilogue"
    if contracted:
        weight_layout = call.layout
        if query.present and len(query.value.operands) >= 2:
            payload, matrix = query.value.operands[:2]
            activation = payload.quant_mode if payload.quant_mode in {"mx_fp4", "mx_fp8"} else payload.dtype
            weight = matrix.quant_mode if matrix.quant_mode in {"mx_fp4", "mx_fp8"} else matrix.dtype
            weight_layout = matrix.layout
        fused = grouped_swiglu_abi(call.arch, weight_dtype=weight)
        if fused is None:
            return (), "grouped_swiglu_quant:unsupported_arch"
        int8 = activation == "int8" and weight == "int8"
        int4 = activation == "int8" and weight == "int4" and call.arch in _ARCH22
        mx = call.arch == "A5" and any(
            activation in group and weight in group for group in (_MXFP4, _MXFP8)
        )
        if (int8 or int4 or mx) and (call.layout in {"NZ", "FRACTAL_NZ"} or weight_layout in {"NZ", "FRACTAL_NZ"}):
            return (fused,), ""
        return (), f"{fused.implementation}:ineligible_dtype_or_layout"
    if (
        call.abi.catlass_grouped_gemm.value_or(False)
        and activation == weight == "bf16"
        and call.layout in {"NZ", "FRACTAL_NZ"}
    ):
        return (_GROUPED_CAT, _GROUPED_GEMM), ""
    return (_GROUPED_GEMM,), ""


_OBSERVED_ABIS = MappingProxyType({
    cann_symbols.MsaIndexScore: _Abi("MsaIndexScore", cann_symbols.MsaIndexScore),
    _QSA_MASK_PREP: _Abi(_QSA_MASK_PREP, _QSA_MASK_PREP, "triton"),
    _QSA_OUTPUT_COPY: _Abi(_QSA_OUTPUT_COPY, _QSA_OUTPUT_COPY, "triton"),
    cann_symbols.InplaceScatter: _Abi(cann_symbols.InplaceScatter, cann_symbols.InplaceScatter),
    _GDN_COMMIT.symbol: _GDN_COMMIT,
    _GDN_GROUPED_COMMIT.symbol: _GDN_GROUPED_COMMIT,
    **{symbol: _Abi(symbol, symbol, "triton") for symbol in (
        "_triton_rope", "split_qkv_rmsnorm_rope_kernel", "_map_to_physical_kernel",
        "precopy_mamba_align_fused_kernel", "_compact_conv_state_kernel",
        "_commit_kda_state_kernel", "_commit_kda_state_grouped_kernel",
        "_record_expert_tokens_kernel", "_ngram_scan_kernel", "_ngram_finalize_kernel",
        "_prepare_commit_plan_kernel",
        "_selector_walk_kernel_ascend", "_post_update_num_computed_tokens_kernel", "_write_output",
        "_write_keypool_caches_kernel", "_prepare_gdn_kernel", "fused_qkvzba_split_reshape_cat_kernel", "_fused_merge_kernel",
        "_dcp_local_seq_lens_kernel", "_penalties_kernel", "split_qkv_rmsnorm_rope_simt_kernel",
        "_pack_prompt_bin_mask_kernel", "_bincount_kernel", "_pack_t1_peer",
    )},
    **{symbol: _Abi(symbol, symbol) for symbol in (
        cann_symbols.FlatQuantV2, cann_symbols.NonzeroV2, cann_symbols.RopeWithSinCosCacheV2,
        cann_symbols.SearchSorted, cann_symbols.AddRmsNormBias, "HcPost",
    )},
    "ScatterPaCache": _SCATTER_PA_CACHE,
    _SPARSE_FLOAT_ATTENTION.implementation: _SPARSE_FLOAT_ATTENTION,
    _SPARSE_FLOAT_ATTENTION.symbol: _SPARSE_FLOAT_ATTENTION,
    "HcPre": _Abi("HcPre", cann_symbols.MhcPreSinkhornPremix),
    "hcom_send_": _HCCL_SEND,
    "hcom_receive_": _Abi("hcom_receive_", "HcclRecv", "hccl"),
})


_GDN_HUPDATE_SOURCE = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/fla/chunk_delta_hupdate.py",
    "19a25d233a68f34cfe733e12c96ced18b7243ee913f66e4fe527553cec42b224",
)
_GDN_PREFIX_SOURCE = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/fla/chunk.py",
    "d624a189029371ddbcbf7fa8a602734fc758f341f445ff9bb9677043f127b9f9",
)
_KDA_COMMIT_SOURCE = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/kda/recoverssm.py",
    "7db140838acc15653aa73cc9df1bdb8e0452545caf6ab583401565fa8d0a6252",
)
_TP_QK_NORM_SOURCE = (
    "triton/linearnorm/split_qkv_tp_rmsnorm_rope.py@0744daac"
)
_QK_STATS = _Abi(
    _L2NORM.implementation, "_split_qkv_and_compute_local_qk_var_kernel", "triton",
    _TP_QK_NORM_SOURCE + "#L39",
)
_QK_APPLY = _Abi(
    _STATIC_ABIS["rmsnorm"].implementation, "_apply_global_rmsnorm_kernel", "triton",
    _TP_QK_NORM_SOURCE + "#L129",
)
_TP_QK_NORM_ABIS = MappingProxyType({"qk_local_stats": _QK_STATS, "qk_global_norm_rope": _QK_APPLY})

# These callers declare source launches that have no sealed device probe.
_DECLARED_TRITON_ABIS = MappingProxyType({
    "pcp_gdn_hupdate": _Abi(
        "pcp_gdn_hupdate", "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64", "triton",
        _GDN_HUPDATE_SOURCE.relative_path,
    ),
    "pcp_gdn_prefix_scan": _Abi(
        "pcp_gdn_prefix_scan", "pcp_gdn_prefix_scan_kernel", "triton", _GDN_PREFIX_SOURCE.relative_path,
    ),
    "kda_compact_conv_state": _Abi(
        "_compact_conv_state_kernel", "_compact_conv_state_kernel", "triton", _KDA_COMMIT_SOURCE.relative_path,
    ),
    "recover_ssm_commit": _Abi(
        "kda_recoverssm_commit", "kda_recoverssm_commit", "triton", _KDA_COMMIT_SOURCE.relative_path,
    ),
})


_EP_COLLECTIVE_ABIS = MappingProxyType({
    kind: replace(_STATIC_ABIS[kind], implementation=f"moe_transport_{kind}")
    for kind in ("alltoall", "alltoallv", "allgather", "reduce_scatter")
})

_CATALOG_ABI_ALIASES = MappingProxyType({
    "KvCompressEpilogV2": _STATIC_ABIS["kv_compress_epilog"].implementation,
    "ScatterNdUpdateSk": _STATIC_ABIS["state_scatter"].implementation,
    cann_symbols.AddRmsNorm: _STATIC_ABIS["add_rmsnorm"].implementation,
    cann_symbols.MoeGatingTopKHash: _STATIC_ABIS["moe_gating_topk_hash"].implementation,
})

# Direct catalog requests use the entry ID as their implementation. The
# capability matrix also contains evidence-only entries with no physics leaf.
_CATALOG_DIRECT_IMPLEMENTATIONS = frozenset({
    "AdaBlockSparseAttention", "AdaLayerNormFused", "AttnResFwd", "CatlassMatmulAddFfn",
    "ChunkKdaFwd", "EPBuffer.combine", "EPBuffer.dispatch", "EagleBlockSparseAttention",
    "EagleQuantBlockSparseAttention", "HcclBroadcast", "IndexerRegionScore", "MsaIndexScore",
    "LaurelLowRankResidual", "QuantFourOverSixA5", "RainFusionBlockSparseAttention", "RecurrentKda",
    "RmsNormRopeConcatFused", "VllmAscendQuantLightningIndexerV2", "_C_ascend.npu_hc_post",
    "_C_ascend.npu_hc_pre_v2", "_cache_update_kernel", "_commit_gdn_state_kernel",
    "_gdn_recoverssm_verify_kernel", "_glm5_next_lightning_indexer_score_kernel", "_hc_combine_norm_kernel",
    "_kda_recoverssm_verify_kernel", "_prepare_nonempty_keypool_inputs_kernel", "_remap_sort",
    "_swiglustep_kernel", "_triton_rope_siso", cann_symbols.AllGatherMatmulV2, cann_symbols.CausalConv1d,
    cann_symbols.ChunkGatedDeltaRule, cann_symbols.ChunkGatedDeltaRuleFwd,
    cann_symbols.DequantSwigluQuant, cann_symbols.Div, cann_symbols.DynamicMxQuant,
    cann_symbols.GenericBlockSparseAttention, cann_symbols.GroupedMatmulSwigluQuant,
    cann_symbols.GroupedMatmulSwigluQuantV2, cann_symbols.Index, cann_symbols.IndexerQuantCache,
    cann_symbols.InnerLightningIndexerV2, cann_symbols.InnerQuantLightningIndexer, cann_symbols.InplaceZero,
    cann_symbols.KvQuantSparseFlashAttention, cann_symbols.MatmulReduceScatterV2,
    cann_symbols.MlaPrologV3WeightNz, cann_symbols.MlaPrologV4WeightNz, cann_symbols.MoeTokenUnpermute,
    cann_symbols.QuantMatmulV4, cann_symbols.RecurrentGatedDeltaRule, cann_symbols.ScatterPaKvCache,
    cann_symbols.SwiGlu, cann_symbols.TextGatedResidual, "deepselect_topk_bf16", "deepselect_topk_fp32",
    "flash_mla::sparse_decode_fwd", "flash_mla::sparse_prefill_fwd", "tilekernels.mhc_pre_big_fuse_fwd",
    "tilelang_dsl.mixed_quant_sparse_flash_mla", "torch_npu.npu_add_rms_norm",
})
_CATALOG_IMPLEMENTATIONS = frozenset(
    abi.implementation for abi in (*_KNOWN_ABIS, *_OBSERVED_ABIS.values())
) | _CATALOG_DIRECT_IMPLEMENTATIONS


_SEALED_MSO_SUPERKERNEL_MARKERS = frozenset({
    "sk_scope_kernel_begin_dav_2201",
    "sk_placeholder_kernel_dav_2201",
    "sk_scope_kernel_end_dav_2201",
    "sk_scope_kernel_begin_dav_3510",
    "sk_placeholder_kernel_dav_3510",
    "sk_scope_kernel_end_dav_3510",
})


def _is_superkernel_primitive(name: str) -> bool:
    lower = name.casefold()
    if lower in _SEALED_MSO_SUPERKERNEL_MARKERS:
        return False
    compact = lower.replace("_", "").replace("-", "")
    return lower.startswith("sk_") or "superkernel" in compact


def _deferred_primitive(name: str) -> bool:
    compact = name.casefold().replace("_", "").replace("-", "")
    return any(primitive in compact for primitive in (
        "updatablegraph", "load3d", "nddma", "sqcq",
    ))


def _collective_rank_count(op: LogicalOpNode) -> int:
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, CollectiveSemantics) and semantics.collective_kind in {"allgather", "reduce_scatter"}:
        return len(semantics.ordered_group_ranks)
    return 0


SUPERKERNEL_FAMILY = "super_kernel"
DCCI_AFTER_KERNEL_END = "dcci_after_kernel_end"
SuperKernelCore: TypeAlias = Literal["MIX_AIC", "AI_VECTOR_CORE"]
_SUPERKERNEL_MOTIFS: Mapping[SuperKernelCore, str] = MappingProxyType({
    "MIX_AIC": "superkernel_mix_aic",
    "AI_VECTOR_CORE": "superkernel_aiv",
})


@dataclass(frozen=True, slots=True, kw_only=True)
class SuperKernelAbiBinding(ResolvedAbiCapability):
    """Exact joint ABI and compiler evidence, sealed with the physical occurrence."""

    region: SuperKernelRegionSpec
    query: AbiQueryKey
    core_type: SuperKernelCore
    ecosystem: AbiEcosystem
    dcci_enabled: bool
    snapshot_sha256: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = ResolvedAbiCapability.canonical_fields(self, encode)
        fields.update(region=encode(self.region), query=encode(self.query.to_dict()), core_type=encode(self.core_type),
                      dcci_enabled=encode(self.dcci_enabled), ecosystem=encode(self.ecosystem),
                      snapshot_sha256=encode(self.snapshot_sha256))
        return fields


def _is_dcci_primitive(name: str) -> bool:
    return name.casefold().replace("_", "").replace("-", "").startswith("dcci")


def superkernel_capability_gap(primitive: str, reason: str, *, entry: str) -> NoReturn:
    raise UnmodeledCapabilityError(
        capability=primitive, entry=entry, code="SIM_CAPABILITY_GAP_V021",
        message=f"{reason}:{primitive}",
    )


def superkernel_dcci_floor(
    hw: ResolvedHardwareEnv, symbol: str, core_type: SuperKernelCore, *, dcci_enabled: bool,
) -> float:
    arch = hw.microarch.value if hw.microarch.present else None
    if (arch is None or arch.aiv_count <= 0 or (core_type == "MIX_AIC" and arch.aic_count <= 0)
            or arch.l2_bytes * arch.l2_effective_fraction <= 0
            or not isfinite(hw.l2_service_bytes_per_s) or hw.l2_service_bytes_per_s <= 0):
        superkernel_capability_gap(symbol, "superkernel_l2_hardware_evidence_required", entry="superkernel")
    if not dcci_enabled:
        return 0.0
    floor = next((ms for name, ms in arch.invocation_floors_ms if name == DCCI_AFTER_KERNEL_END), 0.0)
    if not isfinite(floor) or floor <= 0:
        superkernel_capability_gap(DCCI_AFTER_KERNEL_END, "superkernel_dcci_hardware_timing_required", entry="superkernel")
    return floor


def _has_metadata_input(op: LogicalOpNode) -> bool:
    return any(value_id == f"{producer}.metadata" and op.logical_inputs[index].name == value_id
               for index, producer, value_id in op.input_producers)


def _candidates(call: _Call, query_binding: Slot[AbiQueryKey]) -> tuple[tuple[_Abi, ...], str]:
    """[Cohesive-Pipeline] Select ordered ABI candidate bindings for a logical operator call.

    Resolves source-recipe pins, architecture-specific kernel families, and cache/index
    specializations in a single deterministic precedence cascade.
    """
    query = query_binding.value if query_binding.present else None
    kind = _KIND_ALIASES.get(call.op.semantic_kind, call.op.semantic_kind).removeprefix(
        "mindie_sd_"
    )
    if call.arch == "A5" and kind in {"megamoe", "moe_dispatch", "moe_combine", "mc2_protocol"}:
        requested = call.feature_plan.value.moe.enable_fused_mc2 if call.feature_plan.present else call.fused_mode
        if requested == 3 and routed_activation_dtype(call.quant) == "int8" and call.quant.ffn_routed_weight in {"int8", "w8a8"}:
            raise ModelingError(NGP18_REASON)
    source_recipe = call.source_recipe
    if kind == "mla_prolog" and call.native_kind == cann_symbols.MlaPrologV4WeightNz:
        return (_Abi("ascend_mla_prolog_v4", cann_symbols.MlaPrologV4WeightNz),), ""
    if call.native_kind == _KV_RMS_ROPE_CACHE.symbol:
        return (_KV_RMS_ROPE_CACHE,), ""
    if kind == "embedding" and call.arch == "A2":
        return (_Abi("embedding", cann_symbols.Index),), ""
    if call.source.kernel == Slot.of(_KDA_VERIFY.symbol):
        return (_KDA_VERIFY,), ""
    if (sparse_mla := _sparse_mla_caller(call, query)) is not None:
        return (sparse_mla,), ""
    if _is_vector_neg(call) or (query is not None and query.abi_id == _NEG.symbol):
        return (_NEG,), ""
    cache_kind = call.op.logical_attrs.cache_kind.value_or("none")
    if (
        call.native_kind in {_SCATTER_ND_SK.symbol, _SCATTER_ND_SK.implementation}
        or (query is not None and query.abi_id in {_SCATTER_ND_SK.symbol, _SCATTER_ND_SK.implementation})
    ):
        return (_SCATTER_ND_SK,), ""
    if call.op.semantic_kind in {"cache_store", "kv_cache_write"} and cache_kind == "index_scale_store":
        if (
            query is not None
            and not query.has_kpool_indexer
            and call.op.logical_attrs.kv_plane_count.value_or(1) == 1
            and len(query.operands) == 3
            and (query.operands[0].role, query.operands[1].role) == ("key_cache", "slot_mapping")
        ):
            return (_SCATTER_ND_SK, _INDEX_SCALE_SCATTER), ""
        return (_INDEX_SCALE_SCATTER,), ""
    if (call.op.semantic_kind in {"cache_store", "kv_cache_write"} and cache_kind == "index_store"
            and call.op.logical_attrs.kv_plane_count.value_or(1) == 1 and query is not None
            and len(query.operands) == 3
            and (query.operands[0].role, query.operands[1].role) == ("key_cache", "slot_mapping")):
        if call.arch == "A5" and query.operands[-1].dtype == "bf16":
            return (_SCATTER_PA_CACHE, _SCATTER_ND_SK), ""
        return (_SCATTER_ND_SK, _INDEX_SCALE_SCATTER), ""
    if call.op.semantic_kind == "cache_store" and call.source.kernel == Slot.of(_COMPRESSOR_RING_UPDATE.symbol):
        return (_COMPRESSOR_RING_UPDATE,), ""
    if call.op.logical_attrs.native_kind == Slot.of(SymbolName(_DCP_FP32_INDEXER.symbol)):
        return (_DCP_FP32_INDEXER,), ""
    if call.op.logical_attrs.native_kind == Slot.of(SymbolName(_MINIMAX_QK_CACHE.symbol)):
        return (_MINIMAX_QK_CACHE,), ""
    if kind == "rmsnorm" and call.op.logical_attrs.native_kind == Slot.of(SymbolName(_GEMMA_RMS_KERNEL)):
        return (_GEMMA_RMS_NORM,), ""
    if (kind == "attention" and call.op.logical_attrs.native_kind == Slot.of(SymbolName(cann_symbols.GenericBlockSparseAttention))
            and call.op.logical_attrs.fa_quant_mode.text_or("") != "mxfp8_qfa"):
        return (_GBSA,), ""
    if kind == "moe_gating_topk_hash" or (
        kind == "moe_gating_topk"
        and call.op.logical_attrs.native_kind == Slot.of(SymbolName(cann_symbols.MoeGatingTopKHash))
    ):
        return (_STATIC_ABIS["moe_gating_topk_hash"],), ""
    if kind == "moe_gating_topk" and call.op.logical_attrs.native_kind == Slot.of(SymbolName(cann_symbols.MoeGatingTopK)):
        return (_STATIC_ABIS["moe_gating_topk"],), ""
    semantics = call.op.semantics
    if (kind == "swiglu" and semantics.present
            and isinstance(semantics.value, NormPointwiseSemantics)
            and semantics.value.activation.kind == "clipped_swiglu"
            and query is not None and len(query.operands) == len(query.outputs) == 1
            and query.operands[0].shape and query.outputs[0].shape
            and query.operands[0].shape[-1] == 2 * query.outputs[0].shape[-1]):
        return (_SOURCE_ABIS["clipped_swiglu"],), ""
    if call.op.semantic_kind == "megamoe":
        return _moe(call)
    boundary = call.swiglu_boundary.text_or()
    if boundary == "grouped_epilogue":
        return _grouped_moe(call, query_binding)
    if boundary == "shared_dequant":
        return (_SHARED_SWIGLU,), ""
    if boundary == "shared_accumulator":
        return (_QUANT_MATRIX,), ""
    if kind in {"kv_offload_h2d", "memfabric_entry_gather"} and source_recipe == "memfabric_entry_gather":
        return (_OFFLOAD_GATHER,), ""
    if kind in {"kv_offload_d2h", "kv_offload_h2d", "memfabric_sparse_copy_d2h", "memfabric_sparse_copy_h2d"}:
        sparse = (_OFFLOAD_SPARSE_KV, _OFFLOAD_SPARSE_MOE)
        if query is not None:
            transfer = tuple(abi for abi in sparse if query.abi_id == abi.symbol)
            if transfer:
                return transfer, ""
        return (_SWAP_BLOCKS,), ""
    if kind in {"kv_offload_exchange", "memfabric_kv_exchange"}:
        return (_OFFLOAD_EXCHANGE,), ""
    if kind == "memfabric_entry_gather":
        return (_OFFLOAD_GATHER,), ""
    if kind == "slice":
        return (_AFFINE_SLICE,), ""
    if kind == "contiguous_tensor_move":
        return (_AFFINE_CONTIGUOUS,), ""
    if kind == "tensor_materialization":
        if source_recipe == "tensor_pad" or call.native_kind == "PadV3":
            return (_STATIC_ABIS["pad"], _STATIC_ABIS["tensor_copy"]), ""
        if source_recipe == "tensor_concat" or call.native_kind == "ConcatD":
            return (_SOURCE_ABIS["qkv_concatenate"], _STATIC_ABIS["pad"], _STATIC_ABIS["tensor_copy"]), ""
        return (_STATIC_ABIS["tensor_copy"],), ""
    declared = _DECLARED_TRITON_ABIS.get(source_recipe)
    if declared is not None and (source_recipe.startswith("pcp_gdn_")
                                 or call.native_kind == declared.symbol):
        return (declared,), ""
    if kind == "gelu" and (
        source_recipe == "geglu_gelu" or call.op.op_id.rsplit(":", 1)[-1].startswith("vision.")
    ):
        return (_GELU,), ""
    if (qk_norm := _TP_QK_NORM_ABIS.get(source_recipe)) is not None and call.native_kind == qk_norm.symbol:
        return (qk_norm,), ""
    if (router := _ROUTER_SOURCE_ABIS.get(source_recipe)) is not None:
        return (router,), ""
    if call.abi.vision_bias_width.value_or(0) > 0 or source_recipe == "catalog_vision_residual":
        return (_STATIC_ABIS["add"],), ""
    if source_recipe == "catalog_vision_merge" and domain_id_text(call.source.semantic_family) == "spatial_merge_concat":
        return (_STATIC_ABIS["tensor_copy"],), ""
    if kind == _SPARSE_PREFILL.symbol and query is not None and query.graph_motif == "sparse_mla_attention":
        return (_SPARSE_PREFILL,), ""
    if source_recipe == "draft_d2t_scatter" and call.op.role == "draft" and kind == "elementwise":
        return (_STATIC_ABIS["state_scatter"],), ""
    if source_recipe == "route_normalize" and kind in {"elementwise", _ROUTE_NORMALIZE.symbol} and query is not None:
        return (_ROUTE_NORMALIZE,), ""
    if (kind == "kv_compress_epilog" and query is not None and query.operands
            and query.operands[0].role == "cache" and query.operands[0].dtype in {"uint8", "fp8_e4m3fn"}
            and (call.abi.native_quantize_and_scatter.value_or(False) or call.op.semantic_kind == "kv_compress")):
        if call.arch == "A5":
            return (_KV_COMPRESS_EPILOG_V2, _STATIC_ABIS["kv_compress_epilog"]), ""
        return (_STATIC_ABIS["kv_compress_epilog"],), ""
    if source_recipe == "cann_keypool_state_gather":
        return (_STATIC_ABIS["tensor_select"],), ""
    if call.abi.pcp_restore_idx.value_or(False):
        return (_STATIC_ABIS["tensor_select"],), ""
    if source_recipe == "index_cache_fold":
        return (_INDEX_CACHE_FOLD,), ""
    for declared in (_INDEX_SCALE_SCATTER, _SCATTER_ND_SK, _BLOCK_QUANT):
        if (query is not None and query.abi_id in {declared.symbol, declared.implementation}
                or call.native_kind in {declared.symbol, declared.symbol.removeprefix(CANN_CALL_NAMESPACE), declared.implementation}):
            return (declared,), ""
    if source_recipe == "cann_keypool_nonempty_inputs":
        symbol = "_prepare_nonempty_keypool_inputs_kernel"
        return (_Abi(symbol, symbol, "triton"),), ""
    if source_recipe == "index_topk" and call.native_kind == "cann_keypool_pack":
        return (_KEYPOOL_PACK,), ""
    if kind == "key_pool" and call.native_kind == "KeyPool":
        return (_Abi(cann_symbols.KeyPool, cann_symbols.KeyPool),), ""
    if source_recipe == "index_pack" and call.native_kind == "_pack_qsa_group_indices_kernel":
        # Both packers execute the same declared sparse-index memory stages.
        return (_Abi("_pack_indices_kernel", "_pack_qsa_group_indices_kernel", "triton"),), ""
    if query and query.abi_id in {_MQSMLA_DSL.symbol, _MQSMLA_DSL.implementation}:
        heads = call.op.logical_attrs.local_q_heads.value_or(0)
        if not heads and query.operands and len(query.operands[0].shape) >= 3:
            heads = query.operands[0].shape[-2]
        if call.arch == "A5" and not mqsmla_heads_supported(heads):
            return (), f"{_MQSMLA_DSL.implementation}:mqsmla_local_q_heads={heads}:requires_n1_ge_64_aligned_16"
        return (_MQSMLA_DSL,), ""
    if query and query.abi_id in {_MQSMLA.symbol, _MQSMLA.implementation}:
        return (_MQSMLA,), ""
    if call.op.logical_attrs.kv_pointwise_kind.value_or("cast_int8") == "round":
        return (_C8_ROUND,), ""
    if (query and source_recipe in {"kv_store", "scatter_pa_kv_cache"}
            and len(query.outputs) == 2
            and all(port.dtype == "int8" and port.layout == "PA_NZ" for port in query.outputs)):
        return (_PAGED_CACHE_SCATTER_NZ,), ""
    if (source_recipe == "kv_store" and query and len(query.operands) >= 2
            and tuple(port.role for port in query.operands[:2]) == ("key", "value")
            and all(port.dtype == "bf16" for port in query.operands[:2])):
        return (_TORCH_CACHE_SCATTER,), ""
    if "ScatterPaCache" in (query.abi_id if query else "", call.native_kind, kind, source_recipe) or (
        source_recipe == "scatter_pa_kv_cache"
    ):
        return (_SCATTER_PA_CACHE, _PAGED_CACHE_SCATTER), ""
    for selector in (query.abi_id if query else "", call.native_kind, source_recipe, kind):
        if selector in _OBSERVED_ABIS:
            return (_OBSERVED_ABIS[selector],), ""
    if kind == "elementwise" and call.op.op_id.endswith(".attention.residual"):
        return (_STATIC_ABIS["add"],), ""
    if kind == "moe_transport_alltoall" or source_recipe == "moe_transport_alltoall":
        return (replace(_ALL_TO_ALL, implementation="moe_transport_alltoall"),), ""
    if kind == "mc2_protocol":
        for stage in ("dispatch", "combine"):
            native = _MC2.get((call.arch, stage))
            protocol_abis = (native,) if native is not None else (_MC2["A3", stage], _MC2["A5", stage])
            for abi in protocol_abis:
                if call.native_kind == abi.symbol.removeprefix(CANN_CALL_NAMESPACE):
                    return (abi,), ""
    kernel = call.source.kernel.value_or("")
    if source_recipe == "candidate_pack" and kernel in _CANDIDATE_PACK_ABIS:
        return (_CANDIDATE_PACK_ABIS[kernel],), ""
    if source_recipe.startswith("candidate_merge") and kernel in _CANDIDATE_MERGE_ABIS:
        return (_CANDIDATE_MERGE_ABIS[kernel],), ""
    if source_recipe == "region_summary_cache_update":
        phase = "verify" if call.op.role == "verify" else "decode" if call.decode else "prefill"
        return (_REGION_SUMMARY_ABIS[phase],), ""
    if source_recipe == "index_store" and call.native_kind == "quantize_mxfp4_indexer":
        return (_MXFP4_INDEX_STORE,), ""
    if (source_recipe == "index_query_quantize" and call.abi.packed_elements.value_or(0) > 1
            and query and query.outputs and query.outputs[0].dtype in _MXFP4):
        return (_MXFP4_INDEX_QUERY,), ""
    if source_recipe == "index_scores" and call.native_kind == _REGION_SCORE.implementation:
        return (_REGION_SCORE,), ""
    if source_recipe == "quant_lightning_indexer" and (
        call.abi.mxfp4_indexer_ports.value_or(False)
        or (query is not None and len(query.operands) == 5
            and query.operands[0].dtype in _MXFP4 and query.operands[3].dtype in _MXFP4)
    ):
        return (_MXFP4_QLI,), ""
    if call.native_kind == cann_symbols.QuantSparseLightningIndexer:
        return (_SOURCE_ABIS["sparse_lightning_indexer"],), ""
    if (source_recipe == "latent_attention0" and call.op.logical_attrs.program_kind.text_or("") == "indexed_attention"
            and any(dep.endswith(".dcp_query_allgather") for dep in call.op.data_deps)
            and _has_metadata_input(call.op)):
        return (_DSA,), ""
    if call.native_kind == cann_symbols.SparseFlashMla and kind in {"mla", "dsa", "paged_mla", "attention"}:
        return (_DSA,), ""
    if (call.op.logical_attrs.native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2)) and call.arch == "A3"
            and call.abi.candidate_scores_dtype.text_or("") == "fp32" and call.abi.dcp_int8_indexer_ports.value_or(False)):
        return (_DCP_FP32_INDEXER,), ""
    if source_recipe == "quant_lightning_indexer" and query is not None:
        if (call.arch == "A5" and query.dcp_size > 1 and call.abi.candidate_scores_dtype.text_or("") == "bf16"
                and tuple(port.dtype for port in query.outputs) == ("int32", "bf16")):
            operands = _fp8_indexer_query(query).operands
            if tuple(port.dtype for port in operands) == ("fp8_e4m3fn", "fp8_e4m3fn", "fp32", "fp32", "fp32"):
                return (_DCP_FP32_INDEXER,), ""
        if (call.arch == "A3" and query.dcp_size == 1 and len(query.operands) == 5
                and query.operands[0].dtype == query.operands[1].dtype == "int8" and len(query.outputs) == 1):
            return (_INDEX_QUANT_LIGHTNING,), ""
    if call.op.op_id.rsplit(".", 1)[-1].startswith("candidate_sort_prepare"):
        return (_SOURCE_ABIS["candidate_sort_prepare"],), ""
    if query is not None and query.abi_id == _DYNAMIC_MX_QUANT.symbol:
        return (_DYNAMIC_MX_QUANT,), ""
    if source_recipe in {"ascend_paged_mla_decode_arch22", "ascend_paged_mla_decode_arch35"}:
        return (_PAGED_MLA_FIA,), ""
    if (call.arch == "A5" and kind == "rmsnorm_quant"
            and call.native_kind in {"RmsNormDynamicMxQuant", _RMS_NORM_MX.symbol}):
        return (_RMS_NORM_MX,), ""
    if kind in _NORM_QUANT_KINDS or source_recipe == "ascend_native_norm_quant":
        ports = query.operands if query is not None else ()
        inputs = sum(port.role not in {"gamma", "weight"} for port in ports)
        residual = inputs > 1 if ports else kind == "add_rmsnorm_quant" or len(call.op.logical_inputs) > 1
        output_format = call.source.output_format.value_or(query.outputs[0].dtype if query and query.outputs else "")
        mx = output_format in _MXFP4 | _MXFP8 | {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn"}
        if residual:
            return ((_ADD_NORM_MX if mx else _ADD_NORM_QUANT),), ""
        return ((_BLOCK_QUANT if mx or call.source.activation_group_size.value_or(0) else _STATIC_ABIS["quantize"]),), ""
    if (kind == "add_rmsnorm" and domain_id_text(call.abi.native_norm_kind) == "AddRmsNormBias"
            and (not call.feature_plan.present or call.feature_plan.value.feature_track != "eager")
            and not call.norm_weight_offset
            and not call.norm_caller_weight_offset):
        return (_STATIC_ABIS["add_rms_norm_bias"], _STATIC_ABIS["add_rmsnorm"]), ""
    if kind in {"rmsnorm", "add_rmsnorm"} and (
        call.norm_weight_offset == 1.0 or call.norm_caller_weight_offset == 1.0
    ):
        return (_STATIC_ABIS[SpecializedVectorAbi.UNIT_OFFSET_RMS],), ""
    if kind == "elementwise" and call.native_kind == "l2norm_fwd":
        return (_L2NORM,), ""
    if kind == "elementwise" and call.op.op_id.startswith("dit."):
        if call.op.op_id.endswith("_gate_add"):
            return (_STATIC_ABIS["add"],), ""
        if call.op.op_id == "dit.cfg_guidance":
            return (_STATIC_ABIS["scalar_add"],), ""
    if (kind == "tensor_copy" and query and query.operands and query.outputs
            and (query.operands[0].dtype != query.outputs[0].dtype
                 or (call.op.logical_attrs.materialization_reason.text_or("") == "fla_BSN_to_BNS"
                     and query.outputs[0].dtype == "fp32"))):
        return (_STATIC_ABIS["cast"],), ""
    if (kind == "quantize" and query and query.outputs
            and (source_recipe == "dynamic_quantize" or query.abi_id == _BLOCK_QUANT.symbol)
            and (query.outputs[0].dtype in _NATIVE_MX
                 or (query.outputs[0].shape and 0 < call.source.activation_group_size.value_or(0) < query.outputs[0].shape[-1])
                 or query.abi_id == _BLOCK_QUANT.symbol)):
        return (_BLOCK_QUANT,), ""
    if kind == "inplace_partial_rotary_mul" or query and query.abi_id in {
        "InplacePartialRotaryMul", cann_symbols.InplacePartialRotaryMul,
    }:
        return (_STATIC_ABIS["inplace_partial_rotary_mul"],), ""
    if kind == "swiglu" and query and query.activation_kind == "swiglu_clamped":
        return (_SOURCE_ABIS["clipped_swiglu"],), ""
    if (query and (query.abi_id in {cann_symbols.TransposeBatchMatMul, _TRANSPOSE_BATCHMATMUL.symbol}
                   or query.graph_motif == "transpose_batchmatmul")
            or call.abi.native_tensor_view_kind.text_or("") == "transpose_batchmatmul"
            or call.abi.native_tensor_view_kind.text_or("") == "transpose_batchmatmul"):
        return (_TRANSPOSE_BATCHMATMUL,), ""
    if source_recipe == "router" and query and len(query.operands) == 2 and query.outputs:
        if query.operands[1].layout in {"NZ", "FRACTAL_NZ"} and query.outputs[0].dtype == "fp32":
            return (_MATRIX_NZ,), ""
        if (call.arch == "A3" and query.outputs[0].dtype == "fp32"
                and all(port.dtype in _FLOAT16 and port.layout == "ND" for port in query.operands)):
            return (_MATRIX_FP32_OUTPUT,), ""
        return (_MATRIX,), ""
    if kind == "swiglu" and (query.activation_kind if query else call.op.logical_attrs.activation_kind.text_or("")) == "swiglustep":
        return (_SWIGLUSTEP,), ""
    if (kind == "engram_apply" and source_recipe in {"", "engram_apply"}) or source_recipe in {
        "catalog_engram_gate_apply", "ple_gate",
    }:
        return ((_ENGRAM_GATE_A3 if call.arch == "A3" else _ENGRAM_GATE),), ""
    if source_recipe == "short_convolution" or kind == "short_convolution":
        causal_conv = _SOURCE_ABIS["ascend_causal_conv1d_update"]
        return (causal_conv, _CAUSAL_CONV_FN), ""
    if kind == "indexer" and (
        call.native_kind in {"LightningIndexer", cann_symbols.LightningIndexer, cann_symbols.LightningIndexerV2,
                                     "npu_lightning_indexer"}
        or call.op.op_id.endswith(".index_lightning") and source_recipe == "index_scores"
    ):
        return (_INDEX_LIGHTNING,), ""
    recurrent_recipe = source_recipe.removeprefix("vllm_")
    if recurrent_recipe in {"ascend_recurrent_kda_arch22", "ascend_recurrent_kda_arch35",
                         "kda_recurrent_raw_beta"}:
        native = _KIMI_KDA if source_recipe.endswith("arch35") else _KDA
        return (native, _KDA_SCAN), ""
    if kind == "recurrent_vector" and call.abi.recurrent_attention_kind.text_or("") == "gdn":
        return (_GDN_DECODE,), ""
    if (kind == "tensor_copy" and call.op.logical_attrs.materialization_reason.text_or("") == "concatenate"
            and query is not None and len(query.operands) in {2, 3} and len(query.outputs) == 1
            and all(port.dtype == query.outputs[0].dtype for port in query.operands)):
        return (_SOURCE_ABIS["qkv_concatenate"],), ""
    recurrent_stage = {
        "chunk_fwd_h": "recurrent_scan",
        "pcp_gdn_fwd_h_rerun": "recurrent_scan",
        "ascend_kda_fwd_h": "recurrent_scan",
    }.get(recurrent_recipe, (source_recipe or kind).rstrip("0123456789"))
    if recurrent_stage == "recurrent_output" and call.abi.recurrent_attention_kind.text_or("") == "gdn":
        return (_GDN_OUTPUT,), ""
    if recurrent_stage in _RECURRENT_ABIS:
        symbols = _RECURRENT_ABIS[recurrent_stage]
        if len(symbols) > 1 and call.abi.recurrent_attention_kind.text_or("") in {"kda", "gdn"}:
            kda_symbol, gdn_symbol = symbols
            symbols = (kda_symbol if call.abi.recurrent_attention_kind.text_or("") == "kda" else gdn_symbol,)
        candidates = tuple(_Abi(symbol, symbol, "triton") for symbol in symbols)
        if recurrent_stage == "triangular_solve":
            candidates += (_STATIC_ABIS["triangular_solve"],)
        return candidates, ""
    if source_recipe == "catalog_engram_node_exchange" and query is not None and query.world_size == 1:
        if query.operands and query.outputs and query.operands[0].dtype != query.outputs[0].dtype:
            return (_STATIC_ABIS["cast"],), ""
        return (_STATIC_ABIS["tensor_copy"],), ""
    if source_recipe == "dcp_output_pack" and query is not None and query.operands and query.outputs:
        out_shape = query.outputs[0].shape
        if (query.operands[0].dtype == "bf16"
                and call.arch in _DCP_VECTOR_CORES_BY_ARCH
                and len(out_shape) == _DCP_PACK_TENSOR_RANK
                and out_shape[-1] <= _DCP_BATCHED_PACK_MAX_HEAD_DIM
                and out_shape[0] * out_shape[1] >= _DCP_BATCHED_PACK_ROWS_PER_CORE * _DCP_VECTOR_CORES_BY_ARCH[call.arch]):
            return (_DCP_OUTPUT_PACK_BATCHED, _STATIC_ABIS["dcp_output_pack"]), ""
        return (_STATIC_ABIS["dcp_output_pack"],), ""
    if source_recipe == "dcp_lse_merge" and query is not None and query.outputs:
        out_shape = query.outputs[0].shape
        if (call.arch in {"A3", "A5"}
                and query.outputs[0].dtype == "bf16"
                and len(out_shape) == _DCP_PACK_TENSOR_RANK
                and out_shape[-1] <= _DCP_HEAD_SCATTER_MAX_HEAD_DIM):
            return (_DCP_LSE_MERGE_HEAD_SCATTER, _STATIC_ABIS["dcp_lse_merge"]), ""
        return (_STATIC_ABIS["dcp_lse_merge"],), ""
    if source_recipe == "moe_receive_reorder" and query is not None and query.abi_id == cann_symbols.InplaceCopy:
        return (_STATIC_ABIS["tensor_copy"],), ""
    if (call.arch == "A5" and source_recipe == "swiglu_quantize"
            and (call.source.kernel == Slot.of(_SWIGLU_GROUP_QUANT.symbol)
                 or (query is not None and query.outputs
                     and query.outputs[0].dtype in _MXFP8 | {"fp8_e4m3", "fp8_e4m3fn"}))):
        return (_SWIGLU_GROUP_QUANT,), ""
    source_abi = _SOURCE_ABIS.get(source_recipe) or _SOURCE_ABIS.get(kind)
    if source_abi is not None and not (kind == "add_rmsnorm" and source_abi == _STATIC_ABIS["rmsnorm"]):
        return (source_abi,), ""
    if kind == "attention":
        return _attention(call, query_binding)
    if kind in {"mla", "paged_mla", "dsa"}:
        return _mla(call, kind, query_binding)
    if kind in {"gdn", "gdn_prefill", "gdn_decode", "kda"}:
        return _recurrent(call, kind, query_binding)
    if kind == "moe_transport":
        return _moe(call)
    if kind == "grouped_moe":
        return _grouped_moe(call, query_binding)
    if kind in {"mc2_all_gather_matmul", "mc2_matmul_reduce_scatter"}:
        return (_STATIC_ABIS[kind],), ""
    if call.op.logical_attrs.program_kind.text_or("") == "matmul" or kind in {"matrix", "gemm"}:
        weight = (call.op.logical_attrs.weight_dtype.value.value if call.op.logical_attrs.weight_dtype.present else query.operands[1].dtype if query and len(query.operands) == 2 else "")
        if weight in _FLOAT16 | {"fp32", "float32"}:
            if query and len(query.operands) == 2 and query.operands[1].layout in {"NZ", "FRACTAL_NZ"}:
                return (_MATRIX, _MATRIX_NZ), ""
            return (_MATRIX,), ""
        if weight == "int4":
            method = call.source.linear_method.value_or("")
            if method == "w4a16":
                return (_WEIGHT_ONLY_INT4,), ""
            if method == "w4a4_laos" and query and query.operands and query.operands[0].dtype != "int4":
                return (), "w4a4_activation_materialization_required"
        if weight in {"int8", "int4"} | _NATIVE_MX:
            return (_QUANT_MATRIX,), ""
        return (), f"matrix_weight_format_unbound:{weight}"
    if kind in _STATIC_ABIS:
        abi = _STATIC_ABIS[kind]
        if (kind in _EP_COLLECTIVE_ABIS
                and call.group_axis == "ep"
                and (call.abi.moe_transport_kind.text_or(""))):
            abi = _EP_COLLECTIVE_ABIS[kind]
        return (abi,), ""
    return (), ""


def _comm_modes(call: _Call, binding: ResolvedAbiCapability) -> ResolvedAbiCapability:
    name = binding.implementation_id
    if name in {_MEGA.implementation, _FUSED_MC2.implementation}:
        return replace(
            binding,
            fused_mc2_mode=call.fused_mode,
        )
    if not name.startswith("mc2_") and name not in {"alltoallv", "moe_transport_alltoallv"}:
        return binding
    activation = call.abi.gate_up_activation.text_or(call.quant.activation_dtype)
    model_mode = call.abi.model_comm_quant_mode.value_or(0)
    is_mx = activation in _MXFP4 | _MXFP8
    if not call.combine and name.startswith("mc2_"):
        quantize = call.abi.dispatch_with_quant.value_or(activation not in _FLOAT16)
        model_mode = (4 if call.arch == "A5" and is_mx else 2) if quantize else 0
    elif call.combine and name.startswith("mc2_") and not call.abi.model_comm_quant_mode.present:
        model_mode = (
            4
            if call.arch == "A5" and activation in _MXFP8 and call.abi.mx_scale_alg.text_or("") != "ceil"
            else 0
        )
    mode = call.abi.comm_quant_mode_override.value_or(call.op.logical_attrs.comm_quant_mode.value_or(model_mode))
    algorithm = call.mc2_comm_alg if name.startswith("mc2_") else "default"
    return replace(binding, comm_quant_mode=Slot.of(mode), mc2_comm_alg=algorithm)


def _release(snapshot: CannAbiSnapshot) -> CannVersionSpec:
    version = snapshot.cann_version
    if isinstance(version, str):
        return parse_cann_version(version.removeprefix("cann-").partition("+")[0])
    return version


_LAUNCH_BY_BACKEND: Mapping[str, _Launch] = MappingProxyType({
    CANN_API_BACKEND: CANN_CALL_NAMESPACE, "hccl_mc2": "hccl", "triton": "triton", "catlass": "catlass",
    L1BackendKind.CUSTOM_CSRC: "ascend_custom_ops",
    L1BackendKind.TRITON_ASCEND: "triton",
    L1BackendKind.TILELANG_PTO: "pto",
    "ascendc": "ascendc", "tilelang": "tilelang", "third_party_wheel": "third_party_wheel",
    "ascend_custom_ops": "ascend_custom_ops", "torch_npu": "torch_npu",
    "pto": "pto", "fla_npu": "fla_npu", "shmem": "shmem", "megamoe": "megamoe",
})
_NATIVE_MX = _MXFP4 | _MXFP8 | frozenset({
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2", "hifloat8",
})
_FEATURE_BY_IMPLEMENTATION = MappingProxyType({
    "ascend_mla_prolog_v3": "mla_prolog_fusion",
    "cann_megamoe_fusion": "cann_megamoe_fusion",
    "grouped_matmul_swiglu_quant_v2": "gmm_swiglu_quant_fusion",
    "gdn_prefill_arch35": "gdn_chunk32_prefill",
    "gdn_prefill_fla_chunk64_external_qk_kv": "gdn_chunk64_prefill",
    "kda_recurrent_raw_beta": "recurrent_decode_native_kernels",
    "kda_recurrent_fp32_preprocessed_beta": "recurrent_decode_native_kernels",
})
_NORM_INPUT_ROLES = MappingProxyType({
    "torch_npu.npu_rms_norm": ("self",),
    cann_symbols.AddRmsNorm: ("x1", "x2"),
    "torch_npu.npu_add_rms_norm": ("x1", "x2"),
    "_C_ascend.add_rms_norm_bias": ("x1", "x2"),
    cann_symbols.AddRmsNormDynamicQuant: ("x1", "x2"),
    cann_symbols.AddRmsNormDynamicMxQuant: ("x1", "x2"),
})
_NORM_STAT_SYMBOLS = frozenset({
    "torch_npu.npu_rms_norm", _STATIC_ABIS[SpecializedVectorAbi.UNIT_OFFSET_RMS].symbol,
    "torch_npu.npu_add_rms_norm", "_C_ascend.add_rms_norm_bias",
})


def _dense_port(port: OperandPortSig, role: str) -> OperandPortSig:
    quant_mode = "dense" if port.quant_mode == "none" and port.scale_dtype == "none" else port.quant_mode
    return replace(port, role=role, quant_mode=quant_mode)


def _norm_query(call: _Call, symbol: str, query: AbiQueryKey) -> AbiQueryKey:
    """Project norm ABI ports from graph values and declared parameter metadata."""
    input_roles = _NORM_INPUT_ROLES.get(symbol)
    if input_roles is None or not query.operands or not query.outputs:
        return query

    output = query.outputs[0]
    activation = query.operands[0]
    # A producer may expose a flat buffer which the norm consumes in rows.
    shape = activation.shape
    if len(shape) == 1 and output.shape and prod(output.shape, start=1) == shape[0]:
        shape = output.shape
    native_rms = symbol in {
        "torch_npu.npu_rms_norm", "torch_npu.npu_add_rms_norm", "_C_ascend.add_rms_norm_bias",
    }
    add_rms = symbol == cann_symbols.AddRmsNorm
    if (native_rms or add_rms) and output.shape:
        shape = output.shape
    width = call.source.reduction_width.value_or(call.op.logical_attrs.hidden_size.value_or(shape[-1] if shape else 0))
    unit_offset = add_rms and call.op.semantic_kind == "rmsnorm"
    if unit_offset and width > 0 and output.shape and output.shape[-1] != width:
        if prod(output.shape, start=1) % width:
            return query
        shape = (prod(output.shape, start=1) // width, width)
        output = replace(output, shape=shape)
    if width <= 0 or not shape:
        return query
    if shape[-1] != width:
        if not (native_rms or unit_offset) or prod(shape) % width:
            return query
        shape = (prod(shape) // width, width)
        output = replace(output, shape=shape)

    operands = query.operands
    if native_rms and call.source_recipe == "compress_norm":
        operands = (operands[0], *(port for port in operands[1:] if port.role in {"gamma", "weight"}))
    count = len(input_roles)
    gamma_roles = {"gamma", "weight"}
    if unit_offset and sum(port.role not in gamma_roles for port in operands) == 1:
        # The unit-offset caller supplies a neutral residual. It does not
        # publish the ABI's side output as a business-graph value.
        activation = replace(activation, role="x1")
        operands = (activation, replace(activation, role="x2"), *operands[1:])
    has_weight = call.abi.norm_has_weight.value_or(native_rms or add_rms) or unit_offset
    if len(operands) == count and has_weight and not any(
        port.role in gamma_roles for port in operands
    ):
        attributes = call.op.logical_attrs
        runtime_format = attributes.norm_gamma_runtime_format.text_or("")
        weight_dtype = attributes.norm_weight_dtype.value.value if attributes.norm_weight_dtype.present else ""
        runtime_format = runtime_format or weight_dtype
        gamma_dtype = canonical_format(runtime_format.strip().lower()) if isinstance(runtime_format, str) and (
            runtime_format.strip()
        ) else activation.dtype
        operands = (*operands, OperandPortSig.create("gamma", gamma_dtype, "ND", False, (width,), "dense", (), "none", ()))
    if len(operands) != count + 1 or operands[-1].shape != (width,):
        return query

    if any(
        port.role in {*input_roles, *gamma_roles} and port.role != role
        for port, role in zip(operands[:-1], input_roles, strict=True)
    ):
        return query
    inputs = tuple(
        replace(_dense_port(port, role), shape=shape) if native_rms or add_rms or port.shape == activation.shape
        else _dense_port(port, role)
        for port, role in zip(operands[:-1], input_roles, strict=True)
    )
    inputs = (*inputs, _dense_port(operands[-1], "gamma"))
    outputs = query.outputs
    if symbol in _NORM_STAT_SYMBOLS and output.shape == shape and len(outputs) in {1, count}:
        y = replace(output, role="y")
        rstd = OperandPortSig.create("rstd", "fp32", "ND", False, (*shape[:-1], 1), "none", (), "none", ())
        if count == 1:
            outputs = (y, rstd)
        elif len(outputs) == 2 and outputs[1].role != "rstd":
            outputs = (y, rstd, replace(outputs[1], role="x_out"))
        elif native_rms or add_rms:
            if len(outputs) == 2:
                rstd = outputs[1]
            outputs = (y, rstd, replace(y, role="x_out", dtype=operands[0].dtype))
    return replace(query, operands=inputs, outputs=outputs)


def _gdn_gating_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) == 4:
        return query
    if not query.outputs or len(query.operands) not in {1, 2}:
        return query
    beta = next((port for port in query.outputs if port.role in {"beta", "beta_output", "bf16_beta"}), query.outputs[0])
    shape = tuple(beta.shape[index] for index in (1, 2)) if len(beta.shape) == 3 and beta.shape[0] == 1 else beta.shape
    if not shape or not shape[-1]:
        return query
    a = query.operands[0]
    if len(query.operands) == 1:
        if not a.shape or a.shape[:-1] != shape[:-1] or a.shape[-1] != 2 * shape[-1]:
            return query
        a = b = replace(a, shape=shape)
    else:
        b = query.operands[1]
        active = call.abi.graph_active_query_rows.value_or(0)
        physical = call.source.graph_physical_query_rows.value_or(0)
        if (
            call.source_recipe == "ascend_gdn_decode_gating" and call.abi.graph_captured.value_or(False)
            and 0 < active < physical and shape[0] == active
            and a.shape == b.shape == (physical, *shape[1:])
        ):
            # vllm-ascend/vllm_ascend/attention/gdn.py:660-664 slices a and b before gating.
            a, b = replace(a, shape=shape), replace(b, shape=shape)
        if a.shape != shape or b.shape != shape:
            return query
    param = OperandPortSig.create("a_log", "fp32", "ND", False, (shape[-1],), "dense", (), "none", ())
    decay = next((port for port in query.outputs if port.role in {"decay", "g", "fp32_decay"}), None)
    g = replace(decay, role="g") if decay is not None else replace(beta, role="g", dtype="fp32")
    return replace(query, operands=(param, _dense_port(a, "a"), _dense_port(b, "b"), replace(param, role="dt_bias")),
                   outputs=(g, replace(beta, role="beta_output")))


def _mrope_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1:
        return query
    qkv, = query.operands
    ports = {port.role: port for port in query.outputs}
    q, k = ports.get("query"), ports.get("key")
    width = call.op.logical_attrs.head_dim.value_or(call.source.reduction_width.value_or(0))
    rotary = call.abi.rotary_dim.value_or(width)
    if q is None or k is None or not qkv.shape or width <= 0 or rotary <= 0:
        return query
    value = ports.get("value")
    if value is None:
        if len(qkv.shape) < 2 or len(q.shape) != len(qkv.shape) or len(k.shape) != len(qkv.shape):
            return query
        remaining = qkv.shape[-1] - q.shape[-1] - k.shape[-1]
        if remaining <= 0:
            return query
        value = replace(qkv, shape=(*qkv.shape[:-1], remaining))
    weight = OperandPortSig.create("q_weight", qkv.dtype, "ND", False, (width,), "dense", (), "none", ())
    cos_sin = replace(weight, role="cos_sin", shape=(*qkv.shape[:-1], rotary))
    return replace(
        query, operands=(_dense_port(qkv, "in_qkv"), weight, replace(weight, role="k_weight"), cos_sin),
        outputs=(replace(q, role="out_q"), replace(k, role="out_k"), replace(value, role="out_v")),
    )


def _norm_quant_query(call: _Call, symbol: str, query: AbiQueryKey) -> AbiQueryKey:
    if not query.operands or not query.outputs:
        return query
    roles = tuple(port.role for port in query.outputs)
    if roles in {("y", "scale"), ("y1", "y2", "x", "scale1", "scale2"), ("y", "x_out", "scale")}:
        return _norm_query(call, symbol, query) if symbol in _NORM_INPUT_ROLES else replace(
            query, operands=tuple(_dense_port(port, "x") for port in query.operands),
        ) if len(query.operands) == 1 else query
    payload = query.outputs[0]
    if not payload.shape:
        return query
    activation = query.operands[0]
    mx_types = _MXFP8 | {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn"}
    if payload.dtype in mx_types:
        payload = replace(payload, dtype="fp8_e4m3fn")
    scale = next((port for port in query.outputs if port.role in {"activation_scales", "scale"}), None)
    outputs: tuple[OperandPortSig, ...]
    if symbol == _ADD_NORM_MX.symbol:
        if scale is None:
            blocks = (payload.shape[-1] + 31) // 32
            scale = OperandPortSig.create("scale", "fp8_e8m0", "ND", False, (*payload.shape[:-1], blocks), "none", (), "none", ())
        elif scale.dtype in {"e8m0", "ue8m0"}:
            scale = replace(scale, dtype="fp8_e8m0")
        outputs = (replace(payload, role="y"), replace(activation, role="x_out"), replace(scale, role="scale"))
    else:
        if scale is None:
            scale = OperandPortSig.create("scale", "fp32", "ND", False, payload.shape[:-1], "none", (), "none", ())
        if symbol == _ADD_NORM_QUANT.symbol:
            outputs = (replace(payload, role="y1"), replace(payload, role="y2"), replace(activation, role="x"),
                       replace(scale, role="scale1"), replace(scale, role="scale2"))
        else:
            outputs = (replace(payload, role="y"), replace(scale, role="scale"))
    if symbol in _NORM_INPUT_ROLES:
        return _norm_query(call, symbol, replace(query, outputs=outputs))
    inputs = tuple(port for port in query.operands if port.role not in {"gamma", "weight"})
    return replace(query, operands=(_dense_port(inputs[0], "x"),), outputs=outputs) if len(inputs) == 1 else query


def _causal_conv_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    """Project the convolution view and its persistent operands for ABI admission."""
    if (
        (call.op.semantic_kind not in {"short_convolution", "causal_conv1d_fn"}
         and call.source_recipe != "short_convolution")
        or not query.operands or len(query.outputs) != 1
    ):
        return query
    ports = {port.role: port for port in query.operands}
    weight, state = ports.get("weight"), ports.get("conv_states")
    if weight is not None and state is not None:
        return query

    output = query.outputs[0]
    kernel = call.abi.kernel_width.value_or(0)
    history = call.abi.state_history_slots.value_or(0)
    state_dtype = call.source.state_dtype.value_or("")
    if not output.shape or (weight is None and kernel <= 0) or (
        state is None and (history <= 0 or not state_dtype)
    ):
        return query

    channels = output.shape[-1]
    activation = ports.get("x")
    if activation is None:
        # The graph records the fused projection; the caller passes its convolution slice.
        activation = query.operands[0]
        if (
            activation.role in {"weight", "conv_states"}
            or len(activation.shape) != len(output.shape)
            or any(source < used for source, used in zip(activation.shape, output.shape, strict=True))
        ):
            return query
        activation = replace(activation, shape=output.shape)
    if weight is None:
        dtype = canonical_format(call.abi.prepared_weight_dtype.text_or(activation.dtype).lower())
        weight = OperandPortSig.create("weight", dtype, "ND", False, (kernel, channels), "dense", (), "none", ())
    if state is None:
        # Without a declared allocation size, describe the history for one slot.
        shape: tuple[int, ...] = (history, channels)
        if (rows := call.abi.state_rows.value_or(0)) > 0:
            shape = (rows, *shape)
        state = OperandPortSig.create(
            "conv_states", canonical_format(state_dtype.lower()), "ND", False, shape, "dense", (), "none", (),
        )
    return replace(query, operands=(_dense_port(activation, "x"), weight, state),
                   outputs=(replace(output, role="y"),))


def _copy_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.outputs) != 1 or len(query.operands) not in {1, 2}:
        return query
    if tuple(port.role for port in query.operands) == ("self", "src"):
        destination, source = query.operands
    else:
        source, *destinations = query.operands
        if destinations and call.op.logical_attrs.materialization_reason.text_or("") != "caller_owned_output":
            return query
        destination = destinations[0] if destinations else query.outputs[0]
    return replace(query, operands=(_dense_port(destination, "self"), _dense_port(source, "src")),
                   outputs=(replace(query.outputs[0], role="self"),))


def _layernorm_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if not query.operands or not query.operands[0].shape or not query.outputs:
        return query
    activation, *parameters = query.operands
    width = call.source.reduction_width.value_or(query.outputs[0].shape[-1] if query.outputs[0].shape else 0)
    inputs = [_dense_port(activation, "x")]
    parameter_dtype = canonical_format(call.abi.norm_parameter_dtype.text_or(activation.dtype).lower())
    for role, aliases, declared in (("gamma", {"gamma", "weight"}, call.abi.norm_has_weight),
                                    ("beta", {"beta", "bias"}, call.source.norm_has_bias)):
        parameter = next((port for port in parameters if port.role in aliases), None)
        if parameter is not None:
            parameters.remove(parameter)
            inputs.append(_dense_port(parameter, role))
        elif width > 0 and declared.value_or(False):
            inputs.append(OperandPortSig.create(role, parameter_dtype, "ND", False, (width,), "dense", (), "none", ()))
    if parameters and not (call.op.op_id.startswith("dit.") and len(inputs) == 1 and len(parameters) == 1):
        return query
    return replace(query, operands=tuple(inputs), outputs=(replace(query.outputs[0], role="y"), *query.outputs[1:]))


def _recurrent_gdn_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 4 or len(query.outputs) != 1:
        return query
    q_port, k_port, v_port, beta_port = query.operands
    tokens = call.op.logical_attrs.num_tokens.value_or(1)
    heads, dk, dv = call.abi.local_v_heads.value_or(0), call.abi.key_dim.value_or(0), call.abi.value_dim.value_or(0)
    state_dtype = canonical_format(call.source.state_dtype.value_or("fp32").lower())
    state_shape = (tokens, heads, dk, dv) if heads and dk and dv else query.outputs[0].shape
    return replace(
        query,
        operands=(
            _dense_port(q_port, "query"),
            _dense_port(k_port, "key"),
            _dense_port(v_port, "value"),
            _dense_port(beta_port, "beta"),
            OperandPortSig.create("state", state_dtype, "ND", False, state_shape, "dense", (), "none", ()),
            OperandPortSig.create("actual_seq_lengths", "int32", "ND", False,
                           (call.op.logical_attrs.sequence_count.value_or(1),), "none", (), "none", ()),
            OperandPortSig.create("ssm_state_indices", "int32", "ND", False, (tokens,), "none", (), "none", ()),
        ),
        outputs=(
            replace(query.outputs[0], role="out", dtype=v_port.dtype),
            OperandPortSig.create("state", state_dtype, "ND", False, state_shape, "none", (), "none", ()),
        ),
    )


def _paged_cache_scatter_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    source_recipe = call.source_recipe
    cache_dtypes = {"bfloat16": "bf16", "float16": "fp16", "float8_e4m3fn": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3"}
    if (call.op.logical_attrs.cache_kind == Slot.of("index_store") and call.op.logical_attrs.kv_plane_count == Slot.of(1)
            and len(query.operands) == 3 and len(query.outputs) == 1):
        cache, slots, key = query.operands
        if ((cache.role, slots.role) == ("key_cache", "slot_mapping") and key.dtype == cache.dtype == "bf16"
                and slots.dtype in {"int32", "int64"}):
            return _project_ports(replace(query, operands=(key,)), ("key",), ("key_cache",))
    if len(query.operands) >= 2 or source_recipe in {"kv_store", "scatter_pa_kv_cache"}:
        query = replace(query,
                        operands=tuple(replace(port, dtype=cache_dtypes.get(port.dtype, port.dtype)) for port in query.operands),
                        outputs=tuple(replace(port, dtype=cache_dtypes.get(port.dtype, port.dtype)) for port in query.outputs))
    if call.op.logical_attrs.cache_kind == Slot.of("index_store") and len(query.operands) == 2 and len(query.outputs) == 1:
        payload, scale = query.operands
        # The index payload is cached in both planes of the shared buffer. Its
        # separate descale tensor is consumed by the indexer, not this call.
        if payload.dtype == query.outputs[0].dtype == "int8" and scale.dtype == "fp16":
            query = replace(query, operands=(replace(payload, role="key"),))
    if len(query.operands) == 1 and len(query.outputs) == 1 and query.operands[0].role in {"key", "output"}:
        if source_recipe == "scatter_pa_kv_cache" and call.op.logical_attrs.kv_plane_count.value_or(1) == 1:
            return _project_ports(query, ("key",), ("key_cache",))
        if call.op.logical_attrs.kv_plane_count.value_or(2) != 2:
            return query
        key_port = _dense_port(query.operands[0], "key")
        kv_dtype = query.outputs[0].dtype
        if key_port.dtype != kv_dtype or query.outputs[0].layout != "ND":
            return query
        val_dim = call.source.value_head_dim.value_or(0)
        val_shape = (*key_port.shape[:-1], val_dim) if val_dim > 0 and key_port.shape else key_port.shape
        val_port = replace(key_port, role="value", shape=val_shape)
        k_out = replace(query.outputs[0], role="key_cache", dtype=kv_dtype)
        return replace(query, operands=(key_port, val_port), outputs=(k_out, replace(k_out, role="value_cache")))
    roles = ("key", "value", "key_cache", "value_cache", "slot_mapping")
    count = len(query.operands)
    if count not in {2, 3, 4, 5} or len(query.outputs) not in {1, 2}:
        return query
    key, value = query.operands[:2]
    if (key.role, value.role) != ("key", "value") and call.source_recipe not in {
        "kv_store", "scatter_pa_kv_cache",
    }:
        return query
    if count == len(roles) and tuple(port.role for port in query.operands) == roles:
        return _project_ports(query, roles, ("key_cache", "value_cache"))
    if len(query.outputs) == 1:
        cache = query.outputs[0]
        if key.dtype != cache.dtype or value.dtype != cache.dtype:
            return query
        query = replace(query, outputs=(cache, cache))
    if count == 3 and query.operands[-1].dtype in {"int32", "int64"}:
        slot = query.operands[-1]
        if slot.role in {"slot_mapping", "slots", "slot_ids"} or source_recipe in {"kv_store", "scatter_pa_kv_cache"}:
            query = replace(query, operands=(key, value, *query.outputs, slot))
            count = 5
    return _project_ports(query, roles[:count], ("key_cache", "value_cache"))


# Ordered native ports for callers whose graph values already describe every tensor.
# A leading "-" marks an unquantized metadata operand rather than a dense tensor.
_CALLER_PORT_ROLES = MappingProxyType({
    cann_symbols.Cast: (("x",), ("y",)),
    _GEMMA_RMS_NORM.symbol: (("x", "gamma"), ("y", "rstd")),
    _MINIMAX_QK_CACHE.symbol: (("packed", "cos_sin", "-positions", "q_weight", "k_weight"),
                               ("query", "key_cache", "value_cache")),
    cann_symbols.GenericBlockSparseAttentionMetadata: (("-sparse_block_idx", "-sparse_block_count"), ("metadata",)),
    cann_symbols.CausalConv1dFn: (("x", "weight"), ("y",)),
    "_swiglustep_kernel": (("x",), ("out",)),
    cann_symbols.Clamp: (("self",), ("out",)),
    cann_symbols.Round: (("self",), ("out",)),
    cann_symbols.Divs: (("x",), ("y",)),
    cann_symbols.Tanh: (("x",), ("y",)),
    "_flash_attention_gate_kernel": (("projected", "gate"), ("out",)),
    "_pool_kernel": (("kv", "score", "cache", "norm_w", "-meta", "-block_table"), ("out",)),
    "_hash_ids_kernel": (("input_ids", "positions", "lookback", "req_ids"), ("hash_ids",)),
    "HcclBroadcast": (("x",), ("y",)),
    "HcclAllreduce": (("x",), ("y",)),
    "HcclAlltoAll": (("x",), ("y",)),
    "_prepare_local_sort_inputs": (("-indices", "scores"), ("keys", "values")),
    _DCP_FP32_INDEXER.symbol: (("q", "k", "w", "q_descale", "k_descale"),
                              ("sparse_indices", "sparse_values")),
    "HcPost": (("x", "residual", "post", "comb"), ("y",)),
    cann_symbols.MhcPreSinkhornPremix: (("x", "hc_fn", "hc_scale", "hc_base"), ("y", "post", "comb")),
    "_engram_gate_a3_kernel": (("hidden", "kv", "q_weight", "k_weight", "rotation", "token_mask"), ("output",)),
    "_probabilistic_rejection_kernel": (
        ("target_logits", "draft_logits", "draft_tokens"),
        ("sampled", "rejected_steps", "target_rejected_logsumexp", "draft_rejected_logsumexp"),
    ),
    cann_symbols.InnerLightningIndexerV2: (("q", "k", "w"), ("sparse_indices", "sparse_values")),
    "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd": (
        ("q", "k", "v", "g", "beta", "initial_state"), ("output", "final_state"),
    ),
    cann_symbols.LightningIndexer: (("query", "key", "weights"), ("sparse_indices", "sparse_values")),
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER: (
        ("q", "k", "w", "descale_q", "candidate_block_indices", "candidate_block_length"),
        ("sparse_indices", "sparse_values"),
    ),
    _SOFTPLUS: (("self",), ("out",)),
    _QSA_MASK_PREP: (("compact_indices", "visible_lens"), ("scatter_indices", "updates", "has_selection")),
    _QSA_OUTPUT_COPY: (("result", "has_selection"), ("output",)),
    cann_symbols.InplaceScatter: (("self", "index", "src"), ("self",)),
    cann_symbols.Silu: (("x",), ("y",)),
    cann_symbols.SwiGlu: (("x",), ("y",)),
    cann_symbols.ClippedSwiglu: (("x",), ("y",)),
    _L2NORM.symbol: (("x",), ("y",)),
    "torch_npu.npu_rotary_mul": (("x", "r1", "r2"), ("y",)),
    cann_symbols.InplacePartialRotaryMul: (("x", "cos", "sin"), ("x",)),
    cann_symbols.Matmul: (("x1", "x2"), ("y",)),
    cann_symbols.MatmulWeightNz: (("x1", "x2"), ("y",)),
    cann_symbols.TransposeBatchMatMul: (("x1", "x2"), ("y",)),
    _TRANSPOSE_BATCHMATMUL.symbol: (("x1", "x2"), ("y",)),
    cann_symbols.SparseFlashMlaMetadata: (("-seq_lens",), ("metadata",)),
    "SparseFlashMlaMetadata": (("-seq_lens",), ("metadata",)),
    cann_symbols.KvCompressEpilog: (("-cache", "x", "-slot_mapping"), ("cache",)),
    "KvCompressEpilogV2": (("-cache", "x", "-slot_mapping"), ("cache",)),
    cann_symbols.QuantLightningIndexerV2: (("q", "k", "w", "q_descale", "k_descale"), ("sparse_indices", "sparse_values")),
    "_quantize_indexer_query_kernel": (("query",), ("payload", "index_scales")),
    "_indexer_quant_cache_int8_kernel": (("x", "slots", "key_cache", "scale_cache"), ("key_cache", "scale_cache")),
    "_fused_eh_norm_kernel": (("pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr"), ("out_ptr",)),
    cann_symbols.NeTensor: (("x1", "x2"), ("out",)),
    cann_symbols.ArgMax: (("self",), ("out",)),
    cann_symbols.InplaceIndexCopy: (("var", "indices", "updates"), ("var",)),
    cann_symbols.Add: (("x1", "x2"), ("y",)),
    NEG_ABI_ID: (("self",), ("out",)),
    cann_symbols.Adds: (("x",), ("y",)),
    cann_symbols.Clamp: (("self",), ("out",)),
    cann_symbols.Muls: (("self",), ("out",)),
    cann_symbols.Mul: (("x1", "x2"), ("y",)),
    cann_symbols.Sigmoid: (("x",), ("y",)),
    cann_symbols.GeGlu: (("self",), ("out", "out_gelu")),
    cann_symbols.Topk: (("self",), ("values", "indices")),
    cann_symbols.Sort: (("self",), ("values", "indices")),
    cann_symbols.GatherV2: (("self", "indices"), ("out",)),
    cann_symbols.IndexSelect: (("self", "indices"), ("out",)),
    cann_symbols.ScatterNdUpdate: (("var", "indices", "updates"), ("var",)),
    _SCATTER_ND_SK.symbol: (("var", "indices", "updates"), ("var",)),
    cann_symbols.MoeInitRoutingV3: (("x", "expert_idx"), ("expanded_x", "expanded_row_idx", "expert_tokens_count")),
    "_layer_norm_fwd_1pass_kernel_npu": (("x", "w", "z"), ("y",)),
    cann_symbols.Mean: (("x",), ("y",)),
    cann_symbols.TriangularSolve: (("self", "a"), ("x", "m")),
    "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra": (("q", "k", "gk", "beta"), ("a", "aqk")),
    "chunk_scaled_dot_kkt_fwd_kernel": (("k", "beta", "g_cumsum"), ("a",)),
    "recompute_w_u_fwd_kernel": (("k", "v", "beta", "a", "g"), ("w", "u")),
    "merge_16x16_to_64x64_inverse_kernel_kda": (("a",), ("ai",)),
    "merge_16x16_to_64x64_inverse_kernel": (("a", "ad"), ("ai",)),
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda": (("k", "w", "u", "gk", "h0"), ("h", "v_new", "ht")),
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": (("k", "v", "w", "g", "h0"), ("h", "v_new", "ht")),
    "chunk_gla_fwd_kernel_o": (("q", "v", "g", "a", "h"), ("o",)),
    "chunk_fwd_kernel_o": (("q", "k", "v", "h", "g"), ("o",)),
    "kda_gate_fwd_kernel": (("g", "a", "g_bias"), ("y",)),
    "_hc_combine_kernel": (("residual", "block_output", "injection"), ("output",)),
    "_hc_combine_final_kernel": (("residual", "block_output", "injection"), ("output",)),
    "_C_ascend.npu_hc_pre_v2": (("x", "hc_fn", "hc_scale", "hc_base"), ("y", "post", "comb")),
    "_C_ascend.npu_hc_post": (("x", "residual", "post", "comb"), ("out",)),
    "_engram_gate_kernel": (("hidden", "kv", "q_weight", "k_weight", "token_mask"), ("output",)),
    "_engram_req_index_kernel": (("-query_start_loc",), ("req_ids",)),
    "_engram_host_uva_gather_dequant_kernel": (("-codes_ptrs", "-ids"), ("output",)),
    "_lookup": (("-ptrs", "-ids"), ("out",)),
    "_pack_indices_kernel": (("-indices", "-positions", "-cumulative"), ("output",)),
})


def _project_ports(query: AbiQueryKey, inputs: tuple[str, ...], outputs: tuple[str, ...]) -> AbiQueryKey:
    if len(query.operands) != len(inputs) or len(query.outputs) != len(outputs):
        return query
    return replace(
        query,
        operands=tuple(
            replace(port, role=role[1:]) if role.startswith("-") else _dense_port(port, role)
            for port, role in zip(query.operands, inputs, strict=True)
        ),
        outputs=tuple(replace(port, role=role) for port, role in zip(query.outputs, outputs, strict=True)),
    )


def _pool_key_indexer_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if call.source_recipe == "cann_pool_key_indexer" and len(query.operands) == 3 and any(
        port.quant_mode not in {"dense", "none"} or port.scale_dtype != "none" for port in (query.operands[0], query.operands[1])
    ):
        return query
    outputs = ("sparse_indices", "sparse_values") if len(query.outputs) == 2 else ("sparse_indices",)
    query = _project_ports(query, ("query", "key", "weights"), outputs)
    if call.source_recipe != "cann_pool_key_indexer" or len(query.operands) != 3:
        return query
    q, key, weights = query.operands
    if not (q.shape and key.shape and q.dtype == key.dtype and q.shape[-1] == key.shape[-1]):
        return query
    # vllm-ascend/vllm_ascend/attention/indexer_kpool.py:1016-1022,1168-1196 supplies per-token descales
    # from the query quantizer and the scale plane of the pooled key cache.
    if q.dtype in {"fp8_e4m3", "fp8_e4m3fn"}:
        scale_dtype = "fp32"
    elif q.dtype == "int8":
        scale_dtype = "fp16"
        if weights.dtype == "bf16":
            weights = replace(weights, dtype="fp16")
    else:
        return query
    q_descale = OperandPortSig.create("q_descale", scale_dtype, "ND", False, q.shape[:-1], "dense", (), "none", ())
    k_descale = replace(q_descale, role="k_descale", shape=key.shape[:-1])
    return replace(query, operands=(q, key, weights, q_descale, k_descale))


def _keypool_pack_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1 or len(query.outputs) != 1:
        return query
    indices = query.operands[0]
    output = query.outputs[0]
    requests = call.abi.active_requests.value_or(0)
    if not (
        requests > 0 and len(indices.shape) == len(output.shape) == 2
        and 0 < output.shape[0] <= indices.shape[0]
        and any(dep.endswith(".cann_pool_key_indexer") for dep in call.op.data_deps)
    ):
        return query
    # vllm-ascend/vllm_ascend/ops/triton/glm5_next_cann_keypool.py:159-175 passes both metadata tensors.
    # The producer carries its score dtype in the graph but returns INT32 indices.
    indices = replace(indices, dtype="int32", shape=(output.shape[0], indices.shape[1]))
    positions = OperandPortSig.create("positions", "int64", "ND", False, (output.shape[0],), "none", (), "none", ())
    cumulative = replace(positions, role="cumulative", dtype="int32", shape=(requests,))
    return _project_ports(replace(query, operands=(indices, positions, cumulative)),
                          ("-indices", "-positions", "-cumulative"), ("output",))


def _keypool_state_gather_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 2 or len(query.outputs) != 1:
        return query
    state, indices = query.operands
    out = query.outputs[0]
    if not (len(state.shape) == len(out.shape) == 3 and state.shape[-1] == out.shape[-1]
            and indices.shape == out.shape and state.dtype == out.dtype):
        return query
    # vllm-ascend/vllm_ascend/ops/cann_keypool.py:10-26 flattens the pages and indices.
    # op-plugin/op_plugin/ops/opapi/IndexSelectKernelNpuOpApi.cpp:22-27 dispatches index_select.
    width = out.shape[-1]
    rows = out.shape[0] * out.shape[1]
    source_rows = state.shape[0] * state.shape[1]
    return replace(query, operands=(replace(state, shape=(source_rows, width)),
                                    replace(indices, role="indices", shape=(rows,))),
                   outputs=(replace(out, shape=(rows, width)),))


def _pcp_restore_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1 or len(query.outputs) != 1:
        return query
    source, = query.operands
    out, = query.outputs
    if (len(source.shape) < 2 or len(out.shape) != 2 or source.dtype != out.dtype
            or prod(source.shape[1:], start=1) != out.shape[1] or source.shape[0] < out.shape[0]):
        return query
    # PCP supplies one precomputed restore index per output row. The query
    # gather may also expose separate head and head-width dimensions.
    source = replace(source, shape=(source.shape[0], out.shape[1]))
    indices = OperandPortSig.create("indices", "int64", "ND", False, (out.shape[0],), "dense", (), "none", ())
    return _project_ports(replace(query, operands=(source, indices)), ("self", "indices"), ("out",))


def _index_cache_fold_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1 or len(query.outputs) != 1:
        return query
    key = query.operands[0]
    folded = query.outputs[0]
    rows = call.abi.valid_store_rows.value_or(0)
    if (
        rows <= 0 or key.dtype not in _MXFP4 or key.layout != "ND" or not key.shape
        or key.shape[-1] != 2 * _FOLDED_INDEX_KEY_BYTES
        or folded.dtype != "uint8" or folded.layout != "PA_BBND"
        or folded.shape != (ceil(rows / _FOLDED_INDEX_ROWS), 1, _FOLDED_INDEX_RECORD_BYTES)
    ):
        return query
    # vllm-ascend/vllm_ascend/ops/triton/fold_indexer_cache.py:57-90 takes byte planes and page/row slots.
    slots = OperandPortSig.create("slots_ptr", "int32", "ND", False, (rows, 2), "dense", (), "none", ())
    key_bytes = replace(key, role="key_ptr", dtype="uint8", shape=(*key.shape[:-1], _FOLDED_INDEX_KEY_BYTES))
    scales = replace(key_bytes, role="scale_ptr", shape=(*key.shape[:-1], _FOLDED_INDEX_SCALE_BYTES))
    return replace(query, operands=(slots, key_bytes, scales), outputs=(replace(folded, role="folded_ptr"),))


def _fia_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.outputs) != 1 or len(query.operands) < 2:
        return query
    q_port = next((port for port in query.operands if port.role in {"q", "query"}), query.operands[0])
    kv = tuple(port for port in query.operands if port is not q_port)
    if query.mla_variant == "latent_mla" and call.op.logical_attrs.program_kind.text_or("") == "indexed_attention":
        payload = tuple(port for port in kv if port.dtype not in {"int32", "int64"})
        if tuple(port.role for port in payload) != ("k", "v"):
            if not payload or len(payload) > 2 or any(port.shape != payload[-1].shape for port in payload):
                return query
            kv = (payload[-1],)
        else:
            kv = payload
    if len(kv) not in {1, 2}:
        return query
    if len(kv) == 1:
        kv = (kv[0], kv[0])
    kv_ports = tuple(
        replace(port, layout="ND", quant_mode="per_channel_int8", scale_dtype="fp32")
        if port.dtype == "int8" and port.quant_mode == "dense"
        else replace(port, layout="ND")
        for port in kv
    )
    return _project_ports(
        replace(query, operands=(replace(q_port, layout="ND"), *kv_ports),
                outputs=(replace(query.outputs[0], layout="ND"),)),
        ("q", "k", "v"), ("out",),
    )


def _gating_topk_query(query: AbiQueryKey) -> AbiQueryKey:
    inputs = ("x", "bias") if len(query.operands) == 2 else ("x",)
    if query.operands and len(query.outputs) in {1, 2}:
        scores, *indices = query.outputs
        index = indices[0] if indices else replace(scores, dtype="int32")
        scratch = replace(scores, dtype="fp32", shape=query.operands[0].shape)
        query = replace(query, outputs=(scores, index, scratch))
    return _project_ports(query, inputs, ("y", "expert_idx", "out"))


def _ordered_caller_query(symbol: str, query: AbiQueryKey) -> AbiQueryKey:
    inputs, outputs = _CALLER_PORT_ROLES[symbol]
    if symbol == _MINIMAX_QK_CACHE.symbol:
        query = replace(query, operands=tuple(
            replace(port, quant_mode="none") if port.role == "positions" else port for port in query.operands
        ))
    if symbol == cann_symbols.MoeInitRoutingV3 and any(port.role == "activation_scales" for port in query.outputs):
        # The scale-bearing pack publishes (payload, scales, inverse map) to CANN.
        aliases = {"expanded_x": "output", "expanded_row_idx": "inverse_indices"}
        outputs = ("output", "activation_scales", "inverse_indices")
        ports = {aliases.get(port.role, port.role): port for port in query.outputs}
        if len(query.outputs) != len(outputs) or ports.keys() != set(outputs):
            return query
        query = replace(query, outputs=tuple(ports[role] for role in outputs))
    if symbol in {"_hc_combine_kernel", "_hc_combine_final_kernel", "kda_gate_fwd_kernel"} and len(query.operands) == 2:
        inputs = inputs[:2]
    if symbol == "_pool_kernel" and len(query.operands) == 2:
        inputs = inputs[:2]
    if symbol == "_prepare_local_sort_inputs" and len(query.operands) == 2:
        scores, indices = query.operands
        if scores.dtype in {"bf16", "fp32"} and indices.dtype == "int32":
            query = replace(query, operands=(indices, scores))
        if len(query.outputs) == 1 and query.outputs[0].dtype == "fp32":
            query = replace(query, outputs=(query.outputs[0], query.outputs[0]))
    if symbol == "_layer_norm_fwd_1pass_kernel_npu" and len(query.operands) == 2:
        inputs = ("x", "z")
    if symbol == "recompute_w_u_fwd_kernel" and len(query.outputs) == 3:
        inputs, outputs = ("k", "v", "beta", "a", "gk"), ("w", "u", "kg")
    if symbol == cann_symbols.TriangularSolve and len(query.outputs) == 1:
        outputs = ("x",)
    if symbol == cann_symbols.GeGlu and len(query.outputs) == 1:
        query = replace(query, outputs=(*query.outputs, query.outputs[0]))
    if symbol == cann_symbols.Topk and len(query.operands) == len(query.outputs) == 1:
        output = query.outputs[0]
        if output.dtype == "int64" or (output.dtype == "int32" and query.operands[0].dtype != output.dtype):
            query = replace(query, outputs=(replace(output, dtype=query.operands[0].dtype),
                                            replace(output, dtype="int64")))
        elif output.dtype == query.operands[0].dtype:
            query = replace(query, outputs=(output, replace(output, dtype="int64")))
    if symbol == cann_symbols.QuantLightningIndexerV2 and len(query.operands) == len(inputs):
        if query.operands[0].scale_dtype == "fp8_e8m0":
            inputs = ("q", "k", "w", "-q_descale", "-k_descale")
        if len(query.outputs) == 1:
            output = query.outputs[0]
            if output.dtype == "bf16":
                query = replace(query, outputs=(replace(output, dtype="int32", shape=output.shape[:-1]), output))
            elif output.dtype == "int32" and query.operands[0].dtype != "int8":
                query = replace(query, outputs=(output, replace(output, dtype="bf16")))
            elif output.dtype == "int32":
                outputs = ("sparse_indices",)
    return _project_ports(query, inputs, outputs)


def _region_summary_query(abi: _Abi, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 2 or len(query.outputs) != 1:
        return query
    qk, z = query.operands
    mean = query.outputs[0]
    if qk.dtype != z.dtype or not mean.shape or z.shape[-1:] != mean.shape[-1:]:
        return query
    # The query/key fusion produces a packed view. Only the key slice and
    # the Z projection participate in the region summary update.
    key = replace(_dense_port(qk, "key"), shape=z.shape)
    z = _dense_port(z, "z")
    rows = z.shape[0]
    slots = OperandPortSig.create("slots", "int64", "ND", False, (rows,), "none", (), "none", ())
    ring_base = replace(slots, role="ring_base")
    controls: tuple[OperandPortSig, ...]
    if abi == _REGION_SUMMARY_ABIS["verify"]:
        controls = (slots, replace(slots, role="query_start", dtype="int32", shape=()),
                    replace(slots, role="seq_lens", dtype="int32", shape=()))
    elif abi == _REGION_SUMMARY_ABIS["prefill"]:
        controls = (replace(slots, role="metadata", shape=()), replace(slots, role="positions"))
    else:
        controls = (slots, replace(slots, role="positions"))
    # Mean stores FP8 bit patterns in uint8 pages. The ring stores BF16 K/Z.
    mean = replace(mean, role="mean", dtype="uint8")
    ring = replace(mean, role="ring", dtype="bf16", shape=(rows, key.shape[-1] + z.shape[-1]))
    return replace(query, operands=(key, z, *controls, ring_base, _dense_port(mean, "mean"),
                                   _dense_port(ring, "ring")), outputs=(mean, ring))


def _mxfp4_index_store_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1 or len(query.outputs) != 2:
        return query
    source = query.operands[0]
    output, scale = query.outputs
    packed = call.abi.packed_elements.value_or(0)
    scale_count = call.source.scale_count.value_or(0)
    if (len(source.shape) != 2 or len(output.shape) != 2 or packed <= 0 or scale_count <= 0
            or output.dtype not in _MXFP4 or scale.dtype not in _INDEX_SCALE_BYTE_DTYPES):
        return query
    rows, width = source.shape
    stored_rows, output_width = output.shape
    if width != output_width or width % packed or rows < stored_rows or scale.shape != (stored_rows, scale_count):
        return query
    # The writer consumes page/row coordinate pairs and updates two byte planes.
    slots = OperandPortSig.create("slots", "int32", "ND", False, (rows, 2), "none", (), "none", ())
    data = replace(output, role="data_cache", dtype="uint8", shape=(stored_rows, width // packed))
    scale = replace(scale, role="scale_cache", dtype="uint8")
    return replace(query, operands=(_dense_port(source, "input"), slots), outputs=(data, scale))


def _mxfp4_qli_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 5 or len(query.outputs) != 1:
        return query
    q, q_scale, weights, key, key_scale = query.operands
    indices = query.outputs[0]
    if (q.dtype not in _MXFP4 or key.dtype not in _MXFP4 or not q.shape or not key.shape
            or q_scale.dtype not in _INDEX_SCALE_BYTE_DTYPES or key_scale.dtype not in _INDEX_SCALE_BYTE_DTYPES
            or len(weights.shape) != 2 or len(indices.shape) != 2):
        return query
    tokens, heads = weights.shape
    # The packaged QLI consumes the byte views of packed E2M1 and E8M0.
    q = replace(q, dtype="uint8", layout="TND", shape=(tokens, heads, q.shape[-1] // 2), scale_dtype="none")
    key = replace(key, dtype="uint8", layout="PA_BBND", shape=(*key.shape[:-1], 1, key.shape[-1] // 2),
                  scale_dtype="none")
    q_scale = replace(q_scale, dtype="uint8", shape=(tokens, heads, *q_scale.shape[1:]))
    key_scale = replace(key_scale, dtype="uint8")
    indices = replace(indices, shape=(indices.shape[0], 1, indices.shape[-1]))
    unused = replace(indices, shape=(0,))
    return _project_ports(
        replace(query, operands=(q, key, weights, q_scale, key_scale),
                outputs=(indices, replace(unused, dtype="bf16"), unused, unused)),
        ("q", "k", "w", "descale_q", "descale_k"),
        ("sparse_indices", "sparse_values", "candidate_block_indices", "candidate_block_length"),
    )


def _folded_qli_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 6 or len(query.outputs) != 1:
        return query
    q, scale, weights, key, candidates, lengths = query.operands
    indices = query.outputs[0]
    if (q.dtype not in _MXFP4 or scale.dtype not in _INDEX_SCALE_BYTE_DTYPES
            or key.layout != "PA_BBND" or len(q.shape) != 2 or len(weights.shape) != 2
            or len(indices.shape) != 2 or q.shape[0] != prod(weights.shape)):
        return query
    rows, heads = weights.shape
    q = replace(q, layout="TND", shape=(rows, heads, q.shape[-1]),
                group_shape=(), scale_dtype="none", scale_shape=())
    scale = replace(scale, dtype="fp8_e8m0", shape=(rows, heads, *scale.shape[1:]))
    return _project_ports(
        replace(query, operands=(q, key, weights, scale, candidates, lengths),
                outputs=(indices, replace(indices, dtype="bf16", shape=(0,)))),
        _CALLER_PORT_ROLES[PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER][0],
        ("sparse_indices", "sparse_values"),
    )


def _region_score_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 3 or len(query.outputs) != 1:
        return query
    q, weights, key = query.operands
    lengths = OperandPortSig.create("actual_kv_lengths", "int32", "ND", False, (), "none", (), "none", ())
    return _project_ports(
        replace(query, operands=(q, weights, key, lengths, replace(lengths, role="block_table"),
                                replace(lengths, role="cu_seq_lens"))),
        ("query", "weights", "key_summary", "-actual_kv_lengths", "-block_table", "-cu_seq_lens"),
        ("selected_region_ids",),
    )


def _step5_gbsa_metadata_query(call: _Call, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1 or len(query.outputs) != 1:
        return query
    ids = query.operands[0]
    if len(ids.shape) != 2 or ids.dtype != "int32":
        return query
    rows, topk = ids.shape
    # Step5 appends the current region and derives the valid count per row.
    block_ids = replace(ids, role="sparse_block_idx", shape=(rows, topk + 1))
    counts = replace(ids, role="sparse_block_count", shape=(rows,))
    batch = call.source.metadata_batch.value_or(0)
    cu_q = replace(ids, role="cu_seqlens_q", dtype="int64", shape=(batch + 1,))
    used_kv = replace(ids, role="seqused_kv", shape=(batch,))
    return replace(query, operands=(block_ids, counts, cu_q, used_kv),
                   outputs=(replace(query.outputs[0], role="metadata"),))


def _paired_sparse_query(call: _Call, abi: _Abi, query: AbiQueryKey) -> AbiQueryKey:
    if query.abi_id == abi.symbol or query.world_size != 1:
        return query
    declared_roles = tuple(port.role for port in query.operands)
    if abi == _PAIRED_FLOAT_ATTENTION:
        if declared_roles != ("query", "key", "value", "sparse_indices"):
            return query
        outputs = query.outputs[:1]
        if call.source.dcp.value_or(query.dcp_size) > 1:
            if len(query.outputs) != 3 or len(query.operands[0].shape) != 3:
                raise ModelingError(f"sparse_mla_statistics_required:{call.op.op_id}")
            rows, heads, _ = query.operands[0].shape
            kv_heads = call.source.kv_heads.value_or(1)
            if not kv_heads or heads % kv_heads:
                raise ModelingError(f"sparse_mla_statistics_head_group_invalid:{call.op.op_id}")
            output, maximum, total = query.outputs
            statistics_shape = (kv_heads, rows, heads // kv_heads)
            outputs = (output, replace(maximum, shape=statistics_shape), replace(total, shape=statistics_shape))
        return replace(query, outputs=outputs, graph_motif="custom_sparse_mla_attention")
    if declared_roles[:4] == ("query", "key", "value", "sparse_indices"):
        return query
    if len(query.outputs) != 1 or not query.operands:
        return query
    output = query.outputs[0]
    if len(output.shape) != 3 or output.dtype != "bf16":
        return query
    cache_dtype = canonical_format(query.kv_cache_dtype)
    if cache_dtype in {"fp8", "fp8_e4m3"}:
        cache_dtype = "fp8_e4m3fn"
    if cache_dtype not in _PACKED_SFA_DTYPES:
        return query
    rows, heads, latent = output.shape
    query_port = query.operands[0]
    if (query_port.dtype != "bf16" or len(query_port.shape) != 3
            or query_port.shape[0] != rows or query_port.shape[1] != heads):
        return query
    rope = query.qk_rope_head_dim or call.abi.rope_dim.value_or(0)
    if query_port.shape[-1] == latent and not rope:
        rope = next((port.shape[-1] - latent for port in query.operands[1:]
                     if port.dtype == "bf16" and port.shape and port.shape[-1] > latent), 0)
    width = max(query_port.shape[-1], latent + rope)
    indices = next((port for port in query.operands if port.role == "sparse_indices"), None)
    if indices is None:
        indices = next((port for port in query.operands if port.dtype == "int32"), None)
    if indices is None:
        return query
    packed_query = replace(_dense_port(query_port, "query"), layout="TND", shape=(rows, heads, width))
    cache = OperandPortSig.create("key", cache_dtype, "PA_BBND", False, (), "none", (), "none", ())
    operands = (packed_query, cache, replace(cache, role="value"),
                replace(indices, role="sparse_indices", quant_mode="none"))
    kv_heads = call.source.kv_heads.value_or(1)
    if not kv_heads or heads % kv_heads:
        raise ModelingError(f"sparse_mla_statistics_head_group_invalid:{call.op.op_id}")
    stats = OperandPortSig.create("softmax_max", "fp32", "ND", False, (kv_heads, rows, heads // kv_heads), "none", (), "none", ())
    outputs = (replace(output, role="attention_out", layout="TND"), stats, replace(stats, role="softmax_sum"))
    return replace(query, operands=operands, outputs=outputs, graph_motif="packed_sparse_mla_attention")


def _fp8_indexer_query(query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 3:
        return query
    q, weights, packed_key = query.operands
    if (q.dtype != "fp8_e4m3fn" or packed_key.dtype != q.dtype or weights.dtype != "fp32"
            or not query.outputs or query.outputs[0].dtype != "int32"
            or len(q.shape) != 2 or len(packed_key.shape) != 2
            or packed_key.shape[1] != q.shape[1] + dtype_bytes(weights.dtype)):
        return query
    # The caller splits the cached row's FP32 descale suffix from its FP8 key.
    key = replace(packed_key, shape=(packed_key.shape[0], q.shape[1]))
    q = replace(q, quant_mode="per_token_fp8", scale_dtype="fp32")
    key = replace(key, quant_mode=q.quant_mode, scale_dtype=q.scale_dtype)
    scales = tuple(
        OperandPortSig.create(role, "fp32", "ND", False, tensor.shape[:-1], "dense", (), "none", ())
        for role, tensor in (("q_descale", q), ("k_descale", key))
    )
    return replace(query, operands=(q, key, weights, *scales))


def _caller_query(call: _Call, abi: _Abi, query: AbiQueryKey) -> AbiQueryKey:
    """[Cohesive-Pipeline] Project caller-specific tensor ports onto a resolved ABI query.

    Adapts packed quantization views, index-store layouts, and operator-specific
    operand ordering so signature verification matches the exact native kernel entry.
    """
    symbol = abi.symbol
    source_recipe = call.source_recipe
    if abi == _EMBEDDING and len(query.operands) == 2 and len(query.outputs) == 1:
        return _project_ports(query, ("weight", "-indices"), ("out",))
    if symbol == cann_symbols.InplaceMaskedFillScalar and source_recipe == "vocab_embedding_mask":
        return _project_ports(query, ("self", "mask"), ("self",))
    if abi == _RMS_NORM_MX and len(query.operands) == len(query.outputs) == 2:
        source, gamma = query.operands
        payload, scale = query.outputs
        if gamma.role in {"gamma", "weight"} and scale.role in {"activation_scales", "mxscale", "scale"}:
            statistics = OperandPortSig.create("rstd", "fp32", "ND", False, (0,), "none", (), "none", ())
            return replace(query, operands=(_dense_port(source, "x"), _dense_port(gamma, "gamma")),
                           outputs=(replace(payload, role="y"), replace(scale, role="mxscale"), statistics))
    if abi == _SWIGLU_GROUP_QUANT and len(query.operands) == 1 and len(query.outputs) == 2:
        source, = query.operands
        payload, scale = query.outputs
        if scale.role in {"activation_scales", "mxscale", "scale"}:
            y_origin = OperandPortSig.create("y_origin", source.dtype, "ND", False, (0,), "none", (), "none", ())
            return replace(
                query, graph_motif="swiglu_group_quant",
                operands=(_dense_port(source, "x"),),
                outputs=(replace(payload, role="y"), replace(scale, role="scale"), y_origin),
            )
    if abi == _KDA_VERIFY and query.graph_motif == "recurrent_kda":
        if tuple(port.role for port in query.operands) != ("q", "k", "v") or len(query.outputs) != 1:
            return query
        q, k, v = query.operands
        requests = call.abi.active_requests.value_or(0)
        state_dtype = call.source.state_dtype.value_or("")
        if not requests or state_dtype != "fp32" or len(q.shape) != 3 or len(v.shape) != 3:
            return query
        rows, heads, value_width = v.shape
        gate = replace(q, role="raw_g")
        beta = replace(q, role="raw_beta", shape=(rows, heads))
        state = replace(q, role="state", dtype=state_dtype, shape=(requests, heads, value_width, q.shape[-1]))
        return replace(query, operands=(q, k, v, gate, beta, state), graph_motif="kda_recoverssm_verify")
    if abi in {_PAIRED_FLOAT_ATTENTION, _PAIRED_QUANT_ATTENTION}:
        return _paired_sparse_query(call, abi, query)
    if abi == _SCATTER_PA_CACHE and len(query.outputs) == 1:
        if tuple(port.role for port in query.operands) == ("key_cache", "slot_mapping", "updates"):
            cache, slots, key = query.operands
            rows, width = cache.shape
            cache = replace(cache, shape=(rows, 1, 1, width))
            key = replace(key, shape=(prod(slots.shape), 1, width))
            slots = replace(slots, shape=(prod(slots.shape),), quant_mode="none")
            query = replace(query, operands=(key, slots, cache), outputs=(cache,))
        return _project_ports(query, ("key", "-slot_mapping", "key_cache"), ("key_cache",))
    if abi == _GBSA:
        return _project_ports(replace(
            query, operands=tuple(replace(port, layout="ND") for port in query.operands),
            outputs=tuple(replace(port, layout="ND") for port in query.outputs),
            graph_motif="block_sparse_attention",
        ), ("query", "key", "value"), ("out",))
    if abi == _INDEX_QUANT_LIGHTNING:
        return _project_ports(query, ("-query", "-key", "weights", "query_dequant_scale", "key_dequant_scale"),
                              ("sparse_indices",))
    if abi == _DCP_FP32_INDEXER and call.arch == "A5":
        return _project_ports(replace(_fp8_indexer_query(query), graph_motif="sharded_qli_v2"),
                              ("-q", "-k", "w", "q_descale", "k_descale"), ("sparse_indices", "sparse_values"))
    if abi == _DCP_FP32_INDEXER and tuple(port.role for port in query.operands) == ("q", "k", "w", "q_descale", "k_descale"):
        q, k, w, q_scale, k_scale = query.operands
        indexer_operands = (replace(q, quant_mode="per_token_int8", scale_dtype=q_scale.dtype, group_shape=()),
                            replace(k, quant_mode="per_token_int8", scale_dtype=k_scale.dtype, group_shape=()),
                            w, q_scale, k_scale)
        return _project_ports(replace(query, operands=indexer_operands),
                              ("q", "k", "w", "q_descale", "k_descale"), ("sparse_indices", "sparse_values"))
    if symbol == cann_symbols.MoeDistributeCombineV3 and len(query.operands) == 6:
        # The sealed row covers the five required operands. Check the live
        # optional buffer against the dispatch frame before matching that row.
        *required, expand_scales = query.operands
        if expand_scales != replace(required[2], role="expand_scales", dtype="fp32"):
            raise ModelingError("mc2_combine_v3_expand_scales_signature_mismatch")
        return replace(query, operands=tuple(required))
    if abi == _SHARED_SWIGLU and call.swiglu_boundary.text_or() == "shared_dequant":
        accumulator, _, row_scale = query.operands
        output, scale = query.outputs
        return replace(query, operands=(replace(
            accumulator, role="x", quant_mode="per_token_int8", group_shape=(),
            scale_dtype=row_scale.dtype, scale_shape=row_scale.shape,
        ),), outputs=(replace(output, role="y"), replace(scale, role="scale")))
    if call.swiglu_boundary.text_or() == "grouped_epilogue":
        return query
    if symbol in {_ALL_GATHER.symbol, _REDUCE_SCATTER.symbol}:
        # Physical lowering binds the communicator; logical ranks can still describe a TP shard.
        world_size = (query.comm_domain_width if query.comm_group_id != "none"
                      else _collective_rank_count(call.op) or query.world_size)
        query = replace(query, world_size=world_size)
    if (symbol == _QUANT_MATRIX.symbol and call.arch == "A3"
            and call.source.linear_method.value_or("") == "w4a8" and len(query.operands) == 2):
        activation, weight = query.operands
        if weight.dtype == "int4" and weight.quant_mode == "w4a8_int" and weight.layout == "ND":
            # The A3 W4A8 caller packs the INT4 weight into NZ for QuantMatmulV5.
            return replace(query, operands=(activation, replace(weight, layout="FRACTAL_NZ")))
    if (abi == _ROUTE_NORMALIZE and source_recipe == "router_prob_divide"):
        return _project_ports(query, ("x1", "x2"), ("y",))
    if (abi == _ROUTE_NORMALIZE and source_recipe == "route_normalize"
            and len(query.operands) == len(query.outputs) == 1 and query.operands[0].shape):
        # The logical node accounts for the row sum and the broadcast division together.
        (output,) = query.outputs
        scores = replace(query.operands[0], role="x1", quant_mode="none")
        denominator = replace(scores, role="x2", shape=(*scores.shape[:-1], 1))
        return replace(query, operands=(scores, denominator), outputs=(replace(output, role="y"),))
    if symbol == cann_symbols.QuantLightningIndexerV2:
        query = _fp8_indexer_query(query)
    if abi == _INDEX_CACHE_FOLD and source_recipe == "index_cache_fold":
        return _index_cache_fold_query(call, query)
    if symbol == _FILL_SCALAR and len(query.outputs) == 1:
        destination = _dense_port(query.outputs[0], "self")
        return replace(query, operands=(destination,), outputs=(destination,))
    if symbol == cann_symbols.PoolKeyIndexer:
        return _pool_key_indexer_query(call, query)
    if abi == _KEYPOOL_PACK and source_recipe == "index_topk":
        return _keypool_pack_query(call, query)
    if abi == _STATIC_ABIS["tensor_select"] and source_recipe == "cann_keypool_state_gather":
        return _keypool_state_gather_query(query)
    if abi == _STATIC_ABIS["tensor_select"] and call.abi.pcp_restore_idx.value_or(False):
        return _pcp_restore_query(query)
    if (symbol == _ALL_TO_ALL_V.symbol and (call.op.logical_attrs.comm_dtype.value.value if call.op.logical_attrs.comm_dtype.present else "") == "int8"
            and len(query.operands) == len(query.outputs) == 1):
        source, = query.operands
        out, = query.outputs
        if (source.dtype == out.dtype and source.dtype in {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn", "fp8_e5m2"}
                and source.layout == out.layout == "ND"):
            # Only the HCCL transport views these bytes as signed integers.
            return replace(query, operands=(replace(source, dtype="int8"),),
                           outputs=(replace(out, dtype="int8"),))
    if abi in _REGION_SUMMARY_ABIS.values() and source_recipe == "region_summary_cache_update":
        return _region_summary_query(abi, query)
    if abi == _MXFP4_INDEX_STORE and source_recipe == "index_store":
        return _mxfp4_index_store_query(call, query)
    if abi == _MXFP4_INDEX_QUERY and len(query.operands) == 1 and len(query.outputs) == 2:
        source = query.operands[0]
        data, scale = query.outputs
        if data.dtype in _MXFP4 and scale.dtype in _INDEX_SCALE_BYTE_DTYPES and data.shape and scale.shape:
            # The Triton output pointers precede the host uint8 views.
            data = replace(data, dtype="int8", shape=(*data.shape[:-1], data.shape[-1] // call.abi.packed_elements.value_or(2)))
            scale = replace(scale, dtype="int32", shape=scale.shape[:-1])
            return _project_ports(replace(query, operands=(source,), outputs=(data, scale)),
                                  ("input",), ("data", "scale"))
    if abi == _REGION_SCORE:
        return _region_score_query(query)
    if abi == _MXFP4_QLI:
        return _mxfp4_qli_query(query)
    if symbol == PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER:
        return _folded_qli_query(query)
    if symbol == cann_symbols.Topk and source_recipe == "router_group_score_top2" and len(query.operands) == 1:
        scores = query.operands[0]
        if len(scores.shape) == 2 and len(query.outputs) == 1 and len(query.outputs[0].shape) == 2:
            rows, experts = scores.shape
            _, group_count = query.outputs[0].shape
            if group_count and experts % group_count == 0:
                # TopK selects within each group before the group-score reduction.
                grouped = replace(scores, shape=(rows * group_count, experts // group_count))
                values = replace(query.outputs[0], shape=(rows * group_count, 2))
                query = replace(query, operands=(grouped,), outputs=(values, replace(values, dtype="int64")))
    if abi == _GBSA_METADATA and call.abi.region_csa.value_or(False):
        return _step5_gbsa_metadata_query(call, query)
    if abi == _DSA and query.operands and len(query.outputs) in {1, 2}:
        by_role = {port.role: port for port in query.operands}
        if "metadata" in by_role and len(query.operands) >= 4:
            output = query.outputs[0]
            lse = query.outputs[1] if len(query.outputs) == 2 else replace(
                output, dtype="fp32", shape=output.shape[:-1],
            )
            ops_in: tuple[OperandPortSig, ...]
            if {"ori_kv", "sparse_indices", "metadata"} <= by_role.keys():
                ops_in = (query.operands[0], by_role["ori_kv"], by_role["sparse_indices"], by_role["metadata"])
            else:
                ops_in = query.operands
            return _project_ports(replace(query, operands=ops_in, outputs=(output, lse)),
                                  ("q", "ori_kv", "-ori_sparse_indices", "-metadata"),
                                  ("attn_out", "softmax_lse"))
        q_port = query.operands[0]
        if "q" in by_role:
            q_port = by_role["q"]
        if "ori_kv" in by_role:
            kv_ports: list[OperandPortSig] = [by_role["ori_kv"]]
            if "cmp_kv" in by_role:
                kv_ports.append(by_role["cmp_kv"])
        else:
            kv_ports = [port for port in query.operands[1:] if port.dtype == "bf16"][:2]
        ops_in = (q_port, *kv_ports)
        in_roles = ("q", "ori_kv", "cmp_kv")[:len(ops_in)]
        out_roles = ("attn_out", "softmax_lse")[:len(query.outputs)]
        return _project_ports(replace(query, operands=ops_in), in_roles, out_roles)
    if (symbol == cann_symbols.InplaceMaskedFillScalar and source_recipe == "router_group_mask"
            and len(query.operands) == 2 and len(query.outputs) == 1):
        groups, scores = query.operands
        output = query.outputs[0]
        if groups.shape[:-1] == scores.shape[:-1] and output.shape == scores.shape:
            # The grouped router scatters selected groups and expands the
            # exclusion mask across the experts before MaskedFill.
            mask = replace(_dense_port(groups, "mask"), dtype="bool", shape=scores.shape)
            return replace(query, operands=(_dense_port(scores, "self"), mask),
                           outputs=(replace(output, role="self"),))
    if abi == _CANDIDATE_BLOCKS and len(query.operands) == 1 and len(query.outputs) == 2:
        indices, = query.operands
        output, lengths = query.outputs
        positions = OperandPortSig.create("positions", "int64", "ND", False, lengths.shape, "dense", (), "none", ())
        return _project_ports(replace(query, operands=(indices, positions), outputs=(output, lengths)),
                              ("indices", "positions"), ("output", "lengths"))
    if abi in _CANDIDATE_PACK_ABIS.values():
        return _project_ports(query, ("-indices", "scores"), ("packed",))
    if abi in _CANDIDATE_MERGE_ABIS.values():
        return _project_ports(query, ("packed",), ("indices",))
    if abi == _CANDIDATE_GATHER and source_recipe == "router_weight_gather" and len(query.operands) == 2:
        # IDs are forwarded to the dispatch path. The gather only writes weights.
        return _project_ports(replace(query, operands=(query.operands[1], query.operands[0]),
                                      outputs=tuple(port for index, port in enumerate(query.outputs) if index == 0)),
                              ("self", "index"), ("out",))
    if abi == _CANDIDATE_GATHER and len(query.operands) == 2 and len(query.outputs) == 1:
        data, indices = query.operands
        output = query.outputs[0]
        if prod(indices.shape, start=1) == prod(output.shape, start=1):
            return _project_ports(replace(query, operands=(data, replace(indices, shape=output.shape))),
                                  ("self", "index"), ("out",))
    if (symbol == _ALL_GATHER.symbol and call.group_axis == "pcp"
            and len(query.outputs) == 1 and query.outputs[0].shape and call.abi.pcp_peer_rows.value_or(0) > 0):
        # PCP passes a uniform rank-local buffer to HCCL after packing or padding.
        output = query.outputs[0]
        shard = replace(_dense_port(output, "x"), shape=(call.abi.pcp_peer_rows.value_or(0), *output.shape[1:]))
        return replace(query, operands=(shard,), outputs=(replace(output, role="y"),))
    if symbol == _HCCL_SEND.symbol and call.op.semantic_kind == "pp_p2p" and len(query.outputs) == 1:
        (output,) = query.outputs
        if (call.op.op_id == "draft_proposal_transfer" and output.dtype == "int64"
                and len(output.shape) == 1 and output.shape[0] > 0):
            # The draft dependencies order proposal generation. HCCL sends the
            # packed token IDs with the same geometry as the peer receive buffer.
            return replace(query, operands=(_dense_port(output, "x"),), outputs=(replace(output, role="y"),))
        if len(query.operands) == 1:
            (source,) = query.operands
            if source.dtype == output.dtype and 0 < prod(output.shape, start=1) <= prod(source.shape, start=1):
                # The PP caller sends its TP slice from the full activation.
                return replace(query, operands=(replace(_dense_port(source, "x"), shape=output.shape),),
                               outputs=(replace(output, role="y"),))
    if (symbol == _ALL_GATHER.symbol and source_recipe == "moe_dp_allgather"
            and len(query.operands) == len(query.outputs) == 1 and query.world_size > 1):
        source, output = query.operands[0], query.outputs[0]
        if (source.shape and output.shape and source.shape[1:] == output.shape[1:]
                and output.shape[0] % query.world_size == 0
                and 0 < source.shape[0] <= output.shape[0] // query.world_size):
            # DP-padded ACLGraph capture pads each rank's send buffer to out_rows // dp.
            shard = replace(_dense_port(source, "x"), shape=(output.shape[0] // query.world_size, *source.shape[1:]))
            return replace(query, operands=(shard,), outputs=(replace(output, role="y"),))
    if (symbol == _REDUCE_SCATTER.symbol and source_recipe == "moe_dp_reduce_scatter"
            and len(query.operands) == len(query.outputs) == 1 and query.world_size > 1):
        source, output = query.operands[0], query.outputs[0]
        if (source.shape and output.shape and source.shape[1:] == output.shape[1:]
                and source.shape[0] % query.world_size == 0
                and 0 < output.shape[0] <= source.shape[0] // query.world_size):
            # Symmetric DP-padded ReduceScatter receives out_rows // dp then slices live rows.
            recv = replace(_dense_port(output, "y"), shape=(source.shape[0] // query.world_size, *output.shape[1:]))
            return replace(query, operands=(replace(source, role="x"),), outputs=(recv,))
    if (symbol == _ALL_GATHER.symbol and source_recipe == "pipeline_tp_allgather"
            and len(query.operands) == len(query.outputs) == 1):
        # The received TP slices are contiguous and then viewed as (rows, hidden).
        source, output = query.operands[0], query.outputs[0]
        return replace(query, operands=(replace(_dense_port(source, "x"), shape=(prod(source.shape, start=1),)),),
                       outputs=(replace(output, role="y", shape=(prod(output.shape, start=1),)),))
    if symbol in {_MQSMLA.symbol, _MQSMLA_DSL.symbol}:
        operands = tuple(
            replace(port, dtype="fp8_e4m3fn") if port.role in {"ori_kv", "cmp_kv"} and
            port.dtype in {"fp8_e4m3", "float8_e4m3fn"} else port for port in query.operands
        )
        return replace(query, operands=operands)
    if (symbol == _COMPRESSOR_RING_UPDATE.symbol or
            (symbol == "_pool_kernel" and call.abi.token_aligned_rows.value_or(0) > 0)):
        if call.source.state_dtype.value_or("") != "fp32" or len(query.operands) < 2 or len(query.outputs) != 1:
            return query
        kv, score = query.operands[:2]
        out = query.outputs[0]
        if kv.dtype == score.dtype == "fp32" and kv.shape == score.shape:
            # The source caller passes INT32 metadata and its block-table view.
            meta = OperandPortSig.create("meta", "int32", "ND", False, (), "none", (), "none", ())
            controls = (meta, replace(meta, role="block_table"))
            pair = (_dense_port(kv, "kv"), _dense_port(score, "score"))
            if symbol == _COMPRESSOR_RING_UPDATE.symbol and out.dtype == "fp32":
                return replace(query, operands=(*pair, *controls), outputs=(replace(out, role="cache"),))
            if out.dtype == "bf16" and prod(out.shape, start=1) == prod(kv.shape, start=1):
                # The token-aligned kernel passes its output as the unused norm argument.
                out = replace(out, shape=kv.shape)
                cache = OperandPortSig.create("cache", "fp32", "ND", False, (), "dense", (), "none", ())
                return replace(query, operands=(*pair, cache, _dense_port(out, "norm_w"), *controls),
                               outputs=(replace(out, role="out"),))
    if (symbol in {cann_symbols.QuantLightningIndexerV2, _DCP_FP32_INDEXER.symbol}
            and call.abi.dcp_int8_indexer_ports.value_or(False) and len(query.operands) == 5):
        q, q_scale, weight, key, key_scale = query.operands
        if (q.dtype, q_scale.dtype, weight.dtype, key.dtype, key_scale.dtype) == (
                "int8", "fp16", "fp16", "int8", "fp16"):
            q = replace(q, quant_mode="per_token_int8", scale_dtype=q_scale.dtype)
            key = replace(key, quant_mode="per_token_int8", scale_dtype=key_scale.dtype)
            query = replace(query, operands=(q, key, weight, q_scale, key_scale))
    if symbol == cann_symbols.ConstantPadNd and len(query.operands) == len(query.outputs) == 1:
        role = "-x" if query.operands[0].dtype == "bool" else "x"
        return _project_ports(query, (role,), ("y",))
    if abi.implementation.startswith("moe_allgather_"):
        if len(query.operands) == 2:
            payload, weights = query.operands
            if weights.role in {"topk_weights", "weights", "probs"} or (
                call.op.logical_attrs.top_k.value_or(0) > 0 and weights.shape == (*payload.shape[:-1], call.op.logical_attrs.top_k.value_or(0))
            ):
                query = replace(query, operands=(payload,))
        return _project_ports(query, ("x",), ("y",))
    if abi.implementation == _INDEX_SCORES.implementation:
        return _project_ports(query, ("query", "key", "weights"), ("output",))
    if symbol == _FIA.symbol:
        return _fia_query(call, query)
    if symbol == cann_symbols.MoeGatingTopK or (
        symbol == cann_symbols.MoeGatingTopKHash and len(query.operands) <= _GATING_TOPK_MAX_SCORE_OPERANDS
    ):
        return _gating_topk_query(query)
    if symbol == _STATIC_ABIS["quantize"].symbol and len(query.operands) == 1 and len(query.outputs) == 2:
        return _project_ports(query, ("x",), ("y", "scale"))
    if symbol == _STATIC_ABIS["dcp_query_pack"].symbol:
        return _project_ports(query, ("q_nope", "q_rope"), ("packed_q",))
    if (symbol in {_STATIC_ABIS["dcp_output_pack"].symbol, _DCP_OUTPUT_PACK_BATCHED.symbol}
            and len(query.operands) == len(query.outputs) == 1
            and query.operands[0].layout in {"ND", "TND"}):
        out_port, send_port = query.operands[0], query.outputs[0]
        lse = OperandPortSig.create("lse", "fp32", "ND", False, send_port.shape[:2], "dense", (), "none", ())
        return replace(query, operands=(replace(_dense_port(out_port, "output"), layout="ND"), lse),
                       outputs=(replace(send_port, role="send", layout="ND"),))
    if symbol in {_STATIC_ABIS["dcp_lse_merge"].symbol, _DCP_LSE_MERGE_HEAD_SCATTER.symbol} and len(query.outputs) == 1:
        # Fuse local/remote partial output and LSE merge operands onto _fused_dcp_lse_combine_kernel.
        out_port = query.outputs[0]
        act_dtype = query.operands[0].dtype if query.operands else out_port.dtype
        recv = OperandPortSig.create("recv", act_dtype, "ND", False, out_port.shape, "dense", (), "none", ())
        local_out = OperandPortSig.create("local_output", act_dtype, "ND", False, out_port.shape, "dense", (), "none", ())
        local_lse = OperandPortSig.create("local_lse", "fp32", "ND", False, out_port.shape[:2], "dense", (), "none", ())
        return replace(query, operands=(recv, local_out, local_lse),
                       outputs=(replace(out_port, role="output", dtype=act_dtype, layout="ND"),))
    if (symbol == _ALL_TO_ALL.symbol and call.source_recipe == "dcp_output_alltoall"
            and len(query.operands) == len(query.outputs) == 1 and query.world_size > 1):
        local, gathered = query.operands[0], query.outputs[0]
        if prod(local.shape, start=1) == prod(gathered.shape, start=1) * query.world_size:
            chunk = prod(gathered.shape, start=1)
            return replace(query, operands=(replace(local, shape=(query.world_size, chunk)),),
                           outputs=(replace(gathered, shape=(1, chunk)),))
    if (symbol == _ALL_GATHER.symbol and call.source_recipe == "dcp_query_allgather"
            and len(query.operands) == len(query.outputs) == 1):
        local, gathered = query.operands[0], query.outputs[0]
        if len(local.shape) == 3:
            rows, heads, width = local.shape
            if gathered.shape == (rows, heads * query.world_size, width):
                # HCCL takes contiguous element counts for the packed query buffers.
                return replace(query, operands=(replace(local, shape=(prod(local.shape, start=1),)),),
                               outputs=(replace(gathered, shape=(prod(gathered.shape, start=1),)),))
    if (symbol == _CAUSAL_CONV_FN.symbol and call.source_recipe == "short_convolution"
            and query.operands and all(port.role != "weight" for port in query.operands)
            and len(query.outputs) == 1 and (kernel := call.abi.kernel_width.value_or(0)) > 0):
        x, output = query.operands[0], query.outputs[0]
        if len(x.shape) == 2:
            width = x.shape[1]
            if len(query.operands) == 3 and x.dtype in _FLOAT16 and all(
                len(port.shape) == 2 and port.shape[0] == x.shape[0] and port.dtype == x.dtype
                for port in query.operands
            ):
                width = sum(port.shape[1] for port in query.operands)
            if output.shape in {(x.shape[0] * width,), (x.shape[0], width)}:
                shape = (x.shape[0], width)
                weight = OperandPortSig.create("weight", x.dtype, "ND", False, (kernel, width),
                                        "dense", (), "none", ())
                query = replace(query, operands=(replace(x, shape=shape, layout="ND"), weight),
                                outputs=(replace(output, shape=shape, layout="ND"),))
    if (symbol == _KDA.symbol and tuple(port.dtype for port in query.operands) == ("bf16",) * 3
            and len(query.outputs) == 1):
        output = query.outputs[0]
        if output.layout == "TND":
            output = replace(output, layout="ND")
        return _project_ports(replace(query, outputs=(output,)), ("q", "k", "v"), ("out",))
    if symbol in _CALLER_PORT_ROLES:
        if symbol == cann_symbols.Add and call.source_recipe in {"router_correction_bias", "router_bias"}:
            experts = call.abi.correction_bias_elements.value_or(0)
            if len(query.operands) == 1 and experts > 0 and query.operands[0].shape[-1:] == (experts,):
                query = replace(query, operands=(*query.operands, OperandPortSig.create(
                    "x2", "fp32", "ND", False, (experts,), "dense", (), "none", (),
                )))
        if symbol == cann_symbols.SwiGlu and query.activation_kind == "silu":
            query = replace(query, activation_kind="swiglu")
        if symbol == _SWIGLUSTEP.symbol and query.activation_kind in {"swiglustep", "situ", "situglu"}:
            # The sealed kernel name already encodes this activation.
            query = replace(query, activation_kind="none")
        if (symbol in {cann_symbols.Clamp, cann_symbols.Mul, cann_symbols.Divs, cann_symbols.Tanh, cann_symbols.Sigmoid}
                and query.activation_kind == "situ"):
            query = replace(query, activation_kind="none")
        if (symbol == cann_symbols.Mul and len(query.operands) == 1
                and len(query.outputs) == 1
                and source_recipe in {"layer_scalar", "router_scalar", "router_dim_scale"}):
            value, = query.operands
            output, = query.outputs
            if (len(output.shape) == 2 and value.dtype == output.dtype and value.layout == output.layout == "ND"
                    and prod(value.shape) == prod(output.shape)):
                # The checkpoint-backed operand has no graph producer.
                scale_shape = (output.shape[-1],) if source_recipe == "router_dim_scale" else (1,)
                scale = OperandPortSig.create("x2", value.dtype, "ND", False, scale_shape, "dense", (), "none", ())
                query = replace(query, operands=(replace(value, shape=output.shape), scale))
        if (symbol == cann_symbols.Mul and len(query.operands) == 1
                and source_recipe in {"situ_gate_scale", "situ_up_scale", "router_routed_scale",
                                      "index_key_basis_scale", "index_query_basis_scale", "index_weights_scale"}):
            value = query.operands[0]
            # The scale is supplied by the activation or router config.
            scalar = OperandPortSig.create("x2", value.dtype, "ND", False, (1,), "dense", (), "none", ())
            query = replace(query, operands=(value, scalar))
        if symbol == cann_symbols.ClippedSwiglu and query.activation_kind in {"swiglu_clamped", "swigluoai"}:
            query = replace(query, activation_kind="clipped_swiglu")
        if symbol in {cann_symbols.Matmul, cann_symbols.MatmulWeightNz} and len(query.operands) == 2:
            x, weight = query.operands
            if str(weight.layout) == "NZ":
                query = replace(query, operands=(x, replace(weight, layout="FRACTAL_NZ")))
            if source_recipe == "attention_output" and call.abi.graph_captured.value_or(False) and len(query.outputs) == 1:
                output = query.outputs[0]
                active = call.abi.graph_active_query_rows.value_or(0)
                physical = call.source.graph_physical_query_rows.value_or(0)
                if (0 < active < physical and len(x.shape) == len(output.shape) == 2
                        and x.shape[0] == physical and output.shape[0] == active):
                    # vllm-ascend/vllm_ascend/attention/gdn.py:586-616 projects the full capture buffer.
                    query = replace(query, outputs=(replace(output, shape=(physical, output.shape[1])),))
        return _ordered_caller_query(symbol, query)
    if symbol == "fused_gdn_gating_kernel":
        return _gdn_gating_query(call, query)
    if symbol == "split_qkv_rmsnorm_mrope_kernel":
        return _mrope_query(call, query)
    if symbol in {_ADD_NORM_QUANT.symbol, _ADD_NORM_MX.symbol, _BLOCK_QUANT.symbol, _STATIC_ABIS["quantize"].symbol}:
        return _norm_quant_query(call, symbol, query)
    if symbol == cann_symbols.CausalConv1d:
        return _causal_conv_query(call, query)
    if symbol == cann_symbols.InplaceCopy:
        return _copy_query(call, query)
    if symbol == cann_symbols.LayerNorm:
        return _layernorm_query(call, query)
    if symbol == _GDN_DECODE.symbol:
        return _recurrent_gdn_query(call, query)
    if symbol == "hc_sinkhorn":
        return replace(query, graph_motif="hc_sinkhorn")
    if symbol == "_hc_gate_mix_kernel" and len(query.operands) == 2 and len(query.outputs) == 1:
        return replace(query, operands=(_dense_port(query.operands[0], "x"), _dense_port(query.operands[1], "gate")),
                       outputs=(replace(query.outputs[0], role="output"),))
    if symbol == _PAGED_CACHE_SCATTER.symbol:
        return _paged_cache_scatter_query(call, query)
    if abi in {_SCATTER_ND_SK, _INDEX_SCALE_SCATTER} and len(query.operands) == 3:
        cache, slots, key = query.operands
        return _project_ports(replace(
            query, operands=(cache, slots, replace(key, quant_mode="dense", group_shape=(),
                                                   scale_dtype="none", scale_shape=())),
        ), ("var", "indices", "updates"), ("var",))
    if symbol == _PAGED_CACHE_SCATTER_NZ.symbol:
        projected = _paged_cache_scatter_query(call, query)
        if len(projected.operands) in (2, 5):
            key, value = projected.operands[:2]
            key_cache, value_cache = projected.outputs
            slot = projected.operands[-1] if len(projected.operands) == 5 else OperandPortSig.create(
                "slot_mapping", "int32", "ND", False, (key.shape[0],), "none", (), "none", (),
            )
            # PA_NZ writes to cache references in place; the wrapper supplies the slot map.
            return replace(projected, operands=(key, key_cache, slot, value, value_cache))
        return projected
    if symbol == cann_symbols.Cat and len(query.outputs) == 1:
        roles = {2: ("x", "z"), 3: ("q", "k", "v")}.get(len(query.operands))
        if roles is not None:
            return replace(query, operands=tuple(_dense_port(port, role)
                                                 for port, role in zip(query.operands, roles, strict=True)),
                           outputs=(replace(query.outputs[0], role="out" if query.outputs[0].dtype == "int8" else "y"),))
    if symbol == cann_symbols.InplaceZero and call.op.semantic_kind == "tensor_fill" and len(query.outputs) == 1:
        # The ABI takes the destination buffer as its sole in-place operand.
        destination = _dense_port(query.outputs[0], "self")
        return replace(query, operands=(destination,), outputs=(destination,))
    return _norm_query(call, symbol, query)


def _affine_copy_binding(
    abi: _Abi, query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot, origin: _Origin,
) -> Slot[ResolvedAbiCapability]:
    """Admit a materialization using its documented CANN tensor signature."""
    if not query_binding.present or not snapshot.entries:
        return EMPTY_SLOT
    query = query_binding.value
    signature = lookup_abi_signature(name=abi.symbol)
    if (signature is None or len(query.operands) != 1 or len(query.outputs) != 1
            or query.soc_arch != snapshot.soc_arch):
        return EMPTY_SLOT
    source, target = query.operands[0], query.outputs[0]
    if (source.dtype != target.dtype or source.scale_dtype != "none" or target.scale_dtype != "none"
            or source.layout != "ND" or target.layout != "ND" or prod(target.shape) > prod(source.shape)):
        return EMPTY_SLOT
    if abi == _AFFINE_CONTIGUOUS and prod(target.shape) != prod(source.shape):
        return EMPTY_SLOT
    kernel = "Slice" if abi == _AFFINE_SLICE else "ContiguousTensorMove"
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, origin, EMPTY_SLOT,
        upstream_source_ref=signature.notes, abi_id=signature.abi_id,
        abi_verification_basis="range_inferred_shipping", device_kernel_expansion=(kernel,),
        l1_backend=resolve_l1_backend_kind(CANN_API_BACKEND),
    )))


def _gelu_binding(
    query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot, origin: _Origin, *, text_geglu: bool,
) -> Slot[ResolvedAbiCapability]:
    """Admit the documented CANN GeLU tensor contract."""
    query = query_binding.value if query_binding.present else None
    if (query is None or len(query.operands) != 1 or len(query.outputs) != 1
            or query.soc_arch != snapshot.soc_arch or not snapshot.entries
            or _release(snapshot) < _GELU_MIN_CANN):
        return Slot()
    operand, output = query.operands[0], query.outputs[0]
    dtypes = _FLOAT16 if text_geglu else _FLOAT16 | {"fp32"}
    if (operand.dtype not in dtypes or operand.dtype != output.dtype
            or operand.layout != "ND" or output.layout != "ND"
            or operand.shape != output.shape or len(operand.shape) != 2
            or min(operand.shape) <= 0 or operand.scale_dtype != "none"):
        return Slot()
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        _GELU.implementation, _GELU.symbol, True, Slot(), _GELU.launch,
        origin, Slot(), upstream_source_ref=_GELU.source, abi_id=_GELU.symbol,
        abi_verification_basis="range_inferred_shipping", device_kernel_expansion=("Gelu",),
        l1_backend=resolve_l1_backend_kind(CANN_API_BACKEND),
    )))


_QK_STATISTICS_PER_ROW = 2


def _tp_qk_norm_signature(abi: _Abi, query: AbiQueryKey) -> bool:
    inputs, outputs = query.operands, query.outputs
    if abi == _QK_STATS and len(inputs) == 1 and len(outputs) == 4:
        packed, = inputs
        stats, q, k, v = outputs
        return (
            (q.role, k.role, v.role) == ("query", "key", "value")
            and packed.dtype == q.dtype == k.dtype == v.dtype and q.dtype in _FLOAT16
            and len(q.shape) == len(k.shape) == len(v.shape) == 3
            and q.shape[0] == k.shape[0] == v.shape[0] and q.shape[-1] == k.shape[-1]
            and k.shape == v.shape
            and packed.shape == (q.shape[0], sum(prod(port.shape[1:]) for port in (q, k, v)))
            and stats.dtype == "fp32" and stats.shape == (q.shape[0], _QK_STATISTICS_PER_ROW)
        )
    if abi == _QK_APPLY and len(inputs) == 3 and len(outputs) == 2:
        q, k, stats = inputs
        return (
            (q.role, k.role) == ("query", "key")
            and q.dtype == k.dtype and q.dtype in _FLOAT16
            and len(q.shape) == len(k.shape) == 3
            and q.shape[0] == k.shape[0] and q.shape[-1] == k.shape[-1]
            and 0 < query.qk_rope_head_dim <= q.shape[-1] and query.qk_rope_head_dim % 2 == 0
            and stats.dtype == "fp32" and stats.shape == (q.shape[0], _QK_STATISTICS_PER_ROW)
            and outputs == (q, k)
        )
    return False


def _router_source_signature(recipe: str, query: AbiQueryKey) -> bool:
    if len(query.outputs) != 1:
        return False
    output, = query.outputs
    ins = tuple((port.dtype, port.shape) for port in query.operands)
    rows = output.shape[0]
    shape = output.shape
    n_dims = len(shape)
    match recipe:
        case "router_softmax":
            return n_dims == 2 and output.dtype == "fp32" and ins == (("fp32", shape),)
        case "router_onehot":
            return (n_dims == 3 and output.dtype == "int64"
                    and ins == (("int64", shape[:-1]), ("int64", (1,)), ("int64", (1,))))
        case "router_mask_sum":
            if n_dims != 2 or output.dtype != "int64" or len(ins) != 1 or ins[0][0] != "int64":
                return False
            in_shape = ins[0][1]
            return len(in_shape) == 3 and (in_shape[0], in_shape[2]) == shape
        case "router_prob_sum":
            return (shape == (rows, 1) and output.dtype == "fp32" and len(ins) == 1
                    and ins[0][0] == "fp32" and len(ins[0][1]) == 2 and ins[0][1][0] == rows)
        case "router_prob_positive":
            return shape == (rows, 1) and output.dtype == "bool" and ins == (("fp32", shape),)
        case "router_prob_divisor":
            return (shape == (rows, 1) and output.dtype == "fp32"
                    and ins == (("bool", shape), ("fp32", shape), ("fp32", (1,))))
        case "router_gather_expert_scale":
            # The BF16 expert scales are a checkpoint vector indexed by the selected IDs.
            return len(shape) == 2 and output.dtype == "bf16" and ins == (("int64", shape),)
    return False


def _source_vector_binding(
    abi: _Abi, call: _Call, query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot,
) -> Slot[ResolvedAbiCapability]:
    if not query_binding.present or not snapshot.entries or _release(snapshot) < _SOURCE_VECTOR_MIN_CANN:
        return EMPTY_SLOT
    query = query_binding.value
    if (query.soc_arch != snapshot.soc_arch or query.rank_placement != "local" or query.world_size != 1
            or any(port.layout != "ND" or port.transposed or port.scale_dtype != "none"
                   or port.quant_mode not in {"none", "dense"} or not port.shape or min(port.shape) <= 0
                   for port in (*query.operands, *query.outputs))):
        return EMPTY_SLOT
    triton = abi.launch == "triton"
    if triton:
        if not _tp_qk_norm_signature(abi, query):
            return EMPTY_SLOT
    elif snapshot.soc_arch != "A5" or not _router_source_signature(call.source_recipe, query):
        return EMPTY_SLOT
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, "auto_default", EMPTY_SLOT,
        upstream_source_ref=abi.source, abi_id=abi.symbol,
        abi_verification_basis="caller_unverified" if triton else "range_inferred_shipping",
        device_kernel_expansion=(call.native_kind,),
        l1_backend=resolve_l1_backend_kind(_ABI_BACKEND_BY_LAUNCH[abi.launch], symbol=abi.symbol),
    )))


def _shared_swiglu_signature(query: AbiQueryKey) -> bool:
    if len(query.operands) != 3 or len(query.outputs) != 2 or query.has_bias:
        return False
    accumulator, weight_scale, row_scale = query.operands
    output, scale = query.outputs
    if len(accumulator.shape) != 2:
        return False
    rows, columns = accumulator.shape
    return (
        rows > 0 and columns > 0 and columns % 2 == 0
        and accumulator.dtype == "int32" and output.dtype == "int8"
        and weight_scale.role == "weight_scale" and row_scale.role == "activation_scales"
        and weight_scale.dtype == row_scale.dtype == scale.dtype == "fp32"
        and weight_scale.shape == (columns,) and row_scale.shape == scale.shape == (rows,)
        and output.shape == (rows, columns // 2) and scale.role == "activation_scales"
        and all(port.layout == "ND" and not port.transposed for port in (*query.operands, *query.outputs))
    )


def _shared_int32_matmul(
    query: AbiQueryKey, snapshot: CannAbiSnapshot, rows: tuple[ProbedAbiEntry, ...], origin: _Origin,
) -> Slot[ResolvedAbiCapability]:
    """Bind the documented INT32 tuple against snapshot evidence for the V5 entry."""
    if (len(query.operands) != 3 or len(query.outputs) != 1 or query.has_bias
            or query.abi_id != _QUANT_MATRIX.symbol or query.soc_arch != snapshot.soc_arch
            or query.rank_placement != "local" or query.world_size != 1
            or query.activation_kind != "none"):
        return EMPTY_SLOT
    activation, weight, scale = query.operands
    output, = query.outputs
    if (
        (activation.role, weight.role, scale.role, output.role) != ("x1", "x2", "x2_scale", "y")
        or activation.dtype != "int8" or weight.dtype != "int8" or output.dtype != "int32"
        or activation.layout != "ND" or weight.layout not in {"ND", "FRACTAL_NZ"} or output.layout != "ND"
        or scale.dtype not in {"bf16", "fp32"} or scale.layout != "ND"
        or activation.transposed or scale.transposed or output.transposed
        or any(port.scale_dtype != "none" or port.scale_shape for port in (*query.operands, output))
        or len(activation.shape) != 2 or len(weight.shape) != 2 or len(output.shape) != 2
        or min(*activation.shape, *weight.shape, *output.shape) <= 0
    ):
        return EMPTY_SLOT
    tokens, reduction = activation.shape
    columns, weight_reduction = weight.shape
    if not weight.transposed:
        columns, weight_reduction = weight_reduction, columns
    if weight_reduction != reduction or output.shape != (tokens, columns) or scale.shape != (columns,):
        return EMPTY_SLOT
    reference = f"matmul/quant_batch_matmul_v4/docs/{cann_symbols.QuantMatmulV5}_en.md"
    documented = tuple(row for row in rows if row.source_ref.relative_path == reference)
    if len(documented) != 1:
        return EMPTY_SLOT
    row, = documented
    return Slot.of(validate_executable_abi(replace(
        _QUANT_MATRIX.binding(origin, EMPTY_SLOT, snapshot, row), abi_id=query.abi_id,
    )))


def _binding_for(entries: tuple[AbiPinBinding | StackBindingEntry, ...], op: LogicalOpNode) -> Slot[str]:
    pins = {entry.selector: (entry.abi_id if isinstance(entry, AbiPinBinding) else entry.implementation).value
            for entry in entries}
    for key in (op.op_id, op.semantic_kind, f"lowerings.{op.semantic_kind}"):
        if key in pins:
            return Slot.of(pins[key])
    return Slot()


def _matches_pin_symbol(abi: _Abi, pin: str, rows: tuple[ProbedAbiEntry, ...]) -> bool:
    return pin in {abi.symbol, abi.cann_entry} or any(
        pin in (row.abi_id, row.symbol_or_kernel) for row in rows
    )


def _select_pin(
    candidates: tuple[_Abi, ...], pin: str, rows_for: Callable[[str], tuple[ProbedAbiEntry, ...]],
) -> _Abi | None:
    exact = next((item for item in candidates if _matches_pin_symbol(item, pin, rows_for(item.symbol))), None)
    if exact is not None:
        return exact
    return next((item for item in candidates if pin == item.implementation), None)


def _catalog_candidate(symbol: str, rows: tuple[ProbedAbiEntry, ...]) -> Slot[_Abi]:
    if not rows:
        return Slot()
    abi_id = rows[0].abi_id
    alias = _CATALOG_ABI_ALIASES.get(abi_id)
    implementation = abi_id if alias is None else alias
    if implementation in _CATALOG_IMPLEMENTATIONS and (launch := _LAUNCH_BY_BACKEND.get(rows[0].backend_kind)):
        return Slot.of(_Abi(implementation, symbol, launch))
    return Slot()


AbiCompileKey: TypeAlias = tuple[
    str, str, bool, str, int, bool, LogicalOpAttributes,
    tuple[str, ...], Slot[str], Slot[str], str, str, str, int,
]


def _ideal_ports_match(logical: tuple[TensorSpec, ...], physical: tuple[OperandPortSig, ...] | None) -> bool:
    roles = {port.name for port in logical}
    if len(roles) != len(logical) or "" in roles or any(
        not port.dtype or port.logical_bytes < 0 or any(dim < 0 for dim in port.shape) for port in logical
    ):
        return False
    if physical is None:
        return True
    return len(physical) == len(logical) and {
        (port.name, canonical_format(port.dtype), port.shape) for port in logical
    } == {
        (port.role, canonical_format(port.dtype), port.shape) for port in physical
    }


_IDEAL_PRIMITIVES: Mapping[str, _Abi] = MappingProxyType({
    "embedding": _EMBEDDING,
    "add": _Abi(cann_symbols.Add, cann_symbols.Add),
    "neg": _NEG,
    "mul": _Abi(cann_symbols.Mul, cann_symbols.Mul),
    "cast": _Abi(cann_symbols.Cast, cann_symbols.Cast),
    "tensor_copy": _Abi(cann_symbols.InplaceCopy, cann_symbols.InplaceCopy),
    "rmsnorm": _Abi("torch_npu.npu_rms_norm", "torch_npu.npu_rms_norm", "torch_npu"),
    "add_rmsnorm": _Abi("add_rmsnorm", "torch_npu.npu_add_rms_norm", "torch_npu"),
    "layernorm": _Abi(cann_symbols.LayerNorm, cann_symbols.LayerNorm),
    "rotary": _Abi("torch_npu.npu_rotary_mul", "torch_npu.npu_rotary_mul", "torch_npu"),
    "swiglu": _Abi("swiglu", cann_symbols.SwiGlu),
    "situ": _SWIGLUSTEP,
    "sigmoid": _Abi(cann_symbols.Sigmoid, cann_symbols.Sigmoid),
    "silu": _Abi(cann_symbols.Silu, cann_symbols.Silu),
    "gelu": _GELU,
    "quantize": _Abi("torch_npu.npu_dynamic_quant", "torch_npu.npu_dynamic_quant", "torch_npu"),
    "paged_cache_scatter": _PAGED_CACHE_SCATTER,
    "kv_compress_epilog": _PAGED_CACHE_SCATTER,
    "gather": _Abi(cann_symbols.GatherV2, cann_symbols.GatherV2),
    "tensor_select": _Abi(cann_symbols.IndexSelect, cann_symbols.IndexSelect),
    "allreduce": _Abi("allreduce", "HcclAllreduce", "hccl"),
    "allgather": _ALL_GATHER,
    "reduce_scatter": _REDUCE_SCATTER,
    "alltoall": _ALL_TO_ALL,
    "alltoallv": _ALL_TO_ALL_V,
    "pp_p2p": _HCCL_SEND,
    "dcp_query_pack": _Abi("_q_gather_prep_head_major_kernel", "_q_gather_prep_head_major_kernel", "triton"),
    "dcp_output_pack": _Abi("_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_kernel", "triton"),
    "dcp_lse_merge": _Abi("_fused_dcp_lse_combine_kernel", "_fused_dcp_lse_combine_kernel", "triton"),
    "grouped_moe": _GROUPED_GEMM,
    "indexer": _INDEX_LIGHTNING,
    "index_pool": _Abi("_pool_kernel", "_pool_kernel", "triton"),
    "moe_gating_topk": _Abi("moe_gating_topk", cann_symbols.MoeGatingTopK),
    "moe_gating_topk_hash": _Abi("moe_gating_topk_hash", cann_symbols.MoeGatingTopKHash),
    "topk": _Abi(cann_symbols.Topk, cann_symbols.Topk),
    "kda_recurrent_raw_beta": _KDA,
    "linear_output_norm_gate": _Abi("_layer_norm_fwd_1pass_kernel_npu", "_layer_norm_fwd_1pass_kernel_npu", "triton"),
    "rotary_position_embedding": _Abi("torch_npu.npu_rotary_mul", "torch_npu.npu_rotary_mul", "torch_npu"),
    "short_convolution": _Abi("ascend_causal_conv1d_update", cann_symbols.CausalConv1d),
    "route_pack": _Abi(cann_symbols.MoeInitRoutingV3, cann_symbols.MoeInitRoutingV3),
    "route_unpack": _Abi(cann_symbols.MoeTokenUnpermute, cann_symbols.MoeTokenUnpermute),
    "residual_add": _Abi(cann_symbols.Add, cann_symbols.Add),
    "expert_add": _Abi(cann_symbols.Add, cann_symbols.Add),
})


def _ideal_primitive(call: _Call, query: AbiQueryKey | None) -> _Abi | None:
    kind = call.op.semantic_kind
    if kind in _KIND_ALIASES:
        kind = _KIND_ALIASES[kind]
    program = call.op.logical_attrs.program_kind.text_or("")
    if call.source.kernel == Slot.of(_KDA_VERIFY.symbol):
        return _KDA_VERIFY
    if _is_vector_neg(call):
        return _NEG
    if kind == "grouped_moe":
        return _GROUPED_GEMM
    if program == "matmul" or kind in {"gemm", "matrix"}:
        if query is not None and query.graph_motif == "transpose_batchmatmul":
            return _TRANSPOSE_BATCHMATMUL
        weight = call.op.logical_attrs.weight_dtype
        if weight.present and weight.value.value in {"int4", "int8"} | _NATIVE_MX:
            return _QUANT_MATRIX
        return _MATRIX
    if kind in {"attention", "mla", "paged_mla", "dsa"}:
        if (sparse := _sparse_mla_caller(call, query)) is not None:
            return sparse
        if call.source_recipe in {"ascend_paged_mla_decode_arch22", "ascend_paged_mla_decode_arch35"}:
            return _PAGED_MLA_FIA
        if kind in {"mla", "paged_mla", "dsa"} or call.abi.is_mla.value_or(False):
            return _mla_fia(call)
        return _FIA
    if kind == "kda":
        return _KDA if call.decode else _KDA_PREFILL
    if kind in {"gdn", "gdn_decode", "recurrent_vector"}:
        return _KDA if call.abi.recurrent_attention_kind.text_or("") == "kda" else _GDN_DECODE
    if kind == "recurrent_scan" and call.abi.recurrent_attention_kind.text_or("") == "kda":
        return _KDA if call.decode else _KDA_SCAN
    if kind == "topk" and call.source_recipe == "moe_gating_topk":
        return _IDEAL_PRIMITIVES["moe_gating_topk"]
    if call.source_recipe == "swiglu_quantize" and call.source.kernel == Slot.of(_SWIGLU_GROUP_QUANT.symbol):
        return _SWIGLU_GROUP_QUANT
    return _IDEAL_PRIMITIVES.get(kind) or _IDEAL_PRIMITIVES.get(call.source_recipe)


class DefaultAbiCapabilityResolver(AbiCapabilityResolver):
    """Resolve shipping ABIs and ideal hardware primitives under their stack policy."""

    def __init__(self, *, leaf_registry: LeafFamilyRegistry | None = None) -> None:
        self._ideal_owners = None if leaf_registry is None else MappingProxyType({
            key: descriptor
            for descriptor in leaf_registry.descriptors()
            for key in descriptor.owned_implementation_ids
        })

    @staticmethod
    def compile_key(op: LogicalOpNode, quant: LayerQuantBinding, policy: StackBindingPolicy,
                    features: Slot[ResolvedFeaturePlan]) -> AbiCompileKey:
        """Identify the operator facts consumed by ABI selection within a plan."""
        op_id = op.op_id
        # Layer numbering affects selection through explicit pins. The other
        # ID checks use the recipe suffix and the vision/diffusion namespaces.
        parts = op_id.split(".", 2)
        layered = (len(parts) == 3 and parts[0].startswith("s") and parts[0][1:].isdigit()
                   and parts[1].startswith("l") and parts[1][1:].isdigit())
        pins = features.value.resolved_abi_pins if features.present else policy.stack_bindings
        return (
            op.semantic_kind, op.role, layered, parts[2] if layered else op_id, len(op.logical_inputs), _has_metadata_input(op), op.logical_attrs,
            tuple(dep.rsplit(".", 1)[-1] for dep in op.data_deps if "." in dep),
            _binding_for(policy.caller_pins, op), _binding_for(pins, op),
            quant.activation_dtype, routed_activation_dtype(quant), quant.ffn_routed_weight,
            _collective_rank_count(op),
        )

    def resolve_superkernel(
        self, *, region: SuperKernelRegionSpec, core_type: SuperKernelCore, hw: ResolvedHardwareEnv,
        snapshot: CannAbiSnapshot, query: AbiQueryKey,
    ) -> SuperKernelAbiBinding:
        """Admit a compiler-produced region against a device-verified bound signature."""
        symbol = region.abi_symbol
        if not region.dcci_after_kernel_end.present or not region.compiler_receipt_sha256.present:
            superkernel_capability_gap(symbol, "superkernel_compiler_dcci_evidence_required", entry="resolve_abi")
        try:
            matches = tuple(fullmatch(pattern, symbol) for pattern in region.dcci_after_kernel_end.value)
        except RegexError:
            superkernel_capability_gap(symbol, "superkernel_invalid_dcci_pattern", entry="resolve_abi")
        dcci_enabled = any(matches)
        superkernel_dcci_floor(hw, symbol, core_type, dcci_enabled=dcci_enabled)
        registry = resolve_abi_registry()
        if (hw.soc_arch != snapshot.soc_arch or hw.soc_arch not in registry.archs
                or registry.get_snapshot(hw.soc_arch).payload_sha256 != snapshot.manifest_sha256
                or symbol not in snapshot.available_symbols):
            superkernel_capability_gap(symbol, "superkernel_abi_snapshot_evidence_required", entry="resolve_abi")
        core_motif = _SUPERKERNEL_MOTIFS[core_type]
        release = _release(snapshot)
        query = replace(query, abi_id=symbol, graph_motif=core_motif, soc_arch=hw.soc_arch,
                        sku_id=hw.canonical_sku, stack_or_cann_version=release.raw_version, pr_track="shipping")
        providers = frozenset(row.optional_provider_pkg for row in snapshot.entries if row.optional_provider_pkg)
        verdict = registry.verify(query, installed_providers=providers)
        admitted = frozenset(row.entry_id for row in snapshot.entries)
        row = next((row for row in registry.lookup(symbol, hw.soc_arch)
                    if row.entry_id == verdict.matched_entry_id and row.entry_id in admitted
                    and row.graph_motif == core_motif and row.symbol_or_kernel == symbol), None)
        if (verdict.status != "admitted_shipping" or row is None
                or row.verification_basis(release).value != "verified_shipping"):
            superkernel_capability_gap(
                symbol, f"superkernel_verified_abi_required:{core_type}:{verdict.rejection_reason}", entry="resolve_abi",
            )
        launch: _Launch
        if row.backend_kind == "ascend_custom_ops":
            launch = "ascend_custom_ops"
            ecosystem: AbiEcosystem = "ascendc"
        elif row.backend_kind == CANN_API_BACKEND:
            launch = CANN_CALL_NAMESPACE
            ecosystem = CANN_API_BACKEND
        else:
            superkernel_capability_gap(symbol, "superkernel_abi_backend_unsupported", entry="resolve_abi")
        return SuperKernelAbiBinding(
            SUPERKERNEL_FAMILY, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT,
            upstream_source_ref=_source_ref(row), abi_id=row.abi_id, abi_verification_basis="verified_shipping",
            device_kernel_expansion=row.device_kernel_expansion, region=region, query=query, core_type=core_type,
            dcci_enabled=dcci_enabled, ecosystem=ecosystem, snapshot_sha256=snapshot.manifest_sha256,
            l1_backend=resolve_l1_backend_kind(row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=symbol),
        )

    def _resolve_ideal_abi(
        self, call: _Call, hw: ResolvedHardwareEnv, abi_query: Slot[AbiQueryKey],
    ) -> ResolvedAbiCapability:
        owners = self._ideal_owners
        op = call.op
        if owners is None:
            raise ModelingError(f"ideal_abi_leaf_registry_required:{op.op_id}")
        seal = hw.primitive_binding
        if (seal.mode == "disabled" or not seal.sku_id or not seal.band_entries or not seal.verified_member_hashes
                or not fullmatch(r"[0-9a-f]{64}", seal.manifest_sha256) or not seal.manifest_sha256.strip("0")
                or not hw.microarch.present or not isfinite(hw.hbm_peak_gbps) or hw.hbm_peak_gbps <= 0):
            raise ModelingError(f"ideal_abi_hardware_envelope_required:{op.op_id}:{hw.canonical_sku}")
        query = abi_query.value if abi_query.present else None
        if query is not None and (query.soc_arch != hw.soc_arch or query.sku_id != hw.canonical_sku.lower()):
            raise ModelingError(f"ideal_abi_hardware_mismatch:{op.op_id}")
        if query is not None and query.world_size > 1 and not hw.fabric.present:
            raise ModelingError(f"ideal_abi_fabric_required:{op.op_id}")
        if not (_ideal_ports_match(op.logical_inputs, query.operands if query is not None else None)
                and _ideal_ports_match(op.logical_outputs, query.outputs if query is not None else None)):
            raise ModelingError(f"ideal_abi_port_bijection_mismatch:{op.op_id}")
        pin = _binding_for(call.policy.caller_pins, op)
        abi = _ideal_primitive(call, query)
        descriptor = owners.get(abi.implementation) if abi is not None else None
        if abi is None or descriptor is None or (pin.present and pin.value not in {
            abi.implementation, abi.symbol, abi.cann_entry,
        }):
            raise ModelingError(f"ideal_abi_semantic_binding_unavailable:{op.op_id}:{op.semantic_kind}:{pin.value_or('')}")
        flags = call.feature_plan.value.enabled_feature_ids if call.feature_plan.present else frozenset()
        binding = ResolvedAbiCapability(
            abi.implementation, abi.cann_entry or abi.symbol, True, EMPTY_SLOT, abi.launch,
            "ideal_hardware_primitive", EMPTY_SLOT, abi_id=abi.symbol,
            upstream_source_ref=f"primitive_table:{seal.sku_id}@{seal.manifest_sha256}",
            abi_verification_basis="theoretical_hardware_envelope",
            active_feature_flags=flags & descriptor.declared_feature_flags,
            l1_backend=resolve_l1_backend_kind(
                _ABI_BACKEND_BY_LAUNCH[abi.launch], role=op.semantic_kind, symbol=abi.symbol,
            ),
        )
        return validate_executable_abi(_comm_modes(call, binding), allow_ideal=True)

    def resolve_abi(
        self,
        *,
        logical_op: LogicalOpNode,
        hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding,
        requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
        abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        """[Cohesive-Pipeline] Resolve and verify one logical operator's executable ABI binding.

        The ideal stack requires an injected leaf registry. It validates the
        selected primitive and ports against the hardware environment and uses
        no CANN snapshot evidence. Other stacks verify against their snapshot.
        """
        features = feature_plan.value if feature_plan.present else None
        ideal = stack_policy.stack_id == StackReleasePin.IDEAL_TARGET.value
        env = hw.runtime_env.value if hw.runtime_env.present else None
        providers = frozenset(env.installed_providers) if env is not None else frozenset()
        call = _Call(
            logical_op, hw.soc_arch, quant_binding, requested_layout.upper(), stack_policy,
            feature_plan, providers,
        )
        selectors = (logical_op.semantic_kind, logical_op.op_id.rsplit(".", 1)[-1],
                     call.native_kind, call.source_recipe,
                     abi_query.value.abi_id if abi_query.present else "", _binding_for(stack_policy.caller_pins, logical_op).value_or(""),
                     _binding_for(features.resolved_abi_pins if features else stack_policy.stack_bindings,
                                  logical_op).value_or(""))
        if primitive := next(
            (selector for selector in selectors if _is_superkernel_primitive(selector) or _is_dcci_primitive(selector)),
            "",
        ):
            superkernel_capability_gap(primitive, "superkernel_region_evidence_required", entry="resolve_abi")
        if primitive := next(
            (selector for selector in selectors if _deferred_primitive(selector)),
            "",
        ):
            reason = f"Unsupported capability: {primitive} is not modeled in the current simulator"
            gap = CapabilityGap(f"simulation:{primitive}", "SIM_CAPABILITY_GAP_V021", "simulation", "sim_core",
                                stack_policy.stack_id if ideal else _release(cann_abi_snapshot).raw_version, primitive, reason,
                                hw_arch=hw.soc_arch)
            raise UnmodeledCapabilityError(capability=primitive, entry="resolve_abi", code=gap.code,
                                           message=gap.reason, blockers=({
                                               "gap_id": gap.gap_id, "code": gap.code, "gap_scope": gap.gap_scope,
                                               "stack_id": gap.stack_id, "stack_revision": gap.stack_revision,
                                               "feature_or_knob": gap.feature_or_knob, "reason": gap.reason,
                                               "severity": gap.severity, "blocking_shipping": gap.blocking_shipping,
                                               "phase": gap.phase, "role": gap.role, "hw_arch": gap.hw_arch,
                                               "remediation": gap.remediation,
                                           },))
        if ideal:
            return self._resolve_ideal_abi(call, hw, abi_query)
        snapshot = cann_abi_snapshot
        reasons: list[str] = []
        if hw.soc_arch != snapshot.soc_arch:
            reasons.append(f"snapshot_arch_mismatch:{snapshot.soc_arch}!={hw.soc_arch}")
            snapshot = replace(snapshot, available_symbols=SortedLabels(), entries=())
        registry = default_abi_registry()
        release = _release(snapshot)
        if env is not None and (release < env.cann_version or env.cann_version < release):
            raise ModelingError(f"snapshot_runtime_cann_version_mismatch:{release.raw_version}:{env.cann_version.raw_version}")
        track: StackTrack = features.feature_track if features else "shipping"
        enabled_ids = features.enabled_feature_ids if features else frozenset()
        enabled_passes = abi_query.value.enabled_stack_passes if abi_query.present else frozenset()
        if features:
            enabled_passes |= frozenset(features.fusions.enabled_passes)
            # Shipping features can enable this rewrite without a manifest binding.
            if features.fusions.add_rmsnorm_quant:
                enabled_passes |= {"norm_quant_fusion"}
        # The planner can materialize a fused recipe before feature resolution.
        if (
            track != "eager" and stack_policy.stack_id != "raw-eager"
            and call.source_recipe in {
                "add_rmsnorm_quantize", "rmsnorm_quantize", "ascend_native_norm_quant",
            }
        ):
            enabled_passes |= {"norm_quant_fusion"}
        candidates, rejection = _candidates(call, abi_query)
        boundary = call.swiglu_boundary
        contracted = (logical_op.semantic_kind == "megamoe" or boundary.present
                      or _SOURCE_ABIS["swiglu_quantize"] in candidates
                      or _SWIGLU_GROUP_QUANT in candidates)
        admitted_entries = frozenset(entry.entry_id for entry in snapshot.entries)

        def rows_for(symbol: str) -> tuple[ProbedAbiEntry, ...]:
            if symbol not in snapshot.available_symbols:
                return ()
            return tuple(
                row for row in registry.lookup(symbol, hw.soc_arch)
                if row.entry_id in admitted_entries and row.supports_cann_version(release)
                and (not row.optional_provider_pkg.present or row.optional_provider_pkg.value in providers)
                and (row.upstream_track == "merged" or (
                    track in {"proposed", "target"} and row.required_mechanism_id in enabled_ids
                ))
            )

        def bind(abi: _Abi, origin: _Origin, pin: str = "") -> Slot[ResolvedAbiCapability]:
            if abi in {_AFFINE_SLICE, _AFFINE_CONTIGUOUS}:
                affine_binding = _affine_copy_binding(abi, abi_query, snapshot, origin)
                if not affine_binding.present:
                    reasons.append(f"{abi.symbol}:affine_copy_signature_unsupported")
                return affine_binding
            if abi == _GELU:
                gelu_binding = _gelu_binding(
                    abi_query, snapshot, origin, text_geglu=call.source_recipe == "geglu_gelu",
                )
                if not gelu_binding.present:
                    reasons.append(f"{abi.symbol}:gelu_signature_unsupported")
                return gelu_binding
            if origin == "auto_default" and abi in (
                _TP_QK_NORM_ABIS.get(call.source_recipe), _ROUTER_SOURCE_ABIS.get(call.source_recipe),
            ):
                source_binding = _source_vector_binding(abi, call, abi_query, snapshot)
                if not source_binding.present:
                    reasons.append(f"{abi.symbol}:source_vector_signature_unsupported")
                return source_binding
            if origin == "auto_default" and abi == _DECLARED_TRITON_ABIS.get(call.source_recipe):
                return Slot.of(ResolvedAbiCapability(
                    abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, origin, EMPTY_SLOT,
                    upstream_source_ref=abi.source, abi_verification_basis="caller_unverified",
                    l1_backend=resolve_l1_backend_kind(_ABI_BACKEND_BY_LAUNCH[abi.launch], symbol=abi.symbol),
                ))
            rows = rows_for(abi.symbol)
            # The sealed matrix records this CANN dispatch through its
            # torch_npu caller. Verify the same joint tensor signature.
            lookup_symbol = abi.symbol
            if not rows and abi.symbol == cann_symbols.AddRmsNorm:
                lookup_symbol = _STATIC_ABIS["add_rmsnorm"].symbol
                rows = tuple(row for row in rows_for(lookup_symbol)
                             if "AddRmsNorm" in row.device_kernel_expansion)
            pinned_rows = tuple(row for row in rows if pin in (row.abi_id, row.symbol_or_kernel))
            if pinned_rows:
                rows = pinned_rows
            reason = f"symbol_unavailable:{abi.symbol}"
            if boundary.text_or() == "shared_dequant" and (
                not abi_query.present or not _shared_swiglu_signature(abi_query.value)
            ):
                reasons.append("shared_dequant_swiglu_quant_signature_unsupported")
                return EMPTY_SLOT
            if rows and abi == _QUANT_MATRIX and boundary.text_or() == "shared_accumulator":
                supply = _shared_int32_matmul(abi_query.value, snapshot, rows, origin) if abi_query.present else EMPTY_SLOT
                if not supply.present:
                    reasons.append("shared_gate_up_int32_signature_unsupported")
                return supply
            query = _caller_query(call, abi, abi_query.value) if abi_query.present else None
            dtypes = {(call.op.logical_attrs.weight_dtype.value.value if call.op.logical_attrs.weight_dtype.present else "")}
            if query is not None:
                dtypes.update(port.dtype for port in (*query.operands, *query.outputs))
            if hw.soc_arch in _ARCH22 and (dtypes & _NATIVE_MX or abi.symbol == _QFA_PROVIDER):
                rows, reason = (), "unsupported_hardware_precision"
            if rows and (origin == "caller" or abi in _OFFLOAD_ABIS
                         or (not (origin == "auto_default" and abi in {
                             _STATIC_ABIS[SpecializedVectorAbi.UNIT_OFFSET_RMS],
                             _STATIC_ABIS["moe_gating_topk_hash"],
                         })
                             and any(row.abi_id in _CATALOG_ABI_ALIASES for row in rows))) and not abi_query.present:
                rows, reason = (), "caller_abi_query_required"
            if rows and query is not None:
                query = replace(
                    query, abi_id=lookup_symbol, soc_arch=hw.soc_arch, sku_id=hw.canonical_sku,
                    stack_or_cann_version=release.raw_version,
                    pr_track="shipping" if track == "eager" else track,
                    enabled_stack_passes=enabled_passes,
                )
                verdict = registry.verify(
                    query, installed_providers=providers, manifest_bindings=manifest_bindings,
                    entry_ids=frozenset(row.entry_id for row in rows),
                )
                rows = tuple(row for row in rows if row.entry_id == verdict.matched_entry_id) if verdict.status in {
                    "admitted_shipping", "admitted_proposed_pr",
                } else ()
                reason = verdict.rejection_reason or "entry_outside_snapshot"
            if rows:
                verified_ports = abi_query.present and not (
                    abi in {_PAIRED_FLOAT_ATTENTION, _PAIRED_QUANT_ATTENTION}
                    and query is not None and len(query.operands) == 4
                )
                binding = abi.binding(origin, Slot.of(" -> ".join(reasons)) if reasons else Slot(),
                                      snapshot, rows[0], verified_ports=verified_ports)
                if abi == _EMBEDDING and call.arch == "A5" and query is not None:
                    weight, indices = query.operands
                    if weight.shape and (
                        (weight.shape[-1] * dtype_bytes(weight.dtype) >= _EMBEDDING_SIMT_ROW_BYTES
                         and prod(indices.shape) >= _EMBEDDING_GATHER_MIN_INDICES)
                        or max(prod(weight.shape), prod(indices.shape) * weight.shape[-1]) > _EMBEDDING_MAX_ELEMENTS
                    ):
                        binding = replace(binding, device_kernel_expansion=("GatherV2",))
                if (abi.symbol == cann_symbols.ConstantPadNd and query is not None
                        and call.source_recipe in {"sequence_parallel_right_pad", "sequence_parallel_reduce_scatter_pad"}):
                    if call.arch == "A5":
                        binding = replace(binding, device_kernel_expansion=("PadV3",))
                    elif call.arch == "A3":
                        expansion = (("Cast", "Cast", "MemSet", "PadV3", "Cast")
                                     if query.operands[0].dtype == "bool" else ("MemSet", "PadV3"))
                        binding = replace(binding, device_kernel_expansion=expansion)
                if abi == _DSA and call.source.kernel == Slot.of("SparseFlashMlaVllm"):
                    binding = replace(binding, device_kernel_expansion=("SparseFlashMlaVllm",))
                feature_id = _FEATURE_BY_IMPLEMENTATION.get(abi.implementation)
                flags = enabled_ids & {feature_id, rows[0].required_mechanism_id}
                binding = replace(binding, active_feature_flags=SortedLabels(flags))
                binding = _comm_modes(call, binding)
                if env is not None and (abi.launch == "hccl" or binding.comm_quant_mode.present or binding.fused_mc2_mode):
                    binding = replace(binding, hccl_expansion_mode=Slot.of(env.hccl_op_expansion_mode))
                try:
                    return Slot.of(validate_executable_abi(binding))
                except ValueError as exc:
                    reason = str(exc)
            reasons.append(f"{abi.implementation}:{reason}")
            return Slot()

        def reject(code: str, selector: str) -> NoReturn:
            failure = " -> ".join(reasons or ["no_native_binding"])
            raise UnmodeledCapabilityError(
                capability=logical_op.semantic_kind, entry="resolve_abi", code=code,
                message=f"{code}:{logical_op.op_id}:{selector}:{failure}",
                blockers=tuple({"reason": reason} for reason in reasons), minimal_replay_input={
                    "selector": selector, "soc_arch": hw.soc_arch,
                    "cann_version": release.raw_version, "query": repr(abi_query.value if abi_query.present else None),
                },
            )

        caller_binding = _binding_for(stack_policy.caller_pins, logical_op)
        if caller_binding.present:
            caller_pin = caller_binding.value
            pin_candidates = candidates if contracted else (*candidates, *_KNOWN_ABIS)
            abi = _select_pin(pin_candidates, caller_pin, rows_for)
            if abi is None and not contracted:
                abi = candidate_slot.value if (candidate_slot := _catalog_candidate(caller_pin, rows_for(caller_pin))).present else None
            if abi is not None:
                binding = bind(abi, "caller", caller_pin)
                if binding.present:
                    return binding.value
            else:
                reasons.append(f"symbol_unavailable:{caller_pin}")
            if rejection:
                reasons.append(rejection)
            reject("caller_abi_unavailable", caller_pin)
        if stack_policy.stack_id == "raw-eager" or track == "eager":
            reasons.append("raw-eager:stack_defaults_disabled")
        else:
            pins = features.resolved_abi_pins if features else stack_policy.stack_bindings
            stack_binding = _binding_for(pins, logical_op)
            if stack_binding.present:
                stack_pin = stack_binding.value
                abi = _select_pin(candidates, stack_pin, rows_for)
                if abi is None and not contracted and not rejection:
                    stack_rows = rows_for(stack_pin)
                    if not candidates or any(row.abi_id in _CATALOG_ABI_ALIASES for row in stack_rows):
                        abi = candidate_slot.value if (candidate_slot := _catalog_candidate(stack_pin, stack_rows)).present else None
                if abi is not None:
                    binding = bind(abi, "stack_policy", stack_pin)
                    if binding.present:
                        return binding.value
                reasons.append(f"{stack_pin}:stack_binding_unavailable_or_ineligible")
        if rejection:
            reasons.append(rejection)
        if abi_query.present and not rejection and not contracted:
            requested = abi_query.value.abi_id
            if requested in _CATALOG_ABI_ALIASES:
                candidates = (*_catalog_candidate(requested, rows_for(requested)).entries, *candidates)
        if not candidates and not rejection and not contracted:
            candidates = _catalog_candidate(logical_op.semantic_kind, rows_for(logical_op.semantic_kind)).entries
        for candidate in candidates:
            binding = bind(candidate, "auto_default")
            if binding.present:
                if reasons:
                    return replace(binding.value, fallback_reason=Slot.of(" -> ".join((*reasons, candidate.implementation))))
                return binding.value
        reject("executable_abi_unavailable", logical_op.semantic_kind)
