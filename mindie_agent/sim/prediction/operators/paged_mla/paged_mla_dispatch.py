# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit paged MLA host-owner metadata and complete partition validation.

[Role] Preserve CPU host dispatch output separately from kernel tile mechanics.
[Invariants] AIC segments partition each sequence's real KV tiles exactly once.
  AIV ranges partition each split output's physical heads exactly once. Context
  identity is explicit; a declaration for one geometry cannot price another.
[Timeouts & Locks] O(owners + segments + batch), no tile expansion or locks.
[Side-Effect Policy] Pure immutable metadata only; no source compilation or I/O.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, lcm
from types import MappingProxyType
from typing import Literal, overload

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.contracts.vocabulary import build_unmodeled_onboarding_hint
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.cache_abi import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    LeafKernelSpec,
    MlaParams,
    PagedAttentionParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.modeling_contracts import MegaKernelFeasibilityProof
from mindie_agent.sim.ir.op_enums import (
    LeafVariant,
    NativeImplementation,
    OperandName,
    PhysicalLayout,
    QuantizedAttention,
    TransferPipe,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.physical_plan import (
    AnalysisPhase,
    PhysicalFamily,
    PhysicalKernelOp,
    PhysicalPort,
    PlanCaptureMode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.attention.tiling import FiaSchedule
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    align_up,
    dtype_bytes,
)
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, KernelBufferUse
from mindie_agent.sim.schema.json_wire import normalize_json_object
from mindie_agent.sim.schema.physical_mechanisms import DAV_3510_PRESET
from mindie_agent.sim.schema.scenario_contracts import PhysicalFeasibilityVerdict
from mindie_agent.sim.schema.workload import RequestView

from ..attention.leaf import paged_mla_qfa_program
from ..attention.tiling import SparseBankRow, online_attention_ops, sparse_bank_schedule
from .paged_mla_host_v2 import (
    FD_SOFTMAX_STATE_SCALARS,
    MlaMxCache,
    SourceDispatch,
    mla_bank_counts,
    mla_gather_control,
    mla_mx_cache,
    mla_page_traffic,
    mla_paged_schedule,
    mla_query_rows,
    mla_selection_traffic,
    mla_softmax_caps,
    mla_sparse_metadata,
    mla_vector_caps,
    source_dispatch,
)

FAMILY = "paged_mla"
CONTRACT_KEY = "paged_mla_contract"
FIA_ABI = cann_symbols.FusedInferAttentionScore
FLASH_ABI = cann_symbols.FlashMla
FLASH_ENTRY = "cann_ops_transformer.ops.flash_mla"
DSL_FLASH_ABI = "tilelang_dsl.flash_mla_with_kvcache"
MQS_ABI = cann_symbols.MixedQuantSparseFlashMla
MQS_ENTRY = "cann_ops_transformer.ops.mixed_quant_sparse_flash_mla"
DSL_MQS_ABI = "tilelang_dsl.mixed_quant_sparse_flash_mla"
SPARSE_FLASH_MLA_ABI = cann_symbols.SparseFlashMla
SPARSE_FLASH_MLA_ENTRY = "cann_ops_transformer.ops.sparse_flash_mla"
ARCH35_ID = DAV_3510_PRESET
MQS_ABIS = frozenset({MQS_ABI, DSL_MQS_ABI})
SUPPORTED_ABIS = frozenset({FIA_ABI, FLASH_ABI, DSL_FLASH_ABI}) | MQS_ABIS
ABI_PUBLIC_IDENTITY: Mapping[str, tuple[str, str, str]] = MappingProxyType({
    FLASH_ABI: ("FlashMla", FLASH_ENTRY, CANN_CALL_NAMESPACE),
    DSL_FLASH_ABI: ("FlashMla", DSL_FLASH_ABI, "cann_kernel"),
    MQS_ABI: ("MixedQuantSparseFlashMla", MQS_ENTRY, CANN_CALL_NAMESPACE),
    DSL_MQS_ABI: ("MixedQuantSparseFlashMla", DSL_MQS_ABI, "third_party_wheel"),
    SPARSE_FLASH_MLA_ABI: ("SparseFlashMla", SPARSE_FLASH_MLA_ENTRY, CANN_CALL_NAMESPACE),
    FIA_ABI: ("FusedInferAttentionScore", "torch_npu.npu_fused_infer_attention_score", CANN_CALL_NAMESPACE),
})
_FLASH_FAMILY_ABIS = frozenset({FLASH_ABI, DSL_FLASH_ABI, SPARSE_FLASH_MLA_ABI}) | MQS_ABIS


def _build_abi_identity_maps() -> tuple[Mapping[str, str], Mapping[str, str]]:
    alias_map: dict[str, str] = {}
    native_by_kind: dict[str, str] = {}
    for abi, (kind, entry, namespace) in ABI_PUBLIC_IDENTITY.items():
        alias_map[abi] = abi
        alias_map[entry] = abi
        if namespace == CANN_CALL_NAMESPACE:
            native_by_kind[kind] = abi
            alias_map.setdefault(kind, abi)
    dsl_native_backing: dict[str, str] = {}
    for abi, (kind, _entry, namespace) in ABI_PUBLIC_IDENTITY.items():
        if namespace != CANN_CALL_NAMESPACE and kind in native_by_kind:
            dsl_native_backing[abi] = native_by_kind[kind]
    return MappingProxyType(alias_map), MappingProxyType(dsl_native_backing)


_ABI_ALIAS_MAP, _DSL_NATIVE_BACKING = _build_abi_identity_maps()


def default_dense_abi(arch_id: str | None) -> str:
    """Select the architecture's default dense MLA ABI (FlashMla on Arch35)."""
    return FLASH_ABI if arch_id == ARCH35_ID else FIA_ABI


def _normalize_paged_mla_abi(raw: str | None) -> str | None:
    token = "" if raw is None else raw.strip()
    return _ABI_ALIAS_MAP.get(token, token) if token else None


def _abis_compatible(abi_a: str, native_a: bool, abi_b: str, native_b: bool) -> bool:
    return (
        abi_a == abi_b
        or (native_b and _DSL_NATIVE_BACKING.get(abi_a) == abi_b)
        or (native_a and _DSL_NATIVE_BACKING.get(abi_b) == abi_a)
    )


def _resolve_paged_mla_abi_declarations(
    raw_declarations: tuple[tuple[str, str | None, bool], ...], *, arch_id: str | None, flash_from_geometry: bool, force_flash: bool,
) -> str:
    declarations = [(s, abi, nb) for s, raw, nb in raw_declarations if (abi := _normalize_paged_mla_abi(raw)) is not None]
    arch_text = "" if arch_id is None else arch_id
    for idx, (src_a, abi_a, native_a) in enumerate(declarations):
        for src_b, abi_b, native_b in declarations[idx + 1:]:
            if not _abis_compatible(abi_a, native_a, abi_b, native_b):
                raise capability_gap("paged_mla_abi_conflict", f"{src_a}={abi_a} vs {src_b}={abi_b}", arch_text)
    winning_source, resolved = "", None
    if declarations:
        dsl_match = next(((src, abi) for src, abi, _ in declarations if abi in _DSL_NATIVE_BACKING), None)
        winning_source, resolved = dsl_match if dsl_match is not None else (declarations[0][0], declarations[0][1])
    if force_flash or flash_from_geometry:
        if resolved is None:
            return FLASH_ABI
        if resolved not in _FLASH_FAMILY_ABIS:
            flash_source = "force_flash" if force_flash else "attention.geometry.variant"
            raise capability_gap("paged_mla_abi_conflict", f"{flash_source}={FLASH_ABI} vs {winning_source}={resolved}", arch_text)
        return resolved
    return resolved if resolved is not None else default_dense_abi(arch_id)


def _resolve_paged_mla_native_abi_execution(
    execution: OpExecutionContract, *, arch_id: str | None, requested_abi: str | None, force_flash: bool,
) -> str:
    lowering = execution.lowering
    attention = execution.attention.attention_contract.value if execution.attention.attention_contract.present else None
    native = lowering.native_call.value if lowering.native_call.present else None
    return _resolve_paged_mla_abi_declarations(
        (
            ("requested_abi", requested_abi, False), ("lowering.abi_id", lowering.abi_id.value_or(""), False),
            ("native_call.implementation", native.implementation.value_or("") if native is not None else None, False),
            ("native_attention.abi", attention.abi.value if attention is not None else None, True),
            ("lowering.aclnn_symbol", lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else None, True),
        ),
        arch_id=arch_id, flash_from_geometry=attention is not None and attention.geometry.variant == "flash_mla", force_flash=force_flash,
    )


def resolve_paged_mla_native_abi(
    op: LogicalOpNode | PhysicalKernelOp, *, arch_id: str | None = None,
    requested_abi: str | None = None, force_flash: bool = False,
) -> str:
    """Resolve the native ABI across request, selected call, and attention geometry."""
    if isinstance(op, PhysicalKernelOp):
        abi, spec = op.abi_binding, op.spec
        return _resolve_paged_mla_abi_declarations(
            (("requested_abi", requested_abi, False), ("abi_binding.abi_id", abi.abi_id, False),
             ("abi_binding.implementation_id", abi.implementation_id, False), ("abi_binding.aclnn_symbol", abi.aclnn_symbol, True)),
            arch_id=arch_id, flash_from_geometry=isinstance(spec, AttentionKernelSpec) and spec.variant == "flash_mla", force_flash=force_flash,
        )
    return _resolve_paged_mla_native_abi_execution(op.execution, arch_id=arch_id, requested_abi=requested_abi, force_flash=force_flash)


def capability_gap(code: str, abi: str, arch_id: str = "") -> UnmodeledCapabilityError:
    hint = build_unmodeled_onboarding_hint(
        observed_op_type=FAMILY, observed_abi_summary={"abi": abi, "arch_id": arch_id},
    )
    return UnmodeledCapabilityError(
        capability=FAMILY, entry="resolve_operator_plan", code=code,
        message=f"{FAMILY} ABI {abi!r} has no modeled path for {arch_id or 'the declared contract'}",
        hints=(normalize_json_object(hint),),
    )


FIA_DECODE_KEY_TILE = 128
_FP32_BYTES = 4
_FP16_BYTES = 2
_PAGE_INDEX_BYTES = 4
_SOFTMAX_UPDATE_OPS = 3
_SOFTMAX_SCORE_OPS = 8
_SOFTMAX_SPLIT_HEADER_OPS = 26
_SOFTMAX_TILE_HEADER_OPS = 32
_SOFTMAX_SINK_OPS = 4
_DEFAULT_HBM_BURST_GRANULE_BYTES = 128
_SPLIT_MERGE_LSE_OPS = 8
_SPLIT_MERGE_VALUE_OPS = 3
_FLASH_KV_LOOKAHEAD = 2
_FLASH_MXFP4_MIN_UB_BYTES = 259_264
_CANN_FLASH_L1_KV_SLOTS = 3
_CANN_SPARSE_KV_WORKSPACE_SLOTS = 3
_ARCH22_SFA_S2_TILE = 512
_ARCH35_QSFA_S2_TILE = 128
_ARCH35_QSFA_M_TILE = 64
_ARCH35_FLASH_MLA_M_TILE = 96
_ARCH35_FLASH_MLA_S2_TILE = 112
_ARCH35_FLASH_MLA_L0A_Q_CACHE_COLS = 96
_ARCH35_FLASH_MLA_L2_OFF_M_LIMIT = 128
_ARCH35_FLASH_MLA_FD_SYNCALL_COUNT = 2
_SPARSE_FLASH_L1_KV_SLOTS = 4
_MLA_LATENT_HEAD_DIM = 512
_QSFA_C8_SCALE_GROUP_ELEMS = 128
_QSFA_C8_SCALE_BYTES = 4
_QSFA_TQ4_SLOT_BYTES = 386
_MQSMLA_MODE1_SLOT_BYTES = 608
_MQSMLA_DSL_ORI_SLOT_BYTES = 544
_MQSMLA_DSL_CMP_SLOT_BYTES = 320
_TQ4_CMP_SLOT_BYTES = 258
_TQ4_DEQUANT_BATCH_ROWS = 16
_TQ4_DEQUANT_OPS_PER_ELEM = 5
_TQ4_PIPE_V_BARRIERS_PER_BATCH = 9
_SPLIT_G_HEAD_THRESHOLD = 64
_SPLIT_G_PAIR_SIZE = 2
_ARCH22_WS_PRELOAD_SLOTS = 2
_ARCH22_QSFA_KV_MERGE_SLOTS = 4
_ARCH22_MQSMLA_KV_MERGE_SLOTS = 3
_ARCH22_WS_DIM_ALIGN = 32
_ARCH22_SWA_FUSION_M_WAVE = 128
_ARCH22_SWA_FUSION_HEADS = frozenset({16, 32, 64})
_CUBE_M_ALIGN = 16
_SPARSE_FLASH_M_ALIGN = 32
_NS_PER_MS = 1_000_000.0
_CFA_UNINDEXED_MIN_RATIO = 128


@dataclass(frozen=True)
class Dispatch:
    owners: tuple[tuple[tuple[int, ...], ...], ...]
    merges: tuple[tuple[int, ...], ...]

    @classmethod
    def parse(cls, raw: SourceDispatch | None, contexts: tuple[int, ...], heads: int) -> Dispatch | None:
        if raw is None:
            return None
        if tuple(raw['contexts']) != contexts or raw['heads'] != heads:
            raise ModelingError('paged_mla_dispatch_geometry_mismatch')
        owners = tuple(tuple(tuple(span) for span in rows) for rows in raw['aic_owner_segments'])
        merges = tuple(tuple(span) for span in raw['aiv_merge_segments'])
        dispatch = cls(owners, merges)
        dispatch.validate(contexts, heads)
        return dispatch

    def validate(self, contexts: tuple[int, ...], heads: int) -> None:
        owners, merges = self.owners, self.merges
        if not owners or any(not spans for spans in owners) or len(merges) > 2*len(owners):
            raise ModelingError('paged_mla_dispatch_owner_domain')
        kv: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for spans in owners:
            for span in spans:
                if (len(span) != 3 or any(type(x) is not int for x in span)
                        or not 0 <= span[0] < len(contexts) or span[1] < 0 or span[2] < 1):
                    raise ModelingError('paged_mla_dispatch_invalid_kv_segment')
                kv[span[0]].append((span[1],span[1]+span[2]))
        self._cover(kv, {i:(c+FIA_DECODE_KEY_TILE)//FIA_DECODE_KEY_TILE for i,c in enumerate(contexts)}, 'kv')
        output: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for span in merges:
            if (len(span) != 3 or any(type(x) is not int for x in span)
                    or span[0] not in kv or len(kv[span[0]]) <= 1
                    or span[1] < 0 or span[2] < 1):
                raise ModelingError('paged_mla_dispatch_invalid_fd_segment')
            output[span[0]].append((span[1],span[1]+span[2]))
        self._cover(output, {i:heads for i,spans in kv.items() if len(spans)>1}, 'fd')

    @staticmethod
    def _cover(spans: Mapping[int, list[tuple[int, int]]], sizes: Mapping[int, int], kind: str) -> None:
        if set(spans) != set(sizes):
            raise ModelingError(f'paged_mla_dispatch_{kind}_coverage')
        for sequence, size in sizes.items():
            cursor = 0
            for start,end in sorted(spans[sequence]):
                if start != cursor:
                    raise ModelingError(f'paged_mla_dispatch_{kind}_overlap_or_gap')
                cursor = end
            if cursor != size:
                raise ModelingError(f'paged_mla_dispatch_{kind}_extent')

    def jobs(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        counts = Counter(span[0] for rows in self.owners for span in rows)
        return tuple(tuple((*span,counts[span[0]]) for span in rows) for rows in self.owners)


_SPARSE_DECODE = "flash_mla::sparse_decode_fwd"
_SPARSE_PREFILL = "flash_mla::sparse_prefill_fwd"
_FLOAT_SPARSE_ATTENTION_SYMBOLS = frozenset({"SparseFlashAttentionVllm", cann_symbols.SparseFlashAttentionVllm})
FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS = frozenset(_FLOAT_SPARSE_ATTENTION_SYMBOLS)
_QSFA_ABIS = frozenset({
    cann_symbols.KvQuantSparseFlashAttention,
    cann_symbols.KvQuantSparseFlashAttentionV2,
    cann_symbols.KvQuantSparseFlashAttentionVllm,
})
_SPARSE_MLA_NATIVE_SYMBOLS = frozenset({
    cann_symbols.SparseFlashMla,
    f"{cann_symbols.CANN_ENTRY_PREFIX}SparseFlashMlaVllm",
    "SparseFlashMlaVllm",
})
_SPARSE_FLASH = frozenset({_SPARSE_PREFILL, _SPARSE_DECODE})
_PAGED_FIA = frozenset({"paged_mla_attention", "paged_mla_attention_membase"})
_DENSE_FLASH = frozenset({"flash_mla_tnd_pa_bbnd_ntd", "tilelang_dsl.flash_mla_with_kvcache"})
_MIXED_SPARSE = frozenset({"cann_mixed_quant_sparse_flash_mla", "tilelang_dsl.mixed_quant_sparse_flash_mla"})
_SPARSE_MLA_512_ABIS = _SPARSE_FLASH | _MIXED_SPARSE | frozenset({"sparse_flash_mla"})
_ABI_SYMBOLS = MappingProxyType({
    "paged_mla_attention": frozenset({
        cann_symbols.FusedInferAttentionScore, cann_symbols.FusedInferAttentionScoreV2, cann_symbols.FusedInferAttentionScoreV3,
    }),
    "paged_mla_attention_membase": frozenset({
        cann_symbols.FusedInferAttentionScore, cann_symbols.FusedInferAttentionScoreV2, cann_symbols.FusedInferAttentionScoreV3,
    }),
    "paged_mla_qfa": frozenset({cann_symbols.QuantFlashAttn}),
    "flash_mla_tnd_pa_bbnd_ntd": frozenset({cann_symbols.FlashMla}),
    "tilelang_dsl.flash_mla_with_kvcache": frozenset({"tilelang_dsl.flash_mla_with_kvcache"}),
    _SPARSE_PREFILL: frozenset({_SPARSE_PREFILL}),
    _SPARSE_DECODE: frozenset({_SPARSE_DECODE}),
    "cann_mixed_quant_sparse_flash_mla": frozenset({cann_symbols.MixedQuantSparseFlashMla}),
    "tilelang_dsl.mixed_quant_sparse_flash_mla": frozenset({"tilelang_dsl.mixed_quant_sparse_flash_mla"}),
    "sparse_flash_mla": _SPARSE_MLA_NATIVE_SYMBOLS,
    **dict.fromkeys(FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS, FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS),
    **dict.fromkeys(_QSFA_ABIS, _QSFA_ABIS),
})
_FP8 = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "mxfp8"})
_FP4 = frozenset({"mxfp4", "fp4_e2m1"})
_CACHE_PORTS = frozenset({"kv_cache", "latent_cache", "ori_kv", "cmp_kv", "key", "kv_latent"})
_STATIC_SCALE_PORTS = frozenset({"kv_scale", "key_scale", "value_scale", "value_scale_reciprocal"})
_INDEX_PORTS = frozenset({"indices", "topk_indices", "sparse_indices", "ori_sparse_indices", "cmp_sparse_indices", "index_k"})


def _div_up(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)


def _dtype(dtype: str) -> str:
    aliases = {"bfloat16": "bf16", "float16": "fp16", "fp8": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
               "w8a8": "int8", "int8_c8": "int8"}
    return aliases.get(dtype, dtype)


def _implementation(binding: ResolvedAbiCapability, soc_arch: str) -> str:
    abi = binding.implementation_id
    if abi == PAIRED_SFA_FLOAT_RECIPE and binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm:
        return cann_symbols.SparseFlashAttentionVllm
    labels = (abi, binding.aclnn_symbol, binding.abi_id, *binding.device_kernel_expansion, *binding.active_feature_flags)
    for label in filter(None, labels):
        normalized = "".join(char for char in label.lower() if char.isalnum())
        if label.lower().startswith("sk_") or any(tok in normalized for tok in ("superkernel", "updatablegraph", "dcci", "sqcq")):
            raise capability_gap("super_kernel_deferred_v0_2_1", label, soc_arch)
        if "load3d" in normalized or "nddma" in normalized:
            raise capability_gap("load3d_nddma_deferred_v0_2_1", label, soc_arch)
    if abi not in _ABI_SYMBOLS:
        raise ValueError(f"paged_mla_unsupported_binding:{abi}")
    if binding.aclnn_symbol not in _ABI_SYMBOLS[abi]:
        raise ValueError(f"paged_mla_binding_symbol_mismatch:{abi}:{binding.aclnn_symbol}")
    return abi


@dataclass(frozen=True, slots=True)
class _CacheRows:
    primary: int
    secondary: int
    auxiliary: int
    dequant_width: int = 0
    packed_page_alignment: int = 1
    resident: bool = False
    primary_dequant_width: int = 0
    secondary_dequant_width: int = 0


def _cache_rows(spec: AttentionKernelSpec, mla: MlaParams, op: PhysicalKernelOp) -> _CacheRows:
    abi = op.abi_binding.implementation_id
    mode, dtype = spec.fa_quant_mode, spec.kv_dtype
    qk = mla.kv_lora_rank + mla.qk_rope_head_dim
    scale_bytes = sum(port.physical_bytes for port in op.input_ports if port.port_name in _STATIC_SCALE_PORTS
                      and not port.onchip_ub_resident)
    cache_ports = tuple(port for port in op.input_ports if port.port_name in _CACHE_PORTS)
    resident = bool(cache_ports) and all(port.onchip_ub_resident for port in cache_ports)
    if mode == "turboquant_v4" or spec.kv_layout == "TURBOQUANT_V4":
        # Mode 3 keeps SWA ori_kv in uncompressed BF16/FP16 (1024 B/tok for D=512)
        # and packs compressed cmp_kv into 258-byte TQ4 slots.
        ori_row = ceil(mla.kv_lora_rank * dtype_bytes(_dtype(spec.query_dtype)))
        return _CacheRows(
            ori_row, _TQ4_CMP_SLOT_BYTES, scale_bytes, mla.kv_lora_rank,
            resident=resident, primary_dequant_width=0, secondary_dequant_width=mla.kv_lora_rank,
        )
    if mode == "turboquant_sfa" or spec.kv_layout == "TURBOQUANT_SFA":
        return _CacheRows(
            _QSFA_TQ4_SLOT_BYTES, _QSFA_TQ4_SLOT_BYTES, scale_bytes, mla.kv_lora_rank,
            resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
        )
    if abi == _SPARSE_DECODE and dtype in _FP8 | _FP4:
        # FP8 uses BF16 scales per 64 latent values. The FP4 record has
        # half-byte values and BF16 scales per 32 latent values.
        latent = mla.kv_lora_rank
        fp8_row = latent + 2 * _div_up(latent, 64)
        fp4_row = _div_up(latent, 2) + 2 * _div_up(latent, 32)
        return _CacheRows(
            fp8_row, fp4_row if dtype in _FP4 else fp8_row, scale_bytes, latent,
            resident=resident, primary_dequant_width=latent, secondary_dequant_width=latent,
        )
    if abi in _SPARSE_FLASH or abi == "sparse_flash_mla":
        row = ceil(mla.kv_lora_rank * dtype_bytes(dtype))
        return _CacheRows(row, row, scale_bytes, resident=resident)
    if abi in _MIXED_SPARSE:
        # The packed cache writer exposes the complete FP4 row, including
        # BF16 scales, even when the external wrapper has a CANN ABI name.
        packed_pair = (
            spec.paged.present and spec.paged.value.is_mqsmla_packed and dtype in _FP8
            and spec.kv_layout == "PA_BBND" and mla.kv_lora_rank == _MLA_LATENT_HEAD_DIM
            and any(port.dtype in _FP8 and port.logical_shape == (spec.query_tokens, mla.kv_lora_rank)
                    for port in op.input_ports)
            and any(port.dtype == DTypeCode.UINT8
                    and port.logical_shape == (spec.query_tokens, _MQSMLA_DSL_CMP_SLOT_BYTES)
                    for port in op.input_ports)
        )
        if packed_pair or "mqsmla_dsl_544_320" in op.abi_binding.active_feature_flags:
            return _CacheRows(
                _MQSMLA_DSL_ORI_SLOT_BYTES, _MQSMLA_DSL_CMP_SLOT_BYTES, scale_bytes, mla.kv_lora_rank,
                resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
            )
        if dtype in _FP8 | _FP4 or mode == "int8_c8" or dtype in {"int8", "int8_c8", "w8a8"}:
            return _CacheRows(
                _MQSMLA_MODE1_SLOT_BYTES, _MQSMLA_MODE1_SLOT_BYTES, scale_bytes, mla.kv_lora_rank,
                resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
            )
        row = ceil(mla.kv_lora_rank * dtype_bytes(dtype))
        return _CacheRows(row, row, scale_bytes, resident=resident)
    if abi in _QSFA_ABIS and (mode == "int8_c8" or dtype in {"int8", "int8_c8", "w8a8"}):
        # C8 QSFA packs INT8 NoPE + BF16/FP16 RoPE + per-128-elem FP32 scales (656 B for 512+64).
        c8_scales = _QSFA_C8_SCALE_BYTES * _div_up(mla.kv_lora_rank, _QSFA_C8_SCALE_GROUP_ELEMS)
        row = mla.kv_lora_rank + _FP16_BYTES * mla.qk_rope_head_dim + c8_scales
        return _CacheRows(
            row, row, scale_bytes, mla.kv_lora_rank,
            resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
        )
    if mode == "int8_c8" or dtype in {"int8", "int8_c8", "w8a8"}:
        row = mla.kv_lora_rank + 2 * mla.qk_rope_head_dim
        # Static scale and reciprocal are one FP32 value per latent/RoPE lane.
        auxiliary = scale_bytes if any(port.port_name in _STATIC_SCALE_PORTS for port in op.input_ports) else 8 * qk
        return _CacheRows(
            row, row, auxiliary, mla.kv_lora_rank,
            resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
        )
    if dtype in _FP8 and spec.kv_layout == "PACKED_LATENT":
        return _CacheRows(
            _MQSMLA_MODE1_SLOT_BYTES, _MQSMLA_MODE1_SLOT_BYTES, scale_bytes, mla.kv_lora_rank,
            resident=resident, primary_dequant_width=mla.kv_lora_rank, secondary_dequant_width=mla.kv_lora_rank,
        )
    row = ceil(qk * dtype_bytes(dtype))
    dq_width = mla.kv_lora_rank if dtype in _FP8 | _FP4 else 0
    return _CacheRows(
        row, row, scale_bytes, dq_width,
        resident=resident, primary_dequant_width=dq_width, secondary_dequant_width=dq_width,
    )


def uses_arch35_mla_datapath(hw: ResolvedHardwareEnv) -> bool:
    """Use the sealed datapath preset, with legacy support for bindings without a preset."""
    return hw.arch_preset == ARCH35_ID or (not hw.arch_preset and hw.soc_arch == "A5")


def _index_bytes(port: TensorPortContract, hw: ResolvedHardwareEnv) -> int:
    if port.port_name != "index_k":
        return port.physical_bytes
    expected = ("fp8_e4m3", "fp32") if uses_arch35_mla_datapath(hw) else ("int8", "fp16")
    if (_dtype(port.dtype), port.scale_dtype) != expected:
        raise ValueError(f"paged_mla_index_k_dtype_mismatch:{hw.soc_arch}:{expected}")
    return port.physical_bytes + port.scale_bytes


def _cache_precision(spec: AttentionKernelSpec, abi: str, hw: ResolvedHardwareEnv) -> ComputePrecision:
    # QSFA/V2/Vllm dequantizes KV to query_dtype before Cube MMAD (BF16/FP16).
    dtype = _dtype(spec.query_dtype)
    if abi in _SPARSE_FLASH and dtype not in {"bf16", "fp16"}:
        raise ValueError("flash_mla_sparse_requires_16bit_query")
    hw.native_cube_peak_tflops(dtype)
    if not uses_arch35_mla_datapath(hw) and (spec.kv_dtype in _FP8 | _FP4 or spec.fa_quant_mode in {"fp8", "mxfp8_qfa"}):
        raise ValueError(f"paged_mla_cache_precision_unsupported:{hw.soc_arch}:{spec.kv_dtype}")
    token = dtype.strip().lower().replace("-", "_")
    for choice in _PRECISIONS:
        if token == choice:
            return choice
    raise ModelingError(f"operator_choice_invalid:{token}")


@dataclass(frozen=True, slots=True)
class _BankTraffic:
    logical: int = 0
    aligned: int = 0
    hits: int = 0
    dram_service: int = 0


@dataclass(frozen=True, slots=True)
class _Work:
    useful_qk: int
    useful_pv: int
    qk: int
    pv: int
    softmax: int
    update: int
    qk_l0a: int
    qk_l0b: int
    pv_l0a: int
    pv_l0b: int
    score_fixpipe: int
    value_fixpipe: int
    banks: tuple[_BankTraffic, ...]
    dequant_ops: int
    gather_entries: int
    partial_bytes: int
    qb_tiles: int
    split_groups: int
    max_split_tiles: int
    merge_rows: int
    merge_ops: int
    total_real_keys: int
    tq4_dequant_rows: int
    p_ub_l1_bytes: int
    active_query_rows: int
    vec2_state_bytes: int
    key_tile: int
    is_split_g: bool
    qk_width: int
    value_width: int
    sparse_rows: tuple[SparseBankRow, ...] = ()


def _resolve_tile_geometry(
    spec: AttentionKernelSpec, paged: PagedAttentionParams, mla: MlaParams, abi: str, *, arch35: bool,
) -> tuple[int, int, int, int, bool]:
    sparse_flash = abi in _SPARSE_FLASH
    stock_flash = abi in _DENSE_FLASH
    is_qsfa = abi in _QSFA_ABIS
    mixed_or_smla = abi in _MIXED_SPARSE or abi == "sparse_flash_mla"
    if sparse_flash:
        head_tile, key_tile = _ARCH35_QSFA_M_TILE, _ARCH35_QSFA_M_TILE
    elif stock_flash:
        head_tile, key_tile = _ARCH35_FLASH_MLA_M_TILE, _ARCH35_FLASH_MLA_S2_TILE
    elif is_qsfa or mixed_or_smla:
        if arch35:
            head_tile, key_tile = _ARCH35_QSFA_M_TILE, _ARCH35_QSFA_S2_TILE
        else:
            head_tile, key_tile = spec.num_q_heads, _ARCH22_SFA_S2_TILE
    elif abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS and not arch35:
        head_tile, key_tile = _ARCH35_QSFA_M_TILE, _ARCH22_SFA_S2_TILE
    else:
        head_tile, key_tile = _ARCH35_QSFA_M_TILE, _ARCH35_QSFA_S2_TILE
    if paged.s2_base_size and not (sparse_flash or stock_flash):
        key_tile = min(paged.s2_base_size, key_tile)
    if abi in _SPARSE_MLA_512_ABIS:
        qk_width = mla.kv_lora_rank
        value_width = mla.kv_lora_rank
    else:
        qk_width = mla.kv_lora_rank + mla.qk_rope_head_dim
        value_width = mla.kv_lora_rank
    is_split_g = arch35 and (is_qsfa or mixed_or_smla) and spec.num_q_heads > _SPLIT_G_HEAD_THRESHOLD
    return head_tile, key_tile, qk_width, value_width, is_split_g


def _measure_stock_flash(
    spec: AttentionKernelSpec, paged: PagedAttentionParams, cache: _CacheRows,
    sector: int, precision: ComputePrecision, dispatched_splits: Counter[int],
    head_tile: int, key_tile: int, qk_width: int, value_width: int,
) -> _Work:
    """Measure A5 FlashMla with s1*H folded into M=96 shared-KV tiles and 480-elem L0A Q reuse."""
    if not spec.sequences and spec.query_tokens and not paged.selected_tokens.present and not paged.selection_lists:
        raise ValueError("paged_mla_requires_sequence_or_selection_geometry")
    sequences = spec.sequences or ((spec.query_tokens, paged.selected_tokens.value_or(0)),)
    heads = spec.num_q_heads
    qk_columns, value_columns = align_up(qk_width, _CUBE_M_ALIGN), align_up(value_width, _CUBE_M_ALIGN)
    q_cache_cols = min(_ARCH35_FLASH_MLA_L0A_Q_CACHE_COLS, qk_columns)
    operand_bytes = dtype_bytes(precision)
    useful_qk = useful_pv = qk = pv = softmax = update = score = value = 0
    qk_l0a = qk_l0b = pv_l0a = pv_l0b = 0
    split_groups = max_split_tiles = merge_rows = merge_ops = 0
    partial = qb_tiles = dequant = total_real_keys = p_ub_l1 = active_rows = 0
    bank0 = _BankTraffic()
    for request, (q_count, kv_count) in enumerate(sequences):
        if q_count < 0 or kv_count < 0:
            raise ValueError("paged_mla_negative_sequence_length")
        if q_count == 0:
            continue
        req_pairs = 0
        for position in range(q_count):
            end = max(0, kv_count - q_count + position + 1) if spec.causal and spec.sequences else kv_count
            limit = paged.selected_tokens.value if paged.selected_tokens.present else end
            window = spec.window_size if not paged.cmp_bank_tokens else 0
            req_pairs += min(end, limit, window or end)
        useful_qk += 2 * heads * req_pairs * qk_width
        useful_pv += 2 * heads * req_pairs * value_width
        total_m = q_count * heads
        m_blocks = _div_up(total_m, head_tile)
        for m_idx in range(m_blocks):
            m_rows = min(head_tile, total_m - m_idx * head_tile)
            issued_m = align_up(m_rows, _CUBE_M_ALIGN)
            last_pos = min(q_count - 1, (m_idx * head_tile + m_rows - 1) // heads)
            end = max(0, kv_count - q_count + last_pos + 1) if spec.causal and spec.sequences else kv_count
            limit = paged.selected_tokens.value if paged.selected_tokens.present else end
            window = spec.window_size if not paged.cmp_bank_tokens else 0
            keys = min(end, limit, window or end)
            tiles = _div_up(keys, key_tile)
            if not tiles:
                continue
            start = end - keys
            active_rows += 1
            qb_tiles += tiles
            splits = (
                dispatched_splits[request]
                if request in dispatched_splits
                else max(1, min(tiles, paged.kv_splits))
            )
            split_groups += splits
            max_split_tiles = max(max_split_tiles, _div_up(tiles, splits))
            padded_keys = align_up(keys, _CUBE_M_ALIGN)
            qk += 2 * issued_m * padded_keys * qk_columns
            pv += 2 * issued_m * padded_keys * value_columns
            qk_l0a += issued_m * (splits * qk_columns + max(0, tiles - splits) * (qk_columns - q_cache_cols))
            qk_l0b += padded_keys * qk_columns
            pv_l0a += issued_m * padded_keys
            pv_l0b += value_columns * padded_keys
            score += align_up(m_rows, 2) * align_up(padded_keys, _CUBE_M_ALIGN) * _FP32_BYTES
            value += align_up(m_rows, 2) * align_up(value_width, _CUBE_M_ALIGN) * _FP32_BYTES * tiles
            p_ub_l1 += ceil(issued_m * padded_keys * operand_bytes)
            softmax += m_rows * (
                _SOFTMAX_SCORE_OPS * keys
                + _SOFTMAX_SPLIT_HEADER_OPS * splits
                + _SOFTMAX_TILE_HEADER_OPS * (tiles - splits)
            )
            update += m_rows * value_width * _SOFTMAX_UPDATE_OPS * tiles
            if paged.has_sinks:
                softmax += m_rows * _SOFTMAX_SINK_OPS
            if splits > 1:
                partial += _FP32_BYTES * m_rows * (value_width + FD_SOFTMAX_STATE_SCALARS) * (splits - paged.atomic_split_decode)
                merge_rows += m_rows
                merge_ops += m_rows * (splits - 1) * (_SPLIT_MERGE_LSE_OPS + _SPLIT_MERGE_VALUE_OPS * value_width)
            stride = align_up(paged.page_size * cache.primary, lcm(cache.packed_page_alignment, cache.primary))
            table = paged.block_table[request] if paged.block_table else ()
            row_logical, row_aligned = mla_page_traffic(start, keys, cache.primary, paged.page_size, stride, sector, table)
            bank0 = _BankTraffic(bank0.logical + row_logical, bank0.aligned + row_aligned, 0, bank0.dram_service + row_aligned)
            if cache.primary and cache.primary_dequant_width:
                dequant += row_logical // cache.primary * cache.primary_dequant_width
            total_real_keys += keys
    return _Work(
        useful_qk, useful_pv, qk, pv, softmax, update,
        ceil(qk_l0a * operand_bytes), ceil(qk_l0b * operand_bytes),
        ceil(pv_l0a * operand_bytes), ceil(pv_l0b * operand_bytes),
        score, value, (bank0, _BankTraffic()), dequant, 0, partial, qb_tiles,
        split_groups, max_split_tiles, merge_rows, merge_ops,
        total_real_keys, 0, p_ub_l1, active_rows, 0, key_tile, False, qk_width, value_width,
    )


@dataclass(frozen=True, slots=True)
class _BankPolicy:
    """Page layout, sparse gather mode and query sharing common to both KV banks."""

    paged: PagedAttentionParams
    cache: _CacheRows
    abi: str
    sector: int
    burst: int
    heads: int
    sparse_flash: bool
    is_tq4: bool
    is_tq4_v4: bool
    is_qsfa: bool
    is_smla: bool
    mixed: bool
    indexed_original: bool
    a3_int8_swa_eligible: bool
    bank_groups: int
    seq_q_counts: tuple[int, ...]


def _bank_traffic(
    policy: _BankPolicy, request: int, start: int, original: int, compressed: int,
    original_slots: int, compressed_slots: int, selections: tuple[int, ...], banks: list[_BankTraffic],
) -> tuple[int, int]:
    """Accumulate page transfers and count only the rows actually dequantized."""
    dequant = tq4_dequant_rows = 0
    paged, cache, sector = policy.paged, policy.cache, policy.sector
    burst, heads, bank_groups = policy.burst, policy.heads, policy.bank_groups
    seq_q_counts = policy.seq_q_counts
    req_q_count = seq_q_counts[request] if request < len(seq_q_counts) else 1
    swa_fusion_div = (
        min(req_q_count, _ARCH22_SWA_FUSION_M_WAVE // heads)
        if policy.a3_int8_swa_eligible and not compressed and req_q_count > 1 else 1
    )
    for bank, (count, width, dq_width, offset, slots) in enumerate((
        (original, cache.primary, cache.primary_dequant_width, 0, original_slots),
        (compressed, cache.secondary, cache.secondary_dequant_width, original_slots, compressed_slots),
    )):
        if not count:
            continue
        random_gather = (
            bool(selections) or policy.indexed_original or policy.is_qsfa or policy.abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS
            or (bank == 1 and (policy.mixed or policy.is_smla) and (
                paged.selected_tokens.present or paged.cmp_ratio < _CFA_UNINDEXED_MIN_RATIO or policy.is_tq4_v4
            ))
        )
        if selections:
            row_logical, row_aligned, row_hits, row_dram = mla_selection_traffic(
                selections[offset:offset + slots], width, sector, policy.sparse_flash, burst)
        elif random_gather:
            row_logical = count * width
            row_aligned = count * align_up(width, sector)
            row_hits = 0
            row_dram = count * align_up(width, max(sector, burst))
        else:
            row_hits = 0
            stride = align_up(paged.page_size * width, lcm(cache.packed_page_alignment, width))
            table = (paged.bank_page_map[bank] if len(paged.bank_page_map) > bank else
                     paged.block_table[request] if paged.block_table else ())
            begin = 0 if bank and paged.is_mqsmla_packed else start // paged.cmp_ratio if bank else start
            row_logical, row_aligned = mla_page_traffic(begin, count, width, paged.page_size, stride, sector, table)
            if swa_fusion_div > 1:
                row_logical = _div_up(row_logical, swa_fusion_div)
                row_aligned = align_up(_div_up(row_aligned, swa_fusion_div), sector)
            row_dram = row_aligned
        previous = banks[bank]
        banks[bank] = _BankTraffic(
            previous.logical + row_logical * bank_groups,
            previous.aligned + row_aligned * bank_groups,
            previous.hits + row_hits * bank_groups,
            previous.dram_service + row_dram * bank_groups,
        )
        if width and dq_width:
            rows_dq = (row_logical // width) * bank_groups
            if policy.is_tq4:
                # ERR-3: zero inverse Hadamard rotation in attention; 256-entry LUT Gather + FP16 scale mul.
                dequant += rows_dq * dq_width * _TQ4_DEQUANT_OPS_PER_ELEM
                tq4_dequant_rows += rows_dq
            else:
                dequant += rows_dq * dq_width
    return dequant, tq4_dequant_rows


def _measure(spec: AttentionKernelSpec, paged: PagedAttentionParams, mla: MlaParams, cache: _CacheRows,
             abi: str, sector: int, precision: ComputePrecision, dispatch: Dispatch | None = None,
             *, arch35: bool = False, burst: int = _DEFAULT_HBM_BURST_GRANULE_BYTES) -> _Work:
    sparse_flash = abi in _SPARSE_FLASH
    stock_flash = abi in _DENSE_FLASH
    mixed = abi in _MIXED_SPARSE
    is_qsfa = abi in _QSFA_ABIS
    is_smla = abi == NativeImplementation.SPARSE_FLASH_MLA.value
    is_tq4_v4 = (
        spec.fa_quant_mode == QuantizedAttention.TURBOQUANT_V4.value
        or spec.kv_layout == PhysicalLayout.TURBOQUANT_V4.value
    )
    is_tq4 = (
        is_tq4_v4 or spec.fa_quant_mode == QuantizedAttention.TURBOQUANT_SFA.value
        or spec.kv_layout == PhysicalLayout.TURBOQUANT_SFA.value
    )
    head_tile, key_tile, qk_width, value_width, is_split_g = _resolve_tile_geometry(
        spec, paged, mla, abi, arch35=arch35,
    )
    dispatched_splits = Counter(request for owner in dispatch.owners for request, _, _ in owner) if dispatch else Counter()
    if stock_flash:
        return _measure_stock_flash(
            spec, paged, cache, sector, precision, dispatched_splits, head_tile, key_tile, qk_width, value_width,
        )
    heads = spec.num_q_heads
    groups = _SPLIT_G_PAIR_SIZE if is_split_g else _div_up(heads, head_tile)
    issued_heads = (groups * align_up(_div_up(heads, groups), _SPARSE_FLASH_M_ALIGN) if sparse_flash
                    else groups * align_up(_div_up(heads, groups), _CUBE_M_ALIGN) if is_split_g
                    else align_up(heads, _CUBE_M_ALIGN))
    qk_columns, value_columns = align_up(qk_width, _CUBE_M_ALIGN), align_up(value_width, _CUBE_M_ALIGN)
    operand_bytes = dtype_bytes(precision)
    useful_qk = useful_pv = qk = pv = softmax = update = score = value = 0
    qk_l0a = qk_l0b = pv_l0a = pv_l0b = 0
    split_groups = max_split_tiles = merge_rows = merge_ops = 0
    banks = [_BankTraffic(), _BankTraffic()]
    dequant = entries = partial = qb_tiles = 0
    total_real_keys = tq4_dequant_rows = p_ub_l1 = active_query_rows = vec2_state_bytes = 0
    bank_groups = 1 if is_split_g else groups
    two_banks = sparse_flash or mixed or is_smla
    indexed_original = is_smla and not (paged.ori_bank_tokens or paged.cmp_bank_tokens) and paged.selected_tokens.present
    sparse = two_banks or is_qsfa or abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS or bool(paged.selection_lists)
    sparse_rows: list[SparseBankRow] = []
    a3_int8_swa_eligible = (
        abi == NativeImplementation.CANN_MIXED_QUANT_SPARSE_FLASH_MLA.value and not arch35
        and _dtype(spec.kv_dtype) == DTypeCode.INT8 and not paged.cmp_bank_tokens
        and heads in _ARCH22_SWA_FUSION_HEADS
    )
    seq_q_counts = tuple(q for q, _ in spec.sequences) if spec.sequences else (spec.query_tokens,)
    policy = _BankPolicy(
        paged=paged, cache=cache, abi=abi, sector=sector, burst=burst, heads=heads,
        sparse_flash=sparse_flash, is_tq4=is_tq4, is_tq4_v4=is_tq4_v4, is_qsfa=is_qsfa, is_smla=is_smla,
        mixed=mixed, indexed_original=indexed_original, a3_int8_swa_eligible=a3_int8_swa_eligible,
        bank_groups=bank_groups, seq_q_counts=seq_q_counts,
    )
    for query, request, start, keys, raw_end in mla_query_rows(spec, paged):
        # Separate banks do not share their tail tile. Both update the same online state.
        original, compressed = mla_bank_counts(paged, keys, raw_end, two_banks=two_banks, packed_tq=is_tq4_v4)
        original_slots, compressed_slots = original, compressed
        valid = original + compressed
        selections = paged.selection_lists[query] if paged.selection_lists else ()
        if selections:
            entries += valid
            original = sum(address >= 0 for address in selections[:original])
            compressed = sum(address >= 0 for address in selections[valid - compressed:valid])
        tiles = _div_up(original, key_tile) + _div_up(compressed, key_tile)
        if sparse_flash and keys:
            # The source pipelines two blocks for the partial output epilogue.
            tiles = (max(2, _div_up(original, key_tile)) if original else 0) + _div_up(compressed, key_tile)
        if not tiles:
            continue
        active_query_rows += 1
        qb_tiles += tiles * groups
        real_tiles = _div_up(original, key_tile) + _div_up(compressed, key_tile)
        # ERR-2: QSFA/V2/Vllm never splits S2 on A3 or A5.
        splits = 1 if is_qsfa else (dispatched_splits[request] or max(1, min(real_tiles, paged.kv_splits)))
        if sparse:
            m_tile = _div_up(heads, groups) if is_split_g else head_tile
            sparse_rows.append(SparseBankRow(original, compressed, tiles, splits, m_tile, query, request, start))
        split_groups += splits * groups
        max_split_tiles = max(max_split_tiles, _div_up(tiles, splits))
        padded_keys = tiles * key_tile if sparse_flash or mixed else align_up(original, _CUBE_M_ALIGN) + align_up(compressed, _CUBE_M_ALIGN)
        real_keys = original + compressed
        total_real_keys += real_keys
        useful_qk += 2 * heads * real_keys * qk_width
        useful_pv += 2 * heads * real_keys * value_width
        qk += 2 * issued_heads * padded_keys * qk_columns
        pv += 2 * issued_heads * padded_keys * value_columns
        # L1→L0 transfers the Q/K and S/V rectangles. The SV kernel retains
        # the S panel in L0A while it walks the output columns.
        qk_l0a += issued_heads * tiles * qk_columns
        qk_l0b += groups * padded_keys * qk_columns
        pv_l0a += issued_heads * padded_keys
        pv_l0b += groups * value_columns * padded_keys
        if sparse_flash:
            score += issued_heads * padded_keys * _FP32_BYTES
            # The unconditional L0C→UB copy is the final drain of each split.
            # Earlier copies depend on observed changes in the softmax maximum.
            value += issued_heads * value_columns * _FP32_BYTES * splits
        else:
            score += align_up(heads, 2) * align_up(padded_keys, _CUBE_M_ALIGN) * _FP32_BYTES
            value += align_up(heads, 2) * align_up(value_width, _CUBE_M_ALIGN) * _FP32_BYTES * tiles
        if arch35 and (is_qsfa or mixed or is_smla):
            p_ub_l1 += ceil(issued_heads * padded_keys * operand_bytes)
        if not arch35 and (is_qsfa or mixed or is_smla) and tiles > 1:
            vec2_state_bytes += heads * value_width * _FP32_BYTES * (tiles - 1)
        if sparse_flash:
            softmax += heads * (5 * padded_keys + 4 * tiles)
            update += heads * value_width * splits
        elif sparse:
            score_ops, value_ops = online_attention_ops(heads * real_keys, heads * tiles, heads * splits, value_width)
            softmax += score_ops
            update += value_ops
        else:
            softmax += heads * (8 * real_keys + 26 * splits + 32 * (tiles - splits))
            update += heads * value_width * _SOFTMAX_UPDATE_OPS * tiles
        if paged.has_sinks:
            softmax += heads * 4
        if splits > 1:
            partial += _FP32_BYTES * heads * (value_width + 2) * (splits - paged.atomic_split_decode)
            merge_rows += heads
            # Per join: max, two differences and exps, weighted sum and weighted output.
            merge_ops += heads * (splits - 1) * (_SPLIT_MERGE_LSE_OPS + _SPLIT_MERGE_VALUE_OPS * value_width)
        if not selections:
            if indexed_original or spec.variant == LeafVariant.DSA_SPARSE_MLA.value or abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS or is_qsfa:
                entries += real_keys
            elif (mixed or is_smla) and compressed and (paged.selected_tokens.present or paged.cmp_ratio < _CFA_UNINDEXED_MIN_RATIO):
                entries += compressed
        row_ops, tq4_rows = _bank_traffic(
            policy, request, start, original, compressed, original_slots, compressed_slots, selections, banks,
        )
        dequant += row_ops
        tq4_dequant_rows += tq4_rows
    return _Work(useful_qk, useful_pv, qk, pv, softmax, update,
                 ceil(qk_l0a * operand_bytes), ceil(qk_l0b * operand_bytes),
                 ceil(pv_l0a * operand_bytes), ceil(pv_l0b * operand_bytes),
                 score, value, tuple(banks), dequant, entries, partial, qb_tiles,
                 split_groups, max_split_tiles, merge_rows, merge_ops,
                 total_real_keys, tq4_dequant_rows, p_ub_l1, active_query_rows,
                 vec2_state_bytes, key_tile, is_split_g, qk_width, value_width, tuple(sparse_rows))


def _traffic(die: int, direction: Literal["read", "write"], logical: int, aligned: int, sector: int,
             pipe: PipeName, *, hits: int = 0, operand_port: Slot[PortName] = EMPTY_SLOT,
             dram_service_bytes: int | None = None, l2_bypass: bool = False) -> DirectionalHbmAccess:
    miss = aligned - hits
    dram = float(miss if dram_service_bytes is None else max(miss, dram_service_bytes))
    return DirectionalHbmAccess(die, direction, logical, aligned, hits, miss, sector, dram, pipe,
                                l2_bypass=l2_bypass, operand_port=operand_port)


def mla_operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


OperandParts = tuple[tuple[int, Slot[PortName]], ...]


@dataclass(frozen=True, slots=True)
class MlaOperandPorts:
    inputs: tuple[TensorPortContract, ...]
    outputs: tuple[TensorPortContract, ...]
    gathered_query: bool

    def query_parts(self, size: int, rope_bytes: int) -> OperandParts:
        if self.gathered_query:
            return ((size, EMPTY_SLOT),)
        query = mla_operand_port(self.inputs, "query", "q", "query_nope", "q_nope")
        rope = mla_operand_port(self.inputs, "query_rope", "q_rope", "q_pe")
        return ((size - rope_bytes, query), (rope_bytes, rope)) if rope.present else ((size, query),)

    def cache_planes(self, latent_bytes: int, rope_bytes: int) -> OperandParts:
        packed = mla_operand_port(self.inputs, "kv_cache", "latent_cache")
        latent = mla_operand_port(self.inputs, "kv_latent", "kv_cache", "latent_cache", "key", "k")
        rope = mla_operand_port(self.inputs, "key_rope", "k_rope", "k_pe", "kr_cache")
        return (latent_bytes, latent), (rope_bytes, rope if rope.present else packed)

    def cache_parts(self, size: int, rope_bytes: int) -> OperandParts:
        parts = self.cache_planes(size - rope_bytes, rope_bytes)
        # A generic key declaration can describe the combined cache operand.
        if parts[1][1].present:
            return parts
        return ((size, parts[0][1]),)

    def output_parts(self, payload: int, lse_bytes: int) -> OperandParts:
        output = mla_operand_port(self.outputs, "output", "attention_out", "out", "y")
        lse = mla_operand_port(self.outputs, "softmax_lse", "lse")
        return (payload, output), (lse_bytes, lse)


def contiguous_mla_traffic(
    die: int, direction: Literal["read", "write"], parts: OperandParts,
    sector: int, pipe: PipeName, *, cached: bool = False,
) -> tuple[DirectionalHbmAccess, ...]:
    totals: dict[Slot[PortName], int] = {}
    for size, port in parts:
        totals[port] = totals.get(port, 0) + size
    accesses = []
    for port, size in totals.items():
        if size:
            aligned = align_up(size, sector)
            accesses.append(_traffic(die, direction, size, aligned, sector, pipe,
                                     hits=aligned if cached else 0, operand_port=port))
    return tuple(accesses)


def mla_stage_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    cube: defaultdict[ComputePrecision, float] = defaultdict(float)
    vector: defaultdict[ComputePrecision, float] = defaultdict(float)
    for stage in stages:
        for dtype, amount in stage.work.aic_flops:
            cube[dtype] += amount
        for dtype, amount in stage.work.aiv_ops_by_dtype:
            vector[dtype] += amount
    access = tuple(access for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()), aiv_ops=sum(vector.values()), aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
        mte2_aic_bytes=sum(a.aligned_bytes for a in access if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in access if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(stage.work.mte3_bytes for stage in stages) + sum(a.aligned_bytes for a in access if a.copy_pipe == "mte3"),
        fixpipe_bytes=sum(stage.work.fixpipe_bytes for stage in stages),
        hbm_read_bytes=sum(a.dram_service_bytes for a in access if a.direction == "read"),
        hbm_write_bytes=sum(a.dram_service_bytes for a in access if a.direction == "write"),
        l2_bytes=sum(a.hit_bytes for a in access), extended=tuple(term for s in stages for term in s.work.extended),
    )


def _matrix_caps(hw: ResolvedHardwareEnv, l0a: int, l0b: int, aics: float) -> tuple[PipeCapTerm, ...]:
    a_band = hw.primitive_band("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic")
    b_band = hw.primitive_band("P02_load_data", "l1_to_l0b_bytes_per_s_per_aic")
    fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic"
                                 if uses_arch35_mla_datapath(hw) else "fixpipe_out_bytes_per_s_per_aic")
    caps: tuple[PipeCapTerm, ...] = ()
    if l0a + l0b and a_band.found and b_band.found and a_band.value and b_band.value:
        a_rate, b_rate = a_band.value, b_band.value
        per_core = (l0a + l0b) / (l0a / a_rate + l0b / b_rate)
        caps += (PipeCapTerm("mte1", per_core * aics / 1_000, rate_scope="chip_total"),)
    if fix_rate.found and fix_rate.value:
        caps += (PipeCapTerm("fixpipe", fix_rate.value * aics / 1_000, rate_scope="chip_total"),)
    return caps


def tile_stage_share(stage: LeafStageSpec, tiles: int, *, tail: bool) -> LeafStageSpec:
    """Divide the owner cohort into tile steps and preserve sector traffic at the tail."""
    @overload
    def share(amount: int) -> int: ...

    @overload
    def share(amount: float) -> float: ...

    def share(amount: int | float) -> int | float:
        base = amount // tiles
        return amount - base * (tiles - 1) if tail else base

    accesses = []
    for access in stage.hbm_accesses:
        sector = access.sector_bytes
        hits, misses = (share(amount // sector) * sector for amount in (access.hit_bytes, access.miss_bytes))
        aligned = hits + misses
        if aligned:
            # Every slot can contain page padding. Apportion useful bytes
            # by assigned sectors so the drain never gets a negative payload.
            regular = (access.hit_bytes // sector // tiles + access.miss_bytes // sector // tiles) * sector
            # Round payload up only if the drain has no space for its residue.
            padding = access.aligned_bytes - access.logical_bytes
            useful = max(regular * access.logical_bytes // access.aligned_bytes,
                         regular - padding // (tiles - 1)) if tiles > 1 else access.logical_bytes
            logical = access.logical_bytes - useful * (tiles - 1) if tail else useful
            dram = access.dram_service_bytes * misses / access.miss_bytes if access.miss_bytes else 0.0
            accesses.append(replace(access, logical_bytes=logical, aligned_bytes=aligned,
                                    hit_bytes=hits, miss_bytes=misses, dram_service_bytes=dram))
    work = stage.work
    return replace(stage, hbm_accesses=tuple(accesses), latency_ms=stage.latency_ms / tiles,
                   work=ResourceWorkTerms(
                       aic_flops=tuple((dtype, share(amount)) for dtype, amount in work.aic_flops),
                       aiv_ops_by_dtype=tuple((dtype, share(amount)) for dtype, amount in work.aiv_ops_by_dtype),
                       mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                       fixpipe_bytes=share(work.fixpipe_bytes),
                       extended=tuple(replace(term, amount=share(term.amount)) for term in work.extended),
                       hbm_read_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == "read"),
                       hbm_write_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == "write")))


def _flash_pipeline(
    body_stages: tuple[LeafStageSpec, ...],
    epilogue_stages: tuple[LeafStageSpec, ...],
    depth: int,
    input_accesses: int,
    *,
    sparse: bool,
) -> tuple[TileWaveSpec, ...]:
    fetch = body_stages[0]
    inputs = replace(fetch, stage_id="inputs", work=ResourceWorkTerms(), hbm_accesses=fetch.hbm_accesses[:input_accesses])
    fetch_kv = replace(fetch, hbm_accesses=fetch.hbm_accesses[input_accesses:])
    body: tuple[LeafStageSpec, ...]
    drain: tuple[LeafStageSpec, ...]
    if sparse:
        # The sparse kernel keeps the accumulator in L0C and publishes its
        # unconditional PV result at the end of the selection.
        pv, update = body_stages[-2], body_stages[-1]
        publish = replace(pv, stage_id="pv_publish", work=ResourceWorkTerms(fixpipe_bytes=pv.work.fixpipe_bytes))
        pv_body = replace(pv, work=replace(pv.work, fixpipe_bytes=0))
        body = (fetch_kv, *body_stages[1:-2], pv_body)
        drain = (publish, update, *epilogue_stages)
    else:
        body = (fetch_kv, *body_stages[1:])
        drain = epilogue_stages
    edges = tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(body))
    # The AIC issues QK ahead of the previous PV. Each AIV advances the online
    # state in order, while the next KV tile can refill a separate L1 slot.
    edges += (SyncEdge("pv", "qk", "loop_lag", iteration_lag=_FLASH_KV_LOOKAHEAD),)
    if not sparse:
        edges += (SyncEdge("update", "softmax", "loop_lag", iteration_lag=_FLASH_KV_LOOKAHEAD),)
    slots = _SPARSE_FLASH_L1_KV_SLOTS if sparse else _CANN_FLASH_L1_KV_SLOTS
    phases = (
        WavePhaseSpec("tile_inputs", (inputs,)),
        WavePhaseSpec("kv_tiles", tuple(tile_stage_share(stage, depth, tail=False) for stage in body),
                      edges, repeat_count=depth - 1),
        WavePhaseSpec("kv_tail", tuple(tile_stage_share(stage, depth, tail=True) for stage in body), edges),
    )
    drain_edges = tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(drain))
    return (TileWaveSpec(0, (0,), phases, drain_phase=Slot.of(WavePhaseSpec("output", drain, drain_edges, is_drain=True)),
                         slots_depth=slots),)


@dataclass(frozen=True, slots=True)
class _PagedLaunch:
    """Validated ABI, tile geometry and base work across the active query rows."""

    op: PhysicalKernelOp
    hw: ResolvedHardwareEnv
    abi: str
    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    arch: DieMicroarchSpec
    arch35: bool
    binding: ResolvedAbiCapability
    cache: _CacheRows
    die: int
    dispatch: Dispatch | None
    is_qsfa: bool
    is_smla: bool
    mixed: bool
    mla: MlaParams
    mx: MlaMxCache | None
    paged: PagedAttentionParams
    pairs: int
    peak: float
    precision: ComputePrecision
    sector: int
    spec: AttentionKernelSpec
    stock_flash: bool
    stream: StreamOverlapContract
    work: _Work


def _paged_launch(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _PagedLaunch | LeafExecutionProgram:
    binding = op.validate_executable_abi()
    abi = _implementation(binding, hw.soc_arch)
    spec = op.spec
    if spec.kind != PhysicalFamily.ATTENTION.value or not spec.paged.present or not spec.mla.present:
        raise ValueError("paged_mla_requires_paged_attention_spec")
    paged, mla = spec.paged.value, spec.mla.value
    if not hw.microarch.present:
        raise ValueError("paged_mla_requires_microarchitecture")
    arch = hw.microarch.value
    if min(paged.page_size, paged.kv_splits, paged.cmp_ratio, spec.num_q_heads, mla.kv_lora_rank) < 1:
        raise ValueError("paged_mla_invalid_geometry")
    if paged.selection_lists and len(paged.selection_lists) != spec.query_tokens:
        raise ValueError("paged_mla_selection_count_mismatch")
    if abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS and (
        not (paged.selected_tokens.present or paged.selection_lists)
        or _dtype(spec.kv_dtype) not in {DTypeCode.BF16, DTypeCode.FP16}
        or _dtype(spec.query_dtype) not in {DTypeCode.BF16, DTypeCode.FP16}
    ):
        raise ValueError("paged_mla_sparse_attention_requires_float_selection_geometry")
    arch35 = uses_arch35_mla_datapath(hw)
    a3_mqsmla_supported = (
        abi == NativeImplementation.CANN_MIXED_QUANT_SPARSE_FLASH_MLA.value
        and (spec.fa_quant_mode == QuantizedAttention.TURBOQUANT_V4.value or _dtype(spec.kv_dtype) == DTypeCode.INT8)
    )
    if abi in _SPARSE_FLASH | _DENSE_FLASH | _MIXED_SPARSE and not a3_mqsmla_supported and not arch35:
        raise ValueError(f"paged_mla_a5_implementation_required:{abi}")
    if abi in _SPARSE_FLASH and (mla.kv_lora_rank != _MLA_LATENT_HEAD_DIM or spec.num_kv_heads != 1):
        raise ValueError("flash_mla_sparse_geometry_unsupported")
    if abi == _SPARSE_PREFILL and _dtype(spec.kv_dtype) not in {DTypeCode.BF16, DTypeCode.FP16}:
        raise ValueError("flash_mla_sparse_prefill_requires_16bit_kv")
    if abi in _SPARSE_FLASH and spec.kv_dtype in _FP4 and (
            not spec.flash_mla_ub.present or spec.flash_mla_ub.value.bytes_per_aiv < _FLASH_MXFP4_MIN_UB_BYTES):
        raise ValueError("flash_mla_fp4_requires_pinned_ub_allocation")
    if abi == NativeImplementation.PAGED_MLA_QFA.value:
        return paged_mla_qfa_program(op, hw, spec)
    if spec.fa_quant_mode == QuantizedAttention.MXFP8_QFA.value:
        raise ModelingError("paged_mla_qfa_requires_quant_flash_attention")
    precision = _cache_precision(spec, abi, hw)
    peak = hw.native_cube_peak_tflops(precision)
    mx = mla_mx_cache(spec, op.input_ports, arch35=arch35) if abi in _PAGED_FIA else None
    if mx and (paged.selected_tokens.present or paged.selection_lists):
        raise ModelingError("paged_mla_mx_selection_requires_sparse_kernel")
    cache = (_CacheRows(mx.latent + mx.rope, 0, 0, mx.latent + mx.rope, primary_dequant_width=mx.latent + mx.rope)
             if mx else _cache_rows(spec, mla, op))
    sector = arch.l2_sector_bytes
    burst = arch.hbm_burst_granule_bytes
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    pairs = min(len(aics), max(1, len(aivs) // 2))
    dispatch = None
    if (abi == NativeImplementation.PAGED_MLA_ATTENTION.value and paged.source_split_core
            and spec.phase == AnalysisPhase.DECODE.value and spec.sequences):
        contexts = tuple(kv - q for q, kv in spec.sequences)
        dispatch = Dispatch.parse(source_dispatch(contexts, spec.num_q_heads, pairs), contexts, spec.num_q_heads)
    work = _measure(spec, paged, mla, cache, abi, sector, precision, dispatch, arch35=arch35, burst=burst)
    die = op.occurrence_key[2]
    is_qsfa = abi in _QSFA_ABIS
    mixed = abi in _MIXED_SPARSE
    is_smla = abi == NativeImplementation.SPARSE_FLASH_MLA.value
    stock_flash = abi in _DENSE_FLASH
    return _PagedLaunch(
        op=op, hw=hw, abi=abi, aics=aics, aivs=aivs, arch=arch, arch35=arch35, binding=binding,
        cache=cache, die=die, dispatch=dispatch, is_qsfa=is_qsfa, is_smla=is_smla, mixed=mixed, mla=mla,
        mx=mx, paged=paged, pairs=pairs, peak=peak, precision=precision, sector=sector, spec=spec,
        stock_flash=stock_flash, stream=stream, work=work,
    )


@dataclass(frozen=True, slots=True)
class _PagedOperands:
    """Physical query, scale, table, index and output transfers for this call."""

    auxiliary: int
    heads: int
    index_parts: OperandParts
    output_parts: OperandParts
    paged_rows: tuple[tuple[int, int, int, int, int], ...]
    partial: int
    q_bytes: int
    query_parts: OperandParts
    scale_parts: OperandParts
    table_parts: OperandParts


def _paged_operands(launch: _PagedLaunch) -> _PagedOperands:
    op, hw, abi = launch.op, launch.hw, launch.abi
    cache, mla, paged = launch.cache, launch.mla, launch.paged
    precision, spec, work = launch.precision, launch.spec, launch.work
    heads = (work.active_query_rows if paged.selection_lists else spec.query_tokens) * spec.num_q_heads if work.qb_tiles else 0
    q_width = work.qk_width
    q_bytes = ceil(heads * q_width * dtype_bytes(precision))
    query_names = {PhysicalPort.Q.value, PhysicalPort.QUERY.value, OperandName.QUERY_NOPE.value, OperandName.Q_NOPE.value}
    rope_names = {OperandName.QUERY_ROPE.value, OperandName.Q_ROPE.value, OperandName.Q_PE.value}
    query_port = next((port for port in op.input_ports if port.port_name in query_names), None)
    query_rope = next((port for port in op.input_ports if port.port_name in rope_names), None)
    query_parts: tuple[tuple[int, Slot[PortName]], ...] = ((q_bytes, EMPTY_SLOT),)
    if heads and query_port is not None:
        query_parts = (() if query_port.onchip_ub_resident else
                       ((query_port.physical_bytes + query_port.scale_bytes, Slot.of(PortName(query_port.port_name))),))
    # Stock FlashMLA folds RoPE into Q and sparse FlashMLA prices latent Q.
    if heads and query_rope is not None and abi not in _DENSE_FLASH | _SPARSE_MLA_512_ABIS:
        if query_port is None:
            rope_bytes = ceil(heads * mla.qk_rope_head_dim * dtype_bytes(precision))
            query_parts = ((q_bytes - rope_bytes, EMPTY_SLOT),)
        if not query_rope.onchip_ub_resident:
            query_parts += ((query_rope.physical_bytes + query_rope.scale_bytes,
                             Slot.of(PortName(query_rope.port_name))),)
    index_ports = tuple(port for port in op.input_ports if port.port_name in _INDEX_PORTS)
    index_parts: tuple[tuple[int, Slot[PortName]], ...] = (
        tuple((_index_bytes(port, hw), Slot.of(PortName(port.port_name))) for port in index_ports
              if not port.onchip_ub_resident) if index_ports else ((_PAGE_INDEX_BYTES * work.gather_entries, EMPTY_SLOT),)
    )
    table_parts: OperandParts = ()
    if heads and not work.sparse_rows:
        table_port = mla_operand_port(op.input_ports, "block_table", "page_table")
        map_port = mla_operand_port(op.input_ports, "bank_page_map")
        bank_tables = (
            mla_operand_port(op.input_ports, "ori_block_table", "bank_page_map"),
            mla_operand_port(op.input_ports, "cmp_block_table", "bank_page_map"),
        )
        table_parts = (
            (_PAGE_INDEX_BYTES * sum(map(len, paged.block_table)), table_port),
            *((_PAGE_INDEX_BYTES * len(pages), bank_tables[bank] if bank < len(bank_tables) else map_port)
              for bank, pages in enumerate(paged.bank_page_map)),
        )
    paged_rows = tuple(mla_query_rows(spec, paged)) if heads and abi in _PAGED_FIA else ()
    if paged_rows and not (work.sparse_rows or paged.block_table or paged.bank_page_map):
        touched = sum(_div_up(start + keys, paged.page_size) - start // paged.page_size
                      for _, _, start, keys, _ in paged_rows if keys)
        table_parts = ((_PAGE_INDEX_BYTES * touched, mla_operand_port(op.input_ports, "block_table", "page_table")),)
    scale_parts = tuple(
        (port.physical_bytes, Slot.of(PortName(port.port_name)))
        for port in op.input_ports if port.port_name in _STATIC_SCALE_PORTS and not port.onchip_ub_resident
    ) if heads and not launch.mx else ()
    auxiliary = (cache.auxiliary if heads else 0) - sum(size for size, _ in scale_parts)
    output_heads = spec.query_tokens * spec.num_q_heads if paged.selection_lists else heads
    output = ceil(output_heads * (mla.kv_lora_rank * dtype_bytes(_dtype(spec.output_dtype)) + _FP32_BYTES * spec.return_lse))
    output_parts: tuple[tuple[int, Slot[PortName]], ...] = (
        tuple((port.physical_bytes + port.scale_bytes, Slot.of(PortName(port.port_name)))
              for port in op.output_ports if not port.onchip_ub_resident)
        if op.output_ports else ((output, EMPTY_SLOT),)
    )
    partial = work.partial_bytes
    return _PagedOperands(
        auxiliary=auxiliary, heads=heads, index_parts=index_parts, output_parts=output_parts,
        paged_rows=paged_rows, partial=partial, q_bytes=q_bytes, query_parts=query_parts,
        scale_parts=scale_parts, table_parts=table_parts,
    )


@dataclass(frozen=True, slots=True)
class _PagedPlacement:
    """AIC and AIV ownership with sparse gather service and cross-core barriers."""

    active_aics: tuple[int, ...]
    active_aivs: tuple[int, ...]
    caps: tuple[PipeCapTerm, ...]
    cube_placement: tuple[PipePlacement, ...]
    gather_pipe: PipeName
    handoff: float
    handoff_waves: int
    local_flash: bool
    mode0_ns: float
    owners: tuple[int, ...]
    paired_ns: float
    schedule: FiaSchedule | None
    tq4_barrier_ms: float
    used_aics: int
    vector_placement: tuple[PipePlacement, ...]


def _paged_placement(launch: _PagedLaunch, operands: _PagedOperands) -> _PagedPlacement:
    hw, abi, aics = launch.hw, launch.abi, launch.aics
    aivs, arch, cache = launch.aivs, launch.arch, launch.cache
    dispatch, is_qsfa, is_smla = launch.dispatch, launch.is_qsfa, launch.is_smla
    mixed, paged, pairs = launch.mixed, launch.paged, launch.pairs
    spec, work = launch.spec, launch.work
    paged_rows = operands.paged_rows
    if dispatch:
        used_aics = len(dispatch.owners)
    elif is_qsfa:
        # ERR-2: QSFA/V2/Vllm never splits S2; A3 uses min(T_q, aic) and
        # A5 doubles active AICs to min(2*T_q, 32) only when G > 64 (IS_SPLIT_G).
        g_mult = _SPLIT_G_PAIR_SIZE if work.is_split_g else 1
        used_aics = max(1, min(work.active_query_rows * g_mult, pairs))
    else:
        used_aics = max(1, min(work.split_groups, pairs))
    schedule = None
    if work.sparse_rows:
        schedule = sparse_bank_schedule(
            work.sparse_rows, heads=spec.num_q_heads, s2=work.key_tile, owners=used_aics,
            full_panels=mixed or abi in _SPARSE_FLASH, m_align=_SPARSE_FLASH_M_ALIGN if abi in _SPARSE_FLASH else _CUBE_M_ALIGN,
        )
        used_aics = schedule.active
    elif work.total_real_keys and paged_rows and not (paged.selection_lists or paged.selected_tokens.present):
        blocks = tuple(sum(size for _, _, size in spans) for spans in dispatch.owners) if dispatch else ()
        schedule = mla_paged_schedule(
            paged_rows, heads=spec.num_q_heads, head_tile=_ARCH35_QSFA_M_TILE, key_tile=work.key_tile,
            page=paged.page_size, owners=used_aics, core_blocks=blocks, splits=paged.kv_splits,
            reduction=_CUBE_M_ALIGN,
        )
        used_aics = schedule.active
    active_aics = aics[:used_aics]
    active_aivs = aivs[:2 * len(active_aics)]
    cube_pipes: tuple[PipeName, ...] = ("aic", "mte1", "fixpipe")
    cube_placement = tuple(PipePlacement(pipe, active_aics) for pipe in cube_pipes)
    vector_placement = (PipePlacement("aiv", active_aivs),)
    gather_pipe: PipeName = "mte2_aiv" if work.gather_entries or cache.dequant_width or abi in _SPARSE_FLASH else "mte2_aic"
    hbm_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")
    caps: tuple[PipeCapTerm, ...] = (
        (PipeCapTerm("hbm_r", hbm_rate.value / 1_000, rate_scope="chip_total"),) if hbm_rate.found else ()
    )
    owners = active_aivs if gather_pipe == TransferPipe.MTE2_AIV.value else active_aics
    copy_kind = "aiv" if gather_pipe == TransferPipe.MTE2_AIV.value else "aic"
    copy_rate = hw.primitive_band("P01_datacopy", f"mte2_{copy_kind}_hit_bytes_per_s_per_core")
    copy_bps = copy_rate.value_or(0.0) * len(owners)
    if work.gather_entries and work.sparse_rows:
        gather_row = cache.secondary if work.banks[1].logical else cache.primary
        random_gather = hw.gather_cold_bw(gather_row)
        if random_gather.found:
            gather_bps = random_gather.value * len(owners) / arch.aiv_count
            copy_bps = min(copy_bps, gather_bps) if copy_bps else gather_bps
    if schedule:
        cold = hw.cold_aic_hbm_bw(used_aics)
        if cold.found and gather_pipe == TransferPipe.MTE2_AIC.value:
            cap = min(cold.value, hbm_rate.value) if hbm_rate.found else cold.value
            caps = (PipeCapTerm("hbm_r", cap / 1_000),)
        copy_bps *= schedule.kv_lanes / used_aics
    if copy_bps:
        caps += (PipeCapTerm(gather_pipe, copy_bps / 1_000, rate_scope="chip_total"),)
    local_flash = abi in _SPARSE_FLASH | _DENSE_FLASH or (
        launch.arch35 and mixed and cache.secondary == _MQSMLA_DSL_CMP_SLOT_BYTES
        and schedule is not None and not work.is_split_g
    )
    use_mode4 = launch.arch35 and (local_flash or is_qsfa or mixed or is_smla)
    mode4_band = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns") if use_mode4 else None
    if mode4_band is not None and mode4_band.found:
        paired_ns = mode4_band.value
    else:
        paired_ns = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)
    mode0_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    handoff_waves = max(_div_up(work.qb_tiles, len(active_aics)), work.max_split_tiles)
    if schedule:
        handoff_waves = schedule.depth
    handoff = paired_ns * handoff_waves / _NS_PER_MS
    tq4_barrier_ms = 0.0
    if work.tq4_dequant_rows:
        pipe_v_ns = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)
        tq4_batches = _div_up(work.tq4_dequant_rows, _TQ4_DEQUANT_BATCH_ROWS)
        tq4_per_aiv = _div_up(tq4_batches, len(active_aivs))
        tq4_barrier_ms = tq4_per_aiv * _TQ4_PIPE_V_BARRIERS_PER_BATCH * pipe_v_ns / _NS_PER_MS
    return _PagedPlacement(
        active_aics=active_aics, active_aivs=active_aivs, caps=caps, cube_placement=cube_placement,
        gather_pipe=gather_pipe, handoff=handoff, handoff_waves=handoff_waves, local_flash=local_flash,
        mode0_ns=mode0_ns, owners=owners, paired_ns=paired_ns, schedule=schedule,
        tq4_barrier_ms=tq4_barrier_ms, used_aics=used_aics, vector_placement=vector_placement,
    )


@dataclass(frozen=True, slots=True)
class _PagedStages:
    """The fetch, QK, softmax, PV and update stages before workspace publication."""

    fetch_stage: LeafStageSpec
    inputs: tuple[DirectionalHbmAccess, ...]
    pv_stage: LeafStageSpec
    qk_stage: LeafStageSpec
    softmax_stage: LeafStageSpec
    update_stage: LeafStageSpec
    work: _Work


def _paged_stages(
    launch: _PagedLaunch, operands: _PagedOperands, placement: _PagedPlacement,
) -> _PagedStages:
    op, hw, arch = launch.op, launch.hw, launch.arch
    die, mx, paged = launch.die, launch.mx, launch.paged
    precision, sector, spec = launch.precision, launch.sector, launch.spec
    work = launch.work
    heads, query_parts = operands.heads, operands.query_parts
    active_aics, active_aivs, caps = placement.active_aics, placement.active_aivs, placement.caps
    cube_placement, handoff, owners = placement.cube_placement, placement.handoff, placement.owners
    paired_ns, schedule, used_aics = placement.paired_ns, placement.schedule, placement.used_aics
    vector_placement = placement.vector_placement
    sequences = spec.sequences or ((spec.query_tokens, paged.selected_tokens.value_or(0)),)
    max_s1 = max((q for q, _ in sequences), default=spec.query_tokens)
    l2_cache_off = launch.stock_flash and (spec.num_q_heads * max_s1 <= _ARCH35_FLASH_MLA_L2_OFF_M_LIMIT)
    inputs = contiguous_mla_traffic(
        die, "read", (*query_parts, *operands.table_parts, *operands.scale_parts, (operands.auxiliary, EMPTY_SLOT)),
        sector, "mte2_aic",
    )
    inputs += contiguous_mla_traffic(die, "read", operands.index_parts, sector, "mte2_aiv" if work.gather_entries else "mte2_aic")
    if work.sparse_rows:
        inputs += mla_sparse_metadata(hw, die, op.input_ports, paged, work.sparse_rows, indexed=bool(work.gather_entries))
    reads = inputs
    if schedule and schedule.split_rows:
        # Q is consumed once per owner. The first copy is already in inputs.
        replicas = tuple((_div_up(size * schedule.split_rows, heads), port) for size, port in query_parts)
        fits = operands.q_bytes <= arch.l2_bytes * arch.l2_effective_fraction
        reads += contiguous_mla_traffic(die, "read", replicas, sector, "mte2_aic", cached=fits)
    if mx:
        groups = _div_up(spec.num_q_heads, _ARCH35_QSFA_M_TILE)
        spans = tuple((start, keys, groups) for _, _, start, keys, _ in operands.paged_rows if keys)
        reads += mx.reads(spans, die, arch, paged.page_size)
        work = replace(work, dequant_ops=mx.dequant_ops(work.total_real_keys * groups))
        if schedule:
            caps += mla_vector_caps(hw, schedule.kv_lanes * len(active_aivs) / used_aics)
    elif not launch.cache.resident:
        bank_ports = (
            mla_operand_port(op.input_ports, "ori_kv", "kv_cache", "latent_cache", "kv_latent", "key"),
            mla_operand_port(op.input_ports, "cmp_kv"),
        )
        reads += tuple(
            _traffic(
                die, "read", bank.logical, bank.aligned, sector, placement.gather_pipe,
                hits=bank.hits, operand_port=port,
                dram_service_bytes=bank.dram_service or None, l2_bypass=l2_cache_off,
            )
            for bank, port in zip(work.banks, bank_ports, strict=True) if bank.logical
        )
    fetch_stage = LeafStageSpec(
        "fetch", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.dequant_ops),)),
        caps=caps, placement=(*vector_placement, PipePlacement(placement.gather_pipe, owners),
                              *((PipePlacement("mte2_aic", active_aics),) if placement.gather_pipe == TransferPipe.MTE2_AIV.value else ())),
        hbm_accesses=reads, latency_ms=placement.tq4_barrier_ms,
    )
    fetch_stage = mla_gather_control(fetch_stage, arch, active_aivs, work.gather_entries, work.total_real_keys,
                                     paged=spec.kv_layout.startswith("PA_"))
    qk_stage = LeafStageSpec(
        "qk", ResourceWorkTerms(aic_flops=((precision, work.qk),),
                                mte1_bytes=work.qk_l0a + work.qk_l0b,
                                fixpipe_bytes=work.score_fixpipe),
        caps=_matrix_caps(hw, work.qk_l0a, work.qk_l0b, schedule.qk_lanes if schedule else len(active_aics)),
        placement=cube_placement,
    )
    softmax_stage = LeafStageSpec(
        "softmax", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.softmax),)),
        latency_ms=handoff, placement=vector_placement, stage_role=StageRole.PAIRED_VECTOR,
    )
    pv_stage = LeafStageSpec(
        "pv", ResourceWorkTerms(aic_flops=((precision, work.pv),),
                                mte1_bytes=work.pv_l0a + work.pv_l0b,
                                fixpipe_bytes=work.value_fixpipe),
        caps=_matrix_caps(hw, work.pv_l0a, work.pv_l0b, schedule.pv_lanes if schedule else len(active_aics)),
        placement=cube_placement,
    )
    update_stage = LeafStageSpec(
        "update", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.update),)),
        latency_ms=paired_ns / _NS_PER_MS if launch.abi in _SPARSE_FLASH else handoff,
        placement=vector_placement, stage_role=StageRole.PAIRED_VECTOR,
    )
    if schedule:
        qk_stage = replace(qk_stage, caps=(*qk_stage.caps, PipeCapTerm("aic", schedule.qk_lanes / arch.aic_count)))
        pv_stage = replace(pv_stage, caps=(*pv_stage.caps, PipeCapTerm("aic", schedule.pv_lanes / arch.aic_count)))
        exp_ops = spec.num_q_heads * (work.total_real_keys + sum(r.tiles - r.splits for r in work.sparse_rows))
        soft_caps = (mla_softmax_caps(hw, schedule.score_lanes, work.softmax, exp_ops) if work.sparse_rows
                     else mla_vector_caps(hw, schedule.score_lanes))
        softmax_stage = replace(softmax_stage, caps=soft_caps)
        update_stage = replace(update_stage, caps=mla_vector_caps(hw, schedule.update_lanes))
    return _PagedStages(
        fetch_stage=fetch_stage, inputs=inputs, pv_stage=pv_stage, qk_stage=qk_stage,
        softmax_stage=softmax_stage, update_stage=update_stage, work=work,
    )


@dataclass(frozen=True, slots=True)
class _PublishedKV:
    """Materialized workspace slots and their effects on paired pipeline stages."""

    stages: _PagedStages
    publish_kv_stages: tuple[LeafStageSpec, ...]
    workspace_extra_bytes: int


def _arch22_workspace(
    launch: _PagedLaunch, placement: _PagedPlacement, stages: _PagedStages, *,
    inputs_live: int, effective_l2: float, elem_int: int, kv_pub_bytes: int,
) -> _PublishedKV:
    publish_kv_stages: tuple[LeafStageSpec, ...] = ()
    die, sector, spec = launch.die, launch.sector, launch.spec
    active_aics, active_aivs = placement.active_aics, placement.active_aivs
    fetch_stage, pv_stage, qk_stage = stages.fetch_stage, stages.pv_stage, stages.qk_stage
    softmax_stage, update_stage, work = stages.softmax_stage, stages.update_stage, stages.work
    # Arch22 (A3) has no direct L0C->UB or UB->L1 path: all 5 C<->V buffers
    # (mm1ResGm, vec1ResGm, mm2ResGm, vec2ResGm, kvMergeGm) stage via GM workspace
    # (4.0 MiB/AIC = 96 MiB on 24-AIC A3 at G=128) and spill to HBM when exceeding L2.
    m_align = align_up(spec.num_q_heads, _CUBE_M_ALIGN)
    dv_align = align_up(work.value_width, _ARCH22_WS_DIM_ALIGN)
    kv_merge_slots = _ARCH22_MQSMLA_KV_MERGE_SLOTS if launch.mixed else _ARCH22_QSFA_KV_MERGE_SLOTS
    ws_per_aic = (
        _ARCH22_WS_PRELOAD_SLOTS * m_align * work.key_tile * (_FP32_BYTES + elem_int)
        + _ARCH22_WS_PRELOAD_SLOTS * m_align * dv_align * (_FP32_BYTES + _FP32_BYTES)
        + kv_merge_slots * work.key_tile * work.qk_width * elem_int
    )
    workspace_extra_bytes = ws_per_aic * len(launch.aics)
    ws_active = ws_per_aic * len(active_aics)
    ws_resident = bool(launch.hw.l2_service_bytes_per_s) and (ws_active + inputs_live <= effective_l2)

    def _ws_access(direction: Literal["read", "write"], size: int, pipe: PipeName) -> DirectionalHbmAccess:
        aligned = align_up(size, sector)
        return _traffic(die, direction, size, aligned, sector, pipe, hits=aligned if ws_resident else 0)

    if kv_pub_bytes:
        fetch_stage = replace(
            fetch_stage,
            placement=(*fetch_stage.placement, PipePlacement("mte3", active_aivs)),
            hbm_accesses=(*fetch_stage.hbm_accesses, _ws_access("write", kv_pub_bytes, "mte3")),
        )
        qk_stage = replace(
            qk_stage,
            hbm_accesses=(*qk_stage.hbm_accesses, _ws_access("read", kv_pub_bytes, "mte2_aic")),
            placement=(*qk_stage.placement, PipePlacement("mte2_aic", active_aics)),
        )
    if work.score_fixpipe:
        p_gm_bytes = ceil(work.score_fixpipe * dtype_bytes(launch.precision) / _FP32_BYTES)
        qk_stage = replace(
            qk_stage,
            hbm_accesses=(*qk_stage.hbm_accesses, _ws_access("write", work.score_fixpipe, "fixpipe")),
        )
        softmax_stage = replace(
            softmax_stage,
            placement=(
                *softmax_stage.placement,
                PipePlacement("mte2_aiv", active_aivs),
                PipePlacement("mte3", active_aivs),
            ),
            hbm_accesses=(
                _ws_access("read", work.score_fixpipe, "mte2_aiv"),
                _ws_access("write", p_gm_bytes, "mte3"),
            ),
        )
        pv_stage = replace(
            pv_stage,
            placement=(*pv_stage.placement, PipePlacement("mte2_aic", active_aics)),
            hbm_accesses=(*pv_stage.hbm_accesses, _ws_access("read", p_gm_bytes, "mte2_aic")),
        )
    if work.value_fixpipe:
        pv_stage = replace(
            pv_stage,
            hbm_accesses=(*pv_stage.hbm_accesses, _ws_access("write", work.value_fixpipe, "fixpipe")),
        )
        upd_accesses: tuple[DirectionalHbmAccess, ...] = (_ws_access("read", work.value_fixpipe, "mte2_aiv"),)
        upd_placement: tuple[PipePlacement, ...] = (*update_stage.placement, PipePlacement("mte2_aiv", active_aivs))
        if work.vec2_state_bytes:
            upd_accesses += (
                _ws_access("write", work.vec2_state_bytes, "mte3"),
                _ws_access("read", work.vec2_state_bytes, "mte2_aiv"),
            )
            upd_placement += (PipePlacement("mte3", active_aivs),)
        update_stage = replace(update_stage, placement=upd_placement, hbm_accesses=upd_accesses)
    return _PublishedKV(
        _PagedStages(
            inputs=stages.inputs, work=work, fetch_stage=fetch_stage, qk_stage=qk_stage,
            softmax_stage=softmax_stage, pv_stage=pv_stage, update_stage=update_stage,
        ),
        publish_kv_stages, workspace_extra_bytes,
    )


def _publish_cache(
    launch: _PagedLaunch, operands: _PagedOperands, placement: _PagedPlacement, stages: _PagedStages,
) -> _PublishedKV:
    pv_stage, softmax_stage, update_stage = stages.pv_stage, stages.softmax_stage, stages.update_stage
    hw, abi, arch = launch.hw, launch.abi, launch.arch
    arch35, die, is_qsfa = launch.arch35, launch.die, launch.is_qsfa
    precision, sector, spec = launch.precision, launch.sector, launch.spec
    active_aics, active_aivs, handoff = placement.active_aics, placement.active_aivs, placement.handoff
    handoff_waves, mode0_ns = placement.handoff_waves, placement.mode0_ns
    fetch_stage, qk_stage, work = stages.fetch_stage, stages.qk_stage, stages.work
    publish_kv_stages: tuple[LeafStageSpec, ...] = ()
    workspace_extra_bytes = 0
    effective_l2 = arch.l2_bytes * arch.l2_effective_fraction
    inputs_live = sum(bank.aligned for bank in work.banks) + operands.q_bytes
    elem_int = ceil(dtype_bytes(precision))
    kv_pub_bytes = ceil(work.total_real_keys * work.qk_width * dtype_bytes(precision))
    if launch.mixed and placement.local_flash:
        # MqsmlaKernel._vec0_body publishes dequantized KV to a three-slot
        # cross-core L1 ring. QK and PV consume the same slot before reuse.
        publish_kv_stages = (LeafStageSpec(
            "publish_kv", ResourceWorkTerms(mte3_bytes=kv_pub_bytes),
            placement=(PipePlacement("mte3", active_aivs),), latency_ms=handoff,
        ),)
    elif launch.mx and placement.schedule:
        publish_kv_stages = (LeafStageSpec(
            "publish_kv", ResourceWorkTerms(mte3_bytes=kv_pub_bytes * _div_up(spec.num_q_heads, _ARCH35_QSFA_M_TILE)),
            placement=(PipePlacement("mte3", active_aivs),), latency_ms=handoff,
        ),)
        work = replace(work, p_ub_l1_bytes=work.pv_l0a)
    elif abi in _SPARSE_FLASH:
        payload = ceil(work.qk_l0b * dtype_bytes("bf16") / dtype_bytes(precision))
        publish_kv_stages = (LeafStageSpec(
            "publish_kv", ResourceWorkTerms(mte3_bytes=payload),
            placement=(PipePlacement("mte3", active_aivs),), latency_ms=handoff,
        ),)
    elif arch35 and is_qsfa:
        if work.is_split_g and kv_pub_bytes:
            # A5 QSFA IS_SPLIT_G (G>64): V0 writes 1x to v0ResGmBuffers (1,152 B/tok)
            # and both split-G AICs read it (2,304 B/tok = 3,456 B/tok total) with mode0 sync.
            v0_write = kv_pub_bytes
            v0_read = _SPLIT_G_PAIR_SIZE * kv_pub_bytes
            w_aligned, r_aligned = align_up(v0_write, sector), align_up(v0_read, sector)
            v0_per_pair = _CANN_SPARSE_KV_WORKSPACE_SLOTS * work.key_tile * work.qk_width * elem_int
            workspace_extra_bytes = v0_per_pair * max(1, len(launch.aics) // _SPLIT_G_PAIR_SIZE)
            v0_active = v0_per_pair * max(1, len(active_aics) // _SPLIT_G_PAIR_SIZE)
            v0_resident = bool(hw.l2_service_bytes_per_s) and (v0_active + inputs_live <= effective_l2)
            mode0_ms = handoff_waves * mode0_ns / _NS_PER_MS
            fetch_stage = replace(
                fetch_stage,
                placement=(*fetch_stage.placement, PipePlacement("mte3", active_aivs)),
                hbm_accesses=(*fetch_stage.hbm_accesses, _traffic(
                    die, "write", v0_write, w_aligned, sector, "mte3",
                    hits=w_aligned if v0_resident else 0,
                )),
                latency_ms=fetch_stage.latency_ms + mode0_ms,
            )
            qk_stage = replace(
                qk_stage,
                hbm_accesses=(_traffic(
                    die, "read", v0_read, r_aligned, sector, "mte2_aic",
                    hits=r_aligned if v0_resident else 0,
                ),),
                placement=(*qk_stage.placement, PipePlacement("mte2_aic", active_aics)),
            )
        elif kv_pub_bytes:
            # A5 QSFA G<=64 publishes dequantized KV directly via UB->L1 MTE3.
            publish_kv_stages = (LeafStageSpec(
                "publish_kv", ResourceWorkTerms(mte3_bytes=kv_pub_bytes),
                placement=(PipePlacement("mte3", active_aivs),),
            ),)
    elif arch35 and (launch.mixed or launch.is_smla or (abi in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS and work.gather_entries)):
        if kv_pub_bytes:
            # A5 MQSMLA / SparseFlashMla / SFA routes V0 through v0ResGmBuffers:
            # 1x write + 1x read (2,048 B/tok for D=512) or 2x read under IS_SPLIT_G (3,072 B/tok).
            v0_write = kv_pub_bytes
            v0_read = (_SPLIT_G_PAIR_SIZE if work.is_split_g else 1) * kv_pub_bytes
            w_aligned, r_aligned = align_up(v0_write, sector), align_up(v0_read, sector)
            v0_per_slot = _CANN_SPARSE_KV_WORKSPACE_SLOTS * work.key_tile * work.qk_width * elem_int
            v0_slots = max(1, len(launch.aics) // _SPLIT_G_PAIR_SIZE) if work.is_split_g else len(launch.aics)
            v0_active_slots = max(1, len(active_aics) // _SPLIT_G_PAIR_SIZE) if work.is_split_g else len(active_aics)
            workspace_extra_bytes = v0_per_slot * v0_slots
            v0_active = v0_per_slot * v0_active_slots
            v0_resident = bool(hw.l2_service_bytes_per_s) and (v0_active + inputs_live <= effective_l2)
            v0_sync_ms = handoff_waves * mode0_ns / _NS_PER_MS if work.is_split_g else handoff
            fetch_stage = replace(
                fetch_stage,
                placement=(*fetch_stage.placement, PipePlacement("mte3", active_aivs)),
                hbm_accesses=(*fetch_stage.hbm_accesses, _traffic(
                    die, "write", v0_write, w_aligned, sector, "mte3",
                    hits=w_aligned if v0_resident else 0,
                )),
                latency_ms=fetch_stage.latency_ms + v0_sync_ms,
            )
            qk_stage = replace(
                qk_stage,
                hbm_accesses=(_traffic(
                    die, "read", v0_read, r_aligned, sector, "mte2_aic",
                    hits=r_aligned if v0_resident else 0,
                ),),
                placement=(*qk_stage.placement, PipePlacement("mte2_aic", active_aics)),
            )
    elif not arch35 and (is_qsfa or launch.mixed or launch.is_smla):
        return _arch22_workspace(
            launch, placement, stages, inputs_live=inputs_live, effective_l2=effective_l2,
            elem_int=elem_int, kv_pub_bytes=kv_pub_bytes,
        )
    return _PublishedKV(
        _PagedStages(
            inputs=stages.inputs, work=work, fetch_stage=fetch_stage, qk_stage=qk_stage,
            softmax_stage=softmax_stage, pv_stage=pv_stage, update_stage=update_stage,
        ),
        publish_kv_stages, workspace_extra_bytes,
    )


def _paged_result(
    launch: _PagedLaunch, operands: _PagedOperands, placement: _PagedPlacement, published: _PublishedKV,
) -> LeafExecutionProgram:
    stages = published.stages
    publish_p_stages: tuple[LeafStageSpec, ...] = ()
    op, hw, aivs = launch.op, launch.hw, launch.aivs
    arch, binding, die = launch.arch, launch.binding, launch.die
    dispatch, paged, precision = launch.dispatch, launch.paged, launch.precision
    sector, spec = launch.sector, launch.spec
    partial = operands.partial
    active_aivs, handoff_waves = placement.active_aivs, placement.handoff_waves
    mode0_ns, paired_ns, schedule = placement.mode0_ns, placement.paired_ns, placement.schedule
    work = stages.work
    if work.p_ub_l1_bytes:
        publish_p_stages = (LeafStageSpec(
            "publish_p", ResourceWorkTerms(mte3_bytes=work.p_ub_l1_bytes),
            placement=(PipePlacement("mte3", active_aivs),),
        ),)
    body_stages: tuple[LeafStageSpec, ...] = (
        stages.fetch_stage, *published.publish_kv_stages, stages.qk_stage, stages.softmax_stage,
        *publish_p_stages, stages.pv_stage, stages.update_stage,
    )
    epilogue_stages: tuple[LeafStageSpec, ...] = ()
    if partial:
        barrier_count = _ARCH35_FLASH_MLA_FD_SYNCALL_COUNT if launch.stock_flash else 1
        # Atomic reduction revisits the destination; ordinary split-KV uses
        # an intermediate record and launches one vector reduction wave per row cohort.
        reducers = (aivs[:len(dispatch.merges)] if dispatch else
                    active_aivs[:work.merge_rows] if schedule else aivs[:work.merge_rows])
        merge_caps = mla_vector_caps(hw, schedule.merge_lanes) if schedule else ()
        epilogue_stages += (
            LeafStageSpec("split_store", placement=(PipePlacement("mte3", active_aivs),), hbm_accesses=(
                _traffic(die, "write", partial, align_up(partial, sector), sector, "mte3"),)),
            LeafStageSpec("split_merge", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.merge_ops),)),
                          latency_ms=(barrier_count * mode0_ns + paired_ns * _div_up(work.merge_rows, len(aivs))) / _NS_PER_MS,
                          placement=(PipePlacement("aiv", reducers), PipePlacement("mte2_aiv", reducers)),
                          caps=merge_caps,
                          hbm_accesses=(
                              _traffic(die, "read", partial, align_up(partial, sector), sector, "mte2_aiv"),)),
        )
    epilogue_stages += (LeafStageSpec("commit", hbm_accesses=contiguous_mla_traffic(
        die, "write", operands.output_parts, sector, "mte3",
    )),)
    ordered = (*body_stages, *epilogue_stages)
    total = mla_stage_work(ordered)
    mte1_us = total.mte1_bytes * 1e6 / arch.chip_pipe_rate("mte1") if total.mte1_bytes else 0.0
    fixpipe_us = total.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe") if total.fixpipe_bytes else 0.0
    compute = max(total.total_aic_flops / (1e6 * launch.peak), total.vector_time_us(dict(hw.vector_peaks_tflops)),
                  mte1_us, fixpipe_us)
    read = total.hbm_read_bytes / (1e3 * arch.hbm_read_gbps)
    write = total.hbm_write_bytes / (1e3 * arch.hbm_write_gbps)
    hbm = hbm_service_time(read, write, arch.hbm_rw_alpha)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, binding.implementation_id, binding.aclnn_symbol, "MIX",
        op.capture_eligibility.value_or(CaptureEligibility(
            True, op.capture_mode, "device_kernel" if op.capture_mode == PlanCaptureMode.EAGER.value else "aclgraph_replay")),
        TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm)),
        hw.primitive_binding.manifest_sha256, binding.upstream_source_ref,
    )
    edges = tuple(SyncEdge(src.stage_id, dst.stage_id, "paired_ffts" if dst.stage_role is StageRole.PAIRED_VECTOR
                           else "data") for src, dst in pairwise(ordered))
    waves = (_flash_pipeline(body_stages, epilogue_stages, handoff_waves, len(stages.inputs), sparse=launch.abi in _SPARSE_FLASH)
             if placement.local_flash and handoff_waves > 1 else
             (TileWaveSpec(0, (0,), (WavePhaseSpec("paged_attention", ordered, edges),), slots_depth=2),))
    return LeafExecutionProgram(
        op.occurrence_key, op.family, binding.implementation_id, "periodic_waves", total, lineage, launch.stream,
        emitted_ports=op.output_ports, tile_waves=waves, use_c11_wave_accel=True,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=(0 if paged.atomic_split_decode else partial) + published.workspace_extra_bytes,
            ub_peak_bytes=spec.flash_mla_ub.value.bytes_per_aiv if spec.flash_mla_ub.present else 0,
            l2_hit_bytes=round(total.l2_bytes),
            l2_miss_bytes=sum(a.miss_bytes for stage in ordered for a in stage.hbm_accesses),
            hbm_read_bytes=round(total.hbm_read_bytes), hbm_write_bytes=round(total.hbm_write_bytes),
        ), useful_flops=Metric.present(((precision, work.useful_qk + work.useful_pv),)),
    )


@dataclass(frozen=True, slots=True)
class PagedMlaPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """Partition one paged attention call, stage operands and publish FD results."""
        launch = _paged_launch(op, hw)
        if isinstance(launch, LeafExecutionProgram):
            return launch
        operands = _paged_operands(launch)
        placement = _paged_placement(launch, operands)
        stages = _paged_stages(launch, operands, placement)
        published = _publish_cache(launch, operands, placement, stages)
        return _paged_result(launch, operands, placement, published)


PAGED_MLA_LEAF = LeafKernelDescriptor(
    "paged_mla", frozenset({"attention"}), frozenset(_ABI_SYMBOLS), PagedMlaPhysics(),
    declared_feature_flags=frozenset({"mqsmla_dsl_544_320", "enable_prefix_caching"}),
    supports_periodic_waves=True,
    upstream_sources=("cann/ops-transformer/attention/flash_mla", "DeepSeek/FlashMLA"),
)


FLASH_MLA_REQUIRED_SCORE_SLOTS = 1
FLASH_MLA_REQUIRED_RELEASE_STAGE = "score_release0"
FLASH_MLA_RELEASE_STAGES: tuple[str, ...] = (FLASH_MLA_REQUIRED_RELEASE_STAGE,)
FIA_MLA_REQUIRED_SCORE_SLOTS = 2
FIA_MLA_REQUIRED_RELEASE_STAGES: tuple[str, ...] = ("score_release0", "score_release1")
_FLASH_NATIVE_ABIS = frozenset({FLASH_ABI, DSL_FLASH_ABI})
_DENSE_SUPPORTED_ABIS = frozenset({FIA_ABI}) | _FLASH_NATIVE_ABIS


def check_flash_mla_physical_feasibility(
    *,
    is_flash: bool,
    score_slots: int,
    release_stages: tuple[str, ...],
    required_ub_bytes: int,
    available_ub_bytes: int,
) -> PhysicalFeasibilityVerdict:
    """Check pure hardware-physics feasibility for FlashMLA / PagedMLA.

    Enforces the hardware single-slot ``score_release0`` UB synchronization
    invariant for FlashMLA (``flash_mla_block_cube.h:361``), the 2-slot
    alternating parity ``(score_release0, score_release1)`` contract for FIA
    (``_job_pipeline`` parity schedule), and fail-closed UB capacity fit with
    zero clamping.
    """
    if isinstance(required_ub_bytes, bool) or not isinstance(required_ub_bytes, int) or required_ub_bytes < 0:
        raise ModelingError(f"flash_mla_required_ub_invalid:{required_ub_bytes!r}")
    if isinstance(available_ub_bytes, bool) or not isinstance(available_ub_bytes, int) or available_ub_bytes < 0:
        raise ModelingError(f"flash_mla_available_ub_invalid:{available_ub_bytes!r}")

    req_ub, avail_ub = required_ub_bytes, available_ub_bytes
    normalized = tuple(str(stage).strip() for stage in release_stages if str(stage).strip())
    valid_slots = not isinstance(score_slots, bool) and isinstance(score_slots, int)

    def _verdict(feasible: bool, reason_code: str, detail: str) -> PhysicalFeasibilityVerdict:
        return PhysicalFeasibilityVerdict(
            feasible=feasible, reason_code=reason_code, detail=detail,
            required_sram_bytes=req_ub, available_sram_bytes=avail_ub,
        )

    if is_flash:
        if not valid_slots or score_slots != FLASH_MLA_REQUIRED_SCORE_SLOTS:
            return _verdict(False, "flash_mla_single_score_slot_required", f"score_slots={score_slots}:required={FLASH_MLA_REQUIRED_SCORE_SLOTS}")
        if not normalized or set(normalized) != {FLASH_MLA_REQUIRED_RELEASE_STAGE}:
            return _verdict(False, "flash_mla_single_score_slot_required", f"release_stages={normalized}:required=({FLASH_MLA_REQUIRED_RELEASE_STAGE!r},)")
    elif (
        not valid_slots or score_slots != FIA_MLA_REQUIRED_SCORE_SLOTS
        or len(normalized) != FIA_MLA_REQUIRED_SCORE_SLOTS or set(normalized) != set(FIA_MLA_REQUIRED_RELEASE_STAGES)
    ):
        return _verdict(
            False, "paged_mla_score_slot_sync_invalid",
            f"score_slots={score_slots}:required={FIA_MLA_REQUIRED_SCORE_SLOTS}:release_stages={normalized}:required={FIA_MLA_REQUIRED_RELEASE_STAGES}",
        )
    if req_ub > avail_ub:
        return _verdict(False, "ub_capacity_overflow", f"required_ub_bytes={req_ub}>available_ub_bytes={avail_ub}")
    reason = "flash_mla_single_slot_score_release0_verified" if is_flash else "paged_mla_score_slot_sync_verified"
    return _verdict(True, reason, f"score_slots={score_slots}:ub={req_ub}/{avail_ub}")


# Source allocations per owner for the no-mask, no-LSE decode schedules.
_FIA_SYNC_BUFFERS = MappingProxyType({'l1': 516096, 'l0a': 65536, 'l0b': 65536, 'l0c': 262144, 'ub': 241920})
_FLASH_SYNC_BUFFERS = MappingProxyType({'l1': 519168, 'l0a': 65536, 'l0b': 65536, 'l0c': 262144, 'ub': 252928})
_FIA_SYNC_HEAD_TILE = 64
_FLASH_SYNC_HEAD_TILE = 96
_FLASH_SYNC_KEY_TILE = 112
_DENSE_MAX_HEADS = 128
_DENSE_PAGE_ALIGN = 16
_DENSE_MAX_PAGE_SIZE = 1024
_MAX_DISTRIBUTED_SYNC_CUTS = 2


@dataclass(frozen=True, slots=True)
class PagedMlaSyncContract:
    native_abi: str
    is_flash: bool
    score_slots: int
    release_stages: tuple[str, ...]
    ub_bytes: int
    head_tile: int
    key_tile: int


def _validate_dense_sync_geometry(
    geometry: AttentionKernelSpec, paged: PagedAttentionParams, cores: int, *, is_flash: bool,
    dispatch: Slot[Dispatch], native_query_capacity: Slot[int],
) -> None:
    contexts = tuple(context for _, context in geometry.sequences)
    heads, splits, page_size = geometry.num_q_heads, paged.kv_splits, paged.page_size
    head_limit = _DENSE_MAX_HEADS if is_flash else _FIA_SYNC_HEAD_TILE
    if (not contexts or any(type(value) is not int or value < 0 for value in contexts)
            or type(splits) is not int or splits < 1
            or type(heads) is not int or not 1 <= heads <= head_limit
            or type(page_size) is not int or not _DENSE_PAGE_ALIGN <= page_size <= _DENSE_MAX_PAGE_SIZE
            or page_size % _DENSE_PAGE_ALIGN):
        error = ("paged_mla_flash_mla_requires_heads_le128_and_page_mult16" if is_flash
                 else "paged_mla_requires_q1_heads_le64_and_page_mult16")
        raise ModelingError(error)
    if is_flash:
        if dispatch.present or paged.source_split_core:
            raise ModelingError("paged_mla_flash_mla_does_not_support_fia_dispatch")
        return
    if paged.source_split_core and not dispatch.present:
        capacity = native_query_capacity.value_or(len(contexts))
        if type(capacity) is not int or capacity < len(contexts):
            raise ModelingError("paged_mla_query_capacity_below_active_sequences")
        Dispatch.parse(source_dispatch(contexts, heads, cores, capacity), contexts, heads)
    if dispatch.present:
        dispatch.value.validate(contexts, heads)


def _paged_mla_geometry(op: LogicalOpNode | PhysicalKernelOp) -> AttentionKernelSpec | None:
    if isinstance(op, PhysicalKernelOp):
        return op.spec if isinstance(op.spec, AttentionKernelSpec) else None
    contract = op.execution.attention.attention_contract
    return contract.value.geometry if contract.present else None


def resolve_paged_mla_sync_contract(
    op: LogicalOpNode | PhysicalKernelOp, cores: int | None = None, *,
    arch_id: str | None = None, requested_abi: str | None = None,
    force_flash: bool = False, dispatch: Slot[Dispatch] = EMPTY_SLOT,
    native_query_capacity: Slot[int] = EMPTY_SLOT,
) -> PagedMlaSyncContract:
    """Resolve native ABI and score-buffer parity for the paged MLA witness."""
    native_abi = resolve_paged_mla_native_abi(
        op, arch_id=arch_id, requested_abi=requested_abi, force_flash=force_flash,
    )
    if native_abi not in SUPPORTED_ABIS:
        raise capability_gap("paged_mla_unsupported_abi", native_abi, "" if arch_id is None else arch_id)
    geometry = _paged_mla_geometry(op)
    dense_flash = native_abi in _FLASH_NATIVE_ABIS
    if cores is not None and native_abi in _DENSE_SUPPORTED_ABIS and geometry is not None and geometry.paged.present:
        _validate_dense_sync_geometry(
            geometry, geometry.paged.value, cores, is_flash=dense_flash,
            dispatch=dispatch, native_query_capacity=native_query_capacity,
        )
    is_flash = dense_flash or native_abi in MQS_ABIS
    return PagedMlaSyncContract(
        native_abi=native_abi, is_flash=is_flash,
        score_slots=FLASH_MLA_REQUIRED_SCORE_SLOTS if is_flash else FIA_MLA_REQUIRED_SCORE_SLOTS,
        release_stages=FLASH_MLA_RELEASE_STAGES if is_flash else FIA_MLA_REQUIRED_RELEASE_STAGES,
        ub_bytes=(_FLASH_SYNC_BUFFERS if is_flash else _FIA_SYNC_BUFFERS)["ub"],
        head_tile=_FLASH_SYNC_HEAD_TILE if dense_flash else _FIA_SYNC_HEAD_TILE,
        key_tile=_FLASH_SYNC_KEY_TILE if dense_flash else FIA_DECODE_KEY_TILE,
    )


def prove_paged_mla_mega_kernel(
    datapath: DatapathCapabilitySpec, sync: PagedMlaSyncContract, *,
    tp: int, dcp: int, pcp: int, offsets: tuple[int, ...], real_rows: int,
    page_size: int, page_mapping_verified: bool, chunk_order_verified: bool,
    internal_collective_boundaries: tuple[str, ...], whole_region_verified: bool = False,
    uses_simt: bool = False,
) -> MegaKernelFeasibilityProof:
    """Check the paged attention inner schedule and preserved distributed cuts."""
    sizes = _FLASH_SYNC_BUFFERS if sync.is_flash else _FIA_SYNC_BUFFERS
    declared = dict(datapath.buffers)
    pools = tuple(
        (pool, sync.ub_bytes if pool == "ub" else peak,
         datapath.usable_bytes(pool, kernel=KernelBufferUse(simt=uses_simt)) if pool in declared else 0)
        for pool, peak in sizes.items()
    )
    budgets = {pool: (peak, budget) for pool, peak, budget in pools}
    fits = all(0 < required <= available for _, required, available in pools)
    slot_verdict = check_flash_mla_physical_feasibility(
        is_flash=sync.is_flash, score_slots=sync.score_slots, release_stages=sync.release_stages,
        required_ub_bytes=sync.ub_bytes, available_ub_bytes=budgets["ub"][1],
    )
    varlen = (
        bool(offsets) and offsets[0] == 0 and offsets[-1] == real_rows
        and all(left <= right for left, right in pairwise(offsets))
        and page_size > 0 and page_mapping_verified and chunk_order_verified
    )
    direct = datapath.has_path("l0c", "ub") and datapath.has_path("ub", "l1")
    expected_cuts = tuple(boundary for needed, boundary in (
        (dcp > 1, "dcp_query_gather"), (dcp > 1, "dcp_softmax_merge"), (pcp > 1, "pcp_restore"),
    ) if needed)
    parallel_safe = (
        min(tp, dcp, pcp) >= 1 and tp % dcp == 0
        and internal_collective_boundaries == expected_cuts and len(expected_cuts) <= _MAX_DISTRIBUTED_SYNC_CUTS
    )
    reasons = tuple(reason for failed, reason in (
        (not fits, "paged_mla_sram_budget"),
        (not slot_verdict.feasible, slot_verdict.reason_code),
        (not varlen, "paged_mla_tnd_page_or_chunk_unverified"),
        (not direct, "paged_mla_direct_l0c_ub_l1_route_missing"),
        (not parallel_safe, "paged_mla_parallel_cuts_invalid"),
        (not whole_region_verified, "paged_mla_whole_region_schedule_unverified"),
    ) if failed)
    return MegaKernelFeasibilityProof(
        fits and slot_verdict.feasible, *budgets["l1"], *budgets["ub"], not sync.is_flash and slot_verdict.feasible,
        parallel_safe, f"TP{tp}/DCP{dcp}/PCP{pcp}", expected_cuts if parallel_safe else (), varlen,
        ("TND", "paged_kv", "chunked_prefill") if varlen else (), 0, reasons, pools,
    )


def attention_row_layouts(
    specs: tuple[LeafKernelSpec, ...], views: tuple[RequestView, ...], *,
    declared_sequences: tuple[tuple[tuple[int, int], ...], ...] = (),
) -> tuple[str, ...]:
    """Check ragged query and context domains against the bound attention or recurrent leaves."""
    active = tuple(view for view in views if not view.padding and view.logical_q_len)
    if not active:
        return ()
    expected = tuple((view.logical_q_len, view.kv_len) for view in active)
    layouts: set[str] = set()
    for spec in specs:
        if isinstance(spec, RecurrentKernelSpec) and (spec.gdn.present or spec.kda.present):
            if not spec.lengths or any(length < 0 for length in spec.lengths) or any(
                view.draft_proposal_tokens or view.previous_state_publication for view in active
            ):
                return ()
            layouts.add("ordered_recurrent_state")
        if not isinstance(spec, AttentionKernelSpec) or spec.prolog.present:
            continue
        rows = spec.sequences
        if not rows and spec.mla.present and not spec.cp.present and any(
            tuple((query, prior + query) for query, prior in sequences) == expected for sequences in declared_sequences
        ):
            rows = expected
        if (rows != expected and (not spec.cp.present or not rows or not all(0 <= q <= ctx for q, ctx in rows))) or any(
            q < 0 or ctx < q for q, ctx in rows
        ):
            return ()
        layouts.update((spec.kv_layout, "TND"))
        if spec.paged.present:
            paged = spec.paged.value
            if paged.page_size <= 0 or any(view.prefix_cache_key for view in active):
                return ()
            if paged.page_counts and (
                len(paged.page_counts) != len(rows)
                or any(c * paged.page_size < ctx for c, (_, ctx) in zip(paged.page_counts, rows, strict=True))
            ):
                return ()
            if paged.block_table and (
                len(paged.block_table) != len(rows)
                or any(sum(p >= 0 for p in pages) * paged.page_size < ctx for pages, (_, ctx) in zip(paged.block_table, rows, strict=True))
            ):
                return ()
            layouts.add("paged_kv")
    return tuple(sorted(layouts))
