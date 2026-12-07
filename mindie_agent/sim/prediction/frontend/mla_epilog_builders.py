# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve logical MLA epilog policy."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, profiles
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.catalog.ops import barrier_op, gemm_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.op_contracts import CacheRepresentation, ControlEdgeRecord, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    _GROUP_QUANT_OPS_PER_ELEMENT,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.lowering import BuilderCoordinates
from mindie_agent.sim.prediction.projections import precision_abi_for
from mindie_agent.sim.prediction.tensors import TensorLowering
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder as Builder
    from mindie_agent.sim.schema.model import ModelSpec


def raw_eager_requested(runtime: Software | None) -> bool:
    """Whether the caller explicitly requests a PyTorch-eager graph."""
    if runtime is None:
        return False
    policy = declared_field(runtime.metadata, "execution_policy").value_or(False)
    if isinstance(policy, dict) and "raw_eager" in policy:
        return bool(policy["raw_eager"])
    return bool(declared_field(runtime.metadata, "raw_eager").value_or(False))


_CALLER_ATTENTION_INDEXER_KPOOL = SourceRef('', '', 'vllm_ascend.attention.indexer_kpool', '')


_IQC_INPUT_DTYPES = frozenset({"fp16", "bf16"})


_IQC_FP8_DTYPES = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})


_IQC_NORMAL_DTYPES = _IQC_FP8_DTYPES | frozenset({"hifloat8", "hif8", "uint8"})


_IQC_FP4_DTYPES = frozenset({"fp4", "fp4_e2m1", "fp4_e1m2"})


_IQC_HIFP4_DTYPES = frozenset({"hifp4", "hifloat4"})


_IQC_E8M0_SCALES = frozenset({"fp8_e8m0", "e8m0", "uint8"})


_IQC_FP32_SCALES = frozenset({"fp32", "float32"})


_IQC_HIFP4_SCALES = frozenset({"hifp4_scale", "hifloat4_scale", "uint8"})


_PACKED_FP4_ELEMENTS = 2


INDEXER_QUANT_CACHE = cann_symbols.IndexerQuantCache


INDEXER_TOP_K_KIND = cann_symbols.QuantLightningIndexerV2


KV_COMPRESS_EPILOG = cann_symbols.KvCompressEpilog


KV_SCATTER_EPILOG = cann_symbols.ScatterPaKvCache


KV_COMPRESS_EPILOG_FAMILY = "kv_compress_epilog"


INDEXER_QUANT_CACHE_FAMILY = "indexer_quant_cache"


BLOCK_QUANT_KIND = cann_symbols.DynamicBlockQuant


BLOCK_QUANT_TILE = 128


INDEXER_QUANT_CACHE_RECIPE = "cann_indexer_quant_cache_c8"


FP32_BYTES = int(dtype_bytes("fp32"))


FP16_BYTES = int(dtype_bytes("fp16"))


BF16_BYTES = int(dtype_bytes("bf16"))


FP32_WEIGHT_DTYPE = "fp32"


INT32_BYTES = int(dtype_bytes("int32"))


INT64_BYTES = int(dtype_bytes("int64"))


ROPE_OPS = 6


CANDIDATE_BYTES = 8


SHARDED_PREPARE_VECTOR_OPS = 4


SHARDED_PACK_VECTOR_OPS = 4


SHARDED_GATHER_VECTOR_OPS = 1


SHARDED_FUSED_SORT_BITONIC_HALF = 0.5


SHARDED_RADIX_ID_BITS = 20


SHARDED_RADIX_DIGIT_BITS = 13


SHARDED_SCORE_BITS_BF16 = 16


SHARDED_SCORE_BITS_FP32 = 32


SHARDED_RADIX_GATHER_STREAMS = 2


SHARDED_NON_PRESORTED_UNPACK_READ_MULT = 2


SHARDED_NON_PRESORTED_SORT_PASSES = 2


SHARDED_NON_PRESORTED_UNPACK_SELECT_OPS = 4


SHARDED_OWNER_PREFIX_SETUP_OPS = 4


SHARDED_OWNER_PREFIX_PEER_HEAD_OPS = 4


SHARDED_OWNER_PREFIX_COMPARE_OPS = 4


SHARDED_OWNER_PREFIX_REMAP_OPS = 4


SHARDED_OWNER_PREFIX_INTERP_PROBES = 2


SHARDED_OWNER_PREFIX_EXTRA_ITERS = 4


SHARDED_OWNER_PREFIX_PEER_TILE = 256


SHARDED_MERGE_COMPARE_OPS = 4


SHARDED_MERGE_BITONIC_OPS = 2


SHARDED_MERGE_FINALIZE_OPS = 4


SHARDED_A5_MERGE_SYNC_TURNS_PER_ITER = 1


SHARDED_A3_SCALAR_BISECTION_SYNC_TURNS_PER_ITER = 4


KV_COMPRESS_ALU_OPS_PER_ELEM = 14


KV_COMPRESS_REDUCE_OPS_PER_ELEM = 2


KV_COMPRESS_QUANT_SYNC_FLAGS_PER_ROW = 4


KV_COMPRESS_SCATTER_SYNC_FLAGS_PER_ROW = 2


C2_SCATTER_COORD_INTS = 2


MXFP4_INDEXER_NATIVE_KIND = "quantize_mxfp4_indexer"


MIN_LOG_TOPK = 2


M10_INTERLEAVE_ALIGN = 128


SMLA_METADATA_SIZE_A23 = 1024


SMLA_METADATA_SIZE_A5 = 2048


AI_CPU_METADATA_DEFAULT_ELEMS = 512


def validate_m10_mla_legality(
    *,
    plan: LayerPlan | None,
    eff_dcp: int,
    quant_kv_dtype: str,
    arch: str,
    cp_interleave_size: int,
    sharded_indexer: bool = False,
    enforce_shipping_kpool: bool = True,
) -> None:
    """Enforce hardware-verified M10 MLA/SFA structural legality guards."""
    dcp = max(1, int(eff_dcp))
    arch_norm = str(arch or "").strip().upper()
    kv_dt = str(quant_kv_dtype or "").strip().lower()
    if enforce_shipping_kpool and int((plan.index_kpool if plan is not None else 1) or 1) > 1 and dcp > 1:
        raise ModelingError(f"m10_kpool_requires_dcp_eq_1:dcp={dcp}")
    if ((plan.mla_variant if plan is not None else "") == "latent_mqa"
            and (plan.cache_kind if plan is not None else "") == "window_compressed"):
        if dcp > 1:
            raise ModelingError(f"m10_compressed_csa2_requires_dcp_eq_1:dcp={dcp}")
        if arch_norm in {"A2", "A3"} and kv_dt == "int8":
            raise ModelingError(
                f"m10_sparse_flash_mla_a23_forbids_int8_kv:arch={arch_norm}:kv={kv_dt}"
            )
    if (dcp > 1 and bool(plan.indexer if plan is not None else False)
            and not sharded_indexer
            and int(cp_interleave_size) % M10_INTERLEAVE_ALIGN != 0):
        raise ModelingError(
            f"m10_replicated_sfa_dcp_requires_interleave_multiple_128:{cp_interleave_size}"
        )


class _MetadataBuilder(Protocol):
    @property
    def prefix(self) -> str: ...

    @property
    def common(self) -> BuilderCoordinates: ...

    def add(self, op: OpSpec, /) -> str: ...


class _SelectionBuilder(Protocol):
    @property
    def ops(self) -> Sequence[OpSpec]: ...


def emit_ai_cpu_metadata_op(
    b: _MetadataBuilder,
    *,
    kind: str,
    deps: tuple[str, ...],
    rows: int,
    arch: str,
) -> str:
    """Emit explicit ``AI_CPU`` sparse metadata op (A3=1024 / A5=2048 for SMLA)."""
    arch_norm = str(arch or "").strip().upper()
    if arch_norm and arch_norm not in (ASCEND_ARCH_FAMILIES | frozenset({"GENERIC", "SYNTHETIC"})):
        raise ModelingError(f"ai_cpu_metadata_arch_unresolved:{arch!r}")
    if kind == "SparseFlashMlaMetadata":
        meta_elems = SMLA_METADATA_SIZE_A5 if arch_norm == "A5" else SMLA_METADATA_SIZE_A23
    else:
        meta_elems = max(AI_CPU_METADATA_DEFAULT_ELEMS, int(rows))
    meta_bytes = float(meta_elems * INT32_BYTES)
    shape = (max(1, int(rows)), meta_elems)
    symbol = SymbolName(kind)
    return b.add(OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=f"{b.prefix}.ai_cpu_meta_{kind}", deps=deps, family="elementwise",
        recipe=kind, dtype="int32", semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape, hbm_bytes=2 * meta_bytes,
        mte2_bytes=meta_bytes, mte3_bytes=meta_bytes,
        execution=OpExecutionContract(lowering=OpLoweringContract(
            execution_core=Slot.of("aicpu"), invocation_class=Slot.of("aicpu"),
            execution_domain=Slot.of("AI_CPU"), task_type=Slot.of("AI_CPU"),
            native_kinds=(symbol,), kernel=Slot.of(symbol),
        )),
        **b.common,
    ))


class SharedSelectionRef(str):
    """TopK occurrence id plus its produced per-request selected-token rows.

    Later MTP proposal steps reuse one TopK id.  They must consume the
    producer's selection geometry, not the wider proposal batch that merely
    names the same identifier.
    """

    __slots__ = ("selected_token_rows", "selected_by_request")

    selected_token_rows: float
    selected_by_request: dict[str, float]

    def __new__(
        cls, op_id: str, *, selected_token_rows: float, selected_by_request: Mapping[str, float],
    ) -> SharedSelectionRef:
        value = super().__new__(cls, str(op_id))
        value.selected_token_rows = float(selected_token_rows)
        value.selected_by_request = dict(selected_by_request)
        return value

    def rows_for(self, request_id: str) -> float | None:
        """Producer-selected rows owned by one request, or ``None``."""
        if request_id in self.selected_by_request:
            return self.selected_by_request[request_id]
        # A one-request producer may be replayed by a wider proposal batch
        # only when that request owns the complete declared selection. A
        # partial map must not copy request 0's rows onto every request.
        if (len(self.selected_by_request) == 1
                and self.selected_token_rows
                == next(iter(self.selected_by_request.values()))):
            return next(iter(self.selected_by_request.values()))
        return None


def _selection_reference(builder: _SelectionBuilder, op_id: str) -> str:
    """Wrap one TopK occurrence with the selection geometry it produced."""
    op = next((item for item in reversed(builder.ops) if item.op_id == op_id), None)
    if op is None:
        return op_id
    work = op.execution.token_work
    if not work.selected_token_rows.present:
        return op_id
    return SharedSelectionRef(
        op_id, selected_token_rows=work.selected_token_rows.value,
        selected_by_request={item.request_id: item.tokens for item in work.selected_tokens_by_request},
    )


CANDIDATE_BLOCK_OPS = 2


DEFAULT_BLOCK_SIZE = 128


ASCEND_ARCH_FAMILIES = frozenset({"A2", "A3", "A5"})


NATIVE_KEYPOOL_IMPLEMENTATION = "ascend_cann_keypool_caller"


def native_fusion_active(runtime: Software | None, machine: Hardware | None = None) -> bool:
    """True on a declared Ascend family unless eager/generic was requested."""
    if runtime is None or raw_eager_requested(runtime):
        return False
    policy = declared_field(runtime.metadata, "execution_policy").value_or(False)
    if isinstance(policy, dict) and not policy.get("automatic_optional_fusions", True):
        return False
    family = (machine.arch_family if machine is not None else "") or str(declared_field(runtime.metadata, "arch_family").value_or(""))
    return family.upper() in ASCEND_ARCH_FAMILIES


def _is_a5_runtime(runtime: Software | None, machine: Hardware | None = None) -> bool:
    if machine is not None:
        m_fam = str((machine.arch_family if machine is not None else "") or "").strip().upper()
        if m_fam:
            return m_fam == "A5"
        dies = (machine.dies if machine is not None else ()) or ()
        if dies:
            ca = dies[0].compute_arch
            arch_id = ca.preset.strip().lower() if ca is not None else ""
            if arch_id:
                return "3510" in arch_id or arch_id == "a5"
    if runtime is None:
        return False
    arch = declared_field(runtime.metadata, "arch_family").value_or("")
    device = declared_field(runtime.metadata, "device_arch").value_or("")
    fam = str(arch or device).strip().upper()
    if fam:
        return fam == "A5"
    return False


NATIVE_LIGHTNING_INDEXER_IMPLEMENTATIONS = frozenset({
    "cann_bf16_lightning_indexer_v2_complete",
    "cann_c8_lightning_indexer",
})


def native_indexer_active(runtime: Software | None, machine: Hardware | None = None) -> bool:
    """True when a CANN indexer implementation owns this graph.

    Explicit native lowerings (including ``cann_bf16_lightning_indexer_v2_complete``
    and ``cann_c8_lightning_indexer``) own the boundary unless ``raw_eager`` was
    requested.  A caller that explicitly binds a non-CANN PyTorch path keeps it.
    """
    if runtime is None or raw_eager_requested(runtime):
        return False
    lowerings = runtime.kernels.get("lowerings", {})
    if not isinstance(lowerings, dict):
        raise ModelingError("operator_record_expected:lowerings")
    if (select(lowerings, "pool_key_indexer") is not None
            or select(lowerings, "quant_lightning_indexer") is not None):
        return True
    raw_bf16_or_c8 = lowerings.get("lightning_indexer")
    if raw_bf16_or_c8 == "analytical":
        return False
    bf16_or_c8 = select(lowerings, "lightning_indexer") if raw_bf16_or_c8 is not None else None
    if bf16_or_c8 is not None:
        return bf16_or_c8.name in NATIVE_LIGHTNING_INDEXER_IMPLEMENTATIONS
    return native_fusion_active(runtime, machine)


def _reconcile_kv_store_format(
    op: OpSpec, *, model: ModelSpec, cache_fmt: CacheFormat, cache_region: str,
    rows: int, width: int, row_bytes: int,
) -> OpSpec:
    """Align kv_store byte accounting with the resolved layer/phase CacheFormat."""
    attention = op.execution.attention
    stored = rows * row_bytes
    representation = attention.cache_representation
    current_row = op.execution.memory.cache_row_bytes.value_or(0.0) or (
        representation.value.row_bytes.value_or(0) if representation.present else 0
    )
    if int(op.mte3_bytes) == stored and current_row == row_bytes:
        return op
    source = rows * width * dtype_bytes(model.activation_dtype)
    if cache_fmt.group_size:
        groups = (width + cache_fmt.group_size - 1) // cache_fmt.group_size
        shape = (rows, width)
        mte2 = float(source)
        vec_ops = float(rows * (_GROUP_QUANT_OPS_PER_ELEMENT * width + groups))
        dtype = model.activation_dtype
    else:
        shape = (max(1, rows), max(1, row_bytes))
        mte2 = float(stored)
        vec_ops = float(stored)
        dtype = cache_fmt.dtype
    cache = CacheRepresentation(
        region=cache_region, dtype=DTypeCode(cache_fmt.dtype),
        group_size=Slot.of(cache_fmt.group_size), packed_elements=Slot.of(cache_fmt.packed_elements),
        suffix_elements=Slot.of(cache_fmt.suffix_elements),
        scale_dtype=Slot.of(DTypeCode(cache_fmt.scale_dtype)) if cache_fmt.group_size else EMPTY_SLOT,
        suffix_dtype=Slot.of(DTypeCode(cache_fmt.suffix_dtype)) if cache_fmt.suffix_elements else EMPTY_SLOT,
        row_bytes=Slot.of(row_bytes),
    )
    representation = Slot.of(replace(
        representation.value, dtype=cache.dtype, group_size=cache.group_size,
        scale_dtype=cache.scale_dtype, row_bytes=cache.row_bytes,
    )) if representation.present else EMPTY_SLOT
    return replace(
        op,
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype=dtype, vector_ops=vec_ops, mte2_bytes=mte2, mte3_bytes=float(stored),
        hbm_bytes=mte2 + float(stored),
        execution=replace(
            op.execution,
            memory=replace(op.execution.memory, cache_row_bytes=Slot.of(float(row_bytes))),
            attention=replace(attention, cache_format=Slot.of(cache), cache_representation=representation),
        ),
    )


def _unabsorbed_kv_b_input(
    b: Builder, kv_norm: str, store: str | None, *, rows: int, norm_rows: int, cache_read: bool,
) -> str:
    prefix: str = b.prefix
    common = b.placement
    model: ModelSpec = b.model
    plan: LayerPlan = b.plan
    dtype = model.activation_dtype
    shape = (rows, plan.kv_lora_rank)
    if not cache_read:
        if rows == norm_rows:
            return kv_norm
        view: str = b.add(replace(barrier_op(
            op_id=prefix + ".kv_b_latent_view", deps=(kv_norm,),
            recipe="kv_b_latent_view", shape=shape,
            ports=OpPortContract(materialization=Slot.of("view")), **common,
        ), dtype=dtype))
        return view
    # The upstream prefill projects normalized current rows and cache-loaded
    # context chunks. Model their combined work using a contiguous latent buffer.
    deps = tuple(dict.fromkeys((dep for dep in (kv_norm, store) if dep), False))
    payload = rows * plan.kv_lora_rank * dtype_bytes(dtype)
    result: str = b.work(
        "kv_b_latent_load", deps, shape, read=payload, write=payload,
        family="tensor_copy", dtype=dtype,
    )
    op = b.ops[-1]
    layout = TensorLayout.contiguous(shape)
    b.ops[-1] = replace(
        op,
        ports=replace(
            op.ports, control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in deps)),
            source_input=Slot.of(PortName("normalized_kv_cache")),
            source_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides, storage_shape=Slot.of(layout.storage_shape),
            )),
        ),
        quant=replace(op.quant, input_format=Slot.of(op_enums.parse_numeric_format(dtype)), output_format=Slot.of(op_enums.parse_numeric_format(dtype))),
    )
    return result


def kv_cache_epilog(
    op: OpSpec, fmt: CacheFormat, region: str, *, native: bool, row_bytes: float | None = None,
) -> OpSpec:
    """Name the grouped KV quantize+scatter epilog without re-deducting bytes.

    Distinguishes quantizing (``fmt.dtype != op.dtype``, ``aclnnKvCompressEpilog``)
    from same-format scatter (``aclnnScatterPaKvCache``) with source-backed
    instruction/reduction counts and dependent per-row synchronization turns.
    """
    if not native or not fmt.group_size:
        return op
    quantizing = fmt.dtype != op.dtype
    kind = KV_COMPRESS_EPILOG if quantizing else KV_SCATTER_EPILOG
    rows = int(op.local_shape[0]) if op.local_shape else 0
    width = int(op.local_shape[1]) if len(op.local_shape) > 1 else 0
    representation = op.execution.attention.cache_representation
    resolved_row_bytes = (
        int(row_bytes) if row_bytes is not None else (
            op.execution.memory.cache_row_bytes.value_or(0.0)
            or (representation.value.row_bytes.value_or(0) if representation.present else 0.0)
            or fmt.row_bytes(width)
        ) if width else 0
    )
    vector_ops = (
        float(rows * width) * (KV_COMPRESS_ALU_OPS_PER_ELEM + KV_COMPRESS_REDUCE_OPS_PER_ELEM)
        if quantizing and rows > 0 and width > 0 else float(op.vector_ops) if quantizing else 0.0
    )
    return _declare_cache_epilog(op, fmt, kind, resolved_row_bytes, vector_ops, direct_cache_write=bool(quantizing))


def block_quant_epilog(
    op: OpSpec, fmt: CacheFormat, region: str, *, native: bool, width: int, row_bytes: float | None = None,
) -> OpSpec:
    """Name the NoPE C8 block-quantized cache write without changing bytes."""
    if not native or fmt.dtype != "fp8_e4m3" or fmt.group_size != BLOCK_QUANT_TILE:
        return op
    rows = int(op.local_shape[0]) if op.local_shape else 0
    resolved_row_bytes = int(row_bytes) if row_bytes is not None else fmt.row_bytes(width)
    vector_ops = (
        float(rows * width) * float(KV_COMPRESS_ALU_OPS_PER_ELEM + KV_COMPRESS_REDUCE_OPS_PER_ELEM)
        if (rows > 0 and width > 0)
        else float(op.vector_ops)
    )
    return _declare_cache_epilog(op, fmt, BLOCK_QUANT_KIND, resolved_row_bytes, vector_ops)


def _declare_cache_epilog(
    op: OpSpec, fmt: CacheFormat, kind: str, row_bytes: float, vector_ops: float, *,
    direct_cache_write: bool | None = None,
) -> OpSpec:
    quant = replace(
        op.quant, kv_cache_dtype=Slot.of(DTypeCode(fmt.dtype)), group_size=Slot.of(fmt.group_size),
        scale_dtype=Slot.of(DTypeCode(fmt.scale_dtype)) if fmt.scale_dtype else op.quant.scale_dtype,
    )
    execution = replace(
        op.execution,
        lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName(kind))),
        attention=replace(
            op.execution.attention,
            cache_epilog=Slot.of(SymbolName(kind)),
            direct_cache_write=(
                Slot.of(direct_cache_write) if direct_cache_write is not None
                else op.execution.attention.direct_cache_write
            ),
        ),
        memory=replace(
            op.execution.memory, cache_row_bytes=Slot.of(row_bytes), single_read_single_write=Slot.of(True),
        ),
    )
    return replace(op, family=KV_COMPRESS_EPILOG_FAMILY, vector_ops=vector_ops, quant=quant, execution=execution)


def native_cache_store(op: OpSpec, *, native: bool) -> OpSpec:
    """Name an unfused-but-native cache store with its production family.

    The packed prolog writer and a plain latent row are already single native
    stores; on a CANN graph they must not remain the generic eager
    ``cache_store`` boundary.  Grouped writers keep their more specific epilog.
    """
    if not native or op.family != "cache_store":
        return op
    return replace(op, family=KV_COMPRESS_EPILOG_FAMILY,
                   )


def _resolve_arch(runtime: Software | None, machine: Hardware | None = None) -> str:
    if machine is not None:
        m_fam = str((machine.arch_family if machine is not None else "") or "").strip().upper()
        if m_fam in ASCEND_ARCH_FAMILIES:
            return m_fam
        dies = (machine.dies if machine is not None else ()) or ()
        if dies:
            family = str(dies[0].arch_family or "").strip().upper()
            if family in ASCEND_ARCH_FAMILIES:
                return family
            sku = str(machine.sku)
            if sku:
                derived = DERIVED_ASCEND_SKUS.get(sku)
                base = derived["base"] if derived is not None else sku
                profile = profiles().get(base)
                if profile is not None:
                    architecture = profile["architecture"]
                    if isinstance(architecture, str):
                        return architecture
            ca = dies[0].compute_arch
            arch_id = ca.preset.strip().lower() if ca is not None else ""
            if "3510" in arch_id or arch_id == "a5":
                return "A5"
            if "910b" in arch_id or arch_id == "a2":
                return "A2"
            if arch_id == "a3":
                return "A3"
    if runtime is not None:
        for key in ("arch_family", "device_arch"):
            family = str(declared_field(runtime.metadata, key).value_or("") or "").strip().upper()
            if family in ASCEND_ARCH_FAMILIES:
                return family
    return ""


_IQC_MX_GROUP_SIZE = 32


_IQC_HIFP4_GROUP_SIZE = 64


def _uses_fused_sparse_projections(
    plan: LayerPlan, runtime: Software | None, machine: Hardware | None = None,
) -> bool:
    return (
        native_fusion_active(runtime, machine)
        and _resolve_arch(runtime, machine) in {"A3", "A5"}
        and plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
        and plan.indexer and plan.owns_index_k and plan.index_input == "hidden"
        and not plan.candidate_filter and plan.index_kpool == 1 and plan.compress_ratio <= 1
        and not plan.mla_qkv_a_gate_fused and not plan.mla_output_gate
        and min(plan.q_lora_rank, plan.kv_lora_rank, plan.qk_rope_head_dim) > 0
    )


def _floating_projection_quant(b: Builder) -> QuantSpec:
    dtype = b.model.activation_dtype
    return QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)


def _fused_projection(
    b: Builder, *, name: str, deps: tuple[str, ...], hidden: int,
    left: tuple[str, int, int], right: tuple[str, int, int], quant: QuantSpec, category: str,
) -> tuple[str, str]:
    left_name, left_rows, left_width = left
    right_name, right_rows, right_width = right
    rows, width = max(left_rows, right_rows), left_width + right_width
    dtype = b.model.activation_dtype
    producer = b.add(gemm_op(
        op_id=f"{b.prefix}.{name}", deps=deps, m=rows, n=width, k=hidden,
        quant=quant, category=category, recipe=name, output_dtype=dtype,
        prequant_dtype=dtype, **b.common,
    ))
    output = TensorLowering(b).result(producer, (rows, width), dtype, output="output")
    return (
        b.tensor_view(left_name, output.narrow(1, 0, left_width).narrow(0, 0, left_rows)),
        b.tensor_view(right_name, output.narrow(1, left_width, right_width).narrow(0, 0, right_rows)),
    )


def _fuse_index_projections(b: Builder, deps: str, plan: LayerPlan) -> None:
    # The cache path projects valid K rows while the head weights can include
    # graph padding. Keep both consumer views with their original row counts.
    positions = {op.op_id: i for i, op in enumerate(b.ops)}
    key_position = positions.get(f"{b.prefix}.index_k")
    weights_position = positions.get(f"{b.prefix}.index_weights")
    if key_position is None or weights_position is None:
        return
    key, weights = b.ops[key_position], b.ops[weights_position]
    if key.deps != (deps,) or weights.deps != key.deps:
        return
    key_rows, _, hidden = key.local_shape
    weights_rows = weights.local_shape[0]
    original_count = len(b.ops)
    _fused_projection(
        b, name="k_weights_proj", deps=key.deps, hidden=hidden,
        left=("index_k", key_rows, plan.index_dim),
        right=("index_weights", weights_rows, plan.index_heads),
        quant=_floating_projection_quant(b), category="indexer.wk",
    )
    fused, key_view, weights_view = b.ops[original_count:]
    del b.ops[original_count:]
    b.ops[key_position] = key_view
    b.ops[weights_position] = weights_view
    b.ops.insert(min(key_position, weights_position), fused)


def _sparse_qkv_a_quant(b: Builder, arch: str) -> QuantSpec | None:
    q_a = precision_abi_for(b.quant, "mla.q_a", prequant=b.model.activation_dtype)
    kv_a = precision_abi_for(b.quant, "mla.kv_a", prequant=b.model.activation_dtype)
    if q_a != kv_a:
        return None
    # The A3 W4A8 SFA caller loads this replicated projection in BF16.
    if arch == "A3" and q_a.linear_method == "w4a8":
        return _floating_projection_quant(b)
    return b.quant


def _set_norm_contract(
    b: Builder, *, width: int, epsilon: float, weight_dtype: str = "", weight_bytes: float = 0.0,
) -> None:
    op = b.ops[-1]
    b.ops[-1] = replace(
        op,
        execution=replace(op.execution, pointwise=replace(
            op.execution.pointwise, reduction_width=Slot.of(width), norm_has_weight=Slot.of(bool(weight_dtype)),
            norm_gamma_runtime_bytes=Slot.of(weight_bytes) if weight_dtype else EMPTY_SLOT,
            norm_eps=Slot.of(epsilon),
        )),
        quant=replace(op.quant, norm_weight_dtype=Slot.of(DTypeCode(weight_dtype))) if weight_dtype else op.quant,
    )
