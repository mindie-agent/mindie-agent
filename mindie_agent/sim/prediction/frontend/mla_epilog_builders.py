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
from math import prod
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, profiles
from mindie_agent.sim.catalog.cache import packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.catalog.ops import barrier_op, cache_store_op, gemm_op, vector_op
from mindie_agent.sim.catalog.paired_sfa import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    KV_COMPRESS_OPS_PER_ELEMENT,
    grouped_cache_conversion_work,
)
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    RequestShapeRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction import projections
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import PACKED_C8_GROUP_SIZE
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import build_window_compressed_scatter
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.tensors import TensorLowering, affine_index
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder as Builder
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.workload import RequestView


_HEAD_TO_TOKEN_MAJOR_AXES: tuple[int, int, int] = (1, 0, 2)


def _execution_policy(runtime: Software) -> Mapping[str, JsonValue] | None:
    policy = declared_field(runtime.metadata, "execution_policy").value_or(False)
    return policy if isinstance(policy, Mapping) else None


def raw_eager_requested(
    runtime: Software | None, *, feature_plan: ResolvedFeaturePlan | None = None,
) -> bool:
    """Whether the caller explicitly requests a PyTorch-eager graph."""
    if feature_plan is not None:
        return feature_plan.capture.raw_eager_baseline
    if runtime is None:
        return False
    policy = _execution_policy(runtime)
    if policy is not None and "raw_eager" in policy:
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
KV_COMPRESS_EPILOG_V2 = "KvCompressEpilogV2"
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
INT64_BYTES = int(dtype_bytes("int64"))
INT32_BYTES = int(dtype_bytes("int32"))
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
KV_COMPRESS_QUANT_SYNC_FLAGS_PER_ROW = 4
KV_COMPRESS_SCATTER_SYNC_FLAGS_PER_ROW = 2
C2_SCATTER_COORD_INTS = 2
MXFP4_INDEXER_NATIVE_KIND = "quantize_mxfp4_indexer"
MIN_LOG_TOPK = 2
M10_INTERLEAVE_ALIGN = 128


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


class _SelectionBuilder(Protocol):
    @property
    def ops(self) -> Sequence[OpSpec]: ...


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


def native_fusion_active(
    runtime: Software | None,
    machine: Hardware | None = None,
    *,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> bool:
    """True on a declared Ascend family unless eager/generic was requested."""
    if runtime is None or raw_eager_requested(runtime, feature_plan=feature_plan):
        return False
    policy = _execution_policy(runtime)
    if policy is not None and "automatic_optional_fusions" in policy and not policy["automatic_optional_fusions"]:
        return False
    return _resolve_arch(runtime, machine) in ASCEND_ARCH_FAMILIES


def _is_a5_runtime(runtime: Software | None, machine: Hardware | None = None) -> bool:
    return _resolve_arch(runtime, machine) == "A5"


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
    updated_execution = replace(
        op.execution,
        memory=replace(op.execution.memory, cache_row_bytes=Slot.of(float(row_bytes))),
        attention=replace(attention, cache_format=Slot.of(cache), cache_representation=representation),
    )
    if not cache_fmt.group_size:
        base_execution = replace(
            updated_execution,
            memory=replace(updated_execution.memory, memory_accesses=()),
        )
        return cache_store_op(
            op_id=op.op_id, deps=op.deps, stage=op.stage, layer=op.layer,
            requests=op.requests, phase=op.phase, recipe=op.recipe,
            rows=rows, row_bytes=row_bytes, dtype=cache_fmt.dtype,
            kind=attention.cache_kind.value_or("latent"),
            ports=op.ports, quant_contract=op.quant, sharding=op.sharding,
            execution=base_execution, semantics=op.semantics,
            capture=op.capture, provenance=op.provenance,
        )
    source = rows * width * dtype_bytes(model.activation_dtype)
    shape = (rows, width)
    mte2 = float(source)
    vec_ops = grouped_cache_conversion_work(rows, width - cache_fmt.suffix_elements, cache_fmt.group_size)
    return replace(
        op,
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype=model.activation_dtype, vector_ops=vec_ops, mte2_bytes=mte2, mte3_bytes=float(stored),
        hbm_bytes=mte2 + float(stored),
        execution=updated_execution,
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
    arch: str = "",
) -> OpSpec:
    """Bind the grouped quantizing cache epilog and its row work."""
    if not native or not fmt.group_size or fmt.dtype == op.dtype:
        return op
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
    vector_ops = float(rows * width) * KV_COMPRESS_OPS_PER_ELEMENT if rows > 0 and width > 0 else float(op.vector_ops)
    kind = KV_COMPRESS_EPILOG_V2 if str(arch or "").strip().upper() == "A5" else KV_COMPRESS_EPILOG
    return _declare_cache_epilog(op, fmt, kind, resolved_row_bytes, vector_ops, direct_cache_write=True)


def block_quant_epilog(
    op: OpSpec, fmt: CacheFormat, region: str, *, native: bool, width: int, row_bytes: float | None = None,
) -> OpSpec:
    """Name the NoPE C8 block-quantized cache write without changing bytes."""
    if not native or fmt.dtype != "fp8_e4m3" or fmt.group_size != BLOCK_QUANT_TILE:
        return op
    rows = int(op.local_shape[0]) if op.local_shape else 0
    resolved_row_bytes = int(row_bytes) if row_bytes is not None else fmt.row_bytes(width)
    vector_ops = (
        float(rows * width) * KV_COMPRESS_OPS_PER_ELEMENT
        if (rows > 0 and width > 0)
        else float(op.vector_ops)
    )
    return _declare_cache_epilog(op, fmt, BLOCK_QUANT_KIND, resolved_row_bytes, vector_ops, direct_cache_write=True)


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
    """Name an unfused-but-native cache store with its production family."""
    if not native or op.family != "cache_store":
        return op
    return replace(op, family=KV_COMPRESS_EPILOG_FAMILY)


def restore_sparse_decode_query(
    b: Builder, source: str, *, runtime: Software | None, head_gather: int, row_gather: int, sparse: bool,
) -> str:
    """Restore the packed SFA gather's head-major buffer on the explicit TND-copy path."""
    if not sparse or runtime is None or head_gather <= 1 or row_gather != 1 or b.common["phase"] != "decode":
        return source
    extra = declared_field(runtime.metadata, "stack_extra_config").value_or(False)
    if not (isinstance(extra, Mapping) and extra.get("sfa_dcp_force_tmajor_restore") is True):
        return source
    gather = b.ops[-1]
    tokens, heads, width = gather.local_shape
    layout = TensorLayout.contiguous((heads, tokens, width))
    token_major = layout.permute(_HEAD_TO_TOKEN_MAJOR_AXES)
    if token_major.is_contiguous:
        return source
    b.ops[-1] = gather.with_ports(replace(
        gather.ports,
        output_layout=Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(layout.shape), strides=layout.strides, storage_shape=Slot.of(layout.storage_shape),
        )),
    ))
    dtype_code = parse_dtype_code(gather.dtype)
    ssa = LogicalGraphBuilder(
        layer_idx=b.common["layer"], role="decode",
        stage=b.common["stage"], requests=b.common["requests"],
    )
    head_major = ssa.input("output", layout.shape, dtype_code, producer=NodeId(source))
    permuted = ssa.permute(head_major, _HEAD_TO_TOKEN_MAJOR_AXES)
    ssa.materialize_view(permuted, name=f"{source}.token_major", recipe="sfa_decode_query_restore")
    (bridged_view,) = ssa.emit_op_spec_bridge()
    return b.add(replace(bridged_view, dtype=gather.dtype))


def bind_restored_sparse_decode(ops: list[OpSpec], plan: LayerPlan, views: Sequence[RequestView]) -> None:
    """Use the floating SFA ABI for the caller that packs the restored query."""
    restores = {op.op_id for op in ops if op.ports.affine_realizations
                and op.op_id.endswith(".dcp_query_allgather.token_major")}
    if not restores:
        return
    by_request = {view.request_id: view for view in views}
    for index, op in enumerate(ops):
        attention = op.execution.attention
        if (op.family != "attention" or not restores.intersection(op.deps)
                or not attention.indexed_attention_geometry.present
                or op.dtype != "bf16"):
            continue
        geometry = attention.indexed_attention_geometry.value
        rows = geometry.query_rows.value_or(0)
        heads = geometry.physical_heads.value_or(geometry.logical_heads.value_or(0))
        width = plan.kv_lora_rank
        if not rows or not heads or not width:
            continue
        kernels = op.execution.kernels.value_or(KernelExecutionDeclarations())
        ops[index] = replace(
            op, recipe=PAIRED_SFA_FLOAT_RECIPE, launch_shape=(rows, heads, width),
            ports=replace(op.ports, request_shapes=tuple(
                RequestShapeRecord(request, (by_request[request].q_len, by_request[request].context))
                for request in op.requests
            )),
            execution=replace(
                op.execution, kernels=Slot.of(replace(kernels, paired_float_sfa=Slot.of(True))),
                lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.SparseFlashAttention))),
            ),
        )


def _resolve_arch(runtime: Software | None, machine: Hardware | None = None) -> str:
    if machine is not None:
        m_fam = str((machine.arch_family if machine is not None else "") or "").strip().upper()
        if m_fam:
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
        and not plan.mla_qkv_a_gate_fused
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
    if key.deps != (deps,) or weights.deps != key.deps or weights.ports.affine_realizations:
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
    w_decl = weights_view.ports.tensor_outputs[0].layout.value
    w_layout = TensorLayout(w_decl.shape.value, w_decl.strides, w_decl.offset, w_decl.storage_shape.value)
    weights_view = projections.dense_affine_result(
        weights_view, w_decl.shape.value, parse_dtype_code(weights_view.dtype),
        AffinePortRealization("output", Slot.of(affine_index(w_layout, weights_view.dtype)), accepts_strided=False),
    )
    b.ops[key_position] = key_view
    b.ops[weights_position] = weights_view
    b.ops.insert(min(key_position, weights_position), fused)


def attach_mla_slice_realization(
    b: Builder, source_id: str, role: str, width: int, *, wrap_view: bool = False,
) -> str:
    """Attach dense slice legalization for MLA fused ``qkv_a`` / ``qkv_a_proj`` views."""
    idx = next((i for i in range(len(b.ops) - 1, -1, -1) if b.ops[i].op_id == source_id), None)
    if idx is None:
        return source_id
    producer = b.ops[idx]
    if producer.family == "view" and producer.ports.tensor_outputs and producer.ports.tensor_outputs[0].layout.present:
        geom = producer.ports.tensor_outputs[0]
        decl = geom.layout.value
        rows = decl.shape.value[0] if decl.shape.present else 0
        dtype = geom.dtype.value_or(parse_dtype_code(b.model.activation_dtype))
        layout = TensorLayout((rows, width), decl.strides, decl.offset, decl.storage_shape.value_or(decl.shape.value))
        in_place = True
    else:
        part = next((item for item in producer.ports.packed_projection_slices if item.port.value == role), None)
        if part is None:
            return source_id
        rows = part.rows.stop - part.rows.start
        total_width = max(item.columns.stop for item in producer.ports.packed_projection_slices)
        dtype = parse_dtype_code(b.model.activation_dtype)
        layout = TensorLayout.contiguous((rows, total_width)).narrow(1, part.columns.start, width)
        in_place = False
    realization = AffinePortRealization("output", Slot.of(affine_index(layout, dtype.value)), accepts_strided=False)
    if wrap_view:
        if in_place:
            b.ops[idx] = projections.dense_affine_result(producer, (rows, width), dtype, realization)
            return source_id
        return projections.emit_affine_view(b, f"{role}_slice", source_id, layout, dtype, realization)
    b.ops[-1] = b.ops[-1].with_ports(replace(b.ops[-1].ports, affine_realizations=(realization,)))
    return source_id


def split_mla_q_views(
    b: Builder, q_ready: str, rotary: str, *, tokens: int, abs_m: int, proj_heads: int,
    post_q_heads: int, width: int, nope_dim: int, rope_dim: int, do_rope: bool,
) -> tuple[str, str]:
    """Emit unary affine ``q_nope`` / ``q_rope`` slice views off unfused ``q_b``."""
    if nope_dim + rope_dim != width or abs_m <= 0 or post_q_heads <= 0 or abs_m > tokens or post_q_heads > proj_heads:
        return q_ready, rotary
    producer = next((item for item in reversed(b.ops) if item.op_id == q_ready), None)
    outputs = produced_values(producer) if producer is not None else ()
    if not outputs or prod(outputs[0]["storage_shape"]) != tokens * proj_heads * width:
        return q_ready, rotary
    port, dtype = str(outputs[0]["output"]), parse_dtype_code(str(outputs[0]["dtype"]))
    base = TensorLayout.contiguous((tokens, proj_heads, width)).narrow(0, 0, abs_m).narrow(1, 0, post_q_heads)
    slices = (("q_nope", base.narrow(2, 0, nope_dim)), *(
        () if do_rope else (("q_rope", base.narrow(2, nope_dim, rope_dim)),)
    ))
    views = [projections.emit_affine_view(b, name, q_ready, part, dtype, AffinePortRealization(
        port, Slot.of(affine_index(part, dtype.value)), accepts_strided=False,
    )) for name, part in slices]
    return views[0], (rotary if do_rope else views[1])


def _sparse_qkv_a_quant(b: Builder, arch: str) -> QuantSpec | None:
    q_a = projections.precision_abi_for(b.quant, "mla.q_a", prequant=b.model.activation_dtype)
    kv_a = projections.precision_abi_for(b.quant, "mla.kv_a", prequant=b.model.activation_dtype)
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


_C8_BLOCK_QUANT_OPS_PER_ELEM = 4


def _native_tensor_call(op: OpSpec, symbol: str, kernel: str,
                        inputs: tuple[TensorGeometry, ...], outputs: tuple[TensorGeometry, ...]) -> OpSpec:
    declaration = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(kernel,), inputs=inputs, outputs=outputs)
    return replace(
        op, ports=replace(op.ports, tensor_inputs=inputs, tensor_outputs=outputs),
        execution=replace(op.execution, lowering=replace(
            op.execution.lowering, native_kind=Slot.of(SymbolName(kernel)), native_implementation=Slot.of(declaration),
        )),
    )


def _nope_scatter(op: OpSpec, symbol: str, kernel: str, shape: tuple[int, int],
                  index_dtype: DTypeCode, source: str) -> OpSpec:
    cache = TensorGeometry(PortName("var"), Slot.of(DTypeCode(op.dtype)), Slot.of(shape))
    indices = TensorGeometry(PortName("indices"), Slot.of(index_dtype), Slot.of((shape[0], 1)))
    updates = replace(cache, port=PortName("updates"), producer=Slot.of(NodeId(source)))
    return _native_tensor_call(op, symbol, kernel, (cache, indices, updates), (cache,))


def _build_nope_bf16_kv_store(item: OpSpec, rows: int, width: int) -> OpSpec:
    return _nope_scatter(
        replace(item, recipe="nope_kv_scatter_nd_update"), cann_symbols.ScatterNdUpdate, "ScatterNdUpdate",
        (rows, width), DTypeCode.INT32, item.deps[0],
    )


def _build_nope_c8_kv_store_chain(
    item: OpSpec, *, prefix: str, model: ModelSpec, plan: LayerPlan, cache_fmt: CacheFormat,
    store_rows: int, expected_row_bytes: int, stage: int, layer: int,
    requests: tuple[str, ...], phase: str,
) -> list[OpSpec]:
    if not cache_fmt.scale_dtype:
        raise ModelingError("nope_c8_requires_explicit_scale_dtype")
    scale_dtype = cache_fmt.scale_dtype
    bf16_bytes = float(store_rows * plan.kv_lora_rank * dtype_bytes(model.activation_dtype))
    scale_cols = (plan.kv_lora_rank + cache_fmt.group_size - 1) // cache_fmt.group_size
    scale_bytes = float(store_rows * scale_cols * dtype_bytes(scale_dtype))
    int8_bytes = float(store_rows * plan.kv_lora_rank)
    packed_bytes = float(store_rows * expected_row_bytes)
    quant_deps = tuple(dep for dep in item.deps if dep and dep.endswith(".kv_norm")) or item.deps[:1]
    extra_deps = tuple(dep for dep in item.deps if dep and dep not in quant_deps)
    quant_op = vector_op(
        op_id=f"{prefix}.kv_c8_block_quant", deps=quant_deps,
        elements=store_rows * plan.kv_lora_rank, ops_per_element=_C8_BLOCK_QUANT_OPS_PER_ELEM,
        dtype="int8", family="quantize", recipe="nope_c8_block_quant",
        shape=Slot.of((store_rows, plan.kv_lora_rank)),
        read_bytes_override=Slot.of(bf16_bytes), write_bytes_override=Slot.of(int8_bytes + scale_bytes),
        quant_contract=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)),
            input_dtype=Slot.of(DTypeCode(canonical_format(model.activation_dtype))),
            output_format=Slot.of("int8"), output_dtype=Slot.of(DTypeCode.INT8),
            group_size=Slot.of(cache_fmt.group_size), activation_group_size=Slot.of(cache_fmt.group_size),
            scale_dtype=Slot.of(DTypeCode(scale_dtype)),
        ),
        stage=stage, layer=layer, requests=requests, phase=phase,
    )
    payload_shape = Slot.of((store_rows, plan.kv_lora_rank))
    payload = TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), payload_shape)
    scale = TensorGeometry(PortName("scale"), Slot.of(DTypeCode(scale_dtype)), Slot.of((store_rows, scale_cols)))
    quant_op = _native_tensor_call(
        quant_op, cann_symbols.DynamicBlockQuantV2, "DynamicBlockQuant",
        (TensorGeometry(PortName("x"), quant_op.quant.input_dtype, payload_shape, producer=Slot.of(NodeId(quant_deps[0]))),),
        (payload, scale),
    )
    concat_op = vector_op(
        op_id=f"{prefix}.kv_c8_pack_concat", deps=(quant_op.op_id, *extra_deps),
        elements=store_rows * expected_row_bytes, ops_per_element=0,
        dtype="int8", family="tensor_materialization", recipe="tensor_concat",
        shape=Slot.of((store_rows, expected_row_bytes)),
        read_bytes_override=Slot.of(packed_bytes), write_bytes_override=Slot.of(packed_bytes),
        stage=stage, layer=layer, requests=requests, phase=phase,
    )
    source = Slot.of(NodeId(quant_op.op_id))
    tail_bytes = expected_row_bytes - plan.kv_lora_rank
    scale_byte_cols = scale_cols * int(dtype_bytes(scale_dtype))
    tail_producer_port = Slot.of(scale.port) if tail_bytes == scale_byte_cols else EMPTY_SLOT
    concat_op = _native_tensor_call(
        concat_op, cann_symbols.Cat, "ConcatD",
        (replace(payload, port=PortName("x"), producer=source, producer_port=Slot.of(payload.port)),
         TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((store_rows, tail_bytes)),
                        producer=source, producer_port=tail_producer_port)),
        (TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((store_rows, expected_row_bytes))),),
    )
    base_execution = replace(
        item.execution,
        memory=replace(item.execution.memory, memory_accesses=()),
    )
    scatter_op = cache_store_op(
        op_id=item.op_id, deps=(concat_op.op_id,), stage=stage, layer=layer,
        requests=requests, phase=phase, recipe="nope_c8_scatter_nd_update_sk",
        rows=store_rows, row_bytes=expected_row_bytes, dtype="int8",
        kind=item.execution.attention.cache_kind.value_or("latent"),
        ports=item.ports, quant_contract=item.quant, sharding=item.sharding,
        execution=base_execution, semantics=item.semantics,
        capture=item.capture, provenance=item.provenance,
    )
    scatter_op = _nope_scatter(scatter_op, "_C_ascend.npu_scatter_nd_update_sk", "ScatterNdUpdateSk",
                               (store_rows, expected_row_bytes), DTypeCode.INT64, concat_op.op_id)
    return [quant_op, concat_op, scatter_op]


def finalize_mla_kv_store(
    ops: list[OpSpec], *, store: str | None, packed_store: str | None, prefix: str,
    model: ModelSpec, plan: LayerPlan, cache_region: str, store_rows: int,
    do_rope: bool, native_cache_epilogs: bool, stage: int, layer: int,
    requests: tuple[str, ...], phase: str, arch: str = "",
) -> str | None:
    """Apply KV cache epilog/quant/scatter lowering to ``store`` in ``ops``."""
    if store is not None and packed_store is None:
        cache_fmt = cache_format(model, cache_region, plan=Slot.of(plan), phase=phase)
        expected_row_b = packed_region_row_bytes(
            model, cache_region, plan.cache_row_elements, plan=Slot.of(plan), phase=phase,
        )
        for position, item in enumerate(ops):
            if item.op_id != store:
                continue
            item = _reconcile_kv_store_format(
                item, model=model, cache_fmt=cache_fmt, cache_region=cache_region,
                rows=store_rows, width=plan.cache_row_elements, row_bytes=expected_row_b,
            )
            if native_cache_epilogs and not cache_fmt.group_size and cache_fmt.dtype in {"bf16", "fp16"}:
                if plan.cache_kind == "window_compressed":
                    written = build_window_compressed_scatter(item, rows=store_rows, width=plan.cache_row_elements, arch=arch)
                    ops[position], store = written, written.op_id
                    break
                if plan.qk_rope_head_dim == 0:
                    written = _build_nope_bf16_kv_store(item, store_rows, plan.kv_lora_rank)
                    ops[position], store = written, written.op_id
                    break
            if ((plan.qk_rope_head_dim == 0 or (plan.indexer and plan.cache_kind == "dense"))
                    and native_cache_epilogs
                    and cache_fmt.dtype == "int8" and cache_fmt.group_size == PACKED_C8_GROUP_SIZE):
                chain = _build_nope_c8_kv_store_chain(
                    item, prefix=prefix, model=model, plan=plan, cache_fmt=cache_fmt,
                    store_rows=store_rows, expected_row_bytes=expected_row_b,
                    stage=stage, layer=layer, requests=requests, phase=phase,
                )
                ops[position:position + 1] = chain
                store = chain[-1].op_id
                break
            written = (
                kv_cache_epilog(item, cache_fmt, cache_region, native=native_cache_epilogs, row_bytes=expected_row_b, arch=arch)
                if plan.cache_kind == "window_compressed" else item
            )
            if not do_rope and not cache_fmt.group_size and plan.qk_rope_head_dim:
                written = replace(written, ports=replace(written.ports, tensor_inputs=(
                    *written.ports.tensor_inputs,
                    TensorGeometry(PortName("key"), shape=Slot.of((store_rows, plan.kv_lora_rank))),
                    TensorGeometry(PortName("value"), shape=Slot.of((store_rows, plan.qk_rope_head_dim))),
                )))
            if plan.qk_rope_head_dim == 0:
                written = block_quant_epilog(
                    written, cache_fmt, cache_region, native=native_cache_epilogs,
                    width=plan.cache_row_elements, row_bytes=expected_row_b,
                )
            ops[position], store = written, written.op_id
            break
    if store is not None and native_cache_epilogs:
        for position, item in enumerate(ops):
            if item.op_id == store:
                if not item.execution.lowering.native_implementation.present:
                    native_store: OpSpec = native_cache_store(item, native=True)
                    ops[position], store = native_store, native_store.op_id
                break
    return store
