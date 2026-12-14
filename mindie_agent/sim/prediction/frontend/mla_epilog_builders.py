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
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, profiles
from mindie_agent.sim.catalog.cache import packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import KV_COMPRESS_OPS_PER_ELEMENT
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import RequestShapeRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import projections
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import PACKED_C8_GROUP_SIZE
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    build_nope_bf16_kv_store_logical,
    build_nope_c8_kv_store_chain_logical,
    build_window_compressed_scatter_logical,
    reconcile_kv_store_format_logical,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalMlaBuilder
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _ModelQuantBuilder(Protocol):
        model: ModelSpec

        @property
        def quant(self) -> QuantSpec: ...


_HEAD_TO_TOKEN_MAJOR_AXES: tuple[int, int, int] = (1, 0, 2)


def raw_eager_requested(
    runtime: Software | None, *, feature_plan: ResolvedFeaturePlan | None = None,
) -> bool:
    """Whether the caller explicitly requests a PyTorch-eager graph."""
    if feature_plan is not None:
        return feature_plan.capture.raw_eager_baseline
    if runtime is None:
        return False
    policy = runtime.execution_overrides.execution_policy
    if policy.present and policy.value.raw_eager.present:
        return policy.value.raw_eager.value
    return runtime.stack_context.raw_eager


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
KV_COMPRESS_EPILOG_FAMILY: Literal["kv_compress_epilog"] = "kv_compress_epilog"
INDEXER_QUANT_CACHE_FAMILY = "indexer_quant_cache"
BLOCK_QUANT_KIND = cann_symbols.DynamicBlockQuant
BLOCK_QUANT_TILE = 128
FP32_BYTES = int(dtype_bytes("fp32"))
FP16_BYTES = int(dtype_bytes("fp16"))
BF16_BYTES = int(dtype_bytes("bf16"))
FP32_WEIGHT_DTYPE = "fp32"
INT64_BYTES = int(dtype_bytes("int64"))
INT32_BYTES = int(dtype_bytes("int32"))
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
C2_SCATTER_COORD_INTS = 2
MXFP4_INDEXER_NATIVE_KIND = "quantize_mxfp4_indexer"
MIN_LOG_TOPK = 2
M10_INTERLEAVE_ALIGN = 128


def validate_m10_mla_legality(
    *, plan: LayerPlan | None, eff_dcp: int, quant_kv_dtype: str, arch: str,
    cp_interleave_size: int, sharded_indexer: bool = False, enforce_shipping_kpool: bool = True,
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
            raise ModelingError(f"m10_sparse_flash_mla_a23_forbids_int8_kv:arch={arch_norm}:kv={kv_dt}")
    if (dcp > 1 and bool(plan.indexer if plan is not None else False)
            and not sharded_indexer and int(cp_interleave_size) % M10_INTERLEAVE_ALIGN != 0):
        raise ModelingError(f"m10_replicated_sfa_dcp_requires_interleave_multiple_128:{cp_interleave_size}")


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


def _selection_reference_logical(nodes: Sequence[LogicalOpNode], op_id: str) -> str:
    """Wrap one TopK SSA occurrence with the selection geometry it produced."""
    node = next((item for item in reversed(nodes) if item.op_id == op_id), None)
    if node is None:
        return op_id
    work = node.execution.token_work
    if not work.selected_token_rows.present:
        return op_id
    return SharedSelectionRef(
        op_id, selected_token_rows=work.selected_token_rows.value,
        selected_by_request={item.request_id: item.tokens for item in work.selected_tokens_by_request},
    )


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
    policy = runtime.execution_overrides.execution_policy
    if policy.present and policy.value.automatic_optional_fusions == Slot.of(False):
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


def kv_cache_epilog_logical(
    node: LogicalOpNode, fmt: CacheFormat, region: str, *, native: bool, row_bytes: float | None = None,
    arch: str = "",
) -> LogicalOpNode:
    """Bind the grouped quantizing cache epilog onto ``node`` in pure SSA."""
    if not native:
        return node
    arch_upper = str(arch or "").strip().upper()
    shape = node_primary_shape(node)
    rows, width = (int(shape[0]) if shape else 0), (int(shape[1]) if len(shape) > 1 else 0)
    node_dt = node_primary_dtype(node)
    if arch_upper == "A3" and region in {"window", "compressed_kv"} and (fmt.group_size or fmt.dtype not in {"bf16", "fp16"}):
        scatter = node
        if node_dt not in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.INT8, DTypeCode.FP32} and node.logical_outputs:
            first = node.logical_outputs[0]
            scatter = replace(node, logical_outputs=(replace(first, dtype=DTypeCode.BF16), *node.logical_outputs[1:]))
        return build_window_compressed_scatter_logical(scatter, rows=rows, width=width, arch=arch_upper)
    if not fmt.group_size or fmt.dtype == node_dt.value:
        return node
    rep = node.execution.attention.cache_representation
    resolved_row_bytes = int(row_bytes) if row_bytes is not None else (
        int(node.execution.memory.cache_row_bytes.value_or(0.0)
            or (rep.value.row_bytes.value_or(0) if rep.present else 0.0) or fmt.row_bytes(width)) if width else 0
    )
    return _declare_cache_epilog_logical(
        node, fmt, KV_COMPRESS_EPILOG_V2 if arch_upper == "A5" else KV_COMPRESS_EPILOG,
        float(resolved_row_bytes), direct_cache_write=True,
    )


def block_quant_epilog_logical(
    node: LogicalOpNode, fmt: CacheFormat, region: str, *, native: bool, width: int, row_bytes: float | None = None,
) -> LogicalOpNode:
    """Name the NoPE C8 block-quantized cache write in pure SSA."""
    del region
    if not native or fmt.dtype != "fp8_e4m3" or fmt.group_size != BLOCK_QUANT_TILE:
        return node
    resolved_row_bytes = int(row_bytes) if row_bytes is not None else fmt.row_bytes(width)
    return _declare_cache_epilog_logical(node, fmt, BLOCK_QUANT_KIND, float(resolved_row_bytes), direct_cache_write=True)


def _declare_cache_epilog_logical(
    node: LogicalOpNode, fmt: CacheFormat, kind: str, row_bytes: float, *, direct_cache_write: bool | None = None,
) -> LogicalOpNode:
    out_dt = (
        ("uint8" if fmt.dtype in _IQC_FP4_DTYPES | _IQC_HIFP4_DTYPES else fmt.dtype)
        if kind == KV_COMPRESS_EPILOG_V2 else ""
    )
    out_code = DTypeCode(out_dt) if out_dt else None
    out_shape = node_primary_shape(node)
    ports = node.ports
    if out_code is not None:
        if ports.tensor_outputs:
            t_outs = (replace(ports.tensor_outputs[0], dtype=Slot.of(out_code)), *ports.tensor_outputs[1:])
        else:
            t_outs = (TensorGeometry(
                PortName("output"), Slot.of(out_code), Slot.of(out_shape) if out_shape else EMPTY_SLOT,
            ),)
        ports = replace(ports, tensor_outputs=t_outs)
    quant = replace(
        node.quant, kv_cache_dtype=Slot.of(DTypeCode(fmt.dtype)), group_size=Slot.of(fmt.group_size),
        scale_dtype=Slot.of(DTypeCode(fmt.scale_dtype)) if fmt.scale_dtype else node.quant.scale_dtype,
        output_dtype=Slot.of(out_code) if out_code is not None else node.quant.output_dtype,
        output_format=Slot.of(op_enums.parse_numeric_format(out_dt)) if out_dt else node.quant.output_format,
    )
    dcw = Slot.of(direct_cache_write) if direct_cache_write is not None else node.execution.attention.direct_cache_write
    execution = replace(
        node.execution,
        lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(kind))),
        attention=replace(node.execution.attention, cache_epilog=Slot.of(SymbolName(kind)), direct_cache_write=dcw),
        memory=replace(node.execution.memory, cache_row_bytes=Slot.of(row_bytes), single_read_single_write=Slot.of(True)),
    )
    return replace(node, semantic_kind=KV_COMPRESS_EPILOG_FAMILY, ports=ports, quant=quant, execution=execution)


def native_cache_store_logical(node: LogicalOpNode, *, native: bool) -> LogicalOpNode:
    """Name an unfused-but-native cache store with its production family in pure SSA."""
    return replace(node, semantic_kind=KV_COMPRESS_EPILOG_FAMILY) if (native and node.semantic_kind == "cache_store") else node


def restore_sparse_decode_query_logical(gather_node: LogicalOpNode) -> tuple[LogicalOpNode, LogicalOpNode] | None:
    """Emit pure SSA permute+view restoration for packed SFA head-major decode queries."""
    tokens, heads, width = node_primary_shape(gather_node)
    layout = TensorLayout.contiguous((heads, tokens, width))
    if layout.permute(_HEAD_TO_TOKEN_MAJOR_AXES).is_contiguous:
        return None
    updated_gather = replace(
        gather_node,
        ports=replace(
            gather_node.ports,
            output_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides, storage_shape=Slot.of(layout.storage_shape),
            )),
        ),
    )
    dtype_code = node_primary_dtype(gather_node)
    ssa = LogicalGraphBuilder(
        layer_idx=gather_node.layer_idx, role="decode", stage=gather_node.stage, requests=gather_node.requests,
    )
    head_major = ssa.input("output", layout.shape, dtype_code, producer=NodeId(gather_node.op_id))
    ssa.materialize_view(ssa.permute(head_major, _HEAD_TO_TOKEN_MAJOR_AXES), name=f"{gather_node.op_id}.token_major")
    (view_node,) = ssa.emit_logical_nodes()
    return updated_gather, view_node


def maybe_restore_sparse_decode_query_logical(
    b: LogicalMlaBuilder, source: str, *, runtime: Software | None, head_gather: int, row_gather: int, sparse: bool,
) -> str:
    """Conditionally attach pure SSA token-major restoration after sparse decode query gather."""
    if not sparse or runtime is None or head_gather <= 1 or row_gather != 1 or b.common["phase"] != "decode":
        return source
    if not runtime.sharding_overrides.sfa_dcp_force_tmajor_restore:
        return source
    restored = restore_sparse_decode_query_logical(b.nodes[-1])
    if restored is None:
        return source
    updated_gather, view_node = restored
    b.nodes[-1] = updated_gather
    return b.add(view_node)


def bind_restored_sparse_decode_logical(
    nodes: Sequence[LogicalOpNode], plan: LayerPlan, views: Sequence[RequestView],
) -> tuple[LogicalOpNode, ...]:
    """Bind floating SFA ABI onto attention nodes consuming restored token-major queries."""
    restores = {node.op_id for node in nodes if node.ports.affine_realizations
                and node.op_id.endswith(".dcp_query_allgather.token_major")}
    if not restores:
        return tuple(nodes)
    by_request = {view.request_id: view for view in views}
    updated = list(nodes)
    for index, node in enumerate(updated):
        attention = node.execution.attention
        if (node.semantic_kind != "attention" or not restores.intersection(node.data_deps)
                or not attention.indexed_attention_geometry.present
                or node_primary_dtype(node) != DTypeCode.BF16):
            continue
        geometry = attention.indexed_attention_geometry.value
        rows = geometry.query_rows.value_or(0)
        heads = geometry.physical_heads.value_or(geometry.logical_heads.value_or(0))
        width = plan.kv_lora_rank
        if not rows or not heads or not width:
            continue
        kernels = node.execution.kernels.value_or(KernelExecutionDeclarations())
        out_dims = (rows, heads, width)
        out_geom = TensorGeometry(
            PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(out_dims),
            layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_dims), storage_shape=Slot.of(out_dims))),
        )
        updated[index] = replace(
            node,
            ports=replace(node.ports, tensor_outputs=(out_geom,), request_shapes=tuple(
                RequestShapeRecord(req, (by_request[req].q_len, by_request[req].context)) for req in node.requests
            )),
            execution=replace(
                node.execution, kernels=Slot.of(replace(kernels, paired_float_sfa=Slot.of(True))),
                lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.SparseFlashAttention))),
            ),
        )
    return tuple(updated)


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
        family = runtime.stack_context.target_arch.strip().upper()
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


def _floating_projection_quant(b: _ModelQuantBuilder) -> QuantSpec:
    dtype = b.model.activation_dtype
    return QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)


def _sparse_qkv_a_quant(b: _ModelQuantBuilder, arch: str) -> QuantSpec | None:
    q_a = projections.precision_abi_for(b.quant, "mla.q_a", prequant=b.model.activation_dtype)
    kv_a = projections.precision_abi_for(b.quant, "mla.kv_a", prequant=b.model.activation_dtype)
    if q_a != kv_a:
        return None
    if arch == "A3" and q_a.linear_method == "w4a8":
        return _floating_projection_quant(b)
    return b.quant


def _set_norm_contract_logical(
    node: LogicalOpNode, *, width: int, epsilon: float, weight_dtype: str = "", weight_bytes: float = 0.0,
) -> LogicalOpNode:
    return replace(
        node,
        execution=replace(node.execution, pointwise=replace(
            node.execution.pointwise, reduction_width=Slot.of(width), norm_has_weight=Slot.of(bool(weight_dtype)),
            norm_gamma_runtime_bytes=Slot.of(weight_bytes) if weight_dtype else EMPTY_SLOT,
            norm_eps=Slot.of(epsilon),
        )),
        quant=replace(node.quant, norm_weight_dtype=Slot.of(DTypeCode(weight_dtype))) if weight_dtype else node.quant,
    )


def finalize_mla_kv_store_logical(
    nodes: Sequence[LogicalOpNode], *, store: str | None, packed_store: str | None, prefix: str, model: ModelSpec,
    plan: LayerPlan, cache_region: str, store_rows: int, do_rope: bool, native_cache_epilogs: bool,
    stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase, arch: str = "",
) -> tuple[tuple[LogicalOpNode, ...], str | None]:
    """Apply KV cache epilog/quant/scatter lowering to ``store`` in pure SSA."""
    updated = list(nodes)
    if store is not None and packed_store is None:
        cache_fmt = cache_format(model, cache_region, plan=Slot.of(plan), phase=phase)
        expected_row_b = packed_region_row_bytes(model, cache_region, plan.cache_row_elements, plan=Slot.of(plan), phase=phase)
        for position, item in enumerate(updated):
            if item.op_id != store:
                continue
            item = reconcile_kv_store_format_logical(
                item, model=model, cache_fmt=cache_fmt, cache_region=cache_region,
                rows=store_rows, width=plan.cache_row_elements, row_bytes=expected_row_b,
            )
            if native_cache_epilogs and not cache_fmt.group_size and cache_fmt.dtype in {"bf16", "fp16"}:
                if plan.cache_kind == "window_compressed":
                    written = build_window_compressed_scatter_logical(item, rows=store_rows, width=plan.cache_row_elements, arch=arch)
                    updated[position], store = written, written.op_id
                    break
                if plan.qk_rope_head_dim == 0:
                    written = build_nope_bf16_kv_store_logical(item, store_rows, plan.kv_lora_rank)
                    updated[position], store = written, written.op_id
                    break
            if ((plan.qk_rope_head_dim == 0 or (plan.indexer and plan.cache_kind == "dense"))
                    and native_cache_epilogs
                    and cache_fmt.dtype == "int8" and cache_fmt.group_size == PACKED_C8_GROUP_SIZE):
                chain = build_nope_c8_kv_store_chain_logical(
                    item, prefix=prefix, model=model, plan=plan, cache_fmt=cache_fmt, store_rows=store_rows,
                    expected_row_bytes=expected_row_b, stage=stage, layer=layer, requests=requests, phase=phase,
                )
                updated[position:position + 1] = list(chain)
                store = chain[-1].op_id
                break
            written = (
                kv_cache_epilog_logical(item, cache_fmt, cache_region, native=native_cache_epilogs, row_bytes=expected_row_b, arch=arch)
                if plan.cache_kind == "window_compressed" else item
            )
            if written.execution.attention.cache_epilog.present and store_rows > 0 and plan.cache_row_elements > 0:
                cur_rw = written.execution.lowering.resource_work.value_or(ResourceWorkTerms())
                written = replace(
                    written,
                    execution=replace(
                        written.execution,
                        lowering=replace(
                            written.execution.lowering,
                            resource_work=Slot.of(replace(
                                cur_rw,
                                aiv_ops=float(store_rows * plan.cache_row_elements) * KV_COMPRESS_OPS_PER_ELEMENT,
                            )),
                        ),
                    ),
                )
            if not do_rope and not cache_fmt.group_size and plan.qk_rope_head_dim:
                written = replace(written, ports=replace(written.ports, tensor_inputs=(
                    *written.ports.tensor_inputs,
                    TensorGeometry(PortName("key"), shape=Slot.of((store_rows, plan.kv_lora_rank))),
                    TensorGeometry(PortName("value"), shape=Slot.of((store_rows, plan.qk_rope_head_dim))),
                )))
            if plan.qk_rope_head_dim == 0:
                written = block_quant_epilog_logical(
                    written, cache_fmt, cache_region, native=native_cache_epilogs,
                    width=plan.cache_row_elements, row_bytes=expected_row_b,
                )
            updated[position], store = written, written.op_id
            break
    if store is not None and native_cache_epilogs:
        for position, item in enumerate(updated):
            if item.op_id == store:
                if not item.execution.lowering.native_implementation.present:
                    native_store = native_cache_store_logical(item, native=True)
                    updated[position], store = native_store, native_store.op_id
                break
    return tuple(updated), store
