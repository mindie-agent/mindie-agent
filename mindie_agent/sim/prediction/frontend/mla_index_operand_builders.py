# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve indexer operand precision, cache rows, and native quantization."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache_format import _lookup_region_decl, cache_format
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import (
    MemoryAccessDeclaration,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_cp_geometry import owned_store_rows
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _IQC_E8M0_SCALES,
    _IQC_FP4_DTYPES,
    _IQC_FP8_DTYPES,
    _IQC_FP32_SCALES,
    _IQC_HIFP4_DTYPES,
    _IQC_HIFP4_GROUP_SIZE,
    _IQC_HIFP4_SCALES,
    _IQC_INPUT_DTYPES,
    _IQC_MX_GROUP_SIZE,
    _IQC_NORMAL_DTYPES,
    _PACKED_FP4_ELEMENTS,
    ASCEND_ARCH_FAMILIES,
    BF16_BYTES,
    C2_SCATTER_COORD_INTS,
    FP16_BYTES,
    FP32_BYTES,
    INDEXER_QUANT_CACHE,
    INDEXER_QUANT_CACHE_FAMILY,
    INDEXER_TOP_K_KIND,
    INT32_BYTES,
    MXFP4_INDEXER_NATIVE_KIND,
)
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
    node_primary_shape,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.common import dtype_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


    class _OwnedStoreRows(Protocol):
        def __call__(
            self, rows_by_view: Iterable[int], views: Iterable[RequestView],
            parallel: ParallelSpec, block: int, /, *, contexts: Iterable[int] | None,
            rank_candidates: Iterable[int] | None, storage_degrees: Iterable[int] | None,
            ratio: int,
        ) -> int: ...


TRITON_INDEXER_QUANT_CACHE_INT8 = "_indexer_quant_cache_int8_kernel"
TRITON_INDEXER_QUANT_CACHE_INT8_RECIPE = "triton_indexer_quant_cache_int8"
FLASH_ATTENTION_GATE_KERNEL = "_flash_attention_gate_kernel"
_TRITON_IQC_INT8_WIDTH = 128
_TRITON_IQC_INT8_MAX_TOKENS = 128
_TRITON_IQC_INT8_QUANT_MAX = 127.0
_TRITON_IQC_INT8_SCALES = frozenset({"fp16", "float16"})
_HADAMARD_INDEX_DIM = 128
_FLOAT_INDEX_DTYPES = frozenset({"", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})


def _triton_int8_indexer_quant_cache_operands_supported(
    input_dtype: str, payload_dtype: str, scale_dtype: str, *, packed_elements: int = 1,
    width: int = 0, scale_count: int = 0,
) -> bool:
    """Enforce ``vllm_ascend/ops/triton/indexer_quant_cache_int8.py`` operand contract."""
    return (
        packed_elements == 1
        and str(input_dtype or "").strip().lower() == "bf16"
        and str(payload_dtype or "").strip().lower() == "int8"
        and str(scale_dtype or "").strip().lower() in _TRITON_IQC_INT8_SCALES
        and width == _TRITON_IQC_INT8_WIDTH
        and scale_count == 1
    )


def _indexer_quant_cache_available(
    arch: str, *, shipping_available: Callable[[str, str], bool] | None = None,
) -> bool:
    if arch not in ASCEND_ARCH_FAMILIES or shipping_available is None:
        return False
    return shipping_available(INDEXER_QUANT_CACHE, arch)


def _indexer_quant_cache_operands_supported(
    input_dtype: str, payload_dtype: str, scale_dtype: str, *, packed_elements: int = 1,
    width: int = 0, scale_count: int = 0,
) -> bool:
    """Enforce CANN ``indexer_quant_cache_contract.h::IsValidQuantTypes``."""
    x = str(input_dtype or "").strip().lower()
    cache = str(payload_dtype or "").strip().lower()
    scale = str(scale_dtype or "").strip().lower()
    if x not in _IQC_INPUT_DTYPES:
        return False
    if cache in _IQC_FP8_DTYPES and scale in _IQC_E8M0_SCALES:
        if width > 0 and scale_count > 0:
            expected_scales = (width + _IQC_MX_GROUP_SIZE - 1) // _IQC_MX_GROUP_SIZE
            return scale_count == expected_scales
        return True
    if packed_elements == 1 and cache in _IQC_NORMAL_DTYPES and scale in _IQC_FP32_SCALES:
        return scale_count <= 1
    if (cache in _IQC_FP4_DTYPES or (cache == "uint8" and packed_elements == _PACKED_FP4_ELEMENTS)) and scale in _IQC_E8M0_SCALES:
        if width > 0 and scale_count > 0:
            expected_scales = (width + _IQC_MX_GROUP_SIZE - 1) // _IQC_MX_GROUP_SIZE
            return scale_count == expected_scales
        return True
    if cache in _IQC_HIFP4_DTYPES and scale in _IQC_HIFP4_SCALES:
        if width > 0 and scale_count > 0:
            return width % _IQC_HIFP4_GROUP_SIZE == 0 and scale_count == width // _IQC_HIFP4_GROUP_SIZE
        return True
    return False


def _triton_int8_indexer_quant_cache_contract(
    *, rows: int, width: int, source_id: str,
) -> tuple[tuple[TensorGeometry, ...], tuple[TensorGeometry, ...], VectorSemantics]:
    """Build full typed port + VectorSemantics SSA contract for ``_indexer_quant_cache_int8_kernel``."""
    row_shape = (rows, width)
    slot_shape = (rows,)
    scale_shape = (rows, 1)
    x_bytes = rows * width * BF16_BYTES
    slots_bytes = rows * INT32_BYTES
    key_bytes = rows * width
    scale_bytes = rows * FP16_BYTES
    source_slot = Slot.of(NodeId(source_id)) if source_id else EMPTY_SLOT
    tensor_inputs = (
        TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of(row_shape), producer=source_slot),
        TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of(slot_shape)),
        TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.INT8), Slot.of(row_shape)),
        TensorGeometry(PortName("scale_cache"), Slot.of(DTypeCode.FP16), Slot.of(scale_shape)),
    )
    tensor_outputs = (
        TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.INT8), Slot.of(row_shape)),
        TensorGeometry(PortName("scale_cache"), Slot.of(DTypeCode.FP16), Slot.of(scale_shape)),
    )
    x_port = TensorPortContract(
        "x", "ND", DTypeCode.BF16, row_shape, row_shape, x_bytes, x_bytes,
        producer_op_id=source_id, producer_port_name="output",
    )
    slots_port = TensorPortContract("slots", "ND", DTypeCode.INT32, slot_shape, slot_shape, slots_bytes, slots_bytes)
    key_port = TensorPortContract("key_cache", "ND", DTypeCode.INT8, row_shape, row_shape, key_bytes, key_bytes)
    scale_port = TensorPortContract("scale_cache", "ND", DTypeCode.FP16, scale_shape, scale_shape, scale_bytes, scale_bytes)
    max_reduce = ReductionTreeSpec(
        (-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
        RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
    )
    terms = (
        VectorTermBinding(
            "x_fp32", "cast", "convert", ("x",), row_shape, DTypeCode.BF16,
            conversion=Slot.of(CastConversionSpec(DTypeCode.BF16, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
        ),
        VectorTermBinding("abs_x", "unary", "abs", ("x_fp32",), row_shape, DTypeCode.FP32),
        VectorTermBinding("abs_max", "reduce", "max", ("abs_x",), row_shape, DTypeCode.FP32, reduction=Slot.of(max_reduce)),
        VectorTermBinding("scale_fp32", "binary", "div", ("abs_max", _TRITON_IQC_INT8_QUANT_MAX), slot_shape, DTypeCode.FP32),
        VectorTermBinding("scale_bcast", "broadcast", "expand", ("scale_fp32",), row_shape, DTypeCode.FP32),
        VectorTermBinding("normalized", "binary", "div", ("x_fp32", "scale_bcast"), row_shape, DTypeCode.FP32),
        VectorTermBinding(
            "quantized", "cast", "convert", ("normalized",), row_shape, DTypeCode.FP32,
            conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.INT8, RoundingMode.RNE, SaturationMode.SATFINITE)),
        ),
        VectorTermBinding(
            "scale_fp16", "cast", "convert", ("scale_fp32",), scale_shape, DTypeCode.FP32,
            conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.FP16, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
        ),
        VectorTermBinding("key_out", "indexed_move", "scatter", ("quantized", "slots"), row_shape, DTypeCode.INT8),
        VectorTermBinding("scale_out", "indexed_move", "scatter", ("scale_fp16", "slots"), scale_shape, DTypeCode.FP16),
    )
    semantics = VectorSemantics(
        ((PortName("x"), x_port), (PortName("slots"), slots_port)),
        terms,
        ((PortName("key_out"), key_port), (PortName("scale_out"), scale_port)),
        independent_rows=rows,
    )
    return tensor_inputs, tensor_outputs, semantics


def _build_triton_int8_indexer_quant_cache_logical(
    *, store: LogicalOpNode, quantize: LogicalOpNode, inputs: tuple[str, ...], extra: tuple[str, ...],
    rows: int, width: int, fused_members: tuple[str, ...],
) -> LogicalOpNode:
    tensor_inputs, tensor_outputs, semantics = _triton_int8_indexer_quant_cache_contract(
        rows=rows, width=width, source_id=inputs[0] if inputs else "",
    )
    slots_bytes = float(rows * INT32_BYTES)
    declaration = NativeCallDeclaration(
        abi_id=Slot.of(TRITON_INDEXER_QUANT_CACHE_INT8),
        native_kinds=(TRITON_INDEXER_QUANT_CACHE_INT8,),
        inputs=tensor_inputs,
        outputs=tensor_outputs,
    )
    quant = quantize.quant
    execution = store.execution
    return replace(
        store,
        semantic_kind=op_enums.parse_kernel_family(INDEXER_QUANT_CACHE_FAMILY),
        data_deps=tuple(dict.fromkeys((*inputs, *extra), False)),
        ports=replace(strip_legacy_port_shapes(store.ports), tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs),
        semantics=Slot.of(semantics),
        quant=replace(
            store.quant, payload_dtype=Slot.of(DTypeCode.INT8),
            scale_format=Slot.of(DTypeCode.FP16), scale_dtype=Slot.of(DTypeCode.FP16),
            scale_shape=quant.scale_shape, scale_count=quant.scale_count,
            input_dtype=Slot.of(DTypeCode.FP32),
            input_format=quant.input_format, activation_group_size=quant.activation_group_size,
            slot_dtype=Slot.of(DTypeCode.INT32),
        ),
        execution=replace(
            execution,
            lowering=replace(
                execution.lowering,
                native_kind=Slot.of(SymbolName(TRITON_INDEXER_QUANT_CACHE_INT8)),
                native_implementation=Slot.of(declaration),
            ),
            fusion=replace(execution.fusion, fused_members=fused_members),
            memory=replace(
                execution.memory, slot_table_bytes=Slot.of(slots_bytes), single_read_single_write=Slot.of(True),
            ),
            attention=replace(
                execution.attention,
                cache_epilog=Slot.of(SymbolName(TRITON_INDEXER_QUANT_CACHE_INT8)),
                pool_key_indexer=Slot.of(SymbolName(INDEXER_TOP_K_KIND)),
                valid_store_rows=Slot.of(rows),
            ),
        ),
    )


def fuse_triton_int8_indexer_quant_cache_logical(
    nodes: Sequence[LogicalOpNode], *, plan: LayerPlan, arch: str, pcp: int,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Fuse A3 decomposed INT8 indexer quant+cast+2-scatter into ``_indexer_quant_cache_int8_kernel`` in SSA."""
    arch_norm = str(arch or "").strip().upper()
    if (arch_norm != "A3" or pcp > 1 or plan.index_dim != _TRITON_IQC_INT8_WIDTH
            or plan.index_kpool != 1 or plan.cache_kind != "dense"):
        return tuple(nodes)
    is_shipping = (
        shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
        if shipping_available is not None
        else default_abi_registry().is_shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
    )
    if not is_shipping:
        return tuple(nodes)
    by_id = {node.op_id: node for node in nodes}
    for index, key_store in enumerate(nodes):
        if (key_store.semantic_kind != "cache_store" or node_primary_dtype(key_store) != DTypeCode.INT8
                or key_store.execution.attention.cache_kind != Slot.of("index_store")
                or len(key_store.data_deps) != 2):
            continue
        quant_id, scale_store_id = key_store.data_deps
        if quant_id not in by_id or scale_store_id not in by_id:
            continue
        quantize = by_id[quant_id]
        scale_store = by_id[scale_store_id]
        if (quantize.semantic_kind != "quantize" or scale_store.semantic_kind != "cache_store"
                or scale_store.execution.attention.cache_kind != Slot.of("index_scale_store")
                or node_primary_dtype(scale_store).value not in _TRITON_IQC_INT8_SCALES
                or len(scale_store.data_deps) != 1 or scale_store.data_deps[0] not in by_id):
            continue
        scale_cast = by_id[scale_store.data_deps[0]]
        if (scale_cast.semantic_kind != "cast" or scale_cast.data_deps != (quant_id,)
                or node_primary_dtype(scale_cast).value not in _TRITON_IQC_INT8_SCALES):
            continue
        quant = quantize.quant
        q_shape = node_primary_shape(quantize)
        rows = int(q_shape[0]) if q_shape else 0
        if not (0 < rows <= _TRITON_IQC_INT8_MAX_TOKENS):
            continue
        if not _triton_int8_indexer_quant_cache_operands_supported(
            quant.input_format.text_or(node_primary_dtype(quantize).value),
            quant.output_format.text_or(""),
            node_primary_dtype(scale_cast).value,
            packed_elements=quant.packed_elements.value_or(1) or 1,
            width=plan.index_dim,
            scale_count=quant.scale_count.value_or(0),
        ):
            continue
        fused = _build_triton_int8_indexer_quant_cache_logical(
            store=key_store, quantize=quantize, inputs=tuple(quantize.data_deps), extra=(),
            rows=rows, width=plan.index_dim,
            fused_members=(quantize.op_id, scale_cast.op_id, scale_store.op_id, key_store.op_id),
        )
        dropped = {quantize.op_id, scale_cast.op_id, scale_store.op_id}
        rewired: list[LogicalOpNode] = []
        for idx, node in enumerate(nodes):
            if idx == index:
                rewired.append(fused)
                continue
            if node.op_id in dropped:
                continue
            if any(dep in dropped for dep in node.data_deps):
                had_scale_store = scale_store.op_id in node.data_deps
                had_key_store = key_store.op_id in node.data_deps
                new_deps = tuple(dict.fromkeys(
                    (key_store.op_id if dep in dropped else dep for dep in node.data_deps),
                    False,
                ))
                node = replace(node, data_deps=new_deps)
                if had_scale_store:
                    existing = list(node.ports.input_bindings.value_or(()))
                    bound_pairs = {(binding.producer.value, binding.port.value) for binding in existing}
                    added: list[PortBindingRecord] = []
                    if had_key_store and (key_store.op_id, "key_cache") not in bound_pairs:
                        added.append(PortBindingRecord(NodeId(key_store.op_id), PortName("key_cache")))
                    if (key_store.op_id, "scale_cache") not in bound_pairs:
                        added.append(PortBindingRecord(NodeId(key_store.op_id), PortName("scale_cache")))
                    if added:
                        node = replace(node, ports=replace(node.ports, input_bindings=Slot.of((*existing, *added))))
            rewired.append(node)
        return tuple(rewired)
    return tuple(nodes)


def index_row_quantization_logical(
    nodes: Sequence[LogicalOpNode], store_id: str | None, quantize_id: str | None, *,
    width: int, native: bool, arch: str | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str | None]:
    """Fuse index-key quantization and cache scatter into one epilog purely on SSA nodes."""
    if not native or store_id is None or quantize_id is None:
        return tuple(nodes), store_id
    arch_norm = str(arch or "").strip().upper()
    by_id = {node.op_id: node for node in nodes}
    store = by_id.get(store_id)
    quantize = by_id.get(quantize_id)
    if store is None or quantize is None or store.semantic_kind != "cache_store":
        return tuple(nodes), store_id
    if quantize.semantic_kind != "quantize" or quantize_id not in store.data_deps:
        return tuple(nodes), store_id
    quant = quantize.quant
    packed = quant.packed_elements.value_or(1) or 1
    output_format = quant.output_format.text_or("")
    input_format = quant.input_format.text_or(node_primary_dtype(quantize).value)
    scale_format = quant.scale_format.text_or("")
    scale_count = quant.scale_count.value_or(0)
    is_triton_int8 = _triton_int8_indexer_quant_cache_operands_supported(
        input_format, output_format, scale_format,
        packed_elements=packed, width=width, scale_count=scale_count,
    )
    inputs = tuple(quantize.data_deps)
    extra = tuple(dep for dep in store.data_deps if dep != quantize_id)
    execution = store.execution
    if is_triton_int8:
        q_shape = node_primary_shape(quantize)
        rows = int(q_shape[0]) if q_shape else 0
        if (arch_norm != "A3" or shipping_available is None
                or not shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
                or not (0 < rows <= _TRITON_IQC_INT8_MAX_TOKENS)):
            return tuple(nodes), store_id
        fused = _build_triton_int8_indexer_quant_cache_logical(
            store=store, quantize=quantize, inputs=inputs, extra=extra,
            rows=rows, width=width, fused_members=(quantize.op_id, store.op_id),
        )
        kept = [node for node in nodes if node.op_id not in {quantize_id, store_id}]
        kept.append(fused)
        return tuple(kept), fused.op_id
    if not _indexer_quant_cache_available(arch_norm, shipping_available=shipping_available):
        return tuple(nodes), store_id
    if (shipping_available is None or not shipping_available(INDEXER_QUANT_CACHE, arch_norm)
            or not _indexer_quant_cache_operands_supported(
                input_format, output_format, scale_format,
                packed_elements=packed, width=width, scale_count=scale_count,
            )):
        return tuple(nodes), store_id
    fused = replace(
        store,
        semantic_kind=op_enums.parse_kernel_family(INDEXER_QUANT_CACHE_FAMILY),
        data_deps=tuple(dict.fromkeys((*inputs, *extra), False)),
        quant=replace(
            store.quant, payload_dtype=Slot.of(DTypeCode(output_format)),
            scale_format=quant.scale_format, scale_shape=quant.scale_shape,
            scale_count=quant.scale_count, input_format=quant.input_format,
            activation_group_size=quant.activation_group_size,
        ),
        execution=replace(
            execution,
            lowering=replace(execution.lowering, native_kind=Slot.of(SymbolName(INDEXER_QUANT_CACHE))),
            fusion=replace(execution.fusion, fused_members=(quantize.op_id, store.op_id)),
            memory=replace(execution.memory, slot_table_bytes=Slot.of(0.0), single_read_single_write=Slot.of(True)),
            attention=replace(
                execution.attention, cache_epilog=Slot.of(SymbolName(INDEXER_QUANT_CACHE)),
                pool_key_indexer=Slot.of(SymbolName(INDEXER_TOP_K_KIND)),
            ),
        ),
    )
    kept = [node for node in nodes if node.op_id not in {quantize_id, store_id}]
    kept.append(fused)
    return tuple(kept), fused.op_id


def _indexer_matrix_category(quant: QuantSpec | None, role: str) -> str:
    """Resolve role-specific indexer Q/K category with unscanned ``indexer_fp8`` fallback."""
    overrides = dict((quant.category_overrides if quant is not None else ()) or ())
    exclusions = set((quant.exclusions if quant is not None else ()) or ())
    family = role.split(".", 1)[0]
    if role in overrides or role in exclusions or family in overrides or family in exclusions:
        return role
    if "indexer_fp8" in overrides or "indexer_fp8" in exclusions:
        return "indexer_fp8"
    return role


def _resolved_index_k_dtype(plan: LayerPlan, model: ModelSpec | None) -> str:
    if model is None:
        return ""
    owner_id = plan.index_k_owner_layer_id
    fmt_plan = model.layer_plans[owner_id] if 0 <= owner_id < len(model.layer_plans) else plan
    if _lookup_region_decl(model, "index_k", plan=Slot.of(fmt_plan)).present:
        return cache_format(model, "index_k", plan=Slot.of(fmt_plan)).dtype.strip().lower()
    if model.quant.present:
        return model.quant.value.index_dtype.strip().lower()
    return ""


def _indexer_rotates_basis(plan: LayerPlan, model: ModelSpec | None) -> bool:
    """Gate indexer Hadamard rotation on representation/compressor/SFA-quant policy."""
    if (plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
            and plan.index_kpool == 1 and plan.index_input == "hidden"
            and plan.index_dim == _HADAMARD_INDEX_DIM
            and _resolved_index_k_dtype(plan, model) not in _FLOAT_INDEX_DTYPES):
        return True
    return bool(
        plan.compress_ratio > 1
        and plan.compressor_kind == "weighted_pool"
        and plan.index_input != "compressed"
    )


def fold_prescaled_hadamard_basis_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """Fold synthetic ``1/sqrt(d)`` scale nodes into pre-scaled SFA Hadamard weights in pure SSA."""
    rewire: dict[str, str] = {}
    for node in nodes:
        if (node.execution.attention.basis == Slot.of("hadamard")
                and node.execution.pointwise.normalization == Slot.of("inverse_sqrt_width")
                and len(node.data_deps) == 1):
            rewire[node.op_id] = node.data_deps[0]
    if not rewire:
        return tuple(nodes)

    def _remap(op_id: str) -> str:
        return lookup_or(rewire, op_id, op_id)

    kept: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in rewire:
            continue
        new_deps = tuple(_remap(dep) for dep in node.data_deps)
        new_ctrl_deps = tuple(_remap(dep) for dep in node.control_deps)
        new_prods = tuple((idx, _remap(prod), port) for idx, prod, port in node.input_producers)
        ports = node.ports
        new_inputs = tuple(
            replace(inp, producer=Slot.of(NodeId(rewire[inp.producer.value.value])))
            if inp.producer.present and inp.producer.value.value in rewire else inp
            for inp in ports.tensor_inputs
        )
        new_bindings = (
            Slot.of(tuple(
                replace(b, producer=NodeId(rewire[b.producer.value]))
                if b.producer.value in rewire else b
                for b in ports.input_bindings.value
            )) if ports.input_bindings.present else ports.input_bindings
        )
        new_controls = (
            Slot.of(tuple(
                replace(edge, predecessor=NodeId(rewire[edge.predecessor.value]))
                if edge.predecessor.value in rewire else edge
                for edge in ports.control_edges.value
            )) if ports.control_edges.present else ports.control_edges
        )
        if (new_deps != node.data_deps or new_ctrl_deps != node.control_deps
                or new_prods != node.input_producers or new_inputs != ports.tensor_inputs
                or new_bindings != ports.input_bindings or new_controls != ports.control_edges):
            node = replace(
                node, data_deps=new_deps, control_deps=new_ctrl_deps, input_producers=new_prods,
                ports=replace(ports, tensor_inputs=new_inputs, input_bindings=new_bindings, control_edges=new_controls),
            )
        kept.append(node)
    return tuple(kept)


def bind_flash_attention_gate_logical(
    node: LogicalOpNode, *, projected_id: str, gate_id: str, rows: int, width: int, act_dtype: str,
) -> LogicalOpNode:
    """Bind ``_flash_attention_gate_kernel`` with full ports and SFU-preserving ``VectorSemantics`` SSA."""
    shape = (rows, width)
    act_code = DTypeCode(act_dtype)
    payload_bytes = rows * width * int(dtype_bytes(act_dtype))
    projected_src = Slot.of(NodeId(projected_id)) if projected_id else EMPTY_SLOT
    gate_src = Slot.of(NodeId(gate_id)) if gate_id else EMPTY_SLOT
    tensor_inputs = (
        TensorGeometry(PortName("projected"), Slot.of(act_code), Slot.of(shape), producer=projected_src),
        TensorGeometry(PortName("gate"), Slot.of(act_code), Slot.of(shape), producer=gate_src),
    )
    tensor_outputs = (
        TensorGeometry(PortName("out"), Slot.of(act_code), Slot.of(shape)),
    )
    projected_port = TensorPortContract(
        "projected", "ND", act_code, shape, shape, payload_bytes, payload_bytes,
        producer_op_id=projected_id, producer_port_name="output",
    )
    gate_port = TensorPortContract(
        "gate", "ND", act_code, shape, shape, payload_bytes, payload_bytes,
        producer_op_id=gate_id, producer_port_name="output",
    )
    out_port = TensorPortContract("out", "ND", act_code, shape, shape, payload_bytes, payload_bytes)
    if act_code == DTypeCode.FP32:
        terms: tuple[VectorTermBinding, ...] = (
            VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate",), shape, DTypeCode.FP32),
            VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_sigmoid"), shape, DTypeCode.FP32),
        )
    else:
        terms = (
            VectorTermBinding(
                "gate_fp32", "cast", "convert", ("gate",), shape, act_code,
                conversion=Slot.of(CastConversionSpec(act_code, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
            ),
            VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_fp32",), shape, DTypeCode.FP32),
            VectorTermBinding(
                "gate_scale", "cast", "convert", ("gate_sigmoid",), shape, DTypeCode.FP32,
                conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, act_code, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
            ),
            VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_scale"), shape, act_code),
        )
    semantics = VectorSemantics(
        ((PortName("projected"), projected_port), (PortName("gate"), gate_port)),
        terms,
        ((PortName("gated_out"), out_port),),
        independent_rows=0,
    )
    declaration = NativeCallDeclaration(
        abi_id=Slot.of(FLASH_ATTENTION_GATE_KERNEL),
        native_kinds=(FLASH_ATTENTION_GATE_KERNEL,),
        inputs=tensor_inputs,
        outputs=tensor_outputs,
    )
    return replace(
        node,
        ports=replace(strip_legacy_port_shapes(node.ports), tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs),
        semantics=Slot.of(semantics),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                native_kind=Slot.of(SymbolName(FLASH_ATTENTION_GATE_KERNEL)),
                native_implementation=Slot.of(declaration),
            ),
        ),
    )


def _indexer_uses_rmsnorm(plan: LayerPlan | None, model: ModelSpec | None) -> bool:
    """True when the indexer k_norm uses BF16 RMSNorm instead of FP32 LayerNorm."""
    del model
    return (
        (plan.compressor_kind if plan is not None else "") == "gated_ring"
        and (plan.index_input if plan is not None else "") == "compressed"
    )


def _store_rows(
    rows_by_view: Iterable[int], views: Iterable[RequestView], parallel: ParallelSpec, block: int, *,
    contexts: Iterable[int] | None = None, rank_candidates: Iterable[int] | None = None,
    storage_degrees: Iterable[int] | None = None, ratio: int = 1,
) -> int:
    return owned_store_rows(
        rows_by_view, tuple(views), parallel, block, contexts=contexts,
        rank_candidates=rank_candidates, storage_degrees=tuple(storage_degrees) if storage_degrees is not None else None, ratio=ratio,
    )


def _operand_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def build_decomposed_index_quant_store_logical(
    quantize_node: LogicalOpNode, *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase, normalized: str, index_rows: int,
    index_store_rows: int, total_row_b: float, quant: QuantSpec, c2_token_aligned: bool = False,
) -> tuple[LogicalOpNode, tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA FP32-scale dynamic quant update + scale cast + two slot-indexed cache stores."""
    q_quant = quantize_node.quant
    scale_fmt = q_quant.scale_format.value_or("none").strip().lower()
    scale_cnt = q_quant.scale_count.value_or(0)
    scale_row_b = float(scale_cnt * dtype_bytes(scale_fmt)) if (scale_cnt > 0 and scale_fmt not in {"", "none"}) else 0.0
    payload_row_b = float(max(0.0, total_row_b - scale_row_b))
    payload_dtype = q_quant.output_format.text_or(quant.index_dtype).strip().lower()
    updated_quant, scale_dep = quantize_node, normalized
    scale_port = next(
        (s.name for s in quantize_node.logical_outputs[1:] if "scale" in s.name),
        quantize_node.logical_outputs[1].name if len(quantize_node.logical_outputs) > 1 else "",
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_operand_role(phase), stage=stage, requests=requests,
    )
    patches: dict[str, tuple[
        tuple[str, ...], OpPortContract, OpQuantContract | None, OpExecutionContract | None,
        tuple[tuple[int, str, str], ...] | None,
    ]] = {}
    if payload_dtype == "int8" and scale_cnt > 0 and scale_fmt not in {"", "none", "fp32", "float32"}:
        fp32_scale_row_b = scale_cnt * FP32_BYTES
        fp32_scale_bytes = round(index_rows * fp32_scale_row_b)
        updated_outputs = tuple(
            replace(s, dtype=DTypeCode.FP32, logical_bytes=fp32_scale_bytes) if s.name == scale_port else s
            for s in quantize_node.logical_outputs
        )
        updated_geos = tuple(
            replace(g, dtype=Slot.of(DTypeCode.FP32)) if g.port.value == scale_port else g
            for g in quantize_node.ports.tensor_outputs
        )
        updated_quant = replace(
            quantize_node,
            logical_outputs=updated_outputs,
            ports=replace(quantize_node.ports, tensor_outputs=updated_geos),
            quant=replace(q_quant, scale_format=Slot.of(DTypeCode.FP32), scale_dtype=Slot.of(DTypeCode.FP32)),
            execution=replace(quantize_node.execution, memory=replace(
                quantize_node.execution.memory, physical_row_bytes=Slot.of(payload_row_b + fp32_scale_row_b),
            )),
        )
        (cast_val,) = ssa.native_vector(
            ((PortName("x"), ssa.input("x", (index_rows, scale_cnt), DTypeCode.FP32, producer=NodeId(normalized))),),
            family=OpFamilyId("cast"), output_dtype=Slot.of(parse_dtype_code(scale_fmt)),
            extra_deps=(NodeId(normalized),), name="index_scale_cast",
        )
        scale_dep = cast_val.producer
        cast_ports = (
            OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId(normalized), PortName(scale_port)),)))
            if scale_port else OpPortContract()
        )
        patches[scale_dep] = (
            (normalized,), cast_ports,
            OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(op_enums.parse_numeric_format(scale_fmt))),
            None,
            ((0, normalized, scale_port),) if scale_port else None,
        )
    slot_rows = index_rows if c2_token_aligned else index_store_rows
    slots_bytes = float(slot_rows * (C2_SCATTER_COORD_INTS if c2_token_aligned else 1) * INT32_BYTES)
    store_deps: tuple[str, ...] = (normalized,)
    if scale_row_b > 0:
        s_in = ssa.input("x", (max(1, index_store_rows), max(1, int(scale_row_b))), parse_dtype_code(scale_fmt), producer=NodeId(scale_dep))
        s_val = ssa.cache_store(
            s_in, kind="cache_store", cache_kind=Slot.of("index_scale_store"),
            row_bytes=Slot.of(int(scale_row_b)), name="index_scale_store",
        )
        direct_scale = scale_dep == normalized and bool(scale_port)
        s_ports = (
            OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId(normalized), PortName(scale_port)),)))
            if direct_scale else OpPortContract()
        )
        patches[s_val.producer] = (
            (scale_dep,), s_ports, None,
            OpExecutionContract(
                attention=OpAttentionContract(cache_kind=Slot.of("index_scale_store"), cache_visible=Slot.of(True)),
                memory=OpMemoryContract(
                    slot_table_bytes=Slot.of(slots_bytes),
                    memory_accesses=(MemoryAccessDeclaration("index_scale_store", "write", index_store_rows * scale_row_b, residency=Slot.of("cache")),),
                ),
            ),
            ((0, normalized, scale_port),) if direct_scale else None,
        )
        store_deps = (normalized, s_val.producer)
    eff_row_b = payload_row_b if scale_row_b > 0 else total_row_b
    k_in = ssa.input("x", (max(1, index_store_rows), max(1, int(eff_row_b))), parse_dtype_code(payload_dtype), producer=NodeId(normalized))
    k_val = ssa.cache_store(
        k_in, kind="cache_store", cache_kind=Slot.of("index_store"),
        row_bytes=Slot.of(int(eff_row_b)), name="index_store",
    )
    patches[k_val.producer] = (
        store_deps, OpPortContract(), None,
        OpExecutionContract(
            attention=OpAttentionContract(cache_kind=Slot.of("index_store"), cache_visible=Slot.of(True)),
            memory=OpMemoryContract(
                slot_table_bytes=Slot.of(slots_bytes),
                memory_accesses=(MemoryAccessDeclaration("index_store", "write", index_store_rows * eff_row_b, residency=Slot.of("cache")),),
            ),
        ),
        None,
    )
    emitted: list[LogicalOpNode] = []
    for node in ssa.emit_logical_nodes():
        p_deps, p_ports, p_quant, p_exec, p_prods = patches[node.op_id]
        emitted.append(replace(
            node, data_deps=p_deps, ports=p_ports,
            input_producers=p_prods if p_prods is not None else node.input_producers,
            quant=p_quant if p_quant is not None else node.quant,
            execution=p_exec if p_exec is not None else node.execution,
        ))
    return updated_quant, tuple(emitted), k_val.producer


def build_packed_mxfp4_index_store_logical(
    quantize_node: LogicalOpNode, *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase, quant_rows: int, index_store_rows: int, width: int,
) -> LogicalOpNode:
    """Emit fused Triton MXFP4 index quantizer + masked cache write as a pure SSA ``LogicalOpNode``."""
    q_quant = quantize_node.quant
    slots_bytes = float(quant_rows * C2_SCATTER_COORD_INTS * INT32_BYTES)
    q_dt = node_primary_dtype(quantize_node)
    # The Triton writer owns two independent byte arrays. The MXFP4
    # composite includes E8M0, so only the E2M1 payload is a data port.
    data_dt = DTypeCode.FP4_E2M1 if q_dt == DTypeCode.MXFP4 else q_dt
    fmt = q_quant.scale_format.text_or("")
    scale_cnt = q_quant.scale_count.value_or(0)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_operand_role(phase), stage=stage, requests=requests,
    )
    ssa.native_vector(
        ((PortName("x"), ssa.input("x", (index_store_rows, width), q_dt)),),
        family=OpFamilyId("kv_cache_write"), output_dtype=Slot.of(data_dt),
        extra_deps=tuple(NodeId(dep) for dep in quantize_node.data_deps), name="index_store",
    )
    (node,) = ssa.emit_logical_nodes()
    scale_dt = parse_dtype_code(fmt) if fmt and fmt != "none" else DTypeCode.FP8_E8M0
    return replace(
        node, data_deps=quantize_node.data_deps, ports=OpPortContract(),
        logical_outputs=(
            node.logical_outputs[0],
            TensorSpec("index_scales", (index_store_rows, scale_cnt), scale_dt, int(index_store_rows * scale_cnt * dtype_bytes(scale_dt.value))),
        ),
        quant=replace(
            q_quant, payload_dtype=Slot.of(data_dt), native_scale_shape=Slot.of((index_store_rows, scale_cnt)),
            scale_dtype=Slot.of(DTypeCode(fmt)) if fmt and fmt != "none" else EMPTY_SLOT,
            scale_shape=Slot.of((index_store_rows, scale_cnt)),
        ),
        execution=OpExecutionContract(
            attention=OpAttentionContract(valid_store_rows=Slot.of(index_store_rows)),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))),
            memory=OpMemoryContract(slot_table_bytes=Slot.of(slots_bytes)),
            token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(quant_rows)),
        ),
    )
