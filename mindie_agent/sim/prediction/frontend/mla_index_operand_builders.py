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

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache_format import _lookup_region_decl, cache_format
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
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
    FP16_BYTES,
    INDEXER_QUANT_CACHE,
    INDEXER_QUANT_CACHE_FAMILY,
    INDEXER_QUANT_CACHE_RECIPE,
    INDEXER_TOP_K_KIND,
    INT32_BYTES,
)
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


    class _StoreBuilder(Protocol):
        ops: list[OpSpec]

        def add(self, op: OpSpec, /) -> str: ...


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


def _build_triton_int8_indexer_quant_cache_op(
    *, store: OpSpec, quantize: OpSpec, inputs: tuple[str, ...], extra: tuple[str, ...],
    rows: int, width: int, mte3_bytes: float, fused_members: tuple[str, ...],
) -> OpSpec:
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
    alu_fp32_ops = float(sum(
        term.operations for term in semantics.terms
        if term.pipe_work == "alu" and term.dtype == DTypeCode.FP32
    ))
    return replace(
        store, deps=tuple(dict.fromkeys((*inputs, *extra), False)),
        family=INDEXER_QUANT_CACHE_FAMILY,
        mte2_bytes=quantize.mte2_bytes + slots_bytes, mte3_bytes=mte3_bytes,
        hbm_bytes=quantize.mte2_bytes + slots_bytes + mte3_bytes,
        vector_ops=alu_fp32_ops, dtype=quantize.dtype,
        recipe=TRITON_INDEXER_QUANT_CACHE_INT8_RECIPE,
        ports=replace(store.ports, tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs),
        semantics=Slot.of(semantics),
        quant=replace(
            store.quant, payload_dtype=Slot.of(DTypeCode.INT8),
            scale_format=Slot.of("fp16"), scale_dtype=Slot.of(DTypeCode.FP16),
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


def fuse_triton_int8_indexer_quant_cache(
    ops: list[OpSpec], *, plan: LayerPlan, arch: str, pcp: int,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> None:
    """Fuse A3 decomposed INT8 indexer quant+cast+2-scatter into ``_indexer_quant_cache_int8_kernel``."""
    arch_norm = str(arch or "").strip().upper()
    if (arch_norm != "A3" or pcp > 1 or plan.index_dim != _TRITON_IQC_INT8_WIDTH
            or plan.index_kpool != 1 or plan.cache_kind != "dense"):
        return
    is_shipping = (
        shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
        if shipping_available is not None
        else default_abi_registry().is_shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
    )
    if not is_shipping:
        return
    by_id = {op.op_id: op for op in ops}
    for index, key_store in enumerate(ops):
        if (key_store.family != "cache_store" or key_store.dtype != "int8"
                or key_store.execution.attention.cache_kind != Slot.of("index_store")
                or len(key_store.deps) != 2):
            continue
        quant_id, scale_store_id = key_store.deps
        if quant_id not in by_id or scale_store_id not in by_id:
            continue
        quantize = by_id[quant_id]
        scale_store = by_id[scale_store_id]
        if (quantize.family != "quantize" or scale_store.family != "cache_store"
                or scale_store.execution.attention.cache_kind != Slot.of("index_scale_store")
                or scale_store.dtype not in _TRITON_IQC_INT8_SCALES
                or len(scale_store.deps) != 1 or scale_store.deps[0] not in by_id):
            continue
        scale_cast = by_id[scale_store.deps[0]]
        if (scale_cast.family != "cast" or scale_cast.deps != (quant_id,)
                or scale_cast.dtype not in _TRITON_IQC_INT8_SCALES):
            continue
        quant = quantize.quant
        rows = int(quantize.local_shape[0]) if quantize.local_shape else 0
        if not (0 < rows <= _TRITON_IQC_INT8_MAX_TOKENS):
            continue
        if not _triton_int8_indexer_quant_cache_operands_supported(
            quant.input_format.text_or(quantize.dtype),
            quant.output_format.text_or(""),
            scale_cast.dtype,
            packed_elements=quant.packed_elements.value_or(1) or 1,
            width=plan.index_dim,
            scale_count=quant.scale_count.value_or(0),
        ):
            continue
        fused = _build_triton_int8_indexer_quant_cache_op(
            store=key_store, quantize=quantize, inputs=tuple(quantize.deps), extra=(),
            rows=rows, width=plan.index_dim,
            mte3_bytes=key_store.mte3_bytes + scale_store.mte3_bytes,
            fused_members=(quantize.op_id, scale_cast.op_id, scale_store.op_id, key_store.op_id),
        )
        dropped = {quantize.op_id, scale_cast.op_id, scale_store.op_id}
        ops[index] = fused
        rewired: list[OpSpec] = []
        for op in ops:
            if op.op_id in dropped:
                continue
            if any(dep in dropped for dep in op.deps):
                had_scale_store = scale_store.op_id in op.deps
                had_key_store = key_store.op_id in op.deps
                new_deps = tuple(dict.fromkeys(
                    key_store.op_id if dep in dropped else dep for dep in op.deps
                ))
                op = replace(op, deps=new_deps)
                if had_scale_store:
                    existing = list(op.ports.input_bindings.value_or(()))
                    bound_pairs = {(binding.producer.value, binding.port.value) for binding in existing}
                    added: list[PortBindingRecord] = []
                    if had_key_store and (key_store.op_id, "key_cache") not in bound_pairs:
                        added.append(PortBindingRecord(NodeId(key_store.op_id), PortName("key_cache")))
                    if (key_store.op_id, "scale_cache") not in bound_pairs:
                        added.append(PortBindingRecord(NodeId(key_store.op_id), PortName("scale_cache")))
                    if added:
                        op = replace(op, ports=replace(op.ports, input_bindings=Slot.of((*existing, *added))))
            rewired.append(op)
        ops[:] = rewired
        return


def index_row_quantization(
    builder: _StoreBuilder, store_id: str | None, quantize_id: str | None, *,
    width: int, native: bool, arch: str | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> str | None:
    """Fuse index-key quantization and cache scatter into one epilog.

    The quantization producer already writes exactly one cache row per row
    (payload plus group scales).  Keeping it external makes the synthetic
    ``cache_store`` read that row back and write it again.  The fused epilog
    keeps the BF16 input read and the cache-row write, removes the intermediate
    pair, and preserves the total vector work.
    """
    if not native or store_id is None or quantize_id is None:
        return store_id
    arch_norm = str(arch or "").strip().upper()
    by_id = {op.op_id: op for op in builder.ops}
    store = by_id.get(store_id)
    quantize = by_id.get(quantize_id)
    if store is None or quantize is None or store.family != "cache_store":
        return store_id
    if quantize.family != "quantize" or quantize_id not in store.deps:
        return store_id
    quant = quantize.quant
    packed = quant.packed_elements.value_or(1) or 1
    output_format = quant.output_format.text_or("")
    input_format = quant.input_format.text_or(quantize.dtype)
    scale_format = quant.scale_format.text_or("")
    scale_count = quant.scale_count.value_or(0)
    is_triton_int8 = _triton_int8_indexer_quant_cache_operands_supported(
        input_format, output_format, scale_format,
        packed_elements=packed, width=width, scale_count=scale_count,
    )
    inputs = tuple(quantize.deps)
    extra = tuple(dep for dep in store.deps if dep != quantize_id)
    execution = store.execution
    if is_triton_int8:
        rows = int(quantize.local_shape[0]) if quantize.local_shape else 0
        if (arch_norm != "A3" or shipping_available is None
                or not shipping_available(TRITON_INDEXER_QUANT_CACHE_INT8, arch_norm)
                or not (0 < rows <= _TRITON_IQC_INT8_MAX_TOKENS)):
            return store_id
        fused = _build_triton_int8_indexer_quant_cache_op(
            store=store, quantize=quantize, inputs=inputs, extra=extra,
            rows=rows, width=width, mte3_bytes=store.mte3_bytes,
            fused_members=(quantize.op_id, store.op_id),
        )
        builder.ops = [op for op in builder.ops if op.op_id not in {quantize_id, store_id}]
        return builder.add(fused)
    if not _indexer_quant_cache_available(arch_norm, shipping_available=shipping_available):
        return store_id
    if (shipping_available is None or not shipping_available(INDEXER_QUANT_CACHE, arch_norm)
            or not _indexer_quant_cache_operands_supported(
                input_format, output_format, scale_format,
                packed_elements=packed, width=width, scale_count=scale_count,
            )):
        return store_id
    fused = replace(
        store, deps=tuple(dict.fromkeys((*inputs, *extra), False)),
        family=INDEXER_QUANT_CACHE_FAMILY,
        mte2_bytes=quantize.mte2_bytes, mte3_bytes=store.mte3_bytes,
        hbm_bytes=quantize.mte2_bytes + store.mte3_bytes,
        vector_ops=quantize.vector_ops, dtype=quantize.dtype,
        recipe=INDEXER_QUANT_CACHE_RECIPE,
        quant=replace(store.quant, payload_dtype=Slot.of(DTypeCode(output_format)),
                      scale_format=quant.scale_format, scale_shape=quant.scale_shape,
                      scale_count=quant.scale_count, input_format=quant.input_format,
                      activation_group_size=quant.activation_group_size),
        execution=replace(
            execution,
            lowering=replace(execution.lowering, native_kind=Slot.of(SymbolName(INDEXER_QUANT_CACHE))),
            fusion=replace(execution.fusion, fused_members=(quantize.op_id, store.op_id)),
            memory=replace(execution.memory, slot_table_bytes=Slot.of(0.0), single_read_single_write=Slot.of(True)),
            attention=replace(execution.attention, cache_epilog=Slot.of(SymbolName(INDEXER_QUANT_CACHE)),
                              pool_key_indexer=Slot.of(SymbolName(INDEXER_TOP_K_KIND))),
        ),
    )
    builder.ops = [op for op in builder.ops
                   if op.op_id not in {quantize_id, store_id}]
    return builder.add(fused)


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
    """Gate indexer Hadamard rotation on explicit representation/compressor/SFA-quant policy."""
    fields = model.metadata if model is not None else ()
    exec_meta = declared_field(fields, "attention_execution").value_or({})
    if isinstance(exec_meta, dict) and "index_rotate_basis" in exec_meta:
        return bool(exec_meta["index_rotate_basis"])
    cache_reps = declared_field(fields, "cache_representations").value_or({})
    if isinstance(cache_reps, dict):
        idx_rep = cache_reps.get("index_k")
        if isinstance(idx_rep, dict) and "rotate_basis" in idx_rep:
            return bool(idx_rep["rotate_basis"])
    if (plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
            and plan.index_kpool == 1 and plan.index_input == "hidden"
            and plan.index_dim == _HADAMARD_INDEX_DIM
            and _resolved_index_k_dtype(plan, model) not in _FLOAT_INDEX_DTYPES):
        return True
    return bool(
        plan.compress_ratio > 1
        and (plan.compressor_kind if plan is not None else "") == "weighted_pool"
        and (plan.index_input if plan is not None else "hidden") != "compressed"
    )


def fold_prescaled_hadamard_basis(ops: list[OpSpec]) -> None:
    """Fold synthetic ``1/sqrt(d)`` scale ops into pre-scaled SFA Hadamard weights (``indexer.py:402-406``)."""
    rewire: dict[str, str] = {}
    for op in ops:
        if (op.execution.attention.basis == Slot.of("hadamard")
                and op.execution.pointwise.normalization == Slot.of("inverse_sqrt_width")
                and len(op.deps) == 1):
            rewire[op.op_id] = op.deps[0]
    if not rewire:
        return
    def _remap(op_id: str) -> str:
        if op_id in rewire:
            return rewire[op_id]
        return op_id

    kept: list[OpSpec] = []
    for op in ops:
        if op.op_id in rewire:
            continue
        new_deps = tuple(_remap(dep) for dep in op.deps)
        ports = op.ports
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
        if (new_deps != op.deps or new_inputs != ports.tensor_inputs
                or new_bindings != ports.input_bindings or new_controls != ports.control_edges):
            op = replace(
                op, deps=new_deps,
                ports=replace(ports, tensor_inputs=new_inputs, input_bindings=new_bindings, control_edges=new_controls),
            )
        kept.append(op)
    ops[:] = kept


def bind_flash_attention_gate(
    op: OpSpec, *, projected_id: str, gate_id: str, rows: int, width: int, act_dtype: str,
) -> OpSpec:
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
        op,
        ports=replace(op.ports, tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs),
        semantics=Slot.of(semantics),
        execution=replace(
            op.execution,
            lowering=replace(
                op.execution.lowering,
                native_kind=Slot.of(SymbolName(FLASH_ATTENTION_GATE_KERNEL)),
                native_implementation=Slot.of(declaration),
            ),
        ),
    )


def _indexer_uses_rmsnorm(plan: LayerPlan | None, model: ModelSpec | None) -> bool:
    """True when the indexer k_norm uses BF16 RMSNorm instead of FP32 LayerNorm."""
    fields = model.metadata if model is not None else ()
    exec_meta = declared_field(fields, "attention_execution").value_or({})
    if isinstance(exec_meta, dict) and exec_meta.get("index_norm_kind"):
        return str(exec_meta["index_norm_kind"]).strip().lower() == "rmsnorm"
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
