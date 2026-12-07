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

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.total_values import Slot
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
    INDEXER_QUANT_CACHE,
    INDEXER_QUANT_CACHE_FAMILY,
    INDEXER_QUANT_CACHE_RECIPE,
    INDEXER_TOP_K_KIND,
)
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


def _indexer_quant_cache_available(
    arch: str, *, shipping_available: Callable[[str, str], bool] | None = None,
) -> bool:
    return (arch in ASCEND_ARCH_FAMILIES and shipping_available is not None
            and shipping_available(INDEXER_QUANT_CACHE, arch))


def _indexer_quant_cache_operands_supported(
    input_dtype: str, payload_dtype: str, scale_dtype: str, *, packed_elements: int = 1,
    width: int = 0, scale_count: int = 0,
) -> bool:
    """Enforce CANN ``indexer_quant_cache_contract.h::IsValidQuantTypes`` & scale stride."""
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
    if not _indexer_quant_cache_available(arch_norm, shipping_available=shipping_available):
        return store_id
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
    if not _indexer_quant_cache_operands_supported(
        quant.input_format.text_or(quantize.dtype), output_format, quant.scale_format.text_or(""),
        packed_elements=packed, width=width, scale_count=quant.scale_count.value_or(0),
    ):
        return store_id
    inputs = tuple(quantize.deps)
    extra = tuple(dep for dep in store.deps if dep != quantize_id)
    execution = store.execution
    fused = replace(
        store, deps=tuple(dict.fromkeys((*inputs, *extra), False)),
        family=INDEXER_QUANT_CACHE_FAMILY,
        mte2_bytes=quantize.mte2_bytes, mte3_bytes=store.mte3_bytes,
        hbm_bytes=quantize.mte2_bytes + store.mte3_bytes,
        vector_ops=quantize.vector_ops, dtype=quantize.dtype,
        recipe=INDEXER_QUANT_CACHE_RECIPE,
        quant=replace(store.quant, payload_dtype=Slot.of(DTypeCode(output_format)),
                      scale_format=quant.scale_format, scale_shape=quant.scale_shape,
                      scale_count=quant.scale_count),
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


def _indexer_rotates_basis(plan: LayerPlan, model: ModelSpec | None) -> bool:
    """Gate indexer Hadamard rotation on explicit representation/compressor policy."""
    fields = model.metadata if model is not None else ()
    exec_meta = declared_field(fields, "attention_execution").value_or({})
    if isinstance(exec_meta, dict) and "index_rotate_basis" in exec_meta:
        return bool(exec_meta["index_rotate_basis"])
    cache_reps = declared_field(fields, "cache_representations").value_or({})
    if isinstance(cache_reps, dict):
        idx_rep = cache_reps.get("index_k")
        if isinstance(idx_rep, dict) and "rotate_basis" in idx_rep:
            return bool(idx_rep["rotate_basis"])
    return bool(
        plan.compress_ratio > 1
        and (plan.compressor_kind if plan is not None else "") == "weighted_pool"
        and (plan.index_input if plan is not None else "hidden") != "compressed"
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
