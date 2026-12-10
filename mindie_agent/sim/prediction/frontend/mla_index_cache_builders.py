# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA index cache writes and resolve the selection boundary."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.cache import index_row_bytes
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, parse_dtype_code
from mindie_agent.sim.ir.conservation import DSA_INDEX_CARRY
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import ROTARY_MULTIPLY_ADD_PASSES, rotary_lane_work
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import CP_DECODE_COMM_STREAM
from mindie_agent.sim.prediction.frontend.context_parallel_ops import emit_pcp_hidden_gather_restore
from mindie_agent.sim.prediction.frontend.index_pool_builders import _represent_index
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _CALLER_ATTENTION_INDEXER_KPOOL,
    C2_SCATTER_COORD_INTS,
    CANDIDATE_BYTES,
    DEFAULT_BLOCK_SIZE,
    FP32_BYTES,
    INT32_BYTES,
    KV_SCATTER_EPILOG,
    MXFP4_INDEXER_NATIVE_KIND,
    NATIVE_KEYPOOL_IMPLEMENTATION,
    _resolve_arch,
    raw_eager_requested,
)
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    _indexer_matrix_category,
    _indexer_quant_cache_available,
    _indexer_quant_cache_operands_supported,
    _indexer_rotates_basis,
    _indexer_uses_rmsnorm,
    _store_rows,
    index_row_quantization,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_declaration import declare_indexer
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_cache_dtype
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import semantic_index_selection
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    index_layer_norm,
    index_rms_norm,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import owned_completed_rows
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.software_bindings import Selection, select
from mindie_agent.sim.prediction.projections import emit_affine_view
from mindie_agent.sim.prediction.values.rewrite import set_input_ports
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import validate_index_cache_page_geometry
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.prediction.frontend.index_pool_builders import (
        _PoolBuilder as _IndexBuilder,
    )
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _PoolProducer(Protocol):
        def __call__(
            self, b: _IndexBuilder, /, *, source: str, views: Sequence[RequestView],
            plan: LayerPlan, model: ModelSpec, quant: QuantSpec, padded_tokens: int,
            **options: JsonValue,
        ) -> tuple[str, str | None]: ...

    class _PoolSelection(Protocol):
        def __call__(
            self, b: _IndexBuilder, /, *, query: str, weights: str, cache: str | None,
            views: Sequence[RequestView], plan: LayerPlan, quant: QuantSpec, padded_tokens: int,
            l2_bytes: float, runtime: Software | None, hierarchy: MemoryHierarchySpec | None,
            shard_sizes: Sequence[int] | None, physical_rank: int | None, parallel: ParallelSpec,
            machine: Hardware | None, **options: JsonValue,
        ) -> str: ...

    class _QuantIndexerDeclaration(Protocol):
        def __call__(
            self, b: _IndexBuilder, /, *, deps: Sequence[str], views: Sequence[RequestView],
            plan: LayerPlan, quant: QuantSpec, parallel: ParallelSpec, prefix_cache_mode: str,
            **options: JsonValue,
        ) -> str: ...


def _emit_decomposed_index_quant_store(
    b: _IndexBuilder, quantize_op: OpSpec, *, normalized: str, index_rows: int,
    index_store_rows: int, total_row_b: float, quant: QuantSpec, c2_token_aligned: bool = False,
) -> str:
    """Emit dynamic-quant FP32 scale output + scale cast + two slot-indexed scatters."""
    q_quant = quantize_op.quant
    scale_fmt = q_quant.scale_format.value_or("none").strip().lower()
    scale_cnt = q_quant.scale_count.value_or(0)
    scale_row_b = (
        scale_cnt * dtype_bytes(scale_fmt)
        if (scale_cnt > 0 and scale_fmt not in {"", "none"}) else 0
    )
    payload_row_b = max(0, total_row_b - scale_row_b)
    payload_dtype = q_quant.output_format.text_or(quant.index_dtype).strip().lower()
    scale_dep = normalized
    # DynamicQuantKernelNpuOpApi.cpp:188 always writes FP32 scale before caller casts to target.
    if payload_dtype == "int8" and scale_cnt > 0 and scale_fmt not in {"", "none", "fp32", "float32"}:
        fp32_scale_row_b = scale_cnt * FP32_BYTES
        dq_write = float(index_rows * (payload_row_b + fp32_scale_row_b))
        b.ops[-1] = replace(
            quantize_op,
            mte3_bytes=dq_write,
            hbm_bytes=quantize_op.mte2_bytes + dq_write,
            quant=replace(q_quant, scale_format=Slot.of("fp32"), scale_dtype=Slot.of(DTypeCode.FP32)),
            execution=replace(quantize_op.execution, memory=replace(
                quantize_op.execution.memory, physical_row_bytes=Slot.of(payload_row_b + fp32_scale_row_b),
            )),
        )
        scale_dep = b.vector(
            "index_scale_cast", (normalized,), index_rows * scale_cnt, 1,
            family="cast", dtype=scale_fmt, shape=Slot.of((index_rows, scale_cnt)),
            read_bytes_override=Slot.of(index_rows * fp32_scale_row_b),
            write_bytes_override=Slot.of(index_rows * scale_row_b),
        )
        cast = b.ops[-1]
        b.ops[-1] = replace(
            cast, quant=replace(cast.quant, input_format=Slot.of("fp32"), output_format=Slot.of(op_enums.parse_numeric_format(scale_fmt))),
        )
    slot_rows = index_rows if c2_token_aligned else index_store_rows
    slot_ints = C2_SCATTER_COORD_INTS if c2_token_aligned else 1
    slots_bytes = float(slot_rows * slot_ints * INT32_BYTES)
    store_deps: tuple[str, ...] = (normalized,)
    if scale_row_b > 0:
        scale_store = b.store(
            "index_scale_store", (scale_dep,), index_store_rows, scale_row_b, scale_fmt, cache_kind="index_scale_store",
        )
        s_op = b.ops[-1]
        b.ops[-1] = replace(
            s_op,
            mte2_bytes=s_op.mte2_bytes + slots_bytes,
            hbm_bytes=s_op.hbm_bytes + slots_bytes,
            execution=replace(s_op.execution, memory=replace(s_op.execution.memory, slot_table_bytes=Slot.of(slots_bytes))),
        )
        store_deps = (normalized, scale_store)
    index_store = b.store(
        "index_store", store_deps, index_store_rows,
        payload_row_b if scale_row_b > 0 else total_row_b, payload_dtype, cache_kind="index_store",
    )
    k_op = b.ops[-1]
    b.ops[-1] = replace(
        k_op,
        mte2_bytes=k_op.mte2_bytes + slots_bytes,
        hbm_bytes=k_op.hbm_bytes + slots_bytes,
        execution=replace(k_op.execution, memory=replace(k_op.execution.memory, slot_table_bytes=Slot.of(slots_bytes))),
    )
    return index_store


def _emit_packed_mxfp4_index_store(
    b: _IndexBuilder, quantize_op: OpSpec, *, quant_rows: int, index_store_rows: int, total_row_b: float, width: int,
) -> str:
    """Fuse Triton MXFP4 index quantizer + masked cache write (``quantize_mxfp4_indexer.py:127``)."""
    q_quant = quantize_op.quant
    slots_bytes = float(quant_rows * C2_SCATTER_COORD_INTS * INT32_BYTES)
    mte2 = float(quantize_op.mte2_bytes) + slots_bytes
    mte3 = float(index_store_rows * total_row_b)
    b.ops = [op for op in b.ops if op.op_id != quantize_op.op_id]
    store = b.work(
        "index_store", tuple(quantize_op.deps), (index_store_rows, width),
        vector=float(quantize_op.vector_ops),
        read=mte2,
        write=mte3,
        family="kv_cache_write",
        dtype=quantize_op.dtype,
        recipe="index_store",
    )
    op = b.ops[-1]
    fmt = q_quant.scale_format.text_or("")
    b.ops[-1] = replace(
        op, returns=("output", "index_scales"),
        quant=replace(
            q_quant, payload_dtype=Slot.of(DTypeCode(quantize_op.dtype)),
            scale_dtype=Slot.of(DTypeCode(fmt)) if fmt and fmt != "none" else EMPTY_SLOT,
            scale_shape=Slot.of((index_store_rows, q_quant.scale_count.value_or(0))),
        ),
        execution=replace(
            op.execution,
            attention=replace(op.execution.attention, valid_store_rows=Slot.of(index_store_rows)),
            lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))),
            memory=replace(op.execution.memory, slot_table_bytes=Slot.of(slots_bytes)),
            token_work=replace(op.execution.token_work, token_aligned_rows=Slot.of(quant_rows)),
        ),
    )
    return store


def _produce_keypool_index_cache(
    b: _IndexBuilder, plan: LayerPlan, pool_binding: Selection | None,
    views: Sequence[RequestView], deps: str, model: ModelSpec, quant: QuantSpec,
    q: int, runtime: Software | None, parallel: ParallelSpec, *, pcp_prefill: bool = False,
) -> tuple[str, str | None]:
    import mindie_agent.sim.prediction.frontend.index_pool_builders as index_pool
    kpool_source, kpool_views, kpool_q = deps, views, q
    if pcp_prefill and int(parallel.pcp) > 1:
        kpool_views = tuple(
            replace(v, q_len=int(v.global_q_len or v.q_len),
                    query_ranges=((0, int(v.global_q_len or v.q_len)),))
            if v.phase == "prefill" else v
            for v in views
        )
        kpool_q = max(q * int(parallel.pcp), sum(v.q_len for v in kpool_views))
        kpool_source = emit_pcp_hidden_gather_restore(
            b.ops, prefix=b.prefix,
            gather_name="pcp_keypool_hidden_gather",
            restore_name="pcp_keypool_hidden_restore",
            stage=b.placement["stage"], layer=plan.index,
            requests=b.placement["requests"], mode=b.placement["phase"],
            dep=deps, local_rows=q, global_rows=kpool_q,
            hidden=model.hidden_size, pcp=int(parallel.pcp),
            act_dtype=model.activation_dtype, runtime=runtime,
            source=_CALLER_ATTENTION_INDEXER_KPOOL.relative_path,
            stream=CP_DECODE_COMM_STREAM,
        )
    native_pool = False
    if pool_binding is not None and pool_binding.name == "ascend_cann_keypool_caller":
        from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
            supported as native_pool_supported,
        )
        # Both native cache production and analytical fallback retain the full K/V batch.
        supported: bool = native_pool_supported(
            views=kpool_views, plan=plan, model=model, quant=quant)
        native_pool = supported
    if native_pool and pool_binding is not None:
        producer: _PoolProducer = pool_binding.module.producer
        return producer(
            b, source=kpool_source, views=kpool_views, plan=plan, model=model, quant=quant,
            padded_tokens=kpool_q, **pool_binding.options)
    produced: tuple[str, str | None] = index_pool.producer(
        b, source=kpool_source, views=kpool_views, plan=plan, model=model, quant=quant,
        padded_tokens=kpool_q)
    return produced


def _emit_index_cache_store(
    b: _IndexBuilder, plan: LayerPlan, views: Sequence[RequestView], model: ModelSpec,
    quant: QuantSpec, normalized: str, *, ratio: int, index_rows: int,
    index_rows_by_view: Sequence[int], quant_rows: int, c2_token_aligned: bool,
    runtime: Software | None, native_indexer: bool, parallel: ParallelSpec, idx_block: int,
    sharded_index: bool, machine: Hardware | None, store_rank_candidates: Sequence[int] | None,
    raw_block: int | None, shipping_available: Callable[[str, str], bool] | None = None,
) -> str:
    if not quant_rows:
        phase = b.placement["phase"]
        cache_dtype: str = index_cache_dtype(model, plan=plan, phase=phase)
        return b.work(
            "index_store", (normalized,), (index_rows, plan.index_dim),
            family="view", dtype=cache_dtype, recipe=DSA_INDEX_CARRY,
            ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(normalized)),)),
                                 materialized=Slot.of(False)),
            execution=OpExecutionContract(
                attention=OpAttentionContract(cache_kind=Slot.of("index_store"), valid_store_rows=Slot.of(0)),
                lowering=OpLoweringContract(launch_count=Slot.of(0)),
            ),
        )
    last = b.ops[-1]
    quantize_id = (last.op_id if last.family == "quantize"
                   and last.op_id == b.prefix + ".index_key_quantize" else None)
    index_store_rows: int
    if sharded_index and index_rows:
        if ratio > 1:
            query_rows = [view.q_len for view in views]
            index_store_rows = _store_rows(
                query_rows, views, parallel,
                int(raw_block) if raw_block is not None else max(1, idx_block * ratio),
                rank_candidates=store_rank_candidates, ratio=ratio,
            )
        else:
            index_store_rows = _store_rows(
                index_rows_by_view, views, parallel, idx_block,
                rank_candidates=store_rank_candidates,
            )
    else:
        index_store_rows = index_rows
    store_phase = b.placement["phase"]
    total_row_b = index_row_bytes(model, plan.index_dim, plan=Slot.of(plan), phase=store_phase or "")
    arch = _resolve_arch(runtime, machine)
    q_quant = last.quant if quantize_id is not None else OpQuantContract()
    packed_elems = q_quant.packed_elements.value_or(1) or 1
    scale_count = q_quant.scale_count.value_or(0)
    q_input_dtype = q_quant.input_format.text_or(last.dtype)
    iqc_supported = (
        quantize_id is not None
        and _indexer_quant_cache_available(arch, shipping_available=shipping_available)
        and _indexer_quant_cache_operands_supported(
            q_input_dtype, q_quant.output_format.text_or(""), q_quant.scale_format.text_or(""),
            packed_elements=packed_elems, width=plan.index_dim, scale_count=scale_count,
        )
    )
    if quantize_id is not None and native_indexer and packed_elems > 1 and arch == "A5":
        return _emit_packed_mxfp4_index_store(
            b, last, quant_rows=quant_rows, index_store_rows=index_store_rows,
            total_row_b=total_row_b, width=plan.index_dim,
        )
    if quantize_id is not None and native_indexer and not iqc_supported:
        # Target arch or operand tuple lacks shipping aclnnIndexerQuantCache:
        # keep dynamic quant (FP32 scale) + scale cast + two slot-indexed scatters.
        return _emit_decomposed_index_quant_store(
            b, last, normalized=normalized, index_rows=quant_rows,
            index_store_rows=index_store_rows, total_row_b=total_row_b, quant=quant,
            c2_token_aligned=c2_token_aligned,
        )
    store_dtype: str = index_cache_dtype(model, plan=plan, phase=store_phase)
    index_store = b.store("index_store", (normalized,), index_store_rows, total_row_b, store_dtype, cache_kind="index_store")
    if quantize_id is not None:
        quantized_store = index_row_quantization(
            b, index_store, quantize_id, width=plan.index_dim,
            native=native_indexer, arch=arch, shipping_available=shipping_available)
        if quantized_store is not None:
            return quantized_store
    if native_indexer:
        from mindie_agent.sim.prediction.frontend.index_cache_builders import (
            SCATTER_PA_KV_RECIPE,
            SCATTER_PA_KV_SOURCE,
        )
        store_op = next((item for item in reversed(b.ops)
                         if item.op_id == index_store), None)
        if store_op is not None and store_op.family == "cache_store":
            source = replace(SCATTER_PA_KV_SOURCE, name=KV_SCATTER_EPILOG)
            execution = store_op.execution
            slots_bytes = float(index_store_rows * dtype_bytes("int64"))
            upgraded = replace(
                store_op, family="kv_cache_write", recipe=SCATTER_PA_KV_RECIPE,
                mte2_bytes=store_op.mte2_bytes + slots_bytes,
                hbm_bytes=store_op.hbm_bytes + slots_bytes,
                quant=replace(store_op.quant, slot_dtype=Slot.of(DTypeCode.INT64)),
                execution=replace(
                    execution, attention=replace(execution.attention, valid_store_rows=Slot.of(index_store_rows)),
                    memory=replace(execution.memory, slot_table_bytes=Slot.of(slots_bytes)),
                    lowering=replace(
                        execution.lowering, native_kind=Slot.of(SymbolName(KV_SCATTER_EPILOG)),
                        native_source=Slot.of(source), zero_external_casts=Slot.of(True),
                    ),
                    kernels=Slot.of(replace(
                        execution.kernels.value_or(KernelExecutionDeclarations()), native_cache_store=Slot.of(True),
                    )),
                ),
            )
            b.ops = [upgraded if item.op_id == index_store else item
                     for item in b.ops]
    return index_store


def _produce_index_cache(
    b: _IndexBuilder, plan: LayerPlan, pool_binding: Selection | None,
    views: Sequence[RequestView], deps: str, model: ModelSpec, quant: QuantSpec, q: int,
    long_store: str | None, compressed_latent: str | None, ratio: int, valid: int,
    fused_compressor: bool, runtime: Software | None, native_indexer: bool, index_rope: int,
    parallel: ParallelSpec, idx_block: int, sharded_index: bool, *, pcp_prefill: bool = False,
    machine: Hardware | None = None, store_rank_candidates: Sequence[int] | None = None,
    raw_block: int | None = None, shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[str | None, str | None]:
    index_store: str | None = None
    pool_weights: str | None = None
    if plan.owns_index_k and plan.index_kpool > 1:
        index_store, pool_weights = _produce_keypool_index_cache(
            b, plan, pool_binding, views, deps, model, quant, q, runtime, parallel,
            pcp_prefill=pcp_prefill,
        )
    elif plan.owns_index_k:
        index_source = long_store if plan.index_input == "compressed" else deps
        if plan.index_input == "compressed":
            if compressed_latent is not None:
                index_source = compressed_latent
            elif cache_format(model, "compressed_kv").group_size:
                raise ModelingError("packed_compressed_indexer_requires_pre_rope_latent_producer")
        index_rows_by_view: list[int] = []
        for view in views:
            owned_rows: int = owned_completed_rows(view, ratio)
            index_rows_by_view.append(owned_rows)
        index_rows = sum(index_rows_by_view)
        c2_token_aligned = (
            plan.index_input == "compressed"
            and plan.compressor_kind == "gated_ring"
        )
        producer_rows = valid if (c2_token_aligned or plan.index_input != "compressed") else index_rows
        input_width = plan.head_dim if plan.index_input == "compressed" else model.hidden_size
        normalized: str
        if plan.compress_ratio > 1 and plan.index_input == "hidden":
            from mindie_agent.sim.prediction.frontend.mla_compression_builders import compressor
            normalized = compressor(
                b, name="index_compress", source=deps, tokens=valid, padded_tokens=q,
                valid_rows=index_rows, width=plan.index_dim, plan=plan, model=model,
                fused=fused_compressor, arch=_resolve_arch(runtime, machine),
                tokens_by_view=[v.q_len for v in views], shipping_available=shipping_available)
            quant_rows = index_rows
        else:
            if c2_token_aligned:
                # Upstream ``deepseek_v41/indexer.py:85`` creates ``wk`` as unquantized BF16 nn.Linear.
                wk_quant = QuantSpec(
                    name=model.activation_dtype,
                    weight_format=model.activation_dtype,
                    activation_format=model.activation_dtype,
                    native_format=model.activation_dtype,
                )
                assert index_source is not None
                projected = b.add(gemm_op(
                    op_id=b.prefix + ".index_k", deps=(index_source,),
                    m=producer_rows, n=plan.index_dim, k=input_width,
                    quant=wk_quant, category="indexer.wk", recipe="index_k",
                    activation_dtype=model.activation_dtype,
                    output_dtype=model.activation_dtype, **b.placement,
                ))
            else:
                projected = b.matrix(
                    "index_k", () if index_source is None else (index_source,), producer_rows, plan.index_dim,
                    input_width,
                    category=_indexer_matrix_category(b.quant, "indexer.wk"),
                )
            if plan.index_input == "compressed":
                producer = next((op for op in reversed(b.ops)
                                 if op.op_id == index_source), None)
                if producer is not None and any(
                        value["output"] == "latent"
                        for value in produced_values(producer)):
                    # The packed compressor writes the rotated cache value and
                    # the pre-RoPE latent; the indexer consumes the latent port
                    # before any activation quantizer is inserted.
                    port = {
                        "op": producer.op_id, "output": "latent", "source_op": producer.op_id,
                    }
                    rebound: OpSpec = set_input_ports(b.ops[-1], (port,))
                    b.ops[-1] = rebound
            if _indexer_uses_rmsnorm(plan, model):
                normalized = index_rms_norm(
                    b, source=projected, rows=producer_rows, width=plan.index_dim)
            else:
                explicit_quant_indexer = False
                if runtime is not None:
                    default_lowerings: JsonObject = {}
                    raw_lowerings = runtime.kernels.get("lowerings", default_lowerings) or default_lowerings
                    if not isinstance(raw_lowerings, dict):
                        raise ModelingError("implementation_lowerings_require_mapping")
                    lowerings = dict(raw_lowerings)
                    explicit_quant_indexer = select(lowerings, "quant_lightning_indexer") is not None
                fp32_wrapper = (
                    not explicit_quant_indexer
                    and quant.index_dtype in {"bf16", "fp16"}
                )
                normalized = index_layer_norm(
                    b, source=projected, rows=producer_rows, width=plan.index_dim,
                    native=not fp32_wrapper,
                    explicit_fp32_wrapper=fp32_wrapper)
                if fp32_wrapper and producer_rows > 0 and model.activation_dtype != "fp32":
                    normalized = emit_affine_view(
                        b, "index_norm_output", normalized,
                        TensorLayout.contiguous((producer_rows, plan.index_dim)),
                        DTypeCode.FP32,
                        AffinePortRealization(
                            "norm",
                            required_dtype=parse_dtype_code(model.activation_dtype),
                            accepts_strided=False,
                        ),
                    )
            if index_rope:
                partial_rotary = (
                    select(runtime.kernels["lowerings"], "v41_rotary")
                    if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
                    else None
                )
                if partial_rotary is not None:
                    normalized = partial_rotary.module.declare(
                        b, name="index_rotary", deps=(normalized,), tokens=producer_rows,
                        heads=1, head_dim=plan.index_dim, rotary_width=index_rope,
                    )
                    declared = b.ops.pop()
                    normalized = b.vector(
                        "index_rotary", declared.deps, int(declared.vector_ops), 1,
                        family="rotary", dtype=declared.dtype,
                        shape=Slot.of((producer_rows, plan.index_dim)),
                        execution=declared.execution,
                        read_bytes_override=Slot.of(declared.mte2_bytes),
                        write_bytes_override=Slot.of(declared.mte3_bytes),
                    )
                    b.ops[-1] = replace(
                        b.ops[-1],
                        hbm_bytes=declared.hbm_bytes,
                        ports=declared.ports,
                        semantics=declared.semantics,
                        provenance=declared.provenance,
                        source_boundary=declared.source_boundary,
                    )
                else:
                    act_b = dtype_bytes(model.activation_dtype)
                    normalized = b.vector(
                        "index_rotary", (normalized,),
                        rotary_lane_work(ROTARY_MULTIPLY_ADD_PASSES, producer_rows, index_rope, producer_rows, index_rope // 2), 1,
                        family="rotary", shape=Slot.of((producer_rows, plan.index_dim)),
                        execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(index_rope))),
                        read_bytes_override=Slot.of(producer_rows * (
                            index_rope * act_b + index_rope * CANDIDATE_BYTES)),
                        write_bytes_override=Slot.of(producer_rows * index_rope * act_b))
            quant_rows = producer_rows
        if quant_rows:
            normalized = _represent_index(
                b, "index_key", normalized, quant_rows, plan.index_dim,
                quant=quant, model=model, rotate_basis=_indexer_rotates_basis(plan, model))
        index_store = _emit_index_cache_store(
            b, plan, views, model, quant, normalized,
            ratio=ratio, index_rows=index_rows, index_rows_by_view=index_rows_by_view,
            quant_rows=quant_rows, c2_token_aligned=c2_token_aligned,
            runtime=runtime, native_indexer=native_indexer, parallel=parallel,
            idx_block=idx_block, sharded_index=sharded_index, machine=machine,
            store_rank_candidates=store_rank_candidates, raw_block=raw_block,
            shipping_available=shipping_available,
        )
    return index_store, pool_weights


def _resolve_index_page_geometry(
    runtime: Software | None,
    plan: LayerPlan,
    *,
    require_v1_bounds: bool,
) -> tuple[int, int, int]:
    """Resolve ``(manager_block_size, kernel_block_size, pages_per_manager_block)`` from cache ABI."""
    geom = declared_field(runtime.metadata if runtime is not None else (), "index_cache_page_geometry").value_or(JsonNull.NULL)
    if geom is not JsonNull.NULL and not isinstance(geom, dict):
        raise ModelingError("operator_record_expected:index_cache_page_geometry")
    if isinstance(geom, dict) and geom:
        layer_map = geom.get("layers", JsonNull.NULL)
        scope = str(plan.scope or "target")
        native = int(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index)
        owner = int(plan.index_k_owner_layer_id)
        entry: JsonValue = JsonNull.NULL
        if isinstance(layer_map, dict):
            entry = layer_map.get(f"{scope}:{native}") or (
                layer_map.get(f"{scope}:{owner}", JsonNull.NULL) if owner >= 0 else JsonNull.NULL
            )
        mgr_blk = (
            (runtime.kv_block_size if runtime is not None else 0)
            or _index_geometry_int(entry, "manager_block_size")
            or _index_geometry_int(geom, "manager_block_size")
            or DEFAULT_BLOCK_SIZE
        )
        kern_blk = _index_geometry_int(entry, "kernel_block_size") or _index_geometry_int(geom, "default_kernel_block_size")
        pages = validate_index_cache_page_geometry(
            mgr_blk, kern_blk, require_v1_bounds=require_v1_bounds,
        )
        return mgr_blk, kern_blk, pages
    mgr_blk = int((runtime.kv_block_size if runtime is not None else 0) or DEFAULT_BLOCK_SIZE)
    return mgr_blk, mgr_blk, 1


def _index_geometry_int(record: JsonValue, key: str) -> int:
    value = record.get(key, JsonNull.NULL) if isinstance(record, dict) else JsonNull.NULL
    if value is JsonNull.NULL:
        return 0
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return int(value)
    raise ModelingError(f"operator_integer_expected:{key}")


def _select_index_rows(
    b: _IndexBuilder, plan: LayerPlan, pool_binding: Selection | None,
    views: Sequence[RequestView], model: ModelSpec, quant: QuantSpec, q_index: str,
    weights: str, index_store: str | None, q: int, runtime: Software | None,
    hierarchy: MemoryHierarchySpec | None, shard_sizes: Sequence[int] | None,
    selection_deps: Sequence[str], parallel: ParallelSpec, stage: int, ratio: int, shard: int,
    score_rows: float | None, *, machine: Hardware | None = None,
    cp_interleave_size: int | None = None, physical_rank: int | None = None,
    rank_candidates: Sequence[int] | None = None, sharded_dcp: int | None = None,
) -> str:
    """[Cohesive-Pipeline] Lower sparse indexer row selection across native/analytic keypool and DCP sharding paths."""
    topk: str
    if plan.index_kpool > 1:
        import mindie_agent.sim.prediction.frontend.index_pool_builders as index_pool
        native_binding = bool(
            pool_binding
            and pool_binding.name == NATIVE_KEYPOOL_IMPLEMENTATION)
        native_pool = False
        if native_binding:
            from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
                supported as native_pool_supported,
            )
            supported: bool = native_pool_supported(
                views=views, plan=plan, model=model, quant=quant)
            native_pool = supported
        if index_store is None:
            raise ModelingError("index_pool_selection_requires_cache")
        if native_pool and pool_binding is not None:
            native_selection: _PoolSelection = pool_binding.module.selection
            topk = native_selection(
                b, query=q_index, weights=weights, cache=index_store,
                views=views, plan=plan, quant=quant, padded_tokens=q,
                l2_bytes=b.effective_l2_bytes, runtime=runtime,
                hierarchy=hierarchy, shard_sizes=shard_sizes,
                physical_rank=physical_rank, parallel=parallel, machine=machine,
                **pool_binding.options)
        else:
            analytic_options = ({} if native_binding else
                                (pool_binding.options if pool_binding else {}))
            score_mode = analytic_options.get("score_mode", "linear_weighted_query")
            score_implementation = analytic_options.get("score_implementation", "declared")
            if not isinstance(score_mode, str) or not isinstance(score_implementation, str):
                raise ModelingError("index_pool_score_options_require_text")
            topk = index_pool.selection(
                b, query=q_index, weights=weights, cache=index_store,
                views=views, plan=plan, quant=quant, padded_tokens=q,
                l2_bytes=b.effective_l2_bytes, runtime=runtime,
                score_mode=score_mode, score_implementation=score_implementation)
    else:
        empty_lowerings: JsonObject = {}
        lowerings = runtime.kernels.get("lowerings", empty_lowerings) if runtime else empty_lowerings
        if not isinstance(lowerings, dict):
            raise AttributeError(f"'{type(lowerings).__name__}' object has no attribute 'get'")
        quant_indexer = select(lowerings, "quant_lightning_indexer") if runtime else None
        explicit_li_raw = lowerings.get("lightning_indexer")
        has_explicit_li = "lightning_indexer" in lowerings and explicit_li_raw is not None
        bf16_indexer = (
            select(lowerings, "lightning_indexer")
            if runtime and not quant_indexer and has_explicit_li and explicit_li_raw != "analytical"
            else None
        )
        if quant_indexer:
            assert runtime is not None
            declare: _QuantIndexerDeclaration = quant_indexer.module.declare
            topk = declare(
                b, deps=selection_deps, views=views, plan=plan,
                quant=quant, parallel=parallel, prefix_cache_mode=runtime.prefix_cache_mode,
                **quant_indexer.options)
            declare_indexer(
                b.ops, prefix=b.prefix, plan=plan, parallel=parallel,
                model=model, quant=quant, views=views, padded_tokens=q,
                scores=topk, topk=topk)
            # This explicit arch22 source owns its per-query key/scale
            # ledger. Shared capacity does not establish batch read reuse.
        else:
            from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
                V1_INVALID_SENTINEL,
                V1_OUTPUT_DTYPE,
                V1_SPARSE_MODE_CAUSAL,
                V1_SPARSE_MODE_NONE,
                SparseIndexerContract,
            )
            from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
                make_op as make_sparse_indexer_op,
            )
            from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
                ARCH22_TOPK_LIMIT,
                LIGHTNING_ABI,
                _spans_from_request_views,
                select_bf16_lightning_indexer_policy,
            )
            from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_cache_format
            w_op = next((item for item in reversed(b.ops) if item.op_id == weights), None)
            w_out_dtype = (
                str(w_op.quant.output_format.text_or("") or w_op.dtype
                    or model.activation_dtype).strip().lower()
                if w_op is not None else model.activation_dtype
            )
            idx_cache_dt: str = index_cache_dtype(model, plan=plan, phase=b.placement["phase"])
            idx_fmt: CacheFormat = index_cache_format(model)
            policy_sel = select_bf16_lightning_indexer_policy(
                arch=_resolve_arch(runtime, machine),
                layers=(plan,),
                query_dtype=model.activation_dtype,
                cache_dtype=idx_cache_dt,
                packed_elements=idx_fmt.packed_elements,
                weight_dtype=w_out_dtype,
                cp=int(parallel.cp or 1),
                raw_eager=raw_eager_requested(runtime),
                explicit_lowering=(bf16_indexer.name if bf16_indexer is not None else explicit_li_raw),
                has_explicit_lowering=has_explicit_li,
            )
            if (policy_sel.mode == "v2" and bf16_indexer is not None and len(views) == 1
                    and parallel.cp == 1 and not plan.candidate_filter):
                import mindie_agent.sim.prediction.frontend.sparse_builders as li
                if bf16_indexer.name != li.BF16_V2_IMPLEMENTATION:
                    raise ModelingError("mla_lightning_indexer_selected_not_bf16")
                view = views[0]
                _, v2_page_size, _ = _resolve_index_page_geometry(
                    runtime, plan, require_v1_bounds=False,
                )
                lightning_deps = tuple(selection_deps)
                lightning: OpSpec = li.make_bf16_lightning_op(
                    query_rows=view.q_len, context=view.context,
                    op_id=b.prefix + ".index_lightning",
                    deps=lightning_deps, stage=stage, layer=plan.index,
                    requests=(view.request_id,), phase=b.placement["phase"],
                    heads=plan.index_heads, head_dim=plan.index_dim,
                    topk=plan.index_topk, compression=ratio,
                    page_size=v2_page_size,
                    kv_heads=1, query_dtype=model.activation_dtype,
                    cache_dtype=idx_cache_dt,
                    weight_dtype=w_out_dtype,
                    query_lengths=(view.q_len,), context_lengths=(view.context,),
                    binding_revision=str(runtime.stack_version if runtime is not None else "unknown"),
                    runtime_version=str(runtime.stack_version if runtime is not None else "unknown"),
                )
                topk = b.add(lightning)
                declare_indexer(
                    b.ops, prefix=b.prefix, plan=plan, parallel=parallel,
                    model=model, quant=quant, views=views, padded_tokens=q,
                    scores=topk, topk=topk)
            elif (policy_sel.mode == "v1" and runtime is not None
                    and parallel.cp == 1 and not plan.candidate_filter):
                spans = _spans_from_request_views(views)
                total_q = sum(q_i for q_i, _ in spans)
                max_kv = max((kv_i for _, kv_i in spans), default=0)
                if spans and total_q > 0:
                    causal = not bool(plan.noncausal_attention)
                    manager_block_size, kernel_page_size, _ = _resolve_index_page_geometry(
                        runtime, plan, require_v1_bounds=True,
                    )
                    shared_prefix = bool(
                        runtime.prefix_cache_mode == "shared"
                        and runtime.prefix_read_mode != "per_sequence"
                    )
                    contract = SparseIndexerContract(
                        query_tokens=total_q,
                        scanned_rows=max_kv,
                        index_heads=plan.index_heads,
                        index_dim=plan.index_dim,
                        block_size=1,
                        topk_items=plan.index_topk,
                        fused_topk=True,
                        query_dtype=model.activation_dtype,
                        cache_dtype=idx_cache_dt,
                        head_weight_dtype=w_out_dtype,
                        has_head_weights=True,
                        abi=LIGHTNING_ABI,
                        batch_size=len(spans),
                        shared_prefix=shared_prefix,
                        causal=causal,
                        is_sparse_count_over_2k=plan.index_topk > ARCH22_TOPK_LIMIT,
                        compress_ratio=1,
                        residual_tokens=0,
                        native_split_core=True,
                        request_spans=spans,
                        page_size=kernel_page_size,
                        manager_block_size=manager_block_size,
                        layout_query="TND",
                        layout_key="PA_BSND",
                        output_dtype=V1_OUTPUT_DTYPE,
                        return_values=False,
                        sparse_mode=V1_SPARSE_MODE_CAUSAL if causal else V1_SPARSE_MODE_NONE,
                        invalid_sentinel=V1_INVALID_SENTINEL,
                    )
                    active_reqs = tuple(v.request_id for v in views if not v.padding)
                    topk = b.add(make_sparse_indexer_op(
                        contract,
                        op_id=b.prefix + ".index_lightning",
                        deps=tuple(selection_deps),
                        stage=stage,
                        layer=plan.index,
                        requests=active_reqs,
                        phase=b.placement["phase"],
                    ))
                    declare_indexer(
                        b.ops, prefix=b.prefix, plan=plan, parallel=parallel,
                        model=model, quant=quant, views=views, padded_tokens=q,
                        scores=topk, topk=topk)
                else:
                    topk = semantic_index_selection(
                        b, deps=tuple(selection_deps), views=views, plan=plan, model=model,
                        quant=quant, parallel=parallel, shard=shard, prefix=b.prefix,
                        padded_tokens=q, runtime=runtime, score_rows=score_rows,
                        l2_bytes=b.effective_l2_bytes, machine=machine,
                        cp_interleave_size=cp_interleave_size,
                        rank_candidates=rank_candidates, sharded_dcp=sharded_dcp)
            else:
                topk = semantic_index_selection(
                    b, deps=tuple(selection_deps), views=views, plan=plan, model=model,
                    quant=quant, parallel=parallel, shard=shard, prefix=b.prefix,
                    padded_tokens=q, runtime=runtime, score_rows=score_rows,
                    l2_bytes=b.effective_l2_bytes, machine=machine,
                    cp_interleave_size=cp_interleave_size,
                    rank_candidates=rank_candidates, sharded_dcp=sharded_dcp)
    return topk
