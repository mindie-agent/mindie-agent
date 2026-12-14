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
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import CP_DECODE_COMM_STREAM
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_pcp_hidden_gather_restore_logical,
)
from mindie_agent.sim.prediction.frontend.index_representation import index_representation_logical
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    compressor_logical,
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _CALLER_ATTENTION_INDEXER_KPOOL,
    DEFAULT_BLOCK_SIZE,
    KV_SCATTER_EPILOG,
    NATIVE_KEYPOOL_IMPLEMENTATION,
    _resolve_arch,
    native_fusion_active,
    raw_eager_requested,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    attach_pcp_hidden_wire_bytes_logical,
)
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    _indexer_matrix_category,
    _indexer_quant_cache_available,
    _indexer_quant_cache_operands_supported,
    _indexer_rotates_basis,
    _indexer_uses_rmsnorm,
    _store_rows,
    build_decomposed_index_quant_store_logical,
    build_packed_mxfp4_index_store_logical,
    index_row_quantization_logical,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_declaration import declare_indexer_logical
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_cache_dtype
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import (
    build_semantic_index_selection_logical,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    index_layer_norm_logical,
    index_rms_norm_logical,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import owned_completed_rows
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    parse_bridge_phase,
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.rotary_builders import text_rotary_logical
from mindie_agent.sim.prediction.frontend.software_bindings import Selection, select
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype
from mindie_agent.sim.prediction.projections import emit_affine_view_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.stack import validate_index_cache_page_geometry
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalMlaBuilder
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _QuantIndexerDeclarationLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
            model: ModelSpec, deps: Sequence[str], views: Sequence[RequestView],
            plan: LayerPlan, quant: QuantSpec, parallel: ParallelSpec, prefix_cache_mode: str, arch: str,
            **options: JsonValue,
        ) -> LogicalOpNode: ...

    class _DeclareRotaryLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, dtype: str, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int, inverse: bool = False,
        ) -> LogicalOpNode: ...


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def build_empty_index_store_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    normalized: str, index_rows: int, width: int, cache_dtype: str,
) -> LogicalOpNode:
    """Emit zero-launch carry view node when no index rows are materialized."""
    dt = parse_dtype_code(cache_dtype)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    ssa.native_vector(
        ((PortName("x"), ssa.input("x", (index_rows, width), dt)),),
        family=OpFamilyId("view"), output_dtype=Slot.of(dt),
        extra_deps=(NodeId(normalized),), name="index_store",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        # An incomplete compression group updates only the rolling state.
        # The existing index cache has no current-step payload producer.
        node, data_deps=(), control_deps=(normalized,),
        ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(normalized)),)), materialized=Slot.of(False)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(cache_kind=Slot.of("index_store"), valid_store_rows=Slot.of(0)),
            lowering=OpLoweringContract(launch_count=Slot.of(0)),
        ),
    )


def upgrade_native_index_store_logical(node: LogicalOpNode, *, rows: int) -> LogicalOpNode:
    """Upgrade a cache_store SSA node into native ``ScatterPaKvCache`` ``kv_cache_write``."""
    from mindie_agent.sim.prediction.frontend.index_cache_builders import SCATTER_PA_KV_SOURCE
    source = replace(SCATTER_PA_KV_SOURCE, name=KV_SCATTER_EPILOG)
    execution = node.execution
    slots_bytes = float(rows * dtype_bytes("int64"))
    return replace(
        node, semantic_kind="kv_cache_write",
        quant=replace(node.quant, slot_dtype=Slot.of(DTypeCode.INT64)),
        execution=replace(
            execution, attention=replace(execution.attention, valid_store_rows=Slot.of(rows)),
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


def build_index_k_proj_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    source_id: str | None, rows: int, index_dim: int, input_width: int, quant: QuantSpec,
    category: str, act_dtype: str = "", output_dtype: str = "",
) -> LogicalOpNode:
    """Emit pure SSA ``index_k`` matmul ``LogicalOpNode`` (zero ``gemm_op``)."""
    act_dt, w_dt, out_dt, comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
        quant, category, rows, index_dim, input_width, activation_dtype=act_dtype, output_dtype=output_dtype,
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (rows, input_width), act_dt, producer=NodeId(source_id) if source_id is not None else None)
    ssa.matmul(
        x_val, weight_shape=(index_dim, input_width), transpose_b=True,
        output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), name="index_k",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node, data_deps=() if source_id is None else (source_id,),
        ports=OpPortContract(), quant=mm_quant, execution=mm_exec,
    )


def build_index_rotary_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    source_id: str, rows: int, index_dim: int, index_rope: int, act_dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA ``index_rotary`` ``LogicalOpNode``."""
    dt = parse_dtype_code(act_dtype)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    ssa.native_vector(
        ((PortName("x"), ssa.input("x", (rows, index_dim), dt)),),
        family=OpFamilyId("rotary"), output_dtype=Slot.of(dt),
        extra_deps=(NodeId(source_id),), name="index_rotary",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node, data_deps=(source_id,), ports=OpPortContract(),
        execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(index_rope))),
    )


def _produce_keypool_index_cache(
    b: LogicalMlaBuilder, plan: LayerPlan, pool_binding: Selection | None,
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
        kp_gather_nodes, kpool_source = emit_pcp_hidden_gather_restore_logical(
            prefix=b.prefix,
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
        b.extend(attach_pcp_hidden_wire_bytes_logical(
            kp_gather_nodes, hidden=model.hidden_size, pcp=int(parallel.pcp),
            act_dtype=model.activation_dtype,
        ))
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
        from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
            producer_logical as native_pool_producer_logical,
        )
        np_result = native_pool_producer_logical(
            prefix=b.prefix, common=b.common, model=b.model, builder_quant=b.quant,
            source=kpool_source, views=kpool_views, plan=plan, quant=quant, padded_tokens=kpool_q,
        )
        b.extend(np_result[0])
        return np_result[1], None
    kp_nodes, stored, fused_key, cache_dtype, entries = index_pool.producer_logical(
        prefix=b.prefix, stage=b.common["stage"], layer=b.common["layer"],
        requests=b.common["requests"], phase=b.common["phase"], source=kpool_source,
        views=kpool_views, plan=plan, model=model, quant=quant, matmul_quant=b.quant,
        padded_tokens=kpool_q,
    )
    b.extend(kp_nodes)
    index_pool.declare_producer_group_logical(
        b.nodes, prefix=b.prefix, emitted=kp_nodes, entries=entries, anchor=stored,
        views=kpool_views, plan=plan, model=model, padded_tokens=kpool_q, cache_dtype=cache_dtype,
    )
    return stored, fused_key


def _emit_index_cache_store(
    b: LogicalMlaBuilder, plan: LayerPlan, views: Sequence[RequestView], model: ModelSpec,
    quant: QuantSpec, normalized: str, *, ratio: int, index_rows: int,
    index_rows_by_view: Sequence[int], quant_rows: int, c2_token_aligned: bool,
    runtime: Software | None, native_indexer: bool, parallel: ParallelSpec, idx_block: int,
    sharded_index: bool, machine: Hardware | None, store_rank_candidates: Sequence[int] | None,
    raw_block: int | None, shipping_available: Callable[[str, str], bool] | None = None,
) -> str:
    phase = parse_bridge_phase(b.placement["phase"])
    if not quant_rows:
        cache_dtype: str = index_cache_dtype(model, plan=plan, phase=phase)
        return b.add(build_empty_index_store_logical(
            prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=phase, normalized=normalized,
            index_rows=index_rows, width=plan.index_dim, cache_dtype=cache_dtype,
        ))
    last = b.nodes[-1]
    quantize_id = (last.op_id if last.semantic_kind == "quantize"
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
    q_input_dtype = q_quant.input_format.text_or(node_primary_dtype(last).value)
    iqc_supported = (
        quantize_id is not None
        and _indexer_quant_cache_available(arch, shipping_available=shipping_available)
        and _indexer_quant_cache_operands_supported(
            q_input_dtype, q_quant.output_format.text_or(""), q_quant.scale_format.text_or(""),
            packed_elements=packed_elems, width=plan.index_dim, scale_count=scale_count,
        )
    )
    if quantize_id is not None and native_indexer and packed_elems > 1 and arch == "A5":
        packed_node = build_packed_mxfp4_index_store_logical(
            last, prefix=b.prefix, stage=b.placement["stage"],
            layer=b.placement["layer"], requests=b.placement["requests"], phase=phase,
            quant_rows=quant_rows, index_store_rows=index_store_rows, width=plan.index_dim,
        )
        b.nodes[:] = [node for node in b.nodes if node.op_id != last.op_id]
        return b.add(packed_node)
    if quant_rows > 0 and index_store_rows <= 0:
        index_store_rows = quant_rows
    if quantize_id is not None and native_indexer and not iqc_supported:
        # Target arch or operand tuple lacks shipping aclnnIndexerQuantCache:
        # keep dynamic quant (FP32 scale) + scale cast + two slot-indexed scatters.
        updated_q, store_nodes, index_store_id = build_decomposed_index_quant_store_logical(
            last, prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=phase, normalized=normalized,
            index_rows=quant_rows, index_store_rows=index_store_rows, total_row_b=total_row_b,
            quant=quant, c2_token_aligned=c2_token_aligned,
        )
        if updated_q is not last:
            b.nodes[-1] = updated_q
        b.extend(store_nodes)
        return index_store_id
    store_dtype: str = index_cache_dtype(model, plan=plan, phase=store_phase)
    index_store = b.store("index_store", (normalized,), index_store_rows, total_row_b, store_dtype, cache_kind="index_store")
    if quantize_id is not None:
        updated_nodes, quantized_store = index_row_quantization_logical(
            b.nodes, index_store, quantize_id, width=plan.index_dim,
            native=native_indexer, arch=arch, shipping_available=shipping_available,
        )
        b.nodes[:] = updated_nodes
        if quantized_store is not None:
            return quantized_store
    if native_indexer:
        store_idx = next(
            (i for i in range(len(b.nodes) - 1, -1, -1) if b.nodes[i].op_id == index_store),
            None,
        )
        if store_idx is not None and b.nodes[store_idx].semantic_kind == "cache_store":
            b.nodes[store_idx] = upgrade_native_index_store_logical(b.nodes[store_idx], rows=index_store_rows)
    return index_store


def _produce_index_cache(
    b: LogicalMlaBuilder, plan: LayerPlan, pool_binding: Selection | None,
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
            arch = _resolve_arch(runtime, machine)
            comp_nodes, _, normalized = compressor_logical(
                prefix=b.prefix, stage=b.common["stage"], layer=b.common["layer"],
                requests=b.common["requests"], phase=parse_bridge_phase(b.common["phase"]),
                quant=b.quant, name="index_compress", source=deps, tokens=valid, padded_tokens=q,
                valid_rows=index_rows, width=plan.index_dim, plan=plan, model=model,
                fused=fused_compressor, arch=arch,
                tokens_by_view=[v.q_len for v in views], shipping_available=shipping_available)
            b.extend(comp_nodes)
            quant_rows = index_rows
            if (not quant_rows and valid > 0 and native_indexer
                    and plan.compressor_kind == "weighted_pool" and arch == "A3"
                    and not cache_format(model, "window", plan=Slot.of(plan), phase=b.placement["phase"]).group_size):
                quant_rows, index_rows, index_rows_by_view = 1, 1, [1]
        else:
            phase_b = parse_bridge_phase(b.placement["phase"])
            if c2_token_aligned:
                wk_quant = QuantSpec(
                    name=model.activation_dtype, weight_format=model.activation_dtype,
                    activation_format=model.activation_dtype, native_format=model.activation_dtype,
                )
                assert index_source is not None
                wk_node = build_index_k_proj_logical(
                    prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                    requests=b.placement["requests"], phase=phase_b, source_id=index_source,
                    rows=producer_rows, index_dim=plan.index_dim, input_width=input_width,
                    quant=wk_quant, category="indexer.wk",
                    act_dtype=model.activation_dtype, output_dtype=model.activation_dtype,
                )
                projected = b.add(wk_node)
            else:
                wk_cat = _indexer_matrix_category(b.quant, "indexer.wk")
                wk_node = build_index_k_proj_logical(
                    prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                    requests=b.placement["requests"], phase=phase_b, source_id=index_source,
                    rows=producer_rows, index_dim=plan.index_dim, input_width=input_width,
                    quant=b.quant, category=wk_cat,
                )
                projected = b.add(wk_node)
            if plan.index_input == "compressed":
                producer = next((node for node in reversed(b.nodes)
                                 if node.op_id == index_source), None)
                if producer is not None and any(
                        value["output"] == "latent"
                        for value in produced_values_logical(producer)):
                    # The packed compressor writes the rotated cache value and
                    # the pre-RoPE latent; the indexer consumes the latent port
                    # before any activation quantizer is inserted.
                    port = {
                        "op": producer.op_id, "output": "latent", "source_op": producer.op_id,
                    }
                    b.nodes[-1] = set_input_ports_logical(b.nodes[-1], (port,))
            if _indexer_uses_rmsnorm(plan, model):
                (norm_node,) = index_rms_norm_logical(
                    prefix=b.prefix, model=model, stage=b.common["stage"],
                    layer=b.common["layer"], requests=b.common["requests"],
                    phase=b.common["phase"], source=projected, rows=producer_rows, width=plan.index_dim,
                )
                normalized = b.add(norm_node)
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
                (norm_node,) = index_layer_norm_logical(
                    prefix=b.prefix, model=model, stage=b.common["stage"],
                    layer=b.common["layer"], requests=b.common["requests"],
                    phase=b.common["phase"], source=projected, rows=producer_rows, width=plan.index_dim,
                    native=not fp32_wrapper, explicit_fp32_wrapper=fp32_wrapper,
                )
                normalized = b.add(norm_node)
                if fp32_wrapper and producer_rows > 0 and model.activation_dtype != "fp32":
                    norm_port = str(produced_values_logical(norm_node)[0]["output"])
                    normalized = emit_affine_view_logical(
                        b.nodes, prefix=b.prefix, common=b.common,
                        name="index_norm_output", producer=normalized,
                        layout=TensorLayout.contiguous((producer_rows, plan.index_dim)),
                        source_dtype=DTypeCode.FP32,
                        realization=AffinePortRealization(
                            "norm",
                            required_dtype=parse_dtype_code(model.activation_dtype),
                            accepts_strided=False,
                            operand_port="" if norm_port == "norm" else norm_port,
                        ),
                    )
            if index_rope:
                partial_rotary = (
                    select(runtime.kernels["lowerings"], "v41_rotary")
                    if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
                    else None
                )
                if partial_rotary is not None:
                    declare_rotary: _DeclareRotaryLogical = partial_rotary.module.declare_logical
                    declared = declare_rotary(
                        prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                        requests=b.placement["requests"], phase=phase_b, dtype=model.activation_dtype,
                        name="index_rotary", deps=(normalized,), tokens=producer_rows,
                        heads=1, head_dim=plan.index_dim, rotary_width=index_rope,
                    )
                    out0 = declared.logical_outputs[0]
                    declared = replace(
                        declared,
                        logical_outputs=(replace(out0, shape=(producer_rows, plan.index_dim)), *declared.logical_outputs[1:]),
                    )
                    normalized = b.add(declared)
                else:
                    rot_node = build_index_rotary_logical(
                        prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                        requests=b.placement["requests"], phase=phase_b, source_id=normalized,
                        rows=producer_rows, index_dim=plan.index_dim, index_rope=index_rope,
                        act_dtype=model.activation_dtype,
                    )
                    if native_fusion_active(runtime, machine):
                        rot_node = text_rotary_logical(rot_node, index_rope, fused=False)
                    normalized = b.add(rot_node)
            quant_rows = producer_rows
        if quant_rows:
            prod_node = next((node for node in reversed(b.nodes) if node.op_id == normalized), None)
            rep_nodes, normalized = index_representation_logical(
                prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                requests=b.placement["requests"], phase=b.placement["phase"],
                name="index_key", value=normalized, rows=quant_rows, width=plan.index_dim,
                quant=quant, model=model, plan=plan,
                rotate_basis=_indexer_rotates_basis(plan, model) and plan.compressor_kind != "weighted_pool",
                producer_node=prod_node, matmul_quant=b.quant,
            )
            b.extend(rep_nodes)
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
    geom_slot = runtime.execution_overrides.index_cache_page_geometry if runtime is not None else EMPTY_SLOT
    if geom_slot.present:
        geom = geom_slot.value
        if geom.manager_block_size or geom.default_kernel_block_size or geom.pages_per_manager_block or geom.layers:
            scope = str(plan.scope or "target")
            native = int(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index)
            owner = int(plan.index_k_owner_layer_id)
            entry_slot = geom.layer_for(f"{scope}:{native}")
            if not entry_slot.present and owner >= 0:
                entry_slot = geom.layer_for(f"{scope}:{owner}")
            entry_mgr = entry_slot.value.manager_block_size if entry_slot.present else 0
            entry_kern = entry_slot.value.kernel_block_size if entry_slot.present else 0
            mgr_blk = (
                (runtime.kv_block_size if runtime is not None else 0)
                or entry_mgr
                or geom.manager_block_size
                or DEFAULT_BLOCK_SIZE
            )
            kern_blk = entry_kern or geom.default_kernel_block_size
            pages = validate_index_cache_page_geometry(
                mgr_blk, kern_blk, require_v1_bounds=require_v1_bounds,
            )
            return mgr_blk, kern_blk, pages
    mgr_blk = int((runtime.kv_block_size if runtime is not None else 0) or DEFAULT_BLOCK_SIZE)
    return mgr_blk, mgr_blk, 1


def _select_index_rows(
    b: LogicalMlaBuilder, plan: LayerPlan, pool_binding: Selection | None,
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
            from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
                restore_producer_order_logical as native_pool_restore_order_logical,
            )
            from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
                selection_logical as native_pool_selection_logical,
            )
            opts = pool_binding.options
            raw_mode: JsonValue = "linear_weighted_query"
            if "score_mode" in opts:
                raw_mode = opts["score_mode"]
            if not isinstance(raw_mode, str):
                raise ModelingError("native_keypool_reference_score_mode_unknown")
            ns_result = native_pool_selection_logical(
                prefix=b.prefix, common=b.common, model=b.model, builder_quant=b.quant,
                query=q_index, weights=weights, cache=index_store, views=views, plan=plan,
                quant=quant, padded_tokens=q, score_mode=raw_mode, hierarchy=hierarchy,
                runtime=runtime, shard_sizes=tuple(shard_sizes) if shard_sizes is not None else None,
                physical_rank=physical_rank, parallel=parallel, machine=machine,
                options=pool_binding.options,
            )
            ns_nodes, topk = ns_result[0], ns_result[1]
            b.extend(ns_nodes)
            if ns_nodes:
                b.nodes[:] = native_pool_restore_order_logical(
                    b.nodes, prefix=b.prefix, prepared=ns_nodes[0].op_id, query=q_index, weights=weights,
                )
        else:
            analytic_options = ({} if native_binding else
                                (pool_binding.options if pool_binding else {}))
            score_mode = analytic_options.get("score_mode", "linear_weighted_query")
            score_implementation = analytic_options.get("score_implementation", "declared")
            if not isinstance(score_mode, str) or not isinstance(score_implementation, str):
                raise ModelingError("index_pool_score_options_require_text")
            sel_nodes, topk, entries = index_pool.selection_logical(
                prefix=b.prefix, stage=b.common["stage"], layer=b.common["layer"],
                requests=b.common["requests"], phase=b.common["phase"],
                query=q_index, weights=weights, cache=index_store, prior_nodes=b.nodes,
                views=views, plan=plan, model=model, quant=quant, padded_tokens=q,
                score_mode=score_mode, score_implementation=score_implementation, runtime=runtime,
            )
            b.extend(sel_nodes)
            index_pool.declare_selection_group_logical(
                b.nodes, prefix=b.prefix, emitted=sel_nodes, entries=entries, anchor=topk,
                views=views, plan=plan, quant=quant, padded_tokens=q, score_mode=score_mode,
            )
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
            declare_logical: _QuantIndexerDeclarationLogical = quant_indexer.module.declare_logical
            qi_node = declare_logical(
                prefix=b.prefix, stage=b.common["stage"], layer=b.common["layer"],
                requests=b.common["requests"], phase=b.common["phase"], model=model,
                deps=selection_deps, views=views, plan=plan, quant=quant, parallel=parallel,
                arch=_resolve_arch(runtime, machine), prefix_cache_mode=runtime.prefix_cache_mode, **quant_indexer.options,
            )
            topk = b.add(qi_node)
            declare_indexer_logical(
                b.nodes, prefix=b.prefix, plan=plan, parallel=parallel,
                model=model, quant=quant, views=views, padded_tokens=q,
                scores=topk, topk=topk)
        else:
            from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
                V1_INVALID_SENTINEL,
                V1_OUTPUT_DTYPE,
                V1_SPARSE_MODE_CAUSAL,
                V1_SPARSE_MODE_NONE,
                SparseIndexerContract,
            )
            from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
                make_op_logical as make_sparse_indexer_node_logical,
            )
            from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
                ARCH22_TOPK_LIMIT,
                LIGHTNING_ABI,
                _spans_from_request_views,
                select_bf16_lightning_indexer_policy,
            )
            from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_cache_format
            w_node = next((item for item in reversed(b.nodes) if item.op_id == weights), None)
            w_out_dtype = (
                str(w_node.quant.output_format.text_or("") or node_primary_dtype(w_node).value
                    or model.activation_dtype).strip().lower()
                if w_node is not None else model.activation_dtype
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
                lightning = li.make_bf16_lightning_node_logical(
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
                declare_indexer_logical(
                    b.nodes, prefix=b.prefix, plan=plan, parallel=parallel,
                    model=model, quant=quant, views=views, padded_tokens=q,
                    scores=topk, topk=topk)
            elif (policy_sel.mode == "v1" and runtime is not None
                    and parallel.cp == 1 and not plan.candidate_filter
                    and (spans := _spans_from_request_views(views))
                    and (total_q := sum(q_i for q_i, _ in spans)) > 0):
                max_kv = max((kv_i for _, kv_i in spans), default=0)
                causal = not bool(plan.noncausal_attention)
                manager_block_size, kernel_page_size, _ = _resolve_index_page_geometry(
                    runtime, plan, require_v1_bounds=True,
                )
                shared_prefix = bool(
                    runtime.prefix_cache_mode == "shared"
                    and runtime.prefix_read_mode != "per_sequence"
                )
                contract = SparseIndexerContract(
                    query_tokens=total_q, scanned_rows=max_kv, index_heads=plan.index_heads,
                    index_dim=plan.index_dim, block_size=1, topk_items=plan.index_topk,
                    fused_topk=True, query_dtype=model.activation_dtype, cache_dtype=idx_cache_dt,
                    head_weight_dtype=w_out_dtype, has_head_weights=True, abi=LIGHTNING_ABI,
                    batch_size=len(spans), shared_prefix=shared_prefix, causal=causal,
                    is_sparse_count_over_2k=plan.index_topk > ARCH22_TOPK_LIMIT,
                    compress_ratio=1, residual_tokens=0, native_split_core=True,
                    request_spans=spans, page_size=kernel_page_size,
                    manager_block_size=manager_block_size, layout_query="TND", layout_key="PA_BSND",
                    output_dtype=V1_OUTPUT_DTYPE, return_values=False,
                    sparse_mode=V1_SPARSE_MODE_CAUSAL if causal else V1_SPARSE_MODE_NONE,
                    invalid_sentinel=V1_INVALID_SENTINEL,
                )
                active_reqs = tuple(v.request_id for v in views if not v.padding)
                (v1_node,) = make_sparse_indexer_node_logical(
                    contract, op_id=b.prefix + ".index_lightning", deps=tuple(selection_deps),
                    stage=stage, layer=plan.index, requests=active_reqs, phase=b.placement["phase"],
                )
                topk = b.add(v1_node)
                declare_indexer_logical(
                    b.nodes, prefix=b.prefix, plan=plan, parallel=parallel,
                    model=model, quant=quant, views=views, padded_tokens=q,
                    scores=topk, topk=topk,
                )
            else:
                sel_nodes, scores_id, topk, selection_quant = build_semantic_index_selection_logical(
                    b.nodes, prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                    requests=b.placement["requests"], phase=parse_bridge_phase(b.placement["phase"]),
                    deps=tuple(selection_deps), views=views, plan=plan, model=model, quant=quant,
                    parallel=parallel, shard=shard, runtime=runtime, score_rows=score_rows,
                    l2_bytes=b.effective_l2_bytes, machine=machine,
                    cp_interleave_size=cp_interleave_size,
                    rank_candidates=rank_candidates, sharded_dcp=sharded_dcp,
                )
                b.extend(sel_nodes)
                declare_indexer_logical(
                    b.nodes, prefix=b.prefix, plan=plan, parallel=parallel, model=model,
                    quant=selection_quant, views=views, padded_tokens=q, scores=scores_id, topk=topk,
                )
    return topk
