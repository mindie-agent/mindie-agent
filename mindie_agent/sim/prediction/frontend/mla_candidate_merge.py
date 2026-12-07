# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit distributed candidate exchange and top-k merge calls."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    SHARDED_A3_CAST_OPS_PER_SORT,
    SHARDED_FUSED_SORT_TOPK,
    sharded_candidate_allgather_tiles,
    sharded_fused_sort_eligible,
    sharded_indexer_tile_rows,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    BF16_BYTES,
    CANDIDATE_BYTES,
    FP32_BYTES,
    INT32_BYTES,
    INT64_BYTES,
    MIN_LOG_TOPK,
    MXFP4_INDEXER_NATIVE_KIND,
    SHARDED_FUSED_SORT_BITONIC_HALF,
    SHARDED_GATHER_VECTOR_OPS,
    SHARDED_MERGE_BITONIC_OPS,
    SHARDED_MERGE_COMPARE_OPS,
    SHARDED_MERGE_FINALIZE_OPS,
    SHARDED_NON_PRESORTED_SORT_PASSES,
    SHARDED_NON_PRESORTED_UNPACK_READ_MULT,
    SHARDED_NON_PRESORTED_UNPACK_SELECT_OPS,
    SHARDED_OWNER_PREFIX_COMPARE_OPS,
    SHARDED_OWNER_PREFIX_EXTRA_ITERS,
    SHARDED_OWNER_PREFIX_INTERP_PROBES,
    SHARDED_OWNER_PREFIX_PEER_HEAD_OPS,
    SHARDED_OWNER_PREFIX_PEER_TILE,
    SHARDED_OWNER_PREFIX_REMAP_OPS,
    SHARDED_OWNER_PREFIX_SETUP_OPS,
    SHARDED_PACK_VECTOR_OPS,
    SHARDED_PREPARE_VECTOR_OPS,
    SHARDED_RADIX_DIGIT_BITS,
    SHARDED_RADIX_GATHER_STREAMS,
    SHARDED_RADIX_ID_BITS,
    SHARDED_SCORE_BITS_BF16,
    SHARDED_SCORE_BITS_FP32,
    _is_a5_runtime,
)
from mindie_agent.sim.prediction.values.rewrite import set_input_ports as _set_input_ports
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Device

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.operators import OpSpec

    class _IndexerWorkBuilder(Protocol):
        ops: list[OpSpec]

        def work(
            self, name: str, deps: tuple[str, ...], shape: tuple[int, ...], /, *,
            family: str, dtype: str, flops: float = 0, vector: float = 0,
            read: float = 0, write: float = 0, hbm_read: float | None = None,
            recipe: str | None = None, ports: OpPortContract = ..., execution: OpExecutionContract = ...,
        ) -> str: ...


    class _CandidateBuilder(_IndexerWorkBuilder, Protocol):
        def communicate(
            self, name: str, deps: tuple[str, ...], volume: float, family: str, axis: str, *,
            dtype: str, shape: tuple[int, ...], sharding: OpShardingContract,
        ) -> str: ...


set_input_ports: Callable[[OpSpec, tuple[dict[str, str], ...]], OpSpec] = _set_input_ports


def _candidate_execution(
    kernel: str, *, kernels: tuple[str, ...] = (), fused_sort: bool = False,
) -> OpExecutionContract:
    return OpExecutionContract(
        lowering=OpLoweringContract(
            kernel=Slot.of(SymbolName(kernel)), native_kinds=tuple(SymbolName(name) for name in kernels or (kernel,)),
        ),
        attention=OpAttentionContract(sharded_fused_sort=Slot.of(fused_sort)),
    )


def _candidate_ports(
    *, control_deps: tuple[str, ...] = (), output_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
) -> OpPortContract:
    return OpPortContract(
        control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in control_deps)),
        output_shape=output_shape,
    )


def _machine_vector_cores(machine: Hardware | None) -> int | None:
    if machine is None:
        return None
    dies = machine.dies or ()
    if dies:
        die0 = dies[0]
        aiv = die0.units("vector")
        if aiv > 0:
            return aiv
        units = dict(die0.resource_units or ())
        u_aiv = int(units.get("vector", 0) or 0)
        if u_aiv > 0:
            return u_aiv
    return machine.units("vector") if isinstance(machine, Device) else None


def _emit_unfused_presorted_pack(
    b: _IndexerWorkBuilder, *, deps: tuple[str, ...], suffix: str, tile_rows: int, index_topk: int,
    is_a5: bool, raw_cand_bytes: int, log_k: float,
) -> str:
    """Emit ordered 6-kernel (A5) or 8-kernel (A3 + 2 Cast) presorted local pack sequence.

    Matches ``vllm_ascend/ops/triton/sharded_indexer.py:438-470, 520-539``:
    ``_prepare_local_sort_inputs -> Sort -> [Cast ->] GatherElements[V2]
    -> Sort -> [Cast ->] GatherElements[V2] -> _pack_candidates``.
    """
    tile_elems = tile_rows * index_topk
    gather_kernel = "GatherElements" if is_a5 else "GatherElementsV2"
    idx_bytes = INT64_BYTES if is_a5 else INT32_BYTES
    prep = b.work(
        f"candidate_sort_prepare{suffix}", deps, (tile_rows, index_topk),
        vector=tile_elems * SHARDED_PREPARE_VECTOR_OPS,
        read=tile_elems * raw_cand_bytes,
        write=tile_elems * CANDIDATE_BYTES,
        family="elementwise", dtype="fp32",
        execution=_candidate_execution("_prepare_local_sort_inputs"),
        ports=replace(_candidate_ports(control_deps=deps[1:]), output_count=Slot.of(2)),
    )
    prep_op = replace(b.ops[-1], returns=("keys", "values"))
    b.ops[-1] = set_input_ports(prep_op, (
        {"op": deps[0], "output": "output", "source_op": deps[0]},
        {"op": deps[0], "output": "candidate_scores", "source_op": deps[0]},
    ))
    shape = (tile_rows, index_topk)
    sort_ids, id_idx_dep = _emit_candidate_sort(
        b, prep, "keys", "ids", suffix, shape, log_k, is_a5,
    )
    gather_scores = b.work(
        f"candidate_gather_scores{suffix}", (prep, id_idx_dep), (tile_rows, index_topk),
        vector=tile_elems * SHARDED_GATHER_VECTOR_OPS,
        read=tile_elems * (FP32_BYTES + idx_bytes),
        write=tile_elems * FP32_BYTES,
        family="elementwise", dtype="fp32", recipe="candidate_gather_scores",
        execution=_candidate_execution(gather_kernel),
    )
    b.ops[-1] = set_input_ports(b.ops[-1], (
        {"op": prep, "output": "values", "source_op": prep},
        {"op": id_idx_dep, "output": "indices", "source_op": id_idx_dep},
    ))
    sort_scores, score_idx_dep = _emit_candidate_sort(
        b, gather_scores, "output", "scores", suffix, shape, log_k, is_a5,
    )
    gather_ids = b.work(
        f"candidate_gather_ids{suffix}", (sort_ids, score_idx_dep), (tile_rows, index_topk),
        vector=tile_elems * SHARDED_GATHER_VECTOR_OPS,
        read=tile_elems * (FP32_BYTES + idx_bytes),
        write=tile_elems * FP32_BYTES,
        family="elementwise", dtype="fp32", recipe="candidate_gather_ids",
        execution=_candidate_execution(gather_kernel),
    )
    b.ops[-1] = set_input_ports(b.ops[-1], (
        {"op": sort_ids, "output": "values", "source_op": sort_ids},
        {"op": score_idx_dep, "output": "indices", "source_op": score_idx_dep},
    ))
    pack_seq = (
        ("_prepare_local_sort_inputs", "Sort", "GatherElements",
         "Sort", "GatherElements", "_pack_candidates")
        if is_a5 else
        ("_prepare_local_sort_inputs", "Sort", "Cast", "GatherElementsV2",
         "Sort", "Cast", "GatherElementsV2", "_pack_candidates")
    )
    return b.work(
        f"candidate_pack{suffix}", (gather_ids, sort_scores), (tile_rows, index_topk),
        vector=tile_elems * SHARDED_PACK_VECTOR_OPS,
        read=tile_elems * CANDIDATE_BYTES,
        write=tile_elems * CANDIDATE_BYTES,
        family="elementwise", dtype="int32", recipe="candidate_pack",
        execution=_candidate_execution("_pack_candidates", kernels=pack_seq),
        ports=_candidate_ports(output_shape=Slot.of((tile_rows, index_topk, 2))),
    )


def _emit_candidate_sort(
    b: _IndexerWorkBuilder, source: str, source_output: str, key: str, suffix: str,
    shape: tuple[int, ...], log_k: float, is_a5: bool,
) -> tuple[str, str]:
    elements = math.prod(shape)
    sort = b.work(
        f"candidate_sort_{key}{suffix}", (source,), shape,
        vector=elements * log_k, read=elements * FP32_BYTES,
        write=elements * (FP32_BYTES + INT64_BYTES), family="topk", dtype="fp32",
        recipe="candidate_sort",
        execution=_candidate_execution("Sort"),
        ports=OpPortContract(
            primary_output=Slot.of(PortName("values")),
            tensor_outputs=(
                TensorGeometry(PortName("values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(shape)),
                TensorGeometry(PortName("indices"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(shape)),
            ),
        ),
    )
    b.ops[-1] = set_input_ports(replace(b.ops[-1], returns=("values", "indices")), (
        {"op": source, "output": source_output, "source_op": source},
    ))
    if is_a5:
        return sort, sort
    cast = b.work(
        f"candidate_sort_cast{'_scores' if key == 'scores' else ''}{suffix}", (sort,), shape,
        vector=elements, read=elements * INT64_BYTES, write=elements * INT32_BYTES,
        dtype="int32", family="cast", recipe="candidate_sort_cast",
        execution=_candidate_execution("Cast"),
        ports=OpPortContract(primary_output=Slot.of(PortName("indices"))),
    )
    b.ops[-1] = set_input_ports(b.ops[-1], ({"op": sort, "output": "indices", "source_op": sort},))
    return sort, cast


def _plan_candidate_merge_work(
    *,
    tile_rows: int,
    index_topk: int,
    eff_dcp: int,
    presorted: bool,
    return_local: bool,
    empty_local_shard: bool,
    is_a5: bool,
    log_k: float,
) -> tuple[float, float, float]:
    """Compute source-backed read/write/vector work for ``_merge_owner_prefix`` vs ``_merge_candidates``."""
    tile_elems = tile_rows * index_topk
    if not presorted:
        total_k = max(MIN_LOG_TOPK, eff_dcp * index_topk)
        log_total = math.log2(total_k)
        merge_read_bytes = float(tile_elems * eff_dcp * CANDIDATE_BYTES * SHARDED_NON_PRESORTED_UNPACK_READ_MULT)
        merge_write_bytes = float(tile_elems * eff_dcp * CANDIDATE_BYTES + tile_elems * INT32_BYTES)
        a3_cast_ops = (
            SHARDED_A3_CAST_OPS_PER_SORT * SHARDED_NON_PRESORTED_SORT_PASSES
            if not is_a5 else 0
        )
        merge_vec_ops = float(tile_elems * eff_dcp) * (
            SHARDED_NON_PRESORTED_SORT_PASSES * log_total * SHARDED_MERGE_BITONIC_OPS
            + SHARDED_NON_PRESORTED_UNPACK_SELECT_OPS
            + a3_cast_ops
        )
    elif return_local:
        merge_write_bytes = float(tile_elems * INT32_BYTES)
        if empty_local_shard:
            merge_read_bytes = float(tile_elems * CANDIDATE_BYTES)
            merge_vec_ops = float(tile_elems * SHARDED_OWNER_PREFIX_SETUP_OPS)
        else:
            max_iters = int(math.ceil(log_k)) + SHARDED_OWNER_PREFIX_EXTRA_ITERS
            bisect_iters = max(
                1,
                int(math.ceil(math.log2(max(MIN_LOG_TOPK, index_topk // max(1, eff_dcp))))),
            )
            search_iters = min(max_iters, SHARDED_OWNER_PREFIX_INTERP_PROBES + bisect_iters)
            peer_probe_elems = min(
                index_topk,
                max(
                    SHARDED_OWNER_PREFIX_PEER_TILE,
                    math.ceil(index_topk / max(1, eff_dcp)) + SHARDED_OWNER_PREFIX_PEER_TILE,
                ),
            )
            peer_ranks = max(0, eff_dcp - 1)
            probed_peer_elems = min(tile_elems * peer_ranks, tile_rows * peer_ranks * peer_probe_elems)
            merge_read_bytes = float((tile_elems + probed_peer_elems) * CANDIDATE_BYTES)
            merge_vec_ops = float(
                tile_elems * (SHARDED_OWNER_PREFIX_SETUP_OPS + SHARDED_OWNER_PREFIX_REMAP_OPS)
                + tile_rows * peer_ranks * SHARDED_OWNER_PREFIX_PEER_HEAD_OPS
                + tile_rows * search_iters * peer_ranks * peer_probe_elems * SHARDED_OWNER_PREFIX_COMPARE_OPS
            )
    else:
        block_log = int(math.ceil(math.log2(max(MIN_LOG_TOPK, index_topk))))
        block_k = 1 << block_log
        peer_ranks = max(0, eff_dcp - 1)
        merge_read_bytes = float(tile_elems * eff_dcp * CANDIDATE_BYTES)
        merge_write_bytes = float(tile_elems * INT32_BYTES)
        merge_vec_ops = float(tile_rows) * (
            peer_ranks * block_k * (SHARDED_MERGE_COMPARE_OPS + block_log * SHARDED_MERGE_BITONIC_OPS)
            + block_k * SHARDED_MERGE_FINALIZE_OPS
        )

    return merge_read_bytes, merge_write_bytes, merge_vec_ops


def _bind_sharded_indexer_ports(b: _IndexerWorkBuilder, op: OpSpec) -> OpSpec:
    """Expose the query and cached descales carried by the INT8 indexer caller."""
    if op.recipe != "quant_lightning_indexer":
        return op
    query_id, _, key_id = op.deps[:3]
    by_id = {item.op_id: item for item in b.ops}
    query = by_id.get(query_id)
    key = by_id.get(key_id)
    if query is None or key is None or query.dtype != "int8" or key.dtype != "int8":
        return op
    key_scale = next((dep for dep in key.deps
                      if dep in by_id and by_id[dep].recipe == "index_scale_store"), None)
    if (key_scale is None or key_scale in op.deps
            or not any(value["output"] == "index_scales" for value in produced_values(query))):
        return op
    return set_input_ports(replace(
        op, deps=(*op.deps, key_scale),
    ), (
        {"op": query_id, "output": "payload", "source_op": query_id},
        {"op": query_id, "output": "index_scales", "source_op": query_id},
    ))


def _bind_mxfp4_indexer_ports(
    b: _IndexerWorkBuilder, indexer_id: str, query_id: str, cache_id: str, rows: int, topk: int,
) -> None:
    by_id = {op.op_id: op for op in b.ops}
    indexer = by_id[indexer_id]
    cache = by_id.get(cache_id)
    if (indexer.recipe != "quant_lightning_indexer" or cache is None
            or cache.execution.lowering.native_kind != Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))):
        return
    position = b.ops.index(indexer)
    b.ops[position] = set_input_ports(replace(
        indexer, ports=replace(indexer.ports, output_shape=Slot.of((rows, topk))),
        quant=replace(indexer.quant, output_format=Slot.of("int32")),
    ), (
        {"op": query_id, "output": "payload", "source_op": query_id},
        {"op": query_id, "output": "index_scales", "source_op": query_id},
        {"op": cache_id, "output": "output", "source_op": cache_id},
        {"op": cache_id, "output": "index_scales", "source_op": cache_id},
    ))


def _emit_sharded_candidate_merge(
    b: _CandidateBuilder, topk: str, *, valid: int, index_topk: int, eff_dcp: int,
    runtime: Software | None, machine: Hardware | None,
    score_rows: float | None = None, return_local: bool = True,
) -> str:
    """Emit executable per-tile sharded-indexer pack -> AllGather -> merge.

    Matches upstream ``sharded_indexer.py:36-65`` and ``ops/triton/sharded_indexer.py:186-656``:
      * ``valid <= 0`` returns immediately with zero tiles, zero AllGathers, zero Casts.
      * Presorting and fused merge (``_merge_owner_prefix`` for local output /
        ``_merge_candidates`` otherwise) are enabled only when ``index_topk == 2048``.
      * Fused local sort executes ``ceil((20 + score_bits) / 13)`` radix passes
        (3 passes for BF16 on A5, 4 passes for FP32 on A3).
      * Unfused presorted tiles expand into the explicit 6-kernel A5 (8-kernel A3 with
        2 Casts) sequence: prepare -> sort -> gather -> sort -> gather -> pack.
      * Every tile reads ``(ids, scores)`` from ``topk``; empty owner-prefix ranks
        read only their local ``8K`` packed slice without probing peers; non-presorted
        merges account for ``_unpack_candidates`` scratch write/read traffic.
    """
    n_valid = int(valid)
    if n_valid <= 0:
        return topk
    is_a5 = _is_a5_runtime(runtime, machine)
    r_tile = sharded_indexer_tile_rows(eff_dcp, index_topk)
    cand_tiles = sharded_candidate_allgather_tiles(n_valid, eff_dcp, index_topk)
    if cand_tiles <= 0:
        return topk
    for position, op in enumerate(b.ops):
        if op.op_id != topk:
            continue
        scores = next((tensor for tensor in op.ports.tensor_outputs if tensor.port.value == "candidate_scores"), None)
        if scores is None or not scores.dtype.present:
            raise ModelingError(f"sharded_candidate_scores_required:{topk}")
        shape = (n_valid, index_topk)
        output_ports = tuple(
            replace(tensor, shape=Slot.of(shape),
                    storage_bytes=Slot.of(int(n_valid * index_topk * dtype_bytes(scores.dtype.value))))
            if tensor.port == scores.port else tensor
            for tensor in op.ports.tensor_outputs
        )
        b.ops[position] = _bind_sharded_indexer_ports(b, replace(
            op, returns=tuple(dict.fromkeys((*op.returns, scores.port.value), False)),
            ports=replace(op.ports, output_shape=Slot.of(shape), tensor_outputs=output_ports),
            quant=replace(op.quant, output_dtype=Slot.of(DTypeCode.INT32)),
        ))
        break
    vector_cores = _machine_vector_cores(machine)
    presorted = int(index_topk) == SHARDED_FUSED_SORT_TOPK
    raw_cand_bytes = INT32_BYTES + (BF16_BYTES if is_a5 else FP32_BYTES)
    score_bits = SHARDED_SCORE_BITS_BF16 if is_a5 else SHARDED_SCORE_BITS_FP32
    radix_passes = math.ceil((SHARDED_RADIX_ID_BITS + score_bits) / SHARDED_RADIX_DIGIT_BITS)
    log_k = math.log2(max(MIN_LOG_TOPK, index_topk))
    empty_local_shard = score_rows is not None and float(score_rows) <= 0.0
    remaining = n_valid
    dep = topk
    last_merge = topk
    for tile_idx in range(cand_tiles):
        tile_rows = min(r_tile, remaining)
        remaining -= tile_rows
        tile_elems = tile_rows * index_topk
        tile_fused_sort = presorted and return_local and sharded_fused_sort_eligible(
            world_size=eff_dcp, topk=index_topk, rows=tile_rows, vector_cores=vector_cores,
        )
        suffix = "" if tile_idx == 0 else f"_t{tile_idx}"
        tile_deps: tuple[str, ...] = (dep,) if tile_idx == 0 else (dep, last_merge)
        if not presorted:
            merge_kernels: tuple[str, ...] = (
                ("_unpack_candidates", "Sort", "GatherElements", "Sort", "GatherElements", "_select_local_candidates")
                if is_a5 else
                ("_unpack_candidates", "Sort", "Cast", "GatherElementsV2", "Sort", "Cast", "GatherElementsV2", "_select_local_candidates")
            )
            gather_dep = b.work(
                f"candidate_pack{suffix}", tile_deps, (tile_rows, index_topk),
                vector=tile_elems * SHARDED_PACK_VECTOR_OPS,
                read=tile_elems * raw_cand_bytes,
                write=tile_elems * CANDIDATE_BYTES,
                family="elementwise", dtype="int32", recipe="candidate_pack",
                execution=_candidate_execution("_pack_candidates", fused_sort=False),
                ports=_candidate_ports(control_deps=tile_deps[1:], output_shape=Slot.of((tile_rows, index_topk, 2))),
            )
        elif tile_fused_sort:
            merge_kernels = ("_merge_owner_prefix",) if return_local else ("_merge_candidates",)
            per_pass_ops = (
                SHARDED_FUSED_SORT_BITONIC_HALF * log_k * (log_k + 1.0)
                + SHARDED_RADIX_GATHER_STREAMS * SHARDED_GATHER_VECTOR_OPS
            )
            radix_ops = tile_elems * (radix_passes * per_pass_ops + SHARDED_PACK_VECTOR_OPS)
            gather_dep = b.work(
                f"candidate_pack{suffix}", tile_deps, (tile_rows, index_topk),
                vector=radix_ops,
                read=tile_elems * raw_cand_bytes,
                write=tile_elems * CANDIDATE_BYTES,
                family="elementwise", dtype="int32", recipe="candidate_pack",
                execution=_candidate_execution("_pack_sorted_candidates", fused_sort=True),
                ports=_candidate_ports(control_deps=tile_deps[1:], output_shape=Slot.of((tile_rows, index_topk, 2))),
            )
        else:
            merge_kernels = ("_merge_owner_prefix",) if return_local else ("_merge_candidates",)
            gather_dep = _emit_unfused_presorted_pack(
                b, deps=tile_deps, suffix=suffix,
                tile_rows=tile_rows, index_topk=index_topk,
                is_a5=is_a5,
                raw_cand_bytes=raw_cand_bytes, log_k=log_k,
            )
        if not presorted or tile_fused_sort:
            b.ops[-1] = set_input_ports(b.ops[-1], (
                {"op": topk, "output": "output", "source_op": topk},
                {"op": topk, "output": "candidate_scores", "source_op": topk},
            ))
        gathered = b.communicate(
            f"candidate_gather{suffix}", (gather_dep,),
            tile_elems * CANDIDATE_BYTES * (eff_dcp - 1),
            "allgather", "cp", dtype="int32", shape=(eff_dcp, tile_rows, index_topk, 2),
            sharding=OpShardingContract(comm_group_size=Slot.of(eff_dcp), dcp_degree=Slot.of(eff_dcp)),
        )
        merge_read_bytes, merge_write_bytes, merge_vec_ops = _plan_candidate_merge_work(
            tile_rows=tile_rows, index_topk=index_topk, eff_dcp=eff_dcp,
            presorted=presorted, return_local=return_local, empty_local_shard=empty_local_shard,
            is_a5=is_a5, log_k=log_k,
        )
        last_merge = b.work(
            f"candidate_merge{suffix}", (gathered,), (tile_rows, index_topk),
            vector=merge_vec_ops, read=merge_read_bytes, write=merge_write_bytes,
            dtype="int32", family="topk",
            execution=_candidate_execution(merge_kernels[0], kernels=merge_kernels, fused_sort=tile_fused_sort),
        )
    return last_merge
