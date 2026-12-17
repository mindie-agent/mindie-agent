# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sparse indexer, DCP, collective transport, and quantized matrix query projectors.

[Role]
  Register dict-dispatched domain port projectors (``INDEXER_COMM_PROJECTORS``)
  for sparse indexers (QLI/MXFP4/FP8/int8 DCP), KeyPool, region summaries,
  DCP merge, HCCL collectives, MC2 CombineV3, shared SwiGLU, and quantized
  matrix callers.
[Invariants]
  Pure value transformations returning updated ``AbiQueryKey`` or ``None`` to
  fall through to declarative port-role specs; strictly Layer 3 acyclic.
[Timeouts & Locks]
  In-memory tuple/dataclass transforms only; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input queries or nodes.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
)
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .types import (
    MXFP4_DTYPES,
    MXFP4_INDEX_DATA_BYTES,
    MXFP4_INDEX_FORMAT,
    MXFP4_INDEX_SCALE_BYTES,
    MXFP4_INDEX_WIDTH,
    MXFP4_SLOT_COORDS,
    AbiCallContext,
    AbiDescriptor,
    collective_rank_count,
    dense_port,
    project_ports,
)

ProjectorFn = Callable[[AbiCallContext, AbiDescriptor, AbiQueryKey], AbiQueryKey | None]

_INDEX_SCALE_BYTE_DTYPES = frozenset({"uint8", "fp8_e8m0"})
_FOLDED_ROWS, _FOLDED_KEY_B, _FOLDED_SCALE_B = 8, 64, 4
_FOLDED_RECORD_B = _FOLDED_ROWS * (_FOLDED_KEY_B + _FOLDED_SCALE_B)
_PACKAGED_QLI_ROLES = ("q", "k", "w", "descale_q", "candidate_block_indices", "candidate_block_length")
_FP8_TRANSPORT = frozenset({"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn", "fp8_e5m2"})
_CACHE_TRANSFER = frozenset({"bf16", "fp16", "fp32", "int8", "int32", "int64"})
_INT_IDX = frozenset({"int32", "int64"})
_RANK_2D = 2
_RANK_3D = 3


def _fp8_indexer_query(query: AbiQueryKey) -> AbiQueryKey:
    if (
        tuple(p.role for p in query.operands) == ("q", "k", "w", "q_descale", "k_descale")
        and query.operands[0].dtype == "fp8_e4m3fn"
        and query.operands[0].scale_dtype == "fp32"
    ):
        q, key, weights, qs, ks = query.operands
        if (
            key.dtype != q.dtype or (weights.dtype, qs.dtype, ks.dtype) != ("fp32",) * 3
            or len(q.shape) != _RANK_3D or len(key.shape) != _RANK_2D or q.shape[-1] != key.shape[-1]
            or weights.shape != q.shape[:-1] or qs.shape != weights.shape or ks.shape != key.shape[:-1]
        ):
            raise ModelingError("quant_indexer_fp8_descale_geometry")
        return replace(query, operands=(
            replace(q, quant_mode="per_token_fp8"), replace(key, quant_mode="per_token_fp8", scale_dtype=ks.dtype),
            dense_port(weights, "w"), dense_port(qs, "q_descale"), dense_port(ks, "k_descale"),
        ))
    if len(query.operands) != _RANK_3D or not query.outputs:
        return query
    q, w, pk = query.operands
    if (q.dtype != "fp8_e4m3fn" or pk.dtype != q.dtype or w.dtype != "fp32" or query.outputs[0].dtype != "int32"
            or len(q.shape) != _RANK_2D or len(pk.shape) != _RANK_2D or pk.shape[1] != q.shape[1] + dtype_bytes("fp32")):
        return query
    q = replace(q, quant_mode="per_token_fp8", scale_dtype="fp32")
    key = replace(pk, shape=(pk.shape[0], q.shape[1]), quant_mode="per_token_fp8", scale_dtype="fp32")
    scales = tuple(OperandPortSig.create(r, "fp32", "ND", False, t.shape[:-1], "dense", (), "none", ()) for r, t in (("q_descale", q), ("k_descale", key)))
    return replace(query, operands=(q, key, w, *scales))


def normalize_indexer_operands(call: AbiCallContext, symbol: str, query: AbiQueryKey) -> AbiQueryKey:
    """Normalize packed FP8 or DCP INT8 indexer operands prior to declarative role projection."""
    query = _fp8_indexer_query(query) if symbol == cann_symbols.QuantLightningIndexerV2 else query
    if symbol in {cann_symbols.QuantLightningIndexerV2, "VllmAscendQuantLightningIndexerV2"} and call.abi.dcp_int8_indexer_ports.value_or(False) and len(query.operands) == 5:
        q, qs, w, k, ks = query.operands
        if (q.dtype, qs.dtype, w.dtype, k.dtype, ks.dtype) == ("int8", "fp16", "fp16", "int8", "fp16"):
            return replace(query, operands=(replace(q, quant_mode="per_token_int8", scale_dtype=qs.dtype), replace(k, quant_mode="per_token_int8", scale_dtype=ks.dtype), w, qs, ks))
    return query


def _dcp_fp32_indexer_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if call.arch == "A5" and len(query.operands) == _RANK_3D:
        return project_ports(replace(_fp8_indexer_query(query), graph_motif="sharded_qli_v2"), ("-q", "-k", "w", "q_descale", "k_descale"), ("sparse_indices", "sparse_values"))
    if tuple(p.role for p in query.operands) == ("q", "k", "w", "q_descale", "k_descale"):
        q, k, w, qs, ks = query.operands
        return project_ports(replace(query, graph_motif="sharded_qli_v2", operands=(
            replace(q, quant_mode="per_token_int8", scale_dtype=qs.dtype, group_shape=()),
            replace(k, quant_mode="per_token_int8", scale_dtype=ks.dtype, group_shape=()), w, qs, ks,
        )), ("q", "k", "w", "q_descale", "k_descale"), ("sparse_indices", "sparse_values"))
    return None


def _pool_key_indexer_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) == 5:
        q, k, w, qd, kd = query.operands
        w = replace(w, dtype="fp16") if q.dtype == "int8" and w.dtype == "bf16" else w
        return replace(
            query,
            operands=tuple(
                dense_port(p, r)
                for p, r in zip((q, k, w, qd, kd), ("query", "key", "weights", "q_descale", "k_descale"), strict=True)
            ),
            outputs=tuple(
                replace(p, role=r)
                for p, r in zip(
                    query.outputs,
                    ("sparse_indices", "sparse_values") if len(query.outputs) == _RANK_2D else ("sparse_indices",),
                    strict=True,
                )
            ),
        )
    if len(query.operands) == _RANK_3D and any(p.quant_mode not in {"dense", "none"} or p.scale_dtype != "none" for p in query.operands[:2]):
        return query
    query = project_ports(query, ("query", "key", "weights"), ("sparse_indices", "sparse_values") if len(query.outputs) == _RANK_2D else ("sparse_indices",))
    if len(query.operands) != _RANK_3D:
        return query
    q, k, w = query.operands
    sc_dt = {"fp8_e4m3": "fp32", "fp8_e4m3fn": "fp32", "int8": "fp16"}.get(q.dtype)
    if sc_dt is None or not (q.shape and k.shape and q.dtype == k.dtype and q.shape[-1] == k.shape[-1]):
        return query
    w = replace(w, dtype="fp16") if q.dtype == "int8" and w.dtype == "bf16" else w
    qd = OperandPortSig.create("q_descale", sc_dt, "ND", False, q.shape[:-1], "dense", (), "none", ())
    return replace(query, operands=(q, k, w, qd, replace(qd, role="k_descale", shape=k.shape[:-1])))


def _keypool_pack_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) != 1:
        return None
    reqs = call.abi.active_requests.value_or(0)
    if (len(query.outputs) != 1 or reqs <= 0 or len(query.operands[0].shape) != _RANK_2D or len(query.outputs[0].shape) != _RANK_2D
            or not (0 < query.outputs[0].shape[0] <= query.operands[0].shape[0])
            or not any(
                tensor.port.value == "pool_indices" and tensor.producer.present
                and tensor.producer.value.value in call.op.data_deps
                for tensor in call.op.ports.tensor_inputs
            )):
        return query
    idx, out = query.operands[0], query.outputs[0]
    pos = OperandPortSig.create("positions", "int64", "ND", False, (out.shape[0],), "none", (), "none", ())
    return project_ports(replace(query, operands=(replace(idx, dtype="int32", shape=(out.shape[0], idx.shape[1])), pos, replace(pos, role="cumulative", dtype="int32", shape=(reqs,)))),
                         ("-indices", "-positions", "-cumulative"), ("output",))


def _index_select_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) == _RANK_2D and len(query.outputs) == 1 and len(query.operands[0].shape) == _RANK_3D and query.operands[1].shape == query.outputs[0].shape:
        (st, idx), out = query.operands, query.outputs[0]
        return replace(query, operands=(replace(st, shape=(st.shape[0] * st.shape[1], out.shape[-1])), replace(idx, role="indices", shape=(out.shape[0] * out.shape[1],))),
                       outputs=(replace(out, shape=(out.shape[0] * out.shape[1], out.shape[-1])),)) if st.shape[-1] == out.shape[-1] and st.dtype == out.dtype else query
    if call.abi.pcp_restore_idx.value_or(False):
        if len(query.operands) != 1 or len(query.outputs) != 1:
            return query
        src, out = query.operands[0], query.outputs[0]
        if len(src.shape) < _RANK_2D or len(out.shape) != _RANK_2D or src.dtype != out.dtype or prod(src.shape[1:], start=1) != out.shape[1] or src.shape[0] < out.shape[0]:
            return query
        return project_ports(replace(query, operands=(replace(src, shape=(src.shape[0], out.shape[1])), OperandPortSig.create("indices", "int64", "ND", False, (out.shape[0],), "dense", (), "none", ()))), ("self", "indices"), ("out",))
    return None


def _index_cache_fold_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    rows = call.abi.valid_store_rows.value_or(0)
    if (len(query.operands) != 1 or len(query.outputs) != 1 or rows <= 0 or query.operands[0].dtype not in MXFP4_DTYPES
            or query.operands[0].layout != "ND" or not query.operands[0].shape or query.operands[0].shape[-1] != 2 * _FOLDED_KEY_B
            or query.outputs[0].dtype != "uint8" or query.outputs[0].layout != "PA_BBND"
            or query.outputs[0].shape != (ceil(rows / _FOLDED_ROWS), 1, _FOLDED_RECORD_B)):
        return query
    key, folded = query.operands[0], query.outputs[0]
    slots = OperandPortSig.create("slots_ptr", "int32", "ND", False, (rows, _RANK_2D), "dense", (), "none", ())
    kb = replace(key, role="key_ptr", dtype="uint8", shape=(*key.shape[:-1], _FOLDED_KEY_B))
    return replace(query, operands=(slots, kb, replace(kb, role="scale_ptr", shape=(*key.shape[:-1], _FOLDED_SCALE_B))), outputs=(replace(folded, role="folded_ptr"),))


def _region_summary_query(_call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != _RANK_2D or len(query.outputs) != 1:
        return query
    (qk, z), mean = query.operands, query.outputs[0]
    if qk.dtype != z.dtype or not mean.shape or z.shape[-1:] != mean.shape[-1:]:
        return query
    key, z, rows = replace(dense_port(qk, "key"), shape=z.shape), dense_port(z, "z"), z.shape[0]
    slots = OperandPortSig.create("slots", "int64", "ND", False, (rows,), "none", (), "none", ())
    ctrls: tuple[OperandPortSig, ...] = (
        (slots, replace(slots, role="query_start", dtype="int32", shape=()), replace(slots, role="seq_lens", dtype="int32", shape=())) if abi.symbol == "_update_verify"
        else (replace(slots, role="metadata", shape=()), replace(slots, role="positions")) if abi.symbol == "_update_prefill"
        else (slots, replace(slots, role="positions"))
    )
    mean = replace(mean, role="mean", dtype="uint8")
    ring = replace(mean, role="ring", dtype="bf16", shape=(rows, key.shape[-1] + z.shape[-1]))
    return replace(query, operands=(key, z, *ctrls, replace(slots, role="ring_base"), dense_port(mean, "mean"), dense_port(ring, "ring")), outputs=(mean, ring))


def _mxfp4_index_store_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) not in {1, _RANK_2D} or len(query.outputs) != _RANK_2D:
        return query
    src, (out, sc) = query.operands[0], query.outputs
    if (
        len(src.shape) != _RANK_2D or src.shape[1] != MXFP4_INDEX_WIDTH
        or call.abi.packed_elements.value_or(0) != MXFP4_INDEX_FORMAT.packed_elements
        or call.source.scale_count.value_or(0) != MXFP4_INDEX_SCALE_BYTES
        or out.dtype not in MXFP4_DTYPES or sc.dtype not in _INDEX_SCALE_BYTE_DTYPES
    ):
        return query
    stored = call.abi.valid_store_rows.value_or(src.shape[0])
    if (not 0 <= stored <= src.shape[0] or out.shape != (stored, MXFP4_INDEX_WIDTH)
            or sc.shape != (stored, MXFP4_INDEX_SCALE_BYTES)):
        return query
    coords = (src.shape[0], MXFP4_SLOT_COORDS)
    slots = OperandPortSig.create("slots", "int32", "ND", False, coords, "none", (), "none", ())
    if len(query.operands) == _RANK_2D:
        supplied = query.operands[1]
        if supplied.role not in {"slots", "slot_mapping", "slot_indices"} or replace(supplied, role="slots") != slots:
            return query
    elif call.op.quant.slot_dtype.text_or("") != "int32":
        return query
    return replace(
        query, operands=(dense_port(src, "input"), slots),
        outputs=(replace(out, role="data_cache", dtype="uint8", shape=(stored, MXFP4_INDEX_DATA_BYTES)),
                 replace(sc, role="scale_cache", dtype="uint8")),
    )


def _mxfp4_index_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) == 1 and len(query.outputs) == _RANK_2D:
        src, (data, sc) = query.operands[0], query.outputs
        rows = prod(src.shape[:-1])
        if (
            data.dtype in MXFP4_DTYPES and sc.dtype in _INDEX_SCALE_BYTE_DTYPES
            and src.shape[-1:] == (MXFP4_INDEX_WIDTH,)
            and data.shape in {src.shape, (rows, MXFP4_INDEX_WIDTH)}
            and sc.shape == (*data.shape[:-1], MXFP4_INDEX_SCALE_BYTES)
            and call.abi.packed_elements.value_or(0) == MXFP4_INDEX_FORMAT.packed_elements
            and call.source.scale_count.value_or(0) == MXFP4_INDEX_SCALE_BYTES
        ):
            # The kernel flattens all leading axes into one row index, and
            # returns four E8M0 bytes via a single INT32 store per row.
            return project_ports(replace(
                query, operands=(replace(src, shape=(rows, MXFP4_INDEX_WIDTH)),),
                outputs=(replace(data, dtype="int8", shape=(rows, MXFP4_INDEX_DATA_BYTES)),
                         replace(sc, dtype="int32", shape=(rows,))),
            ), ("input",), ("data", "scale"))
    return None


def _mxfp4_qli_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 5 or len(query.outputs) != 1:
        return query
    (q, q_sc, w, key, k_sc), idx = query.operands, query.outputs[0]
    if (q.dtype not in MXFP4_DTYPES or key.dtype not in MXFP4_DTYPES or not q.shape or not key.shape
            or q_sc.dtype not in _INDEX_SCALE_BYTE_DTYPES or k_sc.dtype not in _INDEX_SCALE_BYTE_DTYPES or len(w.shape) != _RANK_2D or len(idx.shape) != _RANK_2D):
        return query
    tokens, heads = w.shape
    idx = replace(idx, shape=(idx.shape[0], 1, idx.shape[-1]))
    unused = replace(idx, shape=(0,))
    return project_ports(
        replace(query, operands=(
            replace(q, dtype="uint8", layout="TND", shape=(tokens, heads, q.shape[-1] // 2), scale_dtype="none"),
            replace(key, dtype="uint8", layout="PA_BBND", shape=(*key.shape[:-1], 1, key.shape[-1] // 2), scale_dtype="none"),
            w, replace(q_sc, dtype="uint8", shape=(tokens, heads, *q_sc.shape[1:])), replace(k_sc, dtype="uint8"),
        ), outputs=(idx, replace(unused, dtype="bf16"), unused, unused)),
        ("q", "k", "w", "descale_q", "descale_k"), ("sparse_indices", "sparse_values", "candidate_block_indices", "candidate_block_length"),
    )


def _folded_qli_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 6 or len(query.outputs) != 1:
        return query
    (q, sc, w, key, cands, lens), idx = query.operands, query.outputs[0]
    if (q.dtype not in MXFP4_DTYPES or sc.dtype not in _INDEX_SCALE_BYTE_DTYPES or key.layout != "PA_BBND"
            or len(q.shape) != _RANK_2D or len(w.shape) != _RANK_2D or len(idx.shape) != _RANK_2D or q.shape[0] != prod(w.shape)):
        return query
    rows, heads = w.shape
    return project_ports(replace(query, operands=(
        replace(q, layout="TND", shape=(rows, heads, q.shape[-1]), group_shape=(), scale_dtype="none", scale_shape=()),
        key, w, replace(sc, dtype="fp8_e8m0", shape=(rows, heads, *sc.shape[1:])), cands, lens,
    ), outputs=(idx, replace(idx, dtype="bf16", shape=(0,)))), _PACKAGED_QLI_ROLES, ("sparse_indices", "sparse_values"))


def _gbsa_metadata_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if not call.abi.region_csa.value_or(False):
        return None
    if len(query.operands) != 1 or len(query.outputs) != 1 or len(query.operands[0].shape) != _RANK_2D or query.operands[0].dtype != "int32":
        return query
    ids, batch = query.operands[0], call.source.metadata_batch.value_or(0)
    return replace(query, operands=(
        replace(ids, role="sparse_block_idx", shape=(ids.shape[0], ids.shape[1] + 1)),
        replace(ids, role="sparse_block_count", shape=(ids.shape[0],)),
        replace(ids, role="cu_seqlens_q", dtype="int64", shape=(batch + 1,)),
        replace(ids, role="seqused_kv", shape=(batch,)),
    ), outputs=(replace(query.outputs[0], role="metadata"),))


def _candidate_gather_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) != _RANK_2D:
        return None
    first, second = query.operands
    if first.dtype in _INT_IDX and second.dtype not in _INT_IDX:
        return project_ports(replace(query, operands=(second, first), outputs=query.outputs[:1]), ("self", "index"), ("out",))
    if len(query.outputs) == 1 and prod(second.shape, start=1) == prod(query.outputs[0].shape, start=1):
        return project_ports(replace(query, operands=(first, replace(second, shape=query.outputs[0].shape))), ("self", "index"), ("out",))
    return None


def _dcp_word_pack_query(_call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    """Project the two-BF16 word view used on the wire without a cast."""
    if len(query.operands) not in (2, 3) or len(query.outputs) != 1:
        return None
    partial, *stats = query.operands
    send, = query.outputs
    if (partial.dtype != "bf16" or len(partial.shape) != _RANK_3D or partial.shape[-1] % 2
            or any(s.dtype != "fp32" or s.shape != partial.shape[:2] for s in stats) or send.dtype != "int32"):
        return None
    rows, heads, width = partial.shape
    if prod(send.shape) != rows * heads * (width // 2 + 1):
        return None
    shape = (heads * width // 2,) if abi.symbol == "_pack_t1_peer" else (rows, heads, width // 2)
    words = OperandPortSig.create("output_words", "int32", "ND", False, shape, "none", (), "none", ())
    roles = ("lse",) if len(stats) == 1 else ("softmax_max", "softmax_sum")
    statistics = tuple(
        replace(dense_port(port, role), layout="ND", shape=(rows, heads, 1))
        for port, role in zip(stats, roles, strict=True)
    )
    return replace(query, operands=(words, *statistics), outputs=(replace(send, role="send", layout="ND"),))


def _dcp_fast_merge_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    """Interpret one received packet as two zero-copy strided views."""
    declarations = call.op.execution.kernels
    if (not declarations.present or not declarations.value.dcp_lse_merge.present
            or len(query.operands) != 1 or len(query.outputs) != 1):
        return None
    merge = declarations.value.dcp_lse_merge.value
    recv, = query.operands
    out, = query.outputs
    if not merge.fast or recv.dtype != "int32" or len(out.shape) != _RANK_3D or out.dtype != "fp32":
        return None
    rows, heads, width = out.shape
    parts = merge.partitions
    if recv.shape != (parts, rows * heads * (width // 2 + 1)) or width % 2:
        return None
    shape = (parts, heads, rows) if rows == 1 else (parts, rows, heads)
    vectors = OperandPortSig.create("partial_out", "bf16", "ND", False, (*shape, width), "dense", (), "none", ())
    lse = OperandPortSig.create("partial_lse", "fp32", "ND", False, shape, "dense", (), "none", ())
    return replace(query, operands=(vectors, lse), outputs=(replace(out, role="out", layout="ND"),))


def _dcp_lse_merge_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.outputs) != 1 or len(query.operands) not in (1, 3):
        return None
    # dcp_a2a.py aliases unused pointer slots to recv when HAS_LOCAL is
    # false. Only live operands require storage or contribute memory work.
    roles = ("recv",) if len(query.operands) == 1 else ("recv", "local_output", "local_lse")
    return project_ports(query, roles, ("output",))


def _scatter_nd_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if abi.implementation not in {"ScatterNdUpdateSk", "index_scale_scatter"} or len(query.operands) != _RANK_3D:
        return None
    (cache, slots, key), outputs = query.operands, query.outputs
    if (call.op.logical_attrs.cache_kind.value_or("none") == "index_scale_store" and cache.dtype == "fp8_e8m0"
            and outputs and outputs[0].dtype == "fp8_e8m0" and outputs[0].shape == cache.shape
            and key.dtype in {"fp8_e4m3", "fp8_e4m3fn", "fp8_e8m0"} and cache.shape and key.shape and slots.shape
            and key.shape[0] == slots.shape[0] and cache.shape[-1] > 0 and key.shape[-1] % cache.shape[-1] == 0):
        cache, key, outputs = replace(cache, dtype="uint8"), replace(key, dtype="uint8", shape=(*key.shape[:-1], cache.shape[-1])), (replace(outputs[0], dtype="uint8"),)
    return project_ports(replace(query, operands=(cache, slots, replace(key, quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=())), outputs=outputs),
                         ("var", "indices", "updates"), ("var",))


def _allgather_or_rs_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    is_ag = abi.symbol == "HcclAllGather"
    ws = query.comm_domain_width if query.comm_group_id != "none" else collective_rank_count(call.op) or query.world_size
    query = replace(query, world_size=ws)
    if is_ag and call.group_axis == "pcp" and len(query.outputs) == 1 and query.outputs[0].shape and call.abi.pcp_peer_rows.value_or(0) > 0:
        out = query.outputs[0]
        return replace(query, operands=(replace(dense_port(out, "x"), shape=(call.abi.pcp_peer_rows.value_or(0), *out.shape[1:])),), outputs=(replace(out, role="y"),))
    if call.group_axis == "dp" and len(query.operands) == len(query.outputs) == 1 and ws > 1:
        src, out = query.operands[0], query.outputs[0]
        if src.shape and out.shape and src.shape[1:] == out.shape[1:]:
            if is_ag and out.shape[0] % ws == 0 and 0 < src.shape[0] <= out.shape[0] // ws:
                return replace(query, operands=(replace(dense_port(src, "x"), shape=(out.shape[0] // ws, *src.shape[1:])),), outputs=(replace(out, role="y"),))
            if not is_ag and src.shape[0] % ws == 0 and 0 < out.shape[0] <= src.shape[0] // ws:
                return replace(query, operands=(replace(src, role="x"),), outputs=(replace(dense_port(out, "y"), shape=(src.shape[0] // ws, *out.shape[1:])),))
    if is_ag and call.op.layer_idx == -1 and call.group_axis == "tp" and len(query.operands) == len(query.outputs) == 1:
        src, out = query.operands[0], query.outputs[0]
        if len(src.shape) == _RANK_2D and src.shape[0] == 1 and prod(src.shape, start=1) * ws == prod(out.shape, start=1):
            return replace(query, operands=(replace(dense_port(src, "x"), shape=(prod(src.shape, start=1),)),), outputs=(replace(out, role="y", shape=(prod(out.shape, start=1),)),))
    if abi.implementation.startswith("moe_allgather_"):
        if len(query.operands) == _RANK_2D and (query.operands[1].role in {"topk_weights", "weights", "probs"} or (
            call.op.logical_attrs.top_k.value_or(0) > 0 and query.operands[1].shape == (*query.operands[0].shape[:-1], call.op.logical_attrs.top_k.value_or(0))
        )):
            query = replace(query, operands=(query.operands[0],))
        return project_ports(query, ("x",), ("y",))
    if is_ag and len(query.operands) == len(query.outputs) == 1 and len(query.operands[0].shape) == _RANK_3D:
        loc, gat = query.operands[0], query.outputs[0]
        if gat.shape == (loc.shape[0], loc.shape[1] * ws, loc.shape[2]):
            return replace(query, operands=(replace(loc, shape=(prod(loc.shape, start=1),)),), outputs=(replace(gat, shape=(prod(gat.shape, start=1),)),))
    return query


def _hccl_send_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.outputs) != 1:
        return None
    out = query.outputs[0]
    if call.op.semantic_kind == "cache_transfer":
        if call.group_axis != "pp" or len(query.operands) != 1 or out.dtype not in _CACHE_TRANSFER:
            return None
        source, = query.operands
        count = prod(out.shape)
        if not out.shape or count <= 0 or source.dtype != out.dtype or prod(source.shape) != count:
            return None
        # HcclSend takes a flat count. Both SSA endpoints retain the page or
        # per-token selection axes needed by their local readers.
        return replace(query, operands=(replace(dense_port(source, "x"), shape=(count,)),),
                       outputs=(replace(out, role="y", shape=(count,)),))
    if (call.op.semantic_kind == "pp_p2p" and len(query.operands) == 1
            and query.operands[0].dtype == out.dtype == "int64" and len(out.shape) == 1 and out.shape[0] > 0):
        return replace(query, operands=(dense_port(out, "x"),), outputs=(replace(out, role="y"),))
    if call.op.semantic_kind == "pp_p2p" and len(query.operands) == 1 and query.operands[0].dtype == out.dtype and 0 < prod(out.shape, start=1) <= prod(query.operands[0].shape, start=1):
        return replace(query, operands=(replace(dense_port(query.operands[0], "x"), shape=out.shape),), outputs=(replace(out, role="y"),))
    return None


def _mc2_combine_v3(_c: AbiCallContext, _a: AbiDescriptor, q: AbiQueryKey) -> AbiQueryKey | None:
    if len(q.operands) != 6:
        return None
    *req, exp_sc = q.operands
    if (len(exp_sc.shape) != 1 or exp_sc != replace(req[2], role="expand_scales", dtype="fp32", shape=exp_sc.shape)
            or req[2].shape != (max(prod(req[1].shape), exp_sc.shape[0] * 128),)):
        raise ModelingError("mc2_combine_v3_expand_scales_signature_mismatch")
    return replace(q, operands=tuple(req))


def _quant_matrix_query(c: AbiCallContext, _a: AbiDescriptor, q: AbiQueryKey) -> AbiQueryKey | None:
    if len(q.operands) != _RANK_2D:
        return None
    (act, wt), m = q.operands, c.source.linear_method.value_or("")
    if c.arch == "A3" and m == "w4a8" and wt.dtype == "int4" and wt.quant_mode == "w4a8_int" and wt.layout == "ND":
        return replace(q, operands=(act, replace(wt, layout="FRACTAL_NZ")))
    if m == "w4a4_laos" and act.dtype == "int4" and wt.dtype == "int4":
        return replace(q, operands=(replace(act, quant_mode="per_token_int4"), replace(wt, quant_mode="per_channel_int4")))
    return None


def _weight_only_query(c: AbiCallContext, _a: AbiDescriptor, q: AbiQueryKey) -> AbiQueryKey | None:
    method = c.source.linear_method.value_or("")
    if method not in {"w8a16", "w4a16"} or len(q.operands) not in {3, 4} or len(q.outputs) != 1:
        return None
    act, wt, scale, *offset = q.operands
    if scale.role != "antiquant_scale" or (offset and offset[0].role != "antiquant_offset"):
        return None
    mode = "antiquant_per_group" if method == "w4a16" else "antiquant_per_channel"
    weight = replace(wt, role="weight", quant_mode=mode, scale_dtype=scale.dtype, scale_shape=scale.shape)
    return replace(q, operands=(dense_port(act, "x"), weight, dense_port(scale, scale.role), *(dense_port(p, p.role) for p in offset)))


INDEXER_COMM_PROJECTORS: Mapping[str, ProjectorFn] = MappingProxyType({
    "VllmAscendQuantLightningIndexerV2": _dcp_fp32_indexer_query,
    "_fold_indexer_rows": _index_cache_fold_query,
    cann_symbols.PoolKeyIndexer: _pool_key_indexer_query,
    "_pack_indices_kernel": _keypool_pack_query,
    cann_symbols.IndexSelect: _index_select_query,
    "_update_decode": _region_summary_query,
    "_update_prefill": _region_summary_query,
    "_update_verify": _region_summary_query,
    "_write_mxfp4_indexer_cache_kernel": _mxfp4_index_store_query,
    "_quantize_mxfp4_indexer_kernel": _mxfp4_index_query,
    PACKAGED_QUANT_LIGHTNING_INDEXER: _mxfp4_qli_query,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER: _folded_qli_query,
    cann_symbols.GenericBlockSparseAttentionMetadata: _gbsa_metadata_query,
    cann_symbols.Gather: _candidate_gather_query,
    "_pack_t1_peer": _dcp_word_pack_query,
    "_pack_token_peer": _dcp_word_pack_query,
    "_pack_token_peer_tiled": _dcp_word_pack_query,
    "_fused_merge_kernel": _dcp_fast_merge_query,
    "_fused_dcp_lse_combine_kernel": _dcp_lse_merge_query,
    "_fused_dcp_lse_combine_head_scatter_kernel": _dcp_lse_merge_query,
    "_C_ascend.npu_scatter_nd_update_sk": _scatter_nd_query,
    cann_symbols.ScatterNdUpdate: _scatter_nd_query,
    cann_symbols.MoeDistributeCombineV3: _mc2_combine_v3,
    cann_symbols.DequantSwigluQuant: lambda c, _a, q: replace(
        q, operands=(replace(q.operands[0], role="x", quant_mode="per_token_int8", group_shape=(),
                             scale_dtype=(rs := next((p for p in q.operands[1:] if p.role == "activation_scales"), q.operands[-1])).dtype, scale_shape=rs.shape),),
        outputs=(replace(q.outputs[0], role="y"), replace(q.outputs[1], role="scale")),
    ) if (c.swiglu_boundary.text_or() == "shared_dequant" or c.native_kind == "DequantSwigluQuant") and q.operands and q.operands[0].dtype == "int32" and len(q.outputs) == _RANK_2D else None,
    "HcclAllGather": _allgather_or_rs_query,
    "HcclReduceScatter": _allgather_or_rs_query,
    "HcclAlltoAll": lambda _c, _a, q: replace(
        q, operands=(replace(q.operands[0], shape=(q.world_size, prod(q.outputs[0].shape, start=1))),),
        outputs=(replace(q.outputs[0], shape=(1, prod(q.outputs[0].shape, start=1))),),
    ) if len(q.operands) == len(q.outputs) == 1 and q.world_size > 1 and prod(q.operands[0].shape, start=1) == prod(q.outputs[0].shape, start=1) * q.world_size else None,
    "HcclAlltoAllV": lambda c, _a, q: replace(
        q, operands=(replace(q.operands[0], dtype="int8"),), outputs=(replace(q.outputs[0], dtype="int8"),),
    ) if c.op.logical_attrs.comm_dtype.present and c.op.logical_attrs.comm_dtype.value.value == "int8" and len(q.operands) == len(q.outputs) == 1 and q.operands[0].dtype == q.outputs[0].dtype and q.operands[0].dtype in _FP8_TRANSPORT and q.operands[0].layout == q.outputs[0].layout == "ND" else None,
    "HcclSend": _hccl_send_query,
    cann_symbols.QuantMatmulV5: _quant_matrix_query,
    cann_symbols.WeightQuantBatchMatmulV2: _weight_only_query,
})
