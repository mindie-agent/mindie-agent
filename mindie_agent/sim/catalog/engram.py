# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engram lookup, exchange, gate and optional host-staging path.

[Role]
  Lower V4.1 Engram layers as explicit query construction, EDP ID exchange,
  local device/UVA host gather-dequant, EDP row all-to-all, TP all-gather,
  WKV projection, optional QuaRot inverse rotation, and fused gate+residual.

[Invariants]
  * ``(max_ngram-1)*n_heads`` lookups per table/token (24 for V4.1); no dedup
    is applied by default.
  * Lookup heads shard uniformly across ``tp * edp`` ranks; non-divisible
    topologies raise ``catalog_engram_heads_not_divisible``.
  * Requests and reverse responses conserve lookup counts.  Diagonal owner
    service is local, not a fabricated remote send.
  * Device table gather reads packed rows (``mte2_bytes``) and writes activation-
    precision responses (``mte3_bytes``); UVA host offload transfers packed rows
    over H2D and writes responses on NPU without CPU dequantization.
  * Metadata/ID exchange (INT32 over EDP), EDP row exchange and TP gather are
    separate collectives with exact group axes.

[Timeouts & Locks]
  Pure arithmetic; no I/O or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from types import MappingProxyType

from mindie_agent.sim.catalog.config import config_sequence, entry_value
from mindie_agent.sim.catalog.ops import comm_op, gemm_op, vector_op, with_host_staging
from mindie_agent.sim.catalog.projection_roles import parameter_node, tag_parameter_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    DTypeFlops,
    OpFamilyId,
    ParameterSelectorId,
    SymbolName,
)
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonNull, is_wire_null, wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import EngramSpec, EngramTableSpec, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import DEFAULT_CACHE_LINE_BYTES
from mindie_agent.sim.schema.workload import RequestView

#: Native V4.1 hash tensor dtype is INT32 (4 B/id, ``hash_state.py:99``).
ENGRAM_HASH_ID_BYTES = 4
#: Output hash tensor width for Triton ``_hash_ids_kernel`` (INT64, ``engram_hash.py:150-154``).
ENGRAM_HASH_OUTPUT_BYTES = 8
#: Triton token tile width for ``_engram_req_index_kernel`` and ``_hash_ids_kernel`` (``engram_hash.py:15,76``).
ENGRAM_HASH_BLOCK_T = 32
#: Per-token binary search ops per iteration in ``_engram_req_index_kernel`` (``engram_hash.py:29-35``).
ENGRAM_REQ_SEARCH_OPS_PER_STEP = 5
#: Per-token rolling-hash ops per shift in ``_hash_ids_kernel`` (``engram_hash.py:98-145``).
ENGRAM_ROLLING_HASH_OPS_PER_SHIFT = 7
#: Per-lookup INT64 modulo + offset ops in ``_hash_ids_kernel`` (``engram_hash.py:150``).
ENGRAM_INT64_MOD_OFFSET_OPS = 2
#: Canonical transfer-mode labels for host-offloaded Engram tables.
ENGRAM_TRANSFER_MODE_PINNED = "pinned_staging"
ENGRAM_TRANSFER_MODE_UVA = "uva_gather"
ENGRAM_PINNED_STAGING_RECIPE = "engram_cpu_decode_pinned_staging_h2d"
ENGRAM_UVA_GATHER_RECIPE = "engram_uva_host_gather_h2d"
_ENGRAM_TRANSFER_MODE_ALIASES = MappingProxyType({
    "pinned_staging": ENGRAM_TRANSFER_MODE_PINNED,
    "pinned": ENGRAM_TRANSFER_MODE_PINNED,
    "pinned_h2d": ENGRAM_TRANSFER_MODE_PINNED,
    "host_pinned": ENGRAM_TRANSFER_MODE_PINNED,
    "uva_gather": ENGRAM_TRANSFER_MODE_UVA,
    "uva": ENGRAM_TRANSFER_MODE_UVA,
})
#: RMSNorm(hidden), RMSNorm(key), and channel-weighted dot reductions per branch.
ENGRAM_GATE_REDUCTIONS = 3
#: Elementwise ops per hidden element: h^2, k^2, qw*kw, h*(qw*kw), *k, gate*v, h+gate*v.
ENGRAM_GATE_ELEMENT_OPS = 7
#: Per-branch scalar ops: two rsqrt, scale, signed-root clamp/sqrt, sigmoid, mask.
ENGRAM_GATE_SCALAR_OPS = 19
#: FP32 element width for QuaRot inverse-rotation matmul operands/weights.
FP32_BYTES = 4
#: Pair of 1D channel-weight vectors (q_weight and k_weight) per branch.
ENGRAM_CHANNEL_WEIGHT_TENSORS = 2
#: Input/output MAC factor (2 * M * N * K) for blockwise QuaRot inverse rotation.
MATMUL_FLOPS_PER_MAC = 2


def _requests(views: Sequence[RequestView]) -> tuple[str, ...]:
    return tuple(view.request_id for view in views)


def engram_table_parameter_id(table_id: int) -> str:
    return parameter_node(f"engram_table_{table_id}", "engram_table", scope="engram").parameter_id


def engram_lookup_traffic(
    row_bytes: int, lookups: int | Sequence[int], *, no_dedup: bool,
    cache_line_bytes: int = DEFAULT_CACHE_LINE_BYTES,
) -> tuple[int, float]:
    """Return charged row reads and cache-line bytes for random table lookups."""
    if row_bytes < 1 or cache_line_bytes < 1:
        raise ModelingError("engram_lookup_geometry_invalid")
    if isinstance(lookups, int):
        stride = math.gcd(row_bytes, cache_line_bytes)
        offsets = range(0, cache_line_bytes, stride)
        average = sum(math.ceil((offset + row_bytes) / cache_line_bytes) for offset in offsets) / len(offsets)
        return lookups, lookups * average * cache_line_bytes
    reads = lookups if no_dedup else tuple(dict.fromkeys(lookups, False))
    lines = sum(
        math.ceil((row_id * row_bytes % cache_line_bytes + row_bytes) / cache_line_bytes)
        for row_id in reads
    )
    return len(reads), float(lines * cache_line_bytes)


def _engram_shard_dims(
    engram: EngramSpec, parallel: ParallelSpec, runtime: Software,
    *, node_ranks: Slot[int] = EMPTY_SLOT,
) -> tuple[int, int, int]:
    """Resolve ``(tp_size, edp_size, local_heads)`` and validate head divisibility.

    Matches ``vllm_ascend/models/deepseek_v41/engram/embedding.py``,
    ``vllm_ascend/ascend_config.py:826-835``, and
    ``vllm/distributed/parallel_state.py:1930-1969``: heads shard uniformly
    across ``tp * edp`` ranks.  In Ascend MRV2 (default), ``engram_cpu_offload``
    with ``dp * pcp > 1`` forces ``dp_shared_memory = True`` (``edp = 1``).
    Otherwise ``edp`` spans the node-local DP x PCP shard group.
    """
    tp = max(1, int(parallel.tp))
    dp_pcp = max(1, int(parallel.dp) * int(parallel.pcp or 1))
    cpu_offload = runtime.engram_cpu_offload
    v2_runner = entry_value(runtime.metadata, "use_v2_model_runner").value_or(True) is not False
    if cpu_offload and dp_pcp > 1 and v2_runner:
        # Ascend MRV2 unconditionally forces shared host tables across DP/PCP
        # peers to eliminate per-step lookup collectives (ascend_config.py:826).
        dp_shared = True
    else:
        dp_shared = bool(entry_value(runtime.metadata, "engram_dp_shared_memory").value_or(False))
    explicit_edp = entry_value(runtime.metadata, "engram_dp_size")
    if dp_shared:
        edp = 1
    elif explicit_edp.present:
        edp = max(1, wire_integer(explicit_edp.value, "engram_dp_size"))
    else:
        raw_node_ranks = node_ranks.value if node_ranks.present else entry_value(runtime.metadata, "ranks_per_node").value_or(0)
        rpn = wire_integer(raw_node_ranks, "ranks_per_node")
        if rpn > 0:
            replica = tp * max(1, int(parallel.pp or 1))
            edp = math.gcd(dp_pcp, rpn // replica) if rpn % replica == 0 else 1
        else:
            edp = dp_pcp
    heads = int(engram.lookups_per_token_per_table)
    num_shards = tp * edp
    if heads <= 0 or heads % num_shards != 0:
        raise ModelingError(f"catalog_engram_heads_not_divisible:{heads}%{num_shards}")
    return tp, edp, heads // num_shards


def _edp_sharding(edp: int, parallel: ParallelSpec) -> OpShardingContract:
    """Select the exact rank group for the effective Engram DP width."""
    if edp <= 1:
        return OpShardingContract(group_axis=Slot.of(AxisName("local")))
    dp = max(1, parallel.dp)
    pcp = max(1, parallel.pcp)
    edp_pcp = math.gcd(edp, pcp)
    edp_dp = max(1, edp // edp_pcp)
    if edp_dp == 1 and edp_pcp > 1:
        axis = "pcp" if edp_pcp == pcp else "dcp_pcp"
    elif edp_pcp == 1 and edp_dp > 1:
        axis = "dp" if edp_dp == dp else "dcp_dp"
    else:
        axis = "cp"
    return OpShardingContract(group_axis=Slot.of(AxisName(axis)), comm_group_size=Slot.of(edp),
                              dp=Slot.of(edp_dp), pcp=Slot.of(edp_pcp))


def _resolve_rotation_block_size(engram: EngramSpec, model: ModelSpec, runtime: Software) -> int:
    """Return declared QuaRot inverse-rotation block size (0 when unrotated)."""
    rotation = entry_value(runtime.metadata, "engram_rotation_block_size")
    if rotation.present and not is_wire_null(rotation.value):
        return max(0, wire_integer(rotation.value, "engram_rotation_block_size"))
    src = dict(engram.source)
    if src.get("rotation_block_size") is not None:
        return max(0, int(src["rotation_block_size"]))
    facts = dict(model.catalog_facts or ())
    if facts.get("engram_rotation_block_size") is not None:
        return max(0, wire_integer(facts["engram_rotation_block_size"], "engram_rotation_block_size"))
    return 0


def _resolve_engram_transfer_mode(engram: EngramSpec, runtime: Software) -> str:
    """Resolve explicit host-offload transfer mode (``pinned_staging`` vs ``uva_gather``)."""
    declared = entry_value(runtime.metadata, "engram_transfer_mode")
    raw = declared.value_or(entry_value(engram.source, "transfer_mode").value_or(ENGRAM_TRANSFER_MODE_PINNED))
    norm = str(raw).strip().lower()
    mode = _ENGRAM_TRANSFER_MODE_ALIASES.get(norm)
    if mode is None:
        raise ModelingError(f"catalog_engram_transfer_mode_invalid:{raw}")
    return mode


def _engram_batch_hash(
    *, prefix: str, stage: int, layer: int, mode: str, requests: tuple[str, ...],
    tokens: int, engram: EngramSpec, table_count: int,
) -> list[OpSpec]:
    columns = engram.lookups_per_token_per_table
    per_token_steps = max(1, len(requests).bit_length())
    token_grid = math.ceil(tokens / ENGRAM_HASH_BLOCK_T)
    inputs = tuple(
        vector_op(
            op_id=f"{prefix}.{name}", deps=(), dtype=dtype, elements=0, ops_per_element=0,
            family="elementwise", recipe=name, shape=Slot.of(shape),
            read_bytes_override=Slot.of(0.0), write_bytes_override=Slot.of(0.0),
            ports=OpPortContract(primary_output=Slot.of(PortName(name)), materialized=Slot.of(False)),
            execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
            stage=stage, layer=layer, phase=mode, requests=requests,
        )
        for name, dtype, shape in (
            ("query_start_loc", "int32", (len(requests) + 1,)),
            ("input_ids", "int32", (tokens,)),
            ("positions", "int64", (tokens,)),
            ("lookback", "int32", (len(requests), engram.max_ngram - 1)),
        )
    )
    req_index = vector_op(
        op_id=f"{prefix}.engram_request_index", deps=(inputs[0].op_id,), dtype="int32",
        elements=tokens * per_token_steps, ops_per_element=ENGRAM_REQ_SEARCH_OPS_PER_STEP,
        family="elementwise", recipe="engram_request_index", shape=Slot.of((tokens, per_token_steps)),
        read_bytes_override=Slot.of(float(tokens * per_token_steps * ENGRAM_HASH_ID_BYTES)),
        write_bytes_override=Slot.of(float(tokens * ENGRAM_HASH_ID_BYTES)),
        ports=OpPortContract(tensor_outputs=(TensorGeometry(
            PortName("req_ids"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((tokens,)),
        ),)),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName("_engram_req_index_kernel")), launch_count=Slot.of(1),
        )),
        stage=stage, layer=layer, phase=mode, requests=requests,
    )
    hash_ids = vector_op(
        op_id=f"{prefix}.engram_hash_ids", deps=(*(op.op_id for op in inputs[1:]), req_index.op_id),
        dtype="int64", elements=tokens * table_count, family="engram_query",
        recipe="catalog_engram_query", semantic_family="engram_ngram_query_construction",
        ops_per_element=(engram.max_ngram * ENGRAM_ROLLING_HASH_OPS_PER_SHIFT
                         + columns * ENGRAM_INT64_MOD_OFFSET_OPS),
        shape=Slot.of((tokens, table_count, columns)),
        read_bytes_override=Slot.of(float(tokens * table_count * (
            ENGRAM_HASH_ID_BYTES * (engram.max_ngram + 1) + ENGRAM_HASH_OUTPUT_BYTES
        ))),
        write_bytes_override=Slot.of(float(tokens * table_count * columns * ENGRAM_HASH_OUTPUT_BYTES)),
        ports=OpPortContract(primary_output=Slot.of(PortName("hash_ids"))),
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(tables=Slot.of(table_count), lookups=Slot.of(tokens * table_count * columns)),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("_hash_ids_kernel")), launch_count=Slot.of(1)),
        ),
        stage=stage, layer=layer, phase=mode, requests=requests,
    )
    return [*inputs, replace(req_index, launch_shape=(token_grid,)),
            replace(hash_ids, launch_shape=(token_grid, table_count))]


def _lower_engram_table(
    *, prefix: str, table: EngramTableSpec, engram: EngramSpec, plan: LayerPlan, stage: int,
    hash_ids: str, table_slot: int, table_count: int, parallel: ParallelSpec, mode: str, padded_tokens: int,
    requests: tuple[str, ...], runtime: Software, response_dtype: str,
    node_ranks: Slot[int] = EMPTY_SLOT, edp_slot_tokens: Slot[int] = EMPTY_SLOT,
) -> tuple[list[OpSpec], str]:
    """[Cohesive-Pipeline] Lower one Engram table's query, EDP ID gather, local gather, EDP alltoall and TP gather."""
    tp, edp, local_heads = _engram_shard_dims(engram, parallel, runtime, node_ranks=node_ranks)
    tokens = max(0, int(padded_tokens))
    raw_slot = edp_slot_tokens.value if edp_slot_tokens.present else entry_value(runtime.metadata, "engram_edp_slot_tokens").value_or(0)
    slot = max(tokens, wire_integer(raw_slot, "engram_edp_slot_tokens")) if edp > 1 else tokens
    slot_lookups = slot * engram.lookups_per_token_per_table
    # Each rank embeds ``edp * slot`` gathered rows for its ``local_heads``
    # columns, conserving ``edp * slot * (heads // (tp * edp)) == slot * (heads // tp)``.
    local_lookups = (slot * edp) * local_heads
    response_row_bytes = float(engram.width) * dtype_bytes(response_dtype)
    columns = engram.lookups_per_token_per_table
    shape = (tokens, columns)
    query = vector_op(
        op_id=f"{prefix}.engram_query_t{table.table_id}", deps=(hash_ids,),
        stage=stage, layer=plan.index, requests=requests,
        elements=0, ops_per_element=0.0, dtype="int64",
        read_bytes_override=Slot.of(0.0), write_bytes_override=Slot.of(0.0),
        family="view", phase=mode, recipe="engram_hash_table_view", shape=Slot.of(shape),
        ports=OpPortContract(materialized=Slot.of(False), tensor_outputs=(TensorGeometry(
            PortName("hash_ids"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(shape),
            layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(shape), storage_shape=Slot.of((tokens, table_count, columns)),
                strides=(table_count * columns, 1), offset=table_slot * columns,
            )),
        ),)),
        execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
    )
    # ``gather_engram_hashes`` gathers INT32 hashes over the EDP group once
    # across all tables; each table bills its own [slot, heads] INT32 slice.
    id_exchange_bytes = (
        float(slot_lookups * ENGRAM_HASH_ID_BYTES * (edp - 1)) if edp > 1 else 0.0
    )
    edp_sharding = _edp_sharding(edp, parallel)
    table_work = OpTokenWorkContract(table_id=Slot.of(table.table_id))
    id_exchange = comm_op(
        op_id=f"{prefix}.engram_ids_t{table.table_id}", deps=(query.op_id,),
        stage=stage, layer=plan.index, requests=requests,
        family="engram_ids", phase=mode, recipe="catalog_engram_node_exchange",
        dtype="int32",
        link_bytes=id_exchange_bytes,
        shape=(slot * edp, engram.lookups_per_token_per_table),
        sharding=edp_sharding,
        execution=OpExecutionContract(token_work=table_work),
    )
    table_ops: list[OpSpec] = [query, id_exchange]
    cpu_offload = runtime.engram_cpu_offload
    transfer_mode = _resolve_engram_transfer_mode(engram, runtime) if cpu_offload else "device_hbm"
    table_ids = entry_value(runtime.metadata, "engram_lookup_ids").value_or(JsonNull.NULL)
    raw_ids = table_ids.get(str(table.table_id), JsonNull.NULL) if isinstance(table_ids, dict) else JsonNull.NULL
    ids = None if is_wire_null(raw_ids) else tuple(
        wire_integer(row, "engram_lookup_ids") for row in config_sequence(raw_ids, "engram_lookup_ids")
    )
    if ids is not None and (len(ids) != local_lookups or any(not 0 <= row_id < table.rows for row_id in ids)):
        raise ModelingError("engram_lookup_ids_do_not_match_local_geometry")
    charged_lookups, read_bytes = engram_lookup_traffic(
        int(engram.row_bytes), local_lookups if ids is None else ids, no_dedup=engram.no_dedup,
        cache_line_bytes=wire_integer(entry_value(runtime.metadata, "engram_cache_line_bytes").value_or(DEFAULT_CACHE_LINE_BYTES),
                                      "engram_cache_line_bytes"),
    )
    packed_bytes = local_lookups * engram.row_bytes
    output_bytes = float(local_lookups) * response_row_bytes
    quantized_storage = engram.storage_mode != "device_bf16"
    skip_device_gather = cpu_offload and packed_bytes > 0.0 and not quantized_storage
    gather_deps = (id_exchange.op_id,)
    if cpu_offload and packed_bytes > 0.0:
        pinned_copy = transfer_mode == ENGRAM_TRANSFER_MODE_PINNED
        host_recipe = (
            ENGRAM_PINNED_STAGING_RECIPE if pinned_copy else ENGRAM_UVA_GATHER_RECIPE
        )
        # Bind executed transfer mode explicitly: pinned staging runs host CPU
        # lookup/staging + issued pinned H2D copy; UVA gather reads pinned host
        # memory over H2D directly from NPU with zero CPU decode work and no
        # pinned-copy setup charge.
        host_token_work = (
            replace(
                table_work,
                charged_lookups=Slot.of(charged_lookups),
                parameter_id=Slot.of(ParameterSelectorId(engram_table_parameter_id(table.table_id))),
            )
            if skip_device_gather
            else replace(table_work, charged_lookups=Slot.of(charged_lookups))
        )
        host_memory = (
            OpMemoryContract(
                storage_mode=Slot.of(op_enums.parse_storage_mode(engram.storage_mode)),
                random_row_cache_line_bytes=Slot.of(read_bytes),
            )
            if skip_device_gather
            else OpMemoryContract(storage_mode=Slot.of(op_enums.parse_storage_mode(engram.storage_mode)))
        )
        host = vector_op(
            op_id=f"{prefix}.engram_host_t{table.table_id}",
            deps=(id_exchange.op_id,), stage=stage, layer=plan.index,
            requests=requests, family="engram_rh2d", phase=mode,
            recipe=host_recipe,
            elements=0, ops_per_element=0.0, dtype=response_dtype if skip_device_gather else "bf16",
            shape=Slot.of((local_lookups, engram.width)),
            read_bytes_override=Slot.of(0.0),
            write_bytes_override=Slot.of(output_bytes if skip_device_gather else 0.0),
            quant_contract=(
                OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(response_dtype)))
                if skip_device_gather else OpQuantContract()
            ),
            sharding=(
                OpShardingContract(local_heads=Slot.of(local_heads))
                if skip_device_gather else OpShardingContract()
            ),
            execution=OpExecutionContract(
                token_work=host_token_work,
                memory=host_memory,
                lowering=(
                    OpLoweringContract(linear_role=Slot.of(OpFamilyId("embedding")))
                    if skip_device_gather else OpLoweringContract()
                ),
            ),
        )
        host = with_host_staging(
            host, host_read_bytes=read_bytes, transfer_bytes=packed_bytes,
            host_vector_ops=float(charged_lookups) if pinned_copy else 0.0,
        )
        if skip_device_gather:
            host = tag_parameter_op(host, scope="engram")
        table_ops.append(host)
        gather_deps = (host.op_id,)
    if skip_device_gather:
        response_deps = gather_deps
    else:
        device_dtype = {
            "device_bf16": "bf16", "device_int8_fp32": "int8",
            "host_fp8_e8m0": "fp8_e4m3",
        }.get(engram.storage_mode, "bf16")
        gather_ops_per_elem = 2.0 if (quantized_storage or not cpu_offload) else 0.0
        gather = vector_op(
            op_id=f"{prefix}.engram_gather_t{table.table_id}", deps=gather_deps,
            stage=stage, layer=plan.index, requests=requests,
            elements=local_lookups * engram.width, ops_per_element=gather_ops_per_elem,
            dtype=device_dtype, family="engram_gather", phase=mode,
            recipe="catalog_engram_device_gather",
            semantic_family="engram_device_table_gather_dequant",
            read_bytes_override=Slot.of(0.0 if cpu_offload else read_bytes),
            write_bytes_override=Slot.of(output_bytes),
            shape=Slot.of((local_lookups, engram.width)),
            quant_contract=OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(response_dtype))),
            sharding=OpShardingContract(local_heads=Slot.of(local_heads)),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id), charged_lookups=Slot.of(charged_lookups), parameter_id=Slot.of(ParameterSelectorId(engram_table_parameter_id(table.table_id)))), memory=OpMemoryContract(storage_mode=Slot.of(op_enums.parse_storage_mode(engram.storage_mode)), random_row_cache_line_bytes=Slot.of(read_bytes)), lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId('embedding')))),
        )
        table_ops.append(tag_parameter_op(gather, scope="engram"))
        response_deps = (gather.op_id,)
    if edp > 1:
        edp_exchange = comm_op(
            op_id=f"{prefix}.engram_response_t{table.table_id}",
            deps=(gather.op_id,), stage=stage, layer=plan.index,
            requests=requests, family="alltoall", phase=mode,
            recipe="catalog_engram_dp_exchange",
            dtype=response_dtype,
            link_bytes=float(output_bytes * (edp - 1) / edp),
            shape=(local_lookups, engram.width),
            sharding=edp_sharding,
            execution=OpExecutionContract(token_work=table_work),
        )
        table_ops.append(edp_exchange)
        response_deps = (edp_exchange.op_id,)
    # Each TP rank contributes its distinct head shard to the reconstruction.
    # The EDP exchange uses uniform slots, including padding on short replicas.
    gather_rows = local_lookups * tp
    tp_gather = comm_op(
        op_id=f"{prefix}.engram_broadcast_t{table.table_id}",
        deps=response_deps, stage=stage, layer=plan.index,
        requests=requests, family="allgather" if tp > 1 else "engram_broadcast", phase=mode,
        recipe="catalog_engram_tp_gather" if tp > 1 else "catalog_engram_tp_broadcast",
        dtype=response_dtype,
        link_bytes=output_bytes * (tp - 1),
        shape=(gather_rows, engram.width),
        ports=OpPortContract(
            input_shape=Slot.of((local_lookups, engram.width)),
            output_shape=Slot.of((gather_rows, engram.width)),
        ),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp" if tp > 1 else "local")),
            comm_group_size=Slot.of(tp) if tp > 1 else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(token_work=table_work),
    )
    table_ops.append(tp_gather)
    return table_ops, tp_gather.op_id


def lower_engram(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, mode: str, padded_tokens: int,
    views: Sequence[RequestView], runtime: Software, node_ranks: Slot[int] = EMPTY_SLOT,
    edp_slot_tokens: Slot[int] = EMPTY_SLOT,
) -> tuple[list[OpSpec], str]:
    if not model.engram.present:
        raise ModelingError(f"catalog_engram_missing:layer{plan.index}")
    engram = model.engram.value
    from mindie_agent.sim.catalog.qwen4_exp import is_qwen4_exp_ple, lower_ple
    if is_qwen4_exp_ple(model.engram):
        return lower_ple(prefix=prefix, plan=plan, stage=stage, deps=deps, model=model,
                         parallel=parallel, quant=quant, mode=mode,
                         padded_tokens=padded_tokens, views=views, runtime=Slot.of(runtime))
    engram.validate()
    ops: list[OpSpec] = []
    requests = _requests(views)
    tokens = max(0, int(padded_tokens))
    h = model.hidden_size
    hc_mult = plan.hc_mult or 1
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // runtime.parallel.pp + int(rank < model.layers % runtime.parallel.pp)
        for rank in range(runtime.parallel.pp)
    )
    first_layer = sum(counts[:stage])
    stage_layers = tuple(
        table.layer_id for table in engram.tables
        if first_layer <= table.layer_id < min(first_layer + counts[stage], len(model.layer_plans))
    )
    if not stage_layers:
        raise ModelingError(f"catalog_engram_table_not_at_stage:{stage}")
    hash_layer = min(stage_layers)
    hash_prefix = f"{prefix.rsplit('.l', 1)[0]}.l{hash_layer}"
    hash_ids = f"{hash_prefix}.engram_hash_ids"
    if plan.index == hash_layer:
        ops.extend(_engram_batch_hash(
            prefix=hash_prefix, stage=stage, layer=hash_layer, mode=mode, requests=requests,
            tokens=tokens, engram=engram, table_count=len(engram.tables),
        ))
    response_lists: list[str] = []
    for table_slot, table in enumerate(engram.tables):
        if table.layer_id != plan.index:
            continue
        table_ops, response_id = _lower_engram_table(
            prefix=prefix, table=table, engram=engram, plan=plan, stage=stage,
            hash_ids=hash_ids, table_slot=table_slot, table_count=len(engram.tables),
            parallel=parallel, mode=mode, padded_tokens=tokens,
            requests=requests, runtime=runtime, response_dtype=model.activation_dtype,
            node_ranks=node_ranks, edp_slot_tokens=edp_slot_tokens,
        )
        ops.extend(table_ops)
        response_lists.append(response_id)
    if not response_lists:
        raise ModelingError(f"catalog_engram_table_not_at_layer:{plan.index}")
    join = comm_op(
        op_id=f"{prefix}.engram_response_join", deps=tuple(response_lists),
        stage=stage, layer=plan.index, requests=requests, family="barrier",
        phase=mode, recipe="catalog_engram_reverse_matrix_join",
        dtype=model.activation_dtype,
        link_bytes=0.0, shape=(tokens, engram.columns_per_table * engram.width),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tables=Slot.of(len(response_lists)))),
    )
    ops.append(join)
    # Native Engram gate: one WKV projection per table, optional FP32 QuaRot
    # inverse rotation, and fused vector RMSNorm + channel-weighted dot +
    # signed-root sigmoid gate + residual add (single [T, hc_mult, H] store).
    gate_ids: list[str] = []
    for table in engram.tables:
        if table.layer_id != plan.index:
            continue
        gate = gemm_op(
            op_id=f"{prefix}.engram_gate_t{table.table_id}", deps=(join.op_id,),
            stage=stage, layer=plan.index, requests=requests, m=tokens,
            n=(hc_mult + 1) * h, k=engram.columns_per_table * engram.width,
            quant=quant, category="engram_gate", phase=mode, family="gemm",
            semantic_family="engram_gate_projection",
            quant_contract=OpQuantContract(source_dtype=Slot.of(DTypeCode(quant.source_format_for('engram_gate')))),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id))),
        )
        ops.append(gate)
        gate_ids.append(gate.op_id)
    branch_rows = tokens * hc_mult
    elem_bytes = dtype_bytes(model.activation_dtype)
    apply_deps: tuple[str, ...] = tuple(gate_ids) + (deps,)
    rot_block = _resolve_rotation_block_size(engram, model, runtime)
    if rot_block > 0 and branch_rows > 0:
        if h % rot_block != 0:
            raise ModelingError(f"catalog_engram_rotation_block_invalid:{h}%{rot_block}")
        rot_flops = float(MATMUL_FLOPS_PER_MAC * branch_rows * h * rot_block)
        rot_blocks_count = h // rot_block
        rot_read = float(branch_rows * h) * elem_bytes + float(rot_blocks_count * rot_block * rot_block * FP32_BYTES)
        rot_write = float(branch_rows * h * FP32_BYTES)
        rotate = OpSpec(
            op_id=f"{prefix}.engram_rotate", family="gemm", phase=mode,
            stage=stage, layer=plan.index, requests=requests,
            semantic_shape=(branch_rows * rot_blocks_count, rot_block, rot_block),
            local_shape=(branch_rows * rot_blocks_count, rot_block, rot_block),
            padded_shape=(branch_rows * rot_blocks_count, rot_block, rot_block),
            launch_shape=(branch_rows * rot_blocks_count, rot_block, rot_block),
            deps=(deps,), dtype="fp32", flops=rot_flops,
            hbm_bytes=rot_read + rot_write, mte2_bytes=rot_read, mte3_bytes=rot_write,
            recipe="catalog_engram_quarot_inverse",
            matrix_flops_typed=(DTypeFlops(DTypeCode.FP32, rot_flops),),
            execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId('engram_quarot_inverse_rotation'))), pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult))),
        )
        ops.append(rotate)
        apply_deps = (*apply_deps, rotate.op_id)
    apply_vec_ops = float(
        branch_rows
        * (
            ENGRAM_GATE_REDUCTIONS * max(0, h - 1)
            + ENGRAM_GATE_ELEMENT_OPS * h
            + ENGRAM_GATE_SCALAR_OPS
        )
    ) if branch_rows > 0 else 0.0
    # Reads hidden [T, C, H], key [T, C, H], value [T, H], and 1D q_weight & k_weight [2, C, H];
    # writes fused output hidden + gate * value [T, C, H] once (engram_gate.py:48).
    apply_read = float(
        (tokens * (ENGRAM_CHANNEL_WEIGHT_TENSORS * hc_mult + 1) + ENGRAM_CHANNEL_WEIGHT_TENSORS * hc_mult) * h
    ) * elem_bytes if tokens > 0 else 0.0
    apply_write = float(branch_rows * h) * elem_bytes
    apply = vector_op(
        op_id=f"{prefix}.engram_apply", deps=apply_deps,
        stage=stage, layer=plan.index, requests=requests,
        elements=branch_rows * h,
        ops_per_element=0.0, vector_ops_override=Slot.of(apply_vec_ops),
        dtype=model.activation_dtype, family="engram_apply",
        phase=mode, recipe="catalog_engram_gate_apply",
        semantic_family="engram_hyper_connection_gate",
        read_bytes_override=Slot.of(apply_read), write_bytes_override=Slot.of(apply_write),
        shape=Slot.of((tokens, hc_mult, h)),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult))),
    )
    ops.append(apply)
    return ops, apply.op_id


__all__ = ("lower_engram",)
