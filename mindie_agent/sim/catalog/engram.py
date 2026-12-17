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
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

from mindie_agent.sim.catalog.ops import (
    comm_logical,
    gemm_logical,
    logical_role,
    vector_logical,
    with_host_staging_logical,
)
from mindie_agent.sim.catalog.projection_roles import parameter_node, tag_parameter_node
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    OpFamilyId,
    ParameterSelectorId,
    SymbolName,
)
from mindie_agent.sim.ir.logical_graph import CaptureIntentSpec, LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import EngramSpec, EngramTableSpec, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import DEFAULT_CACHE_LINE_BYTES
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.workload import RequestView

#: Canonical transfer-mode labels for host-offloaded Engram tables.
ENGRAM_TRANSFER_MODE_PINNED = "pinned_staging"
ENGRAM_TRANSFER_MODE_UVA = "uva_gather"
_ENGRAM_TRANSFER_MODE_ALIASES = MappingProxyType({
    "pinned_staging": ENGRAM_TRANSFER_MODE_PINNED,
    "pinned": ENGRAM_TRANSFER_MODE_PINNED,
    "pinned_h2d": ENGRAM_TRANSFER_MODE_PINNED,
    "host_pinned": ENGRAM_TRANSFER_MODE_PINNED,
    "uva_gather": ENGRAM_TRANSFER_MODE_UVA,
    "uva": ENGRAM_TRANSFER_MODE_UVA,
})
#: FP32 element width for QuaRot inverse-rotation matmul operands/weights.
FP32_BYTES = 4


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
    v2_runner = runtime.stack_context.model_runner_v2.value_or(True) is not False
    # Ascend MRV2 unconditionally forces shared host tables across DP/PCP
    # peers to eliminate per-step lookup collectives (ascend_config.py:826).
    dp_shared = cpu_offload and dp_pcp > 1 and v2_runner
    if dp_shared:
        edp = 1
    else:
        rpn = node_ranks.value if node_ranks.present else runtime.sharding_overrides.ep_ranks_per_node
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


def _resolve_rotation_block_size(engram: EngramSpec, model: ModelSpec) -> int:
    """Return declared QuaRot inverse-rotation block size (0 when unrotated)."""
    src = dict(engram.source)
    if src.get("rotation_block_size") is not None:
        return max(0, int(src["rotation_block_size"]))
    facts = dict(model.catalog_facts or ())
    if facts.get("engram_rotation_block_size") is not None:
        return max(0, wire_integer(facts["engram_rotation_block_size"], "engram_rotation_block_size"))
    return 0


def _resolve_engram_transfer_mode(engram: EngramSpec) -> str:
    """Resolve explicit host-offload transfer mode (``pinned_staging`` vs ``uva_gather``)."""
    raw = (
        next((value for key, value in reversed(engram.source) if key == "transfer_mode"), "")
        or ENGRAM_TRANSFER_MODE_PINNED
    )
    norm = raw.strip().lower()
    mode = _ENGRAM_TRANSFER_MODE_ALIASES.get(norm)
    if mode is None:
        raise ModelingError(f"catalog_engram_transfer_mode_invalid:{raw}")
    return mode


def _engram_batch_hash_logical(
    *, prefix: str, stage: int, layer: int, mode: str, requests: tuple[str, ...],
    tokens: int, engram: EngramSpec, table_count: int,
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> tuple[LogicalOpNode, ...]:
    columns, per_token_steps = engram.lookups_per_token_per_table, max(1, len(requests).bit_length())
    inputs = tuple(
        vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.{name}", deps=(), dtype=dtype, family="elementwise", shape=shape,
            stage=stage, layer=layer, phase=mode, requests=requests,
            ports=OpPortContract(primary_output=Slot.of(PortName(name)), materialized=Slot.of(False)),
            execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
        )
        for name, dtype, shape in (
            ("query_start_loc", "int32", (len(requests) + 1,)), ("input_ids", "int32", (tokens,)),
            ("positions", "int64", (tokens,)), ("lookback", "int32", (len(requests), engram.max_ngram - 1)),
        )
    )
    req_index = vector_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_request_index", deps=(inputs[0].op_id,), dtype="int32", family="elementwise",
        shape=(tokens, per_token_steps), stage=stage, layer=layer, phase=mode, requests=requests,
        ports=OpPortContract(tensor_outputs=(TensorGeometry(PortName("req_ids"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((tokens,))),)),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("_engram_req_index_kernel")), launch_count=Slot.of(1))),
    )
    hash_ids = vector_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_hash_ids", deps=(*(op.op_id for op in inputs[1:]), req_index.op_id),
        dtype="int64", family="engram_query", semantic_family="engram_ngram_query_construction",
        shape=(tokens, table_count, columns), stage=stage, layer=layer, phase=mode, requests=requests,
        ports=OpPortContract(primary_output=Slot.of(PortName("hash_ids"))),
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(tables=Slot.of(table_count), lookups=Slot.of(tokens * table_count * columns)),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("_hash_ids_kernel")), launch_count=Slot.of(1)),
        ),
    )
    return (*inputs, req_index, hash_ids)


def _lower_engram_table_logical(
    *, prefix: str, table: EngramTableSpec, engram: EngramSpec, plan: LayerPlan, stage: int,
    hash_ids: str, table_slot: int, table_count: int, parallel: ParallelSpec, mode: str, padded_tokens: int,
    requests: tuple[str, ...], runtime: Software, response_dtype: str,
    node_ranks: Slot[int] = EMPTY_SLOT, edp_slot_tokens: Slot[int] = EMPTY_SLOT,
    lookup_ids: Slot[Sequence[int]] = EMPTY_SLOT, cache_line_bytes: int = DEFAULT_CACHE_LINE_BYTES,
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> tuple[list[LogicalOpNode], str]:
    """[Cohesive-Pipeline] Lower one Engram table into pure SSA ``LogicalOpNode``s."""
    tp, edp, local_heads = _engram_shard_dims(engram, parallel, runtime, node_ranks=node_ranks)
    tokens = max(0, int(padded_tokens))
    slot = max(tokens, edp_slot_tokens.value_or(0)) if edp > 1 else tokens
    local_lookups, columns = (slot * edp) * local_heads, engram.lookups_per_token_per_table
    shape = (tokens, columns)
    query = vector_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_query_t{table.table_id}", deps=(hash_ids,), stage=stage, layer=plan.index,
        requests=requests, dtype="int64", family="view", phase=mode, shape=shape,
        ports=OpPortContract(
            alias_of=Slot.of(NodeId(hash_ids)), materialized=Slot.of(False), materialization=Slot.of("view"),
            primary_output=Slot.of(PortName("hash_ids")),
            tensor_outputs=(TensorGeometry(
                PortName("hash_ids"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(shape),
                layout=Slot.of(TensorLayoutDeclaration(
                    shape=Slot.of(shape), storage_shape=Slot.of((tokens, table_count, columns)),
                    strides=(table_count * columns, 1), offset=table_slot * columns,
                )),
            ),),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
    )
    edp_sharding, table_work = _edp_sharding(edp, parallel), OpTokenWorkContract(table_id=Slot.of(table.table_id))
    id_exchange = comm_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_ids_t{table.table_id}", deps=(query.op_id,), stage=stage, layer=plan.index,
        requests=requests, family="engram_ids", phase=mode, dtype="int32", shape=(slot * edp, columns),
        sharding=edp_sharding, execution=OpExecutionContract(token_work=table_work),
    )
    table_nodes: list[LogicalOpNode] = [query, id_exchange]
    cpu_offload = runtime.engram_cpu_offload
    transfer_mode = _resolve_engram_transfer_mode(engram) if cpu_offload else "device_hbm"
    ids = tuple(int(row) for row in lookup_ids.value) if lookup_ids.present else None
    if ids is not None and (len(ids) != local_lookups or any(not 0 <= row_id < table.rows for row_id in ids)):
        raise ModelingError("engram_lookup_ids_do_not_match_local_geometry")
    charged_lookups, read_bytes = engram_lookup_traffic(
        int(engram.row_bytes), local_lookups if ids is None else ids,
        no_dedup=engram.no_dedup, cache_line_bytes=cache_line_bytes,
    )
    packed_bytes, quantized_storage = local_lookups * engram.row_bytes, engram.storage_mode != "device_bf16"
    skip_device_gather = cpu_offload and packed_bytes > 0.0 and not quantized_storage
    storage_slot = Slot.of(op_enums.parse_storage_mode(engram.storage_mode))
    param_slot = Slot.of(ParameterSelectorId(engram_table_parameter_id(table.table_id)))
    out_fmt = OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(response_dtype)))
    gather_deps = (id_exchange.op_id,)
    if cpu_offload and packed_bytes > 0.0:
        pinned_copy = transfer_mode == ENGRAM_TRANSFER_MODE_PINNED
        host_work = replace(table_work, charged_lookups=Slot.of(charged_lookups), parameter_id=param_slot if skip_device_gather else EMPTY_SLOT)
        host_mem = OpMemoryContract(storage_mode=storage_slot, random_row_cache_line_bytes=Slot.of(read_bytes) if skip_device_gather else EMPTY_SLOT)
        host = vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.engram_host_t{table.table_id}", deps=(id_exchange.op_id,), stage=stage, layer=plan.index,
            requests=requests, family="engram_rh2d", phase=mode, dtype=response_dtype if skip_device_gather else "bf16",
            shape=(local_lookups, engram.width), quant_contract=out_fmt if skip_device_gather else OpQuantContract(),
            sharding=OpShardingContract(local_heads=Slot.of(local_heads)) if skip_device_gather else OpShardingContract(),
            execution=OpExecutionContract(
                token_work=host_work, memory=host_mem,
                lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId("embedding"))) if skip_device_gather else OpLoweringContract(),
            ),
        )
        host = with_host_staging_logical(
            host, host_read_bytes=read_bytes, transfer_bytes=packed_bytes,
            host_vector_ops=float(charged_lookups) if pinned_copy else 0.0,
        )
        table_nodes.append(tag_parameter_node(host, scope="engram") if skip_device_gather else host)
        gather_deps = (host.op_id,)
    if skip_device_gather:
        response_deps = gather_deps
    else:
        match engram.storage_mode:
            case "device_int8_fp32":
                device_dtype = "int8"
            case "host_fp8_e8m0":
                device_dtype = "fp8_e4m3"
            case _:
                device_dtype = "bf16"
        gather = vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.engram_gather_t{table.table_id}", deps=gather_deps, stage=stage, layer=plan.index,
            requests=requests, dtype=device_dtype, family="engram_gather", phase=mode,
            semantic_family="engram_device_table_gather_dequant", shape=(local_lookups, engram.width),
            quant_contract=out_fmt, sharding=OpShardingContract(local_heads=Slot.of(local_heads)),
            execution=OpExecutionContract(
                token_work=replace(table_work, charged_lookups=Slot.of(charged_lookups), parameter_id=param_slot),
                memory=OpMemoryContract(storage_mode=storage_slot, random_row_cache_line_bytes=Slot.of(read_bytes)),
                lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId("embedding"))),
            ),
        )
        table_nodes.append(tag_parameter_node(gather, scope="engram"))
        response_deps = (gather.op_id,)
    if edp > 1:
        edp_exchange = comm_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.engram_response_t{table.table_id}", deps=response_deps, stage=stage, layer=plan.index,
            requests=requests, family="alltoall", phase=mode, dtype=response_dtype, shape=(local_lookups, engram.width),
            sharding=edp_sharding, execution=OpExecutionContract(token_work=table_work),
        )
        table_nodes.append(edp_exchange)
        response_deps = (edp_exchange.op_id,)
    gather_rows = local_lookups * tp
    tp_gather = comm_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_broadcast_t{table.table_id}", deps=response_deps, stage=stage, layer=plan.index,
        requests=requests, family="allgather" if tp > 1 else "engram_broadcast", phase=mode, dtype=response_dtype,
        shape=(gather_rows, engram.width),
        ports=OpPortContract(input_shape=Slot.of((local_lookups, engram.width)), output_shape=Slot.of((gather_rows, engram.width))),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp" if tp > 1 else "local")), comm_group_size=Slot.of(tp) if tp > 1 else EMPTY_SLOT),
        execution=OpExecutionContract(token_work=table_work),
    )
    table_nodes.append(tp_gather)
    return table_nodes, tp_gather.op_id


def _lower_engram_logical(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, mode: str, padded_tokens: int,
    views: Sequence[RequestView], runtime: Software, node_ranks: Slot[int] = EMPTY_SLOT,
    edp_slot_tokens: Slot[int] = EMPTY_SLOT,
    lookup_ids_by_table: Mapping[int, Sequence[int]] | None = None,
    cache_line_bytes: int = DEFAULT_CACHE_LINE_BYTES,
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> tuple[list[LogicalOpNode], str]:
    """Emit pure SSA ``LogicalOpNode`` sequence for one Engram layer."""
    if not model.engram.present:
        raise ModelingError(f"catalog_engram_missing:layer{plan.index}")
    engram = model.engram.value
    from mindie_agent.sim.catalog.qwen4_exp import is_qwen4_exp_ple, lower_ple_logical
    if is_qwen4_exp_ple(model.engram):
        return lower_ple_logical(
            capture_intent=capture_intent,
            prefix=prefix, plan=plan, stage=stage, deps=deps, model=model, parallel=parallel,
            quant=quant, mode=mode, padded_tokens=padded_tokens, views=views, runtime=Slot.of(runtime),
        )
    engram.validate()
    nodes: list[LogicalOpNode] = []
    requests, tokens, h, hc_mult = _requests(views), max(0, int(padded_tokens)), model.hidden_size, plan.hc_mult or 1
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // runtime.parallel.pp + int(rank < model.layers % runtime.parallel.pp) for rank in range(runtime.parallel.pp)
    )
    first_layer = sum(counts[:stage])
    stage_layers = tuple(t.layer_id for t in engram.tables if first_layer <= t.layer_id < min(first_layer + counts[stage], len(model.layer_plans)))
    if not stage_layers:
        raise ModelingError(f"catalog_engram_table_not_at_stage:{stage}")
    hash_layer = min(stage_layers)
    hash_prefix = f"{prefix.rsplit('.l', 1)[0]}.l{hash_layer}"
    hash_ids = f"{hash_prefix}.engram_hash_ids"
    if plan.index == hash_layer:
        nodes.extend(_engram_batch_hash_logical(capture_intent=capture_intent, prefix=hash_prefix, stage=stage, layer=hash_layer, mode=mode, requests=requests, tokens=tokens, engram=engram, table_count=len(engram.tables)))
    response_lists: list[str] = []
    for table_slot, table in enumerate(engram.tables):
        if table.layer_id != plan.index:
            continue
        table_lookup_ids = (
            Slot.of(lookup_ids_by_table[table.table_id])
            if lookup_ids_by_table is not None and table.table_id in lookup_ids_by_table else EMPTY_SLOT
        )
        table_nodes, response_id = _lower_engram_table_logical(
            capture_intent=capture_intent,
            prefix=prefix, table=table, engram=engram, plan=plan, stage=stage, hash_ids=hash_ids,
            table_slot=table_slot, table_count=len(engram.tables), parallel=parallel, mode=mode,
            padded_tokens=tokens, requests=requests, runtime=runtime, response_dtype=model.activation_dtype,
            node_ranks=node_ranks, edp_slot_tokens=edp_slot_tokens,
            lookup_ids=table_lookup_ids, cache_line_bytes=cache_line_bytes,
        )
        nodes.extend(table_nodes)
        response_lists.append(response_id)
    if not response_lists:
        raise ModelingError(f"catalog_engram_table_not_at_layer:{plan.index}")
    join = comm_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_response_join", deps=tuple(response_lists), stage=stage, layer=plan.index,
        requests=requests, family="barrier", phase=mode, dtype=model.activation_dtype,
        shape=(tokens, engram.columns_per_table * engram.width),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tables=Slot.of(len(response_lists)))),
    )
    nodes.append(join)
    gate_ids: list[str] = []
    for table in engram.tables:
        if table.layer_id != plan.index:
            continue
        gate = gemm_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.engram_gate_t{table.table_id}", deps=(join.op_id,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=(hc_mult + 1) * h, k=engram.columns_per_table * engram.width,
            quant=quant, category="engram_gate", phase=mode, family="gemm", semantic_family="engram_gate_projection",
            quant_contract=OpQuantContract(source_dtype=Slot.of(DTypeCode(quant.source_format_for("engram_gate")))),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id))),
        )
        nodes.append(gate)
        gate_ids.append(gate.op_id)
    branch_rows, apply_deps = tokens * hc_mult, tuple(gate_ids) + (deps,)
    rot_block = _resolve_rotation_block_size(engram, model)
    if rot_block > 0 and branch_rows > 0:
        if h % rot_block != 0:
            raise ModelingError(f"catalog_engram_rotation_block_invalid:{h}%{rot_block}")
        rot_m = branch_rows * (h // rot_block)
        rotate = LogicalOpNode(
            capture_intent=capture_intent,
            op_id=f"{prefix}.engram_rotate", semantic_kind="gemm", layer_idx=plan.index, role=logical_role(mode),
            logical_inputs=(), logical_outputs=(TensorSpec("output", (rot_m, rot_block), DTypeCode.FP32, rot_m * rot_block * FP32_BYTES),),
            data_deps=(deps,), control_deps=(), quant_role="gemm",
            logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(rot_m, rot_block, rot_block))),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("engram_quarot_inverse_rotation"))),
                pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult)),
            ),
            stage=stage, requests=requests,
        )
        nodes.append(rotate)
        apply_deps = (*apply_deps, rotate.op_id)
    apply = vector_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.engram_apply", deps=apply_deps, stage=stage, layer=plan.index, requests=requests,
        dtype=model.activation_dtype, family="engram_apply", phase=mode, semantic_family="engram_hyper_connection_gate",
        shape=(tokens, hc_mult, h), execution=OpExecutionContract(pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult))),
    )
    nodes.append(apply)
    return nodes, apply.op_id


lower_engram_logical = _lower_engram_logical

__all__ = ("engram_lookup_traffic", "engram_table_parameter_id", "lower_engram_logical")
