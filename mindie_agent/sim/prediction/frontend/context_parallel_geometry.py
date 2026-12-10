# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve context-parallel layouts and collective geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.context_parallel import (
    layer_dcp_degree,
    layer_dcp_factors,
    runtime_cp_metadata_flag,
)
from mindie_agent.sim.catalog.context_parallel import runtime_cp_flag as _runtime_flag
from mindie_agent.sim.catalog.ops import comm_op
from mindie_agent.sim.catalog.paired_sfa import SOURCE as PAIRED_SFA_SOURCE
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.leaf_specs import vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalRole
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows as pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.schema.hardware import Hardware

_PAIRED_SFA_DEVICE_SOURCE = SourceRef(
    repository=PAIRED_SFA_SOURCE["repository"],
    revision=PAIRED_SFA_SOURCE["revision"],
    relative_path="vllm_ascend/device/device_op.py",
    source_sha256="",
)


FP32_BYTES = 4


INT32_BYTES = 4


INT8_BYTES = 1


FAST_LSE_WIRE_BYTES = 4


GENERIC_LSE_WIRE_BYTES = 8


PACK_LSE_OPS = 4


MERGE_OPS = 3


REMAP_VECTOR_OPS = 6


UNPERMUTE_VECTOR_OPS = 2


RING_WRITE_VECTOR_OPS = 2


QUANT_VECTOR_OPS = 4


DEQUANT_VECTOR_OPS = 2


SOFTMAX_VECTOR_OPS_PER_PAIR = 5


V41_STATE_RING_ROWS = 32


QUANTIZED_ALLREDUCE_MIN_NUMEL = 16_777_216


QUANTIZED_ALLREDUCE_MIN_CHANNELS = 64


QUANTIZED_ALLREDUCE_MAX_WORLD = 8


MAX_HEADS = 128


SFA_MAX_GENERIC_QUERY_GROUP_SIZE = 64


SFA_PADDED_QUERY_GROUP_SIZE = 128


SINGLE_SFA_CALL = 1


PAIRED_SFA_CALLS = 2


_GROUP_META_KEYS = (
    "group_axis", "comm_axis", "comm_group_size", "group_ranks", "local_tp_width",
    "local_tp_stride", "local_tp_stage", "local_tp_axis",
)


_COMM_AXIS_BY_GROUP_AXIS = MappingProxyType({
    "cp": "dcp",
    "dcp_tp": "dcp",
    "dcp_pcp": "dcp",
    "dcp_dp": "dcp",
    "dcp_a2a": "dcp",
    "local_tp": "tp",
    "etp": "tp",
})


PACKED_C8_GROUP_SIZE = 128


PACKED_C8_LATENT = 512


PACKED_C8_ROPE = frozenset({0, 64})


FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})


PACKED_CACHE_DTYPES = frozenset({"int8"})


PAIRED_FP8_QSFA_IMPLEMENTATION = "paired_fp8_qsfa_analytic"


PAIRED_INT8_C8_SFA_IMPLEMENTATION = "paired_int8_c8_sfa_analytic"


DCP_LSE_MERGE_RECIPE = "dcp_lse_merge"


DCP_LSE_MERGE_EAGER_RECIPE = "dcp_lse_merge_eager"


MS_PER_SECOND = 1000.0


ATTENTION_UPDATE_SOURCE = "ops-transformer/attention/attention_update/op_kernel/decode_update.h"


ATTENTION_UPDATE_MAX_EFFECTIVE_SP = 16


ATTENTION_UPDATE_PIPELINE_SLOTS = 2


ATTENTION_UPDATE_TILE_CAP = 64


ATTENTION_UPDATE_LSE_EXP_OPS = 4


PACKED_KERNEL = "npu_kv_quant_sparse_flash_attention_vllm"


CP_DECODE_COMM_STREAM = "cp_decode_comm_stream"


CP_CHUNKED_PREFILL_STREAM = "cp_chunkedprefill_comm_stream"


CP_WEIGHT_STREAM = "cp_weight_stream"


CAUSAL_SPARSE_MODE = 3


SHARDED_INDEXER_MIN_TILE_ROWS = 256


SHARDED_INDEXER_TILE_BUDGET_BYTES = 256 * 1024 * 1024


SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES = 8


SHARDED_FUSED_SORT_TOPK = 2048


SHARDED_SORT_VECTOR_OPS = 8


SHARDED_A3_CAST_OPS_PER_SORT = 2


SHARDED_SORT_STAGES_PER_LAYER = 2


_FUSED_SORT_BITONIC_HALF = 0.5


_MIN_SHARDED_WORLD_FOR_FUSED_SORT = 2


@dataclass(frozen=True, slots=True)
class DcpLayerExecutionPlan:
    """Authoritative per-layer DCP/PCP execution contract (UML-2a)."""

    layer_id: int
    rank_id: int
    request_phase: str
    kv_owner_layer: int
    index_owner_layer: int
    candidate_owner_layer: int
    preprocess_mode: str
    runs_query_allgather: bool
    candidate_allgather_tiles: int
    indexer_merge_kind: str
    output_exchange_collective: str
    output_pack_kernel: str
    native_calls: tuple[str, ...] = ()


def sharded_indexer_tile_rows(world_size: int, k_loc: int) -> int:
    """Upstream ``sharded_indexer.py`` candidate AllGather tile height ``R_tile``."""
    denom = SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES * max(1, int(world_size)) * max(1, int(k_loc))
    return max(SHARDED_INDEXER_MIN_TILE_ROWS, SHARDED_INDEXER_TILE_BUDGET_BYTES // denom)


def sharded_candidate_allgather_tiles(num_prod: int, world_size: int, k_loc: int) -> int:
    """Number of tiled candidate ``hcom_allGather_`` rounds (0 when ``num_prod == 0``)."""
    n_rows = max(0, int(num_prod))
    if n_rows <= 0 or int(world_size) <= 1:
        return 0
    r_tile = sharded_indexer_tile_rows(world_size, k_loc)
    return (n_rows + r_tile - 1) // r_tile


_MIN_FUSED_SORT_ROW_PERCENT = 75


_FUSED_SORT_PERCENT_BASE = 100


def sharded_fused_sort_eligible(
    *,
    world_size: int,
    topk: int,
    sort_candidates: bool = True,
    fuse_sort: bool = True,
    rows: int | None = None,
    vector_cores: int | None = None,
) -> bool:
    """Exact upstream fused-sort predicate (``sharded_indexer.py:502``: ``W >= 7`` + >=75% core occupancy)."""
    if (not sort_candidates or not fuse_sort
            or int(topk) != SHARDED_FUSED_SORT_TOPK
            or int(world_size) < _MIN_SHARDED_WORLD_FOR_FUSED_SORT):
        return False
    if (rows is not None and vector_cores is not None and int(vector_cores) > 0
            and int(rows) * _FUSED_SORT_PERCENT_BASE < int(vector_cores) * _MIN_FUSED_SORT_ROW_PERCENT):
        return False
    log_k = math.log2(float(topk))
    return float(world_size - 1) * log_k >= _FUSED_SORT_BITONIC_HALF * log_k * (log_k + 1.0)


def build_dcp_layer_execution_plan(
    *,
    layer_id: int,
    rank_id: int,
    request_phase: str,
    pcp_factor: int,
    tp_gather: int,
    dp_width: int,
    sharded_indexer: bool,
    arch: str,
    num_prod_rows: int = 0,
    topk: int = 0,
    local_heads: int = 1,
    v_dim: int = PACKED_C8_LATENT,
    act_dtype: str = "bf16",
    is_global_mixed_prefill: bool = False,
    use_local_topk_output: bool = False,
    sort_candidates: bool = True,
    fuse_sort: bool = True,
    preprocess_mode: str = "native_decomposed",
    kv_owner_layer: int | None = None,
    index_owner_layer: int | None = None,
    candidate_owner_layer: int | None = None,
) -> DcpLayerExecutionPlan:
    """Build deterministic ``DcpLayerExecutionPlan`` covering P==W, mixed-prefill, and sharded sort."""
    pcp_w = max(1, int(pcp_factor))
    tp_w = max(1, int(tp_gather))
    dp_w = max(1, int(dp_width))
    dcp_world = pcp_w * tp_w * dp_w
    a2a_degree = tp_w * dp_w
    kv_owner = layer_id if kv_owner_layer is None else int(kv_owner_layer)
    idx_owner = layer_id if index_owner_layer is None else int(index_owner_layer)
    cand_owner = layer_id if candidate_owner_layer is None else int(candidate_owner_layer)

    # Global/local mixed-prefill KV-gather bypass (replicated indexer): 0 Q-AG, 0 remap, 0 LSE exchange.
    if is_global_mixed_prefill and not sharded_indexer:
        return DcpLayerExecutionPlan(
            layer_id=layer_id, rank_id=rank_id, request_phase=request_phase,
            kv_owner_layer=kv_owner, index_owner_layer=idx_owner, candidate_owner_layer=cand_owner,
            preprocess_mode=preprocess_mode, runs_query_allgather=False,
            candidate_allgather_tiles=0, indexer_merge_kind="none",
            output_exchange_collective="none", output_pack_kernel="none",
            native_calls=(),
        )

    # Exact P == W > 1 switch: a2a_degree == 1 -> 0 Q AllGather, 0 hcom_alltoall_, PCP AllGather directly into LSE combine.
    runs_q_ag = a2a_degree > 1
    calls: list[str] = []
    if runs_q_ag:
        calls.extend(("_q_gather_prep_head_major_kernel", "hcom_allGather_"))

    tiles = 0
    merge_kind = "none"
    if dcp_world > 1 and topk > 0:
        if sharded_indexer:
            k_loc = max(1, int(topk))
            tiles = sharded_candidate_allgather_tiles(num_prod_rows, dcp_world, k_loc)
            fused = (not use_local_topk_output) and sharded_fused_sort_eligible(
                world_size=dcp_world, topk=topk, sort_candidates=sort_candidates, fuse_sort=fuse_sort,
            )
            merge_kind = "sharded_fused_sort" if fused else "sharded_unfused_sort"
            is_a5 = str(arch or "").strip().upper() == "A5"
            presorted = (
                int(topk) == SHARDED_FUSED_SORT_TOPK
                and bool(sort_candidates)
            )
            calls.append("_prepare_local_sort_inputs")
            if not use_local_topk_output:
                if presorted:
                    if is_a5:
                        calls.extend(("Sort", "GatherElements"))
                    else:
                        calls.extend(("Sort", "Cast", "GatherElementsV2"))
                    calls.append("_pack_candidates")
                    if tiles > 0:
                        calls.extend(["hcom_allGather_"] * tiles)
                    calls.append("_merge_candidates" if fused else "_merge_owner_prefix")
                else:
                    calls.append("_pack_candidates")
                    if tiles > 0:
                        calls.extend(["hcom_allGather_"] * tiles)
                    calls.append("_unpack_candidates")
                    if is_a5:
                        calls.extend(("Sort", "GatherElements", "Sort", "GatherElements"))
                    else:
                        calls.extend(("Sort", "Cast", "GatherElementsV2", "Sort", "Cast", "GatherElementsV2"))
                    calls.append("_select_local_candidates")
        else:
            merge_kind = "replicated_remap"
            calls.append("_remap_sort")

    if dcp_world <= 1:
        out_coll = "none"
        pack_k = "none"
    else:
        fast = is_fast_sfa_dcp_exchange(
            pcp_factor=pcp_w, dp_width=dp_w, tp_gather=tp_w,
            local_heads=local_heads, v_dim=v_dim, act_dtype=act_dtype,
            defer_combine=False,
        )
        pack_k = (
            "_pack_t1_peer" if (fast and num_prod_rows == 1)
            else "_pack_token_peer" if fast
            else "_pack_dcp_output_lse_kernel"
        )
        calls.append(pack_k)
        if a2a_degree > 1 and pcp_w > 1:
            out_coll = "alltoall_then_pcp_allgather"
            calls.extend(("hcom_alltoall_", "hcom_allGather_"))
        elif a2a_degree > 1:
            out_coll = "alltoall"
            calls.append("hcom_alltoall_")
        else:
            out_coll = "pcp_allgather_only"
            calls.append("hcom_allGather_")
        calls.append("_fused_merge_kernel" if fast else "_fused_dcp_lse_combine_kernel")

    return DcpLayerExecutionPlan(
        layer_id=layer_id, rank_id=rank_id, request_phase=request_phase,
        kv_owner_layer=kv_owner, index_owner_layer=idx_owner, candidate_owner_layer=cand_owner,
        preprocess_mode=preprocess_mode, runs_query_allgather=runs_q_ag,
        candidate_allgather_tiles=tiles, indexer_merge_kind=merge_kind,
        output_exchange_collective=out_coll, output_pack_kernel=pack_k,
        native_calls=tuple(calls),
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def pcp_o_proj_weight_sharding_enabled(runtime: Software | None) -> bool:
    """True when ``enable_pcp_o_proj_weight_sharding`` is enabled."""
    runtime_slot = EMPTY_SLOT if runtime is None else Slot.of(runtime)
    return bool(_runtime_flag(runtime_slot, "enable_pcp_o_proj_weight_sharding").value_or(False))


def pcp_quantized_allgather_enabled(runtime: Software | None) -> bool:
    """True when PR #22230 quantized W8A8 PCP AllGather is enabled."""
    runtime_slot = EMPTY_SLOT if runtime is None else Slot.of(runtime)
    return bool(_runtime_flag(
        runtime_slot, "pcp_w8a8_quantized_allgather", "enable_pcp_w8a8_allgather",
    ).value_or(False))


def pcp_activation_gather_scale(runtime: Software | None, act_dtype: str) -> float:
    """Wire-byte scale factor (0.5 when quantized INT8/FP8 PCP AllGather is active)."""
    if not pcp_quantized_allgather_enabled(runtime):
        return 1.0
    return 0.5 if dtype_bytes(act_dtype) >= 2 else 1.0


def is_fast_sfa_dcp_exchange(
    *, pcp_factor: int, dp_width: int, tp_gather: int, local_heads: int,
    v_dim: int, act_dtype: str, defer_combine: bool,
) -> bool:
    """Exact ``sfa_dcp_exchange.py`` INT32-packed 4-byte LSE eligibility."""
    return (
        pcp_factor == 1
        and dp_width == 1
        and not defer_combine
        and str(act_dtype).lower() in {"bf16", "bfloat16"}
        and tp_gather > 1
        and _is_power_of_two(tp_gather)
        and _is_power_of_two(local_heads)
        and v_dim > 0
        and v_dim % 2 == 0
        and _is_power_of_two(v_dim // 2)
    )


def should_split_mtp_dcp(
    plan: LayerPlan, views: Sequence[RequestView], *, layer_dcp: int, sparse: bool,
) -> bool:
    """True for causal full-context dense MLA/GQA decode with ``q_len > 1`` and ``context > 0``."""
    if (layer_dcp <= 1 or sparse or plan.noncausal_attention
            or plan.window > 0):
        return False
    return any(
        view.phase in {"decode", "draft"}
        and view.q_len > 1
        and view.context > 0
        for view in views
    )


def _parse_bool_flag(value: JsonValue) -> bool:
    """Parse explicit boolean flags without treating string ``'false'`` as truthy."""
    match value:
        case bool() | int() | float():
            return bool(value)
        case str():
            norm = value.strip().lower()
            if norm in {"true", "1", "yes", "on"}:
                return True
            if norm in {"false", "0", "no", "off", ""}:
                return False
    raise ModelingError(f"invalid_boolean_config_value:{value!r}")


def _extract_quantized_allreduce_dict(
    configuration: Sequence[tuple[str, JsonValue]],
) -> Mapping[str, JsonValue] | None:
    key = "quantized_all_reduce_config"
    direct = declared_field(configuration, key)
    # Retain the precedence used by existing framework declarations. The
    # catalog owns lookup through the framework configuration envelope.
    legacy = runtime_cp_metadata_flag(tuple((name, value) for name, value in configuration if name != key), key)
    raw = legacy.value if legacy.present and isinstance(legacy.value, Mapping) else next(iter(direct.entries), None)
    return raw if isinstance(raw, Mapping) else None


def validate_quantized_allreduce_runtime(
    configuration: Mapping[str, JsonValue], *, arch: str, tp: int,
) -> None:
    """Validate explicit ``stack_extra_config.quantized_all_reduce_config`` at parse time."""
    cfg = _extract_quantized_allreduce_dict(tuple(configuration.items()))
    if cfg is None:
        return
    enabled = _parse_bool_flag(cfg.get("enable", False))
    if not enabled:
        return
    min_numel = _quantized_min_numel(cfg.get("min_numel", QUANTIZED_ALLREDUCE_MIN_NUMEL))
    if min_numel < 1:
        raise ModelingError(
            "quantized_all_reduce_config.min_numel must be >= 1"
        )
    arch_norm = str(arch or "").strip().lower()
    if arch_norm != "a2":
        raise ModelingError(
            f"quantized_all_reduce_config_unsupported_arch:{arch_norm}"
        )
    if int(tp) > QUANTIZED_ALLREDUCE_MAX_WORLD:
        raise ModelingError(
            f"quantized_all_reduce_config_unsupported_tp:{int(tp)}"
        )


def _quantized_min_numel(value: JsonValue) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ModelingError("operator_integer_expected:min_numel")


def _quantized_allreduce_config(
    runtime: Software | None,
    *,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[bool, int]:
    """Parse typed ``feature_plan`` quantized-allreduce config or fallback runtime flags."""
    if feature_plan is not None:
        if feature_plan.parallel.quantized_allreduce_dtype == "none":
            return False, QUANTIZED_ALLREDUCE_MIN_NUMEL
        min_numel = feature_plan.parallel.quantized_allreduce_min_numel or QUANTIZED_ALLREDUCE_MIN_NUMEL
        return (min_numel >= 1), min_numel
    if runtime is None:
        return False, QUANTIZED_ALLREDUCE_MIN_NUMEL
    cfg = _extract_quantized_allreduce_dict(runtime.metadata)
    if cfg is not None:
        if not _parse_bool_flag(cfg.get("enable", False)):
            return False, QUANTIZED_ALLREDUCE_MIN_NUMEL
        min_numel = _quantized_min_numel(cfg.get("min_numel", QUANTIZED_ALLREDUCE_MIN_NUMEL))
        if min_numel < 1:
            return False, min_numel
        return True, min_numel
    flag = _runtime_flag(Slot.of(runtime), "quantized_allreduce")
    if not flag.present:
        return False, QUANTIZED_ALLREDUCE_MIN_NUMEL
    opt_in = flag.value
    if isinstance(opt_in, Mapping):
        if not _parse_bool_flag(opt_in.get("enable", False)):
            return False, QUANTIZED_ALLREDUCE_MIN_NUMEL
        min_numel = _quantized_min_numel(opt_in.get("min_numel", QUANTIZED_ALLREDUCE_MIN_NUMEL))
        return (min_numel >= 1), min_numel
    if _parse_bool_flag(opt_in):
        return True, QUANTIZED_ALLREDUCE_MIN_NUMEL
    return False, QUANTIZED_ALLREDUCE_MIN_NUMEL


def _allreduce_group_size(op: OpSpec, parallel: ParallelSpec, bf16_bytes: float) -> int:
    """Resolve communicator participant count for an AllReduce op."""
    if ranks := op.sharding.group_ranks:
        return len(ranks)
    if local := op.sharding.local_tp_width.value_or(0):
        return local
    axis = op.sharding.group_axis.value_or(AxisName("tp")).value.strip().lower()
    sizes = {"tp": parallel.tp, "ep": parallel.ep, "pcp": parallel.pcp, "dp": parallel.dp}
    if axis in sizes:
        return sizes[axis]
    if bf16_bytes > 0.0 and op.link_bytes > 0.0:
        ratio = op.link_bytes / (2.0 * bf16_bytes)
        if 0.0 < ratio < 1.0:
            return max(2, int(round(1.0 / (1.0 - ratio))))
    return parallel.tp


def quantized_allreduce_eligible(
    runtime: Software | None, *, arch: str, tp: int, act_dtype: str, rows: int, hidden: int,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> bool:
    """Exact ``quantized_all_reduce.py`` eligibility: opt-in, A2, BF16, 2<=world<=8, >=min_numel."""
    if str(arch).strip().lower() != "a2":
        return False
    if not (1 < int(tp) <= QUANTIZED_ALLREDUCE_MAX_WORLD):
        return False
    if str(act_dtype).strip().lower() not in {"bf16", "bfloat16"}:
        return False
    if int(hidden) < QUANTIZED_ALLREDUCE_MIN_CHANNELS or int(rows) <= 0:
        return False
    enabled, min_numel = _quantized_allreduce_config(runtime, feature_plan=feature_plan)
    if not enabled or min_numel < 1:
        return False
    return int(rows) * int(hidden) >= min_numel


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise"
            | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case "draft_prefill":
            return "draft"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def rewrite_quantized_allreduce(
    ops: Sequence[OpSpec],
    runtime: Software | None,
    source_dtype: str,
    *,
    machine: Hardware | None = None,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> list[OpSpec]:
    """Rewrite eligible A2 BF16 AllReduces to ``quantized_all_reduce.py`` INT8 chain."""
    enabled, min_numel = _quantized_allreduce_config(runtime, feature_plan=feature_plan)
    if runtime is None or not enabled or min_numel < 1:
        return list(ops)
    arch = (
        str(machine.arch_family).strip().lower()
        if machine is not None
        else str(declared_field(runtime.metadata, "arch_family").value_or("")).strip().lower()
    )
    if arch != "a2":
        return list(ops)
    parallel = runtime.parallel
    out: list[OpSpec] = []
    for op in ops:
        if op.family != "allreduce":
            out.append(op)
            continue
        raw_shape = tuple(int(d) for d in op.local_shape)
        if len(raw_shape) < 2 or any(d <= 0 for d in raw_shape):
            out.append(op)
            continue
        hidden = raw_shape[-1]
        rows = math.prod(raw_shape[:-1])
        numel = rows * hidden
        bf16_bytes = float(numel * 2)
        group_axis = op.sharding.group_axis.value_or(AxisName("tp"))
        group_size = _allreduce_group_size(op, parallel, bf16_bytes)
        dtype_in = str(op.dtype or source_dtype or "").strip().lower()
        if not dtype_in:
            raise ModelingError(f"quantized_allreduce_dtype_required:{op.op_id}")
        if not quantized_allreduce_eligible(
            runtime, arch=arch, tp=group_size, act_dtype=dtype_in, rows=rows, hidden=hidden,
            feature_plan=feature_plan,
        ):
            out.append(op)
            continue
        ring_factor = 2.0 * float(group_size - 1) / float(group_size)
        amax_id = f"{op.op_id}.quant_ar_amax"
        sync_id = f"{op.op_id}.quant_ar_amax_sync"
        quant_id = f"{op.op_id}.quant_ar_quant"
        int8_id = f"{op.op_id}.quant_ar_int8_reduce"
        scale_bytes = float(hidden * FAST_LSE_WIRE_BYTES)
        row_shape = (rows, hidden)
        vec_shape = (hidden,)
        quant_sharding = OpShardingContract(quantized_allreduce=Slot.of(True))
        out.append(OpSpec(
            op_id=amax_id, family="vector", recipe="quant_allreduce_amax",
            deps=op.deps, semantic_shape=row_shape, local_shape=row_shape,
            padded_shape=row_shape, launch_shape=row_shape, dtype="fp32",
            vector_ops=float(2 * numel), mte2_bytes=bf16_bytes, mte3_bytes=scale_bytes,
            hbm_bytes=bf16_bytes + scale_bytes,
            sharding=quant_sharding,
            phase=op.phase, stage=op.stage, layer=op.layer, requests=op.requests, stream=op.stream,
            precision_abi=EMPTY_SLOT,
        ))
        axis = group_axis.value
        comm_axis = op.sharding.comm_axis.value_or(AxisName(_COMM_AXIS_BY_GROUP_AXIS.get(axis, axis)))
        comm_group_size = op.sharding.comm_group_size.value_or(group_size)
        sharding = replace(
            op.sharding, group_axis=Slot.of(group_axis), comm_axis=Slot.of(comm_axis),
            comm_group_size=Slot.of(comm_group_size), quantized_allreduce=Slot.of(True),
        )
        out.append(replace(
            comm_op(
                op_id=sync_id, deps=(amax_id,), stage=op.stage, layer=op.layer,
                requests=op.requests, family="allreduce", phase=op.phase,
                recipe="quant_allreduce_amax_sync", dtype="fp32",
                link_bytes=scale_bytes * ring_factor, shape=vec_shape,
                sharding=replace(sharding, reduce_op=Slot.of("max")),
            ),
            stream=op.stream,
        ))
        role = _ssa_role(op.phase)
        q_builder = LogicalGraphBuilder(
            layer_idx=op.layer, role=role, stage=op.stage, requests=op.requests,
        )
        q_x = q_builder.input("x", row_shape, DTypeCode.BF16, producer=NodeId(sync_id))
        q_scale = q_builder.input("scale", vec_shape, DTypeCode.FP32, producer=NodeId(sync_id))
        q_builder.vector_ssa(
            (
                VectorTermBinding("scaled", "binary", "div", ("x", "scale"), row_shape, DTypeCode.BF16),
                vector_cast("y", "scaled", row_shape, DTypeCode.BF16, DTypeCode.INT8),
            ),
            {PortName("x"): q_x, PortName("scale"): q_scale},
            name=quant_id, recipe="quant_allreduce_quantize", family=OpFamilyId("quantize"),
            stream=op.stream,
        )
        (bridged_quant,) = q_builder.emit_op_spec_bridge()
        out.append(replace(
            bridged_quant, phase=op.phase, sharding=quant_sharding,
            ports=replace(bridged_quant.ports, input_bindings=EMPTY_SLOT),
        ))
        out.append(replace(
            op, op_id=int8_id, deps=(quant_id,), dtype="int8",
            semantic_shape=row_shape, local_shape=row_shape,
            padded_shape=row_shape, launch_shape=row_shape,
            link_bytes=float(op.link_bytes) * 0.5, sharding=sharding,
        ))
        dq_builder = LogicalGraphBuilder(
            layer_idx=op.layer, role=role, stage=op.stage, requests=op.requests,
        )
        dq_in = dq_builder.input("q", raw_shape, DTypeCode.INT8, producer=NodeId(int8_id))
        dq_scale = dq_builder.input("scale", vec_shape, DTypeCode.FP32, producer=NodeId(int8_id))
        dq_builder.vector_ssa(
            (
                vector_cast("q_bf16", "q", raw_shape, DTypeCode.INT8, DTypeCode.BF16),
                VectorTermBinding("y", "binary", "mul", ("q_bf16", "scale"), raw_shape, DTypeCode.BF16),
            ),
            {PortName("q"): dq_in, PortName("scale"): dq_scale},
            name=op.op_id, recipe="quant_allreduce_dequantize", family=OpFamilyId("vector"),
            stream=op.stream,
        )
        (bridged_dequant,) = dq_builder.emit_op_spec_bridge()
        dequant = replace(
            bridged_dequant,
            phase=op.phase,
            sharding=quant_sharding,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    source=Slot.of(DeclarationSource("quantized_all_reduce.py:npu_anti_quant"))
                )
            ),
            precision_abi=op.precision_abi,
            ports=replace(bridged_dequant.ports, input_bindings=EMPTY_SLOT),
        )
        if op.semantic_shape != raw_shape:
            dequant = replace(dequant, semantic_shape=op.semantic_shape)
        out.append(dequant)
    return out


def resolve_cp_rank_candidates(
    parallel: ParallelSpec, *, eff_cp: int, pcp_factor: int, tp_gather: int, dp_width: int,
    local_dp_pos: int = 0, physical_rank: int | None = None,
    explicit_dp_cohort: bool = False, explicit_physical_rank: bool = False,
) -> tuple[int, ...]:
    """Candidate DCP rank indices owned by this lowered graph (exact rank when pinned)."""
    cp = max(1, int(eff_cp))
    if cp <= 1 or pcp_factor * tp_gather * dp_width != cp:
        return tuple(range(cp))
    p_tp = max(1, parallel.tp)
    p_pcp = max(1, parallel.pcp)
    if physical_rank is not None:
        within_stage = int(physical_rank) % (p_tp * p_pcp)
        tp_local = (within_stage % p_tp) % max(1, tp_gather)
        pcp_local = (within_stage // p_tp) % max(1, pcp_factor)
    else:
        tp_local = pcp_local = 0
    dp_vals = ((int(local_dp_pos) % dp_width,)
               if dp_width > 1 and (explicit_dp_cohort or explicit_physical_rank)
               else tuple(range(dp_width)))
    pcp_vals = ((pcp_local,)
                if pcp_factor > 1 and explicit_physical_rank and physical_rank is not None
                else tuple(range(pcp_factor)))
    tp_vals = ((tp_local,)
               if tp_gather > 1 and explicit_physical_rank and physical_rank is not None
               else tuple(range(tp_gather)))
    if dp_width > 1:
        return tuple(
            (dp_i * pcp_factor + pcp_i) * tp_gather + tp_i
            for dp_i in dp_vals for pcp_i in pcp_vals for tp_i in tp_vals
        )
    return tuple(
        tp_i * pcp_factor + pcp_i
        for tp_i in tp_vals for pcp_i in pcp_vals
    )


def active_layer_dcp_factors(
    plan: LayerPlan, parallel: ParallelSpec, phase: str, *, sharded_indexer: bool = False,
) -> tuple[int, int, int]:
    """Effective ``(pcp_factor, layer_tp_gather, dp_width)`` for one layer and phase."""
    if str(phase) == "prefill" and not sharded_indexer:
        return (1, 1, 1)
    return layer_dcp_factors(plan, parallel)


def active_layer_dcp(
    plan: LayerPlan, parallel: ParallelSpec, phase: str, *, sharded_indexer: bool = False,
) -> int:
    """Effective DCP degree for one layer (prefill active only under sharded indexer)."""
    if str(phase) == "prefill" and not sharded_indexer:
        return 1
    return layer_dcp_degree(plan, parallel)


def resolve_dcp_cohort_decode(
    views: Sequence[RequestView], *, dp_width: int,
    cohort_views_by_member: Sequence[Sequence[RequestView]] | None,
    local_dp_pos: int,
) -> tuple[tuple[RequestView, ...], tuple[int, ...], int]:
    """Return ``(cohort_decode_views, peer_decode_rows, local_dp_pos)`` for cross-DP DCP."""
    width = max(1, int(dp_width))
    if width <= 1:
        local_dec = tuple(v for v in views if v.phase != "prefill")
        return local_dec, (sum(int(v.q_len) for v in local_dec),), 0
    if cohort_views_by_member is not None and len(cohort_views_by_member) == width:
        per_member = tuple(
            tuple(v for v in grp if v.phase != "prefill")
            for grp in cohort_views_by_member
        )
        pos = int(local_dp_pos) if 0 <= int(local_dp_pos) < width else 0
    else:
        local_dec = tuple(v for v in views if v.phase != "prefill")
        per_member = tuple(local_dec for _ in range(width))
        pos = 0
    union = tuple(v for grp in per_member for v in grp)
    peer_rows = tuple(sum(int(v.q_len) for v in grp) for grp in per_member)
    return union, peer_rows, pos
