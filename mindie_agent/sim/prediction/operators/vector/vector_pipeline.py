# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AIV tiled vector, reduction, quantization, gather and scatter recipe.

[Role] Execute streaming, norm/reduction, dynamic quantization, gather, atomic
  scatter, recurrence and write-only families as finite AIV tile phases.
[Invariants] Every tile owns a declared fraction of the operator's physical
  work. Reduction and quantization retain their multi-pass dependencies; an
  atomic scatter uses the declared RMW service instead of a free write.
[Timeouts & Locks] Bounded AIV tile count; no I/O or locks.
[Side-Effect Policy] Submits only to the caller's virtual Engine.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil, prod

from mindie_agent.sim.prediction.program.primitive_lowering import (
    UB_BLOCK_BYTES,
    plan_sort32_mrgsort4,
)
from mindie_agent.sim.prediction.physical_recipe_base import (
    IO_HBM_CATEGORY,
    Phase,
    _phase_amounts,
    _phase_caps,
    _tile_count,
    build_plan,
    io_weight,
    phased_program,
    tiled_phased_program,
)
from mindie_agent.sim.prediction.program.pipeline import PipelineProgram
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    admit_memory_ledger,
    resolve_usable_l2_bytes,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
)
from mindie_agent.sim.primitives.loader import resolve_gather_cold_bw
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from .family_ascend_norm import norm_reduce_ops_fraction, select_arch35_int8_regbase_perf

MS_PER_SECOND = 1000
NS_PER_MS = 1_000_000.0
NS_PER_SECOND = 1_000_000_000.0
HALF_SHARE = 0.5
PIPELINE_SLOTS = 2
# AscendC double-buffered VECIN(2)+VECOUT(2) allows MTE2, VEC and MTE3 to run
# concurrently across 3 in-flight tiles in disjoint-pipe 3-phase pipelines
# (e.g. CANN ops-nn/activation/swi_glu/op_kernel/swi_glu_bf16.hpp:31-33).
THREE_STAGE_PIPELINE_SLOTS = 3
AIV_TILE_CAP = 64
HBM_RW_ASYMMETRY_RATIO = 1.5
# CANN ops-math/math/mul/op_kernel/mul_apt.cpp (BroadcastSch: Brcb/Dup + op + mask).
BROADCAST_VECTOR_OP_FACTOR = 3.0
# CANN ops-math/math/reduce_sum/op_kernel/reduce_sum_apt.cpp (ReduceOpTilingDataNonContiguous).
OUTER_REDUCE_VECTOR_OP_FACTOR = 2.0
NON_STREAMING_VECTOR_SUBMODES = frozenset({"broadcast_elementwise", "outer_axis_reduction"})
_THREE_STAGE_DISJOINT_SUBMODES = frozenset({
    "streaming",
    "gather",
    "broadcast_elementwise",
    "outer_axis_reduction",
})
NORM_FAMILIES = frozenset({"rmsnorm", "add_rmsnorm", "layernorm", "mhc"})
REDUCTION_FAMILIES = frozenset({"attention_residual", "softmax"})
QUANT_FAMILIES = frozenset({"quantize", "rmsnorm_quant", "add_rmsnorm_quant"})
PRECOMPUTED_SCALE_QUANT_RECIPES = frozenset({"quant_allreduce_quantize"})
SCATTER_RECIPES = frozenset({"route_unpack"})
WRITE_ONLY_RECIPES = frozenset({"core_output_zero"})
RECURRENCE_FAMILIES = frozenset({"conv1d", "gdn_gating"})
_ARCH35_IDS = frozenset({"arch35", "dav_3510", "npu_arch_3510"})
_ARCH35_DEFAULT_ID = "npu_arch_3510"
_ROW_OWNED_SUBMODES = frozenset({"reduction", "quantization"})
_ROW_OWNED_FAMILIES = frozenset({"swiglu", "geglu", "situ"})
_SFU_VECTOR_FAMILIES = frozenset({"swiglu", "geglu", "silu", "sigmoid", "gdn_gating"})
_SFU_ACTIVATION_KINDS = frozenset({
    "silu", "gelu", "geglu", "sigmoid", "swiglu",
    "swigluoai", "swiglustep", "swiglu_clamped", "mhc_sigmoid",
})
_INDEXED_GATHER_FAMILIES = frozenset({
    "engram_gather", "embedding", "tensor_select", "state_gather", "state_scatter",
})
_AXIS0_STATE_GATHER_FAMILIES = frozenset({"state_gather", "state_scatter"})
_INT32_INDEX_DTYPE_TOKENS = frozenset({"int32", "i32", "uint32", "u32"})
_TOPK_SORT_FAMILIES = frozenset({"topk", "sort", "sampling"})
_GATHER_D_RECIPES = frozenset({"router_weight_gather", "strided_gather"})
_GATHER_D_SYMBOLS = frozenset({"aclnnGather", "GatherD", "GatherElements"})
_DATA_MOVEMENT_AIV_FAMILIES = frozenset({
    "copy", "tensor_copy", "tensor_materialization",
    "engram_gather", "embedding", "tensor_select", "state_gather", "state_scatter",
    "fill", "tensor_fill", "zero_fill", "pad",
})
_PAD_TWO_LAUNCH_RECIPES = frozenset({"sequence_parallel_cat_zeros_pad"})
_PAD_CONSTANT_ND_RECIPES = frozenset({
    "sequence_parallel_right_pad", "sequence_parallel_reduce_scatter_pad",
    "constant_pad_nd", "pad",
})
_PAD_TWO_LAUNCH_NATIVE_KINDS = frozenset({
    "aclnnConstantPadNd", "aclnnInplaceZero", "PadV3",
})
# CANN PadACTiling::SIMT_BRANCH_SIZE (4 * 1024 elements): Arch22 switches from
# single-core (block_dim=1) to full multi-core MemSet/ZerosLike + PadV3 above this size.
ARCH22_PAD_MULTI_CORE_MIN_ELEMENTS = 4096
_MIN_ROW_SHAPE_RANK = 2

# GatherV2 / GatherElementsV2 physical ABI & CANN tiling constants
# (CANN ops-nn/index/gather_elements_v2/op_host/gather_elements_v2_tiling.cpp:20
# and gather_elements_v2_last_dim_tiling.h:27-36).
INT64_INDEX_BYTES = 8
INT32_INDEX_BYTES = 4
GATHER_D_RESERVED_UB_BYTES = 2048
GATHER_D_LAST_DIM_RESERVED_UB_BYTES = 10240
GATHER_D_LAST_DIM_MAX_SLICES = 5
GATHER_D_LAST_DIM_MAX_RATIO = 256
GATHER_D_SPILL_BURST_TRANSACTIONS = 3
DEFAULT_HBM_BURST_GRANULE_BYTES = 512
CONTIGUOUS_COPY_FULL_BURST_BYTES = 512

# AscendC Sort32 + MrgSort4 row-wave cycle parameters and Arch22 sub-32B cliff.
ARCH22_SORT32_CYCLES_PER_BLOCK = 26.0
ARCH22_MRGSORT4_CYCLES_PER_QUAD = 2.22
ARCH35_SORT32_CYCLES_PER_BLOCK = 16.0
ARCH35_MRGSORT4_CYCLES_PER_QUAD = 1.35
ARCH22_SUB32B_TOPK_SERIAL_RATIO = 3.2
TOPK_ROW_PACK_TRANSACTIONS = 3
DEFAULT_FP32_VECTOR_LANES = 64

# Triton fused_gdn_gating_kernel (vllm_ascend/ops/triton/fused_gdn_gating.py:13-99).
GDN_GATING_TRITON_BLK_HEADS = 8
GDN_GATING_SFU_OPS_PER_ELEM = 5.0
GDN_GATING_ALU_OPS_PER_ELEM = 10.0

# Triton engram_ngram_ids_kernel (vllm_ascend/ops/triton/engram_hash.py:8-154).
ENGRAM_DEFAULT_BLOCK_T = 32
ENGRAM_DEFAULT_MAX_NGRAM = 4
ENGRAM_NGRAM_TAP_OPS = 2.0
ENGRAM_INT64_SOFT_MODULO_OPS = 28.0
ENGRAM_TABLE_OFFSET_ADD_OPS = 1.0
ENGRAM_REQ_INDEX_OPS_PER_TOKEN = 4.0
ENGRAM_DEFAULT_LAUNCH_COUNT = 2
ENGRAM_SCALAR_INT64_WORD_PAIRS = 2.0


def _is_arch35_carrier(carrier) -> bool:
    """True strictly when ``carrier`` declares Arch35 (``npu_arch_3510``)."""
    if carrier is None:
        return False
    datapath = getattr(carrier, "datapath", None)
    if datapath is not None:
        arch_id = str(getattr(datapath, "arch_id", "") or "").strip().lower()
        if arch_id in _ARCH35_IDS:
            return True
    compute_arch = getattr(carrier, "compute_arch", None)
    if compute_arch is not None:
        arch_id = str(getattr(compute_arch, "arch_id", "") or "").strip().lower()
        preset = str(getattr(compute_arch, "preset", "") or "").strip().lower()
        if arch_id in _ARCH35_IDS or preset in _ARCH35_IDS:
            return True
    table = getattr(carrier, "primitive_table", None)
    if table is not None:
        arch_preset = str(getattr(table, "arch_preset", "") or "").strip().lower()
        if arch_preset in _ARCH35_IDS:
            return True
    return False


def _ub_capacity_bytes(carrier) -> int | None:
    """Return declared per-AIV UB capacity in bytes when present."""
    if carrier is None:
        return None
    for attr in ("pool_capacities", "buffers"):
        mapping = getattr(carrier, attr, None)
        if mapping is None:
            continue
        try:
            raw = dict(mapping).get("ub")
        except (TypeError, ValueError):
            raw = None
        if raw is not None and float(raw) > 0.0:
            return int(float(raw))
    datapath = getattr(carrier, "datapath", None)
    if datapath is not None:
        ub = getattr(datapath, "ub_bytes", None)
        if ub is not None and float(ub) > 0.0:
            return int(float(ub))
    return None


def _row_owned_row_count(op, submode: str) -> int | None:
    """Return leading row count for 2D+ row-owned AIV operators, else None."""
    family = str(getattr(op, "family", "") or "")
    metadata = dict(getattr(op, "metadata", ()) or ())
    if (
        submode not in _ROW_OWNED_SUBMODES
        and family not in _ROW_OWNED_FAMILIES
        and str(metadata.get("vector_launch_ownership") or "") != "row_owned"
    ):
        return None
    shape = tuple(getattr(op, "local_shape", ()) or getattr(op, "semantic_shape", ()) or ())
    if len(shape) < _MIN_ROW_SHAPE_RANK:
        return None
    dims = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in dims):
        return None
    return prod(dims[:-1])


def _total_aiv_count(carrier) -> int:
    """Resolve total available AIV core count consistently from geometry or context."""
    effective = int(getattr(carrier, "effective_aiv_cores", 0) or 0)
    if effective > 0:
        return effective
    owners = getattr(carrier, "stream_owners", None)
    if owners is not None and getattr(owners, "aiv_limit", None) is not None:
        return max(1, int(owners.aiv_limit))
    datapath = getattr(carrier, "datapath", None)
    if datapath is not None and getattr(datapath, "aiv_count", None) is not None:
        return max(1, int(datapath.aiv_count))
    units = getattr(carrier, "resource_units", None) or {}
    vec_units = int(units.get("vector", 0) or 0)
    if vec_units > 0:
        return vec_units
    return max(1, int(getattr(carrier, "core_count", 1) or 1))


def _l2_capacity_bytes(carrier) -> int:
    """Return declared die L2 capacity in bytes when present."""
    if carrier is None:
        return 0
    for attr in ("pool_capacities", "buffers"):
        mapping = getattr(carrier, attr, None)
        if mapping is None:
            continue
        try:
            raw = dict(mapping).get("l2")
        except (TypeError, ValueError):
            raw = None
        if raw is not None and float(raw) > 0.0:
            return int(float(raw))
    datapath = getattr(carrier, "datapath", None)
    if datapath is not None:
        l2_bytes = getattr(datapath, "l2_bytes", None)
        if l2_bytes is not None and float(l2_bytes) > 0.0:
            return int(float(l2_bytes))
    hierarchy = getattr(getattr(carrier, "physical_mechanisms", None), "memory_hierarchy", None)
    eff_l2 = getattr(hierarchy, "effective_l2_bytes", None)
    if eff_l2 is not None and float(eff_l2) > 0.0:
        return int(float(eff_l2))
    return 0


def _resolve_arch35_regbase_ledger(carrier, op) -> dict[str, object] | None:
    """Resolve the single CANN arch35 INT8 regbase partition and queue ledger."""
    return select_arch35_int8_regbase_perf(
        op,
        is_arch35=_is_arch35_carrier(carrier),
        ub_capacity_bytes=_ub_capacity_bytes(carrier),
        total_aiv=_total_aiv_count(carrier),
    )


def _arch35_regbase_gamma_traffic(
    carrier,
    op,
    *,
    gamma_bytes_per_core: int,
    used_core_num: int,
) -> tuple[float, float]:
    """Compute per-AIV private MTE2 gamma bytes and shared-L2-ledger DRAM miss bytes."""
    blocks = max(1, int(used_core_num))
    per_core = max(0, int(gamma_bytes_per_core))
    gamma_mte2_bytes = float(blocks * per_core)
    if per_core <= 0:
        return 0.0, 0.0
    die = int(getattr(carrier, "rank", 0) or 0)
    live_view = getattr(carrier, "admission_memory_view", None)
    raw_l2 = _l2_capacity_bytes(carrier)
    eff_l2 = int(resolve_usable_l2_bytes(live_view, die, fallback_raw_l2=raw_l2))
    arch_id = str(getattr(getattr(carrier, "datapath", None), "arch_id", "") or _ARCH35_DEFAULT_ID)
    op_id = str(getattr(op, "op_id", "") or "arch35_regbase")
    gamma_pat = MemoryAccessPattern(
        f"{op_id}:gamma",
        0,
        die,
        0,
        "read",
        "mte2_aiv",
        per_core,
        AddressRunPlan((AddressRun(0, 1, per_core, per_core),)),
        reuse_key=ReuseKey(die, f"{op_id}:gamma", 0, reuse_stream="arch35_regbase_gamma"),
    )
    first_ledger, _, _ = admit_memory_ledger(gamma_pat, live_view, commit=False)
    first_dram = float(first_ledger.dram_sector_bytes)
    if blocks <= 1:
        return gamma_mte2_bytes, first_dram
    scratch_view = AdmissionMemoryView({die: eff_l2}, arch_id=arch_id)
    admit_memory_ledger(gamma_pat, scratch_view, commit=True)
    sub_ledger, _, _ = admit_memory_ledger(gamma_pat, scratch_view, commit=False)
    gamma_hbm_bytes = first_dram + float(blocks - 1) * float(sub_ledger.dram_sector_bytes)
    return gamma_mte2_bytes, gamma_hbm_bytes


def _regbase_stage_placement(
    context,
    work: Mapping[str, float],
    active_cores: int,
) -> dict[str, tuple[int, ...]]:
    """Place regbase AIV-local stage work onto the exact launched AIV subset."""
    placement: dict[str, tuple[int, ...]] = {}
    stream_units = context.stream_owner_units("vector")
    for role in ("vector", "mte2_aiv", "mte2", "mte3"):
        rname = context.resource_names.get(role)
        if not rname or float(work.get(rname, 0.0)) <= 0.0:
            continue
        total_units = int(context.resource_units.get(role, context.resource_units.get(rname, 0)) or 0)
        if total_units <= 0:
            continue
        count = max(1, min(int(active_cores), total_units))
        if stream_units and len(stream_units) >= count and all(0 <= u < total_units for u in stream_units[:count]):
            placement[rname] = tuple(stream_units[:count])
        else:
            placement[rname] = tuple(range(count))
    return placement


def _active_aiv_counts(context, op, submode: str) -> tuple[int, int]:
    """Return ``(active_aiv, total_aiv)`` from regbase partition, engram grid, or row-owned cap."""
    total_aiv = _total_aiv_count(context)
    meta = dict(getattr(op, "metadata", ()) or ())
    partition = meta.get("arch35_regbase_partition")
    if isinstance(partition, dict) and int(partition.get("total_aiv") or 0) == total_aiv:
        return max(1, min(int(partition["used_core_num"]), total_aiv)), total_aiv
    ledger = _resolve_arch35_regbase_ledger(context, op)
    if ledger is not None and ledger.get("used_core_num") is not None:
        return max(1, min(int(ledger["used_core_num"]), total_aiv)), total_aiv
    family = str(getattr(op, "family", "") or "")
    if family == "engram_query":
        rows, _ = _op_rows_and_width(op)
        block_t = max(1, int(meta.get("block_t") or ENGRAM_DEFAULT_BLOCK_T))
        return max(1, min(total_aiv, ceil(max(1, rows) / block_t))), total_aiv
    if family in _TOPK_SORT_FAMILIES:
        rows, _ = _op_rows_and_width(op)
        if rows > 0:
            return max(1, min(rows, total_aiv)), total_aiv
    rows = _row_owned_row_count(op, submode)
    if rows is None:
        return total_aiv, total_aiv
    return max(1, min(rows, total_aiv)), total_aiv


def _primitive_band_p50(context, primitive_id: str, metric: str) -> float | None:
    """Read calibrated ``p50`` rate from ``context.primitive_table`` when available."""
    table = getattr(context, "primitive_table", None)
    if table is None or not hasattr(table, "cell"):
        return None
    try:
        band = table.cell(primitive_id).band(metric)
    except (ModelingError, KeyError, AttributeError, TypeError):
        return None
    val = getattr(band, "p50", None)
    if val is None or float(val) <= 0.0:
        return None
    return float(val)


def _primitive_param(context, primitive_id: str, key: str, default=None):
    """Read a calibrated primitive parameter from ``context.primitive_table``."""
    table = getattr(context, "primitive_table", None)
    if table is None or not hasattr(table, "cell"):
        return default
    try:
        params = table.cell(primitive_id).parameters or {}
    except (ModelingError, KeyError, AttributeError, TypeError):
        return default
    val = params.get(key)
    return default if val is None else val


def _aiv_clock_hz(carrier) -> float | None:
    """Resolve physical AI-Core clock frequency (Hz) from active die compute_arch or P01 profile."""
    compute_arch = getattr(carrier, "compute_arch", None)
    clock = getattr(compute_arch, "clock_hz", None) if compute_arch is not None else None
    if clock is not None and float(clock) > 0.0:
        return float(clock)
    datapath = getattr(carrier, "datapath", None)
    dp_arch = getattr(datapath, "compute_arch", None) if datapath is not None else None
    dp_clock = getattr(dp_arch, "clock_hz", None) if dp_arch is not None else None
    if dp_clock is not None and float(dp_clock) > 0.0:
        return float(dp_clock)
    freq_mhz = _primitive_param(carrier, "P01_datacopy", "observed_aicore_freq_mhz")
    if freq_mhz is not None and float(freq_mhz) > 0.0:
        return float(freq_mhz) * 1_000_000.0
    return None


def _p01_hbm_rate_bps(context, mode_name: str, metric_name: str) -> float | None:
    """Resolve one P01 HBM service rate ONCE from service_modes or P01_datacopy."""
    rate = context.service_rate(mode_name)
    if rate is not None and rate > 0.0:
        return rate
    return _primitive_band_p50(context, "P01_datacopy", metric_name)


def _apply_cap(caps: dict[str, float], name: str, ceiling_ms: float) -> bool:
    """Tighten ``caps[name]`` monotonically when ``ceiling_ms > 0``."""
    if ceiling_ms <= 0.0:
        return False
    prev = caps.get(name)
    target = min(prev, ceiling_ms) if prev is not None else ceiling_ms
    if prev is not None and target == prev:
        return False
    caps[name] = target
    return True


def _op_rows_and_width(op) -> tuple[int, int]:
    """Return ``(rows, width)`` from local/semantic shape, or ``(0, 0)`` if empty."""
    shape = tuple(getattr(op, "local_shape", ()) or getattr(op, "semantic_shape", ()) or ())
    if not shape:
        return 0, 0
    dims = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in dims):
        return 0, 0
    if len(dims) == 1:
        return 1, dims[0]
    return int(prod(dims[:-1])), int(dims[-1])


def _topk_rows_and_width(op) -> tuple[int, int]:
    """Return ``(rows, sort_width)`` honoring full candidate width when output is top-k."""
    rows, width = _op_rows_and_width(op)
    if rows <= 0 or width <= 0:
        return 0, 0
    meta = dict(getattr(op, "metadata", ()) or ())
    raw_candidates = meta.get("sort_width") or meta.get("candidate_width") or meta.get("num_experts")
    if isinstance(raw_candidates, int) and not isinstance(raw_candidates, bool) and raw_candidates > 0:
        return rows, max(width, raw_candidates)
    elem_b = max(1, int(dtype_bytes(getattr(op, "dtype", None) or "fp32")))
    read_b = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
    if read_b > 0.0:
        inferred = int(round(read_b / float(rows * elem_b)))
        if inferred > width:
            return rows, inferred
    return rows, width


def _is_gather_d(op) -> bool:
    """True for ``GatherD`` / ``GatherElements`` indexed-dim gathers."""
    family = str(getattr(op, "family", "") or "")
    recipe = str(getattr(op, "recipe", "") or "")
    meta = dict(getattr(op, "metadata", ()) or ())
    if recipe in _GATHER_D_RECIPES:
        return True
    if family == "routing" and "gather" in recipe:
        return True
    if str(meta.get("aclnn_symbol") or "") in _GATHER_D_SYMBOLS:
        return True
    return str(meta.get("gather_kind") or "").strip().lower() == "gather_d"


def _is_sfu_op(op) -> bool:
    """True when an AIV operator executes transcendental/SFU vector instructions."""
    family = str(getattr(op, "family", "") or "")
    recipe = str(getattr(op, "recipe", "") or "").lower()
    meta = dict(getattr(op, "metadata", ()) or ())
    if family in _SFU_VECTOR_FAMILIES:
        return True
    if str(meta.get("vector_sfu_primitive") or "") == "P08_vec_sfu":
        return True
    if "sigmoid" in recipe or "geglu" in recipe or "silu" in recipe:
        return True
    if family == "activation":
        act_kind = str(meta.get("activation_kind") or meta.get("activation") or "").strip().lower()
        return act_kind in _SFU_ACTIVATION_KINDS
    return False


def _is_arch22_two_launch_pad(carrier, op) -> bool:
    """True strictly for verified 2-launch pad branches (cat_zeros or Arch22 ConstantPadNd).

    Matches CANN ``aclnn_constant_pad_nd.cpp:318``: Arch35 (``IsRegBase``) fuses
    ``PadV3`` into one launch; Arch22 issues ``MemSet`` + ``PadV3``/strided copy
    only on non-empty positive padding (never on zero-pad or empty-self fill).
    """
    if str(getattr(op, "family", "") or "") != "pad":
        return False
    recipe = str(getattr(op, "recipe", "") or "")
    meta = dict(getattr(op, "metadata", ()) or ())
    native_kinds = {str(k) for k in (meta.get("native_kinds") or ())}
    if recipe in _PAD_TWO_LAUNCH_RECIPES or {"ZerosLike", "ConcatD"}.issubset(native_kinds):
        return True
    if _is_arch35_carrier(carrier):
        return False
    if str(meta.get("pad_mode") or "").strip().lower() == "single_kernel":
        return False
    if bool(meta.get("self_empty", False)):
        return False
    raw_pad_rows = meta.get("padding_rows")
    if isinstance(raw_pad_rows, int) and not isinstance(raw_pad_rows, bool) and raw_pad_rows <= 0:
        return False
    if float(getattr(op, "mte2_bytes", 0.0) or 0.0) <= 0.0 and float(getattr(op, "mte3_bytes", 0.0) or 0.0) <= 0.0:
        return False
    if {"MemSet", "PadV3"}.issubset(native_kinds):
        return True
    aclnn_sym = str(meta.get("aclnn_symbol") or "")
    native_kind = str(meta.get("native_kind") or "")
    if aclnn_sym == "aclnnConstantPadNd":
        return True
    # Standalone tensor_pad emits both read and write bytes with native_kind in
    # {aclnnConstantPadNd, aclnnInplaceZero, PadV3} and empty recipe; write-only
    # InplaceZero (mte2_bytes == 0) remains single-launch.
    if (
        native_kind in _PAD_TWO_LAUNCH_NATIVE_KINDS
        and float(getattr(op, "mte2_bytes", 0.0) or 0.0) > 0.0
        and float(getattr(op, "mte3_bytes", 0.0) or 0.0) > 0.0
    ):
        return True
    return recipe in _PAD_CONSTANT_ND_RECIPES


def _aiv_cold_dispatch_setup_ms(context, *, active_aiv: int) -> float:
    """Derive additive AIV dispatch + multi-core barrier latency (ms) from sealed P15 + P13."""
    first_issue_ns = float(_primitive_band_p50(context, "P15_rts_stars", "aiv_first_issue_ns") or 0.0)
    barrier_ns = (
        float(_primitive_band_p50(context, "P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0)
        if active_aiv > 1
        else 0.0
    )
    return (first_issue_ns + barrier_ns) / NS_PER_MS


def _arch22_pad_launch_overheads_ms(context, op) -> tuple[float, float]:
    """Return ``(per_stage_launch_ms, inter_launch_gap_ms)`` for Arch22 2-kernel pad.

    CANN 9.3 Arch22 ``aclnnConstantPadNd`` dispatches two sequential multi-core AIV
    kernels (``ZerosLike``/``MemSet`` + ``PadV3``) above ``ARCH22_PAD_MULTI_CORE_MIN_ELEMENTS``
    (``PadACTiling::SIMT_BRANCH_SIZE``); each kernel incurs calibrated ``P15`` AIV
    dispatch + ``P13`` multi-core barrier, and the second kernel incurs ``P15.host_submit_ns``
    host-to-device dispatch gap in eager execution.
    """
    if _is_arch35_carrier(context):
        return 0.0, 0.0
    rows, width = _op_rows_and_width(op)
    out_elems = max(int(getattr(op, "elements", 0) or 0), rows * width)
    if out_elems <= ARCH22_PAD_MULTI_CORE_MIN_ELEMENTS:
        return 0.0, 0.0
    _, total_aiv = _active_aiv_counts(context, op, "streaming")
    per_stage_ms = _aiv_cold_dispatch_setup_ms(context, active_aiv=total_aiv)
    host_submit_ns = float(_primitive_band_p50(context, "P15_rts_stars", "host_submit_ns") or 0.0)
    return per_stage_ms, host_submit_ns / NS_PER_MS


def _min_strided_32b_cold_bps(context) -> float | None:
    """Return lowest calibrated cold strided BW (bytes/s) at <=32B row granularity."""
    surface = _primitive_param(context, "P01_datacopy", "strided_cold_surface")
    if not isinstance(surface, (list, tuple)) or not surface:
        return None
    rates = [
        float(entry["bps_p50"])
        for entry in surface
        if isinstance(entry, Mapping)
        and float(entry.get("row_bytes") or 0.0) <= float(UB_BLOCK_BYTES)
        and float(entry.get("bps_p50") or 0.0) > 0.0
    ]
    return min(rates) if rates else None


def _gather_d_arch22_ub_spilled(context, op, *, rows: int, width: int) -> bool:
    """Dynamic Arch22 ``GatherElementsV2`` UB-capacity spill predicate (no hardcoded thresholds)."""
    if _is_arch35_carrier(context):
        return False
    ub_bytes = _ub_capacity_bytes(context)
    if ub_bytes is None or ub_bytes <= 0:
        return False
    meta = dict(getattr(op, "metadata", ()) or ())
    elem_b = max(1, int(dtype_bytes(getattr(op, "dtype", None) or "fp32")))
    idx_b = int(meta.get("index_dtype_bytes") or INT32_INDEX_BYTES)
    if idx_b <= 0:
        idx_b = INT32_INDEX_BYTES
    # Explicit last-dim gather follows CANN GatherElementsV2LastDimTiling::DoScalarMode.
    src_width = meta.get("gather_src_width")
    if (
        int(meta.get("gather_dim") or 0) == 1
        and isinstance(src_width, int)
        and not isinstance(src_width, bool)
        and src_width > 0
    ):
        avail_last = max(UB_BLOCK_BYTES, ub_bytes - GATHER_D_LAST_DIM_RESERVED_UB_BYTES)
        x_align = ceil(src_width * elem_b / UB_BLOCK_BYTES) * UB_BLOCK_BYTES
        half_ub = max(UB_BLOCK_BYTES, avail_last // 2)
        x_slices = ceil(x_align / half_ub) if x_align > half_ub else 1
        return x_slices > GATHER_D_LAST_DIM_MAX_SLICES or (src_width // max(1, width)) > GATHER_D_LAST_DIM_MAX_RATIO
    # General GatherD checks simultaneously live 32B-aligned (data + index) rows against UB.
    avail_ub = max(UB_BLOCK_BYTES, ub_bytes - GATHER_D_RESERVED_UB_BYTES)
    data_row_aligned = ceil(width * elem_b / UB_BLOCK_BYTES) * UB_BLOCK_BYTES
    idx_row_aligned = ceil(width * idx_b / UB_BLOCK_BYTES) * UB_BLOCK_BYTES
    return rows * (data_row_aligned + idx_row_aligned) > avail_ub


def _gather_d_arch22_spill_row_ms(context) -> float | None:
    """Derive Arch22 scalar GM-strided GatherD per-row time (ms) from sealed P01 + P12."""
    min_strided_bps = _min_strided_32b_cold_bps(context)
    if min_strided_bps is None or min_strided_bps <= 0.0:
        return None
    burst_bytes = float(
        _primitive_param(context, "P01_datacopy", "hbm_burst_granule_bytes", DEFAULT_HBM_BURST_GRANULE_BYTES)
    )
    io_ns = (float(GATHER_D_SPILL_BURST_TRANSACTIONS) * burst_bytes / min_strided_bps) * NS_PER_SECOND
    sync_ns = (
        float(_primitive_band_p50(context, "P12_intracore_flag", "flag_mte2_v_ns") or 0.0)
        + float(_primitive_band_p50(context, "P12_intracore_flag", "flag_v_mte3_ns") or 0.0)
        + float(_primitive_band_p50(context, "P12_intracore_flag", "flag_ns") or 0.0)
        + float(_primitive_band_p50(context, "P12_intracore_flag", "pipe_v_barrier_ns") or 0.0)
    )
    total_ns = io_ns + sync_ns
    return (total_ns / NS_PER_MS) if total_ns > 0.0 else None


def _topk_sort_duration_ms(
    context,
    op,
    *,
    rows: int,
    sort_width: int,
    active_aiv: int,
) -> float | None:
    """Compute native ``Sort32 + MrgSort4`` duration (ms) + Arch22 sub-32B cliff."""
    if rows <= 0 or sort_width <= 0:
        return None
    elem_b = max(1, int(dtype_bytes(getattr(op, "dtype", None) or "fp32")))
    plan = plan_sort32_mrgsort4(sort_width, elem_bytes=elem_b)
    is_arch35 = _is_arch35_carrier(context)
    c_sort32 = ARCH35_SORT32_CYCLES_PER_BLOCK if is_arch35 else ARCH22_SORT32_CYCLES_PER_BLOCK
    c_mrg4 = ARCH35_MRGSORT4_CYCLES_PER_QUAD if is_arch35 else ARCH22_MRGSORT4_CYCLES_PER_QUAD
    row_cycles = float(plan.sort32_blocks) * c_sort32 + float(plan.mrgsort4_beats) * c_mrg4
    row_waves = ceil(rows / max(1, active_aiv))
    clock_hz = _aiv_clock_hz(context)
    if clock_hz is None or clock_hz <= 0.0:
        return None
    compute_ms = (float(row_waves) * row_cycles / clock_hz) * MS_PER_SECOND
    if not is_arch35 and plan.aligned_row_bytes is not None and plan.aligned_row_bytes <= UB_BLOCK_BYTES:
        min_strided_bps = _min_strided_32b_cold_bps(context)
        if min_strided_bps is not None and min_strided_bps > 0.0:
            pack_bytes = float(rows * TOPK_ROW_PACK_TRANSACTIONS * plan.aligned_row_bytes)
            compute_ms += (pack_bytes / min_strided_bps) * MS_PER_SECOND
        if plan.sub_32b_aligned:
            compute_ms *= ARCH22_SUB32B_TOPK_SERIAL_RATIO
    return compute_ms if compute_ms > 0.0 else None


def _engram_query_spec(carrier, op) -> dict[str, float | int]:
    """Derive structural INT64 hash/modulo/offset work for ``engram_query``."""
    meta = dict(getattr(op, "metadata", ()) or ())
    rows, width = _op_rows_and_width(op)
    tokens = int(meta.get("num_query_rows") or rows)
    max_ngram = max(2, int(meta.get("max_ngram") or ENGRAM_DEFAULT_MAX_NGRAM))
    ngram_orders = max(1, int(meta.get("ngram_orders") or (max_ngram - 1)))
    heads = int(meta.get("heads") or 0)
    eff_width = width if width > 0 else max(1, ngram_orders * max(1, heads))
    block_t = max(1, int(meta.get("block_t") or ENGRAM_DEFAULT_BLOCK_T))
    launch_count = max(1, int(meta.get("launch_count") or ENGRAM_DEFAULT_LAUNCH_COUNT))
    total_aiv = _total_aiv_count(carrier)
    if tokens <= 0:
        return {
            "tokens": 0, "width": eff_width, "block_t": block_t, "active_aiv": 0,
            "padded_tokens": 0, "launch_count": 0, "req_index_ops": 0.0,
            "hash_ids_ops": 0.0, "total_ops": 0.0, "hash_ops_per_elem": 0.0,
            "hash_output_bytes": int(meta.get("hash_output_bytes") or INT64_INDEX_BYTES),
        }
    active_aiv = max(1, min(total_aiv, ceil(tokens / block_t)))
    wave_stride = block_t * active_aiv
    padded_tokens = max(block_t, ceil(tokens / wave_stride) * wave_stride)
    avg_taps = (2.0 + float(max_ngram)) * HALF_SHARE
    hash_ops_per_elem = (
        avg_taps * ENGRAM_NGRAM_TAP_OPS
        + ENGRAM_INT64_SOFT_MODULO_OPS
        + ENGRAM_TABLE_OFFSET_ADD_OPS
    )
    req_index_ops = float(padded_tokens) * ENGRAM_REQ_INDEX_OPS_PER_TOKEN
    hash_ids_ops = float(padded_tokens * eff_width) * hash_ops_per_elem
    return {
        "tokens": tokens,
        "width": eff_width,
        "block_t": block_t,
        "active_aiv": active_aiv,
        "padded_tokens": padded_tokens,
        "launch_count": launch_count,
        "req_index_ops": req_index_ops,
        "hash_ids_ops": hash_ids_ops,
        "total_ops": req_index_ops + hash_ids_ops,
        "hash_ops_per_elem": hash_ops_per_elem,
        "hash_output_bytes": int(meta.get("hash_output_bytes") or INT64_INDEX_BYTES),
    }


def _engram_query_per_aiv_rate(context) -> float | None:
    """Resolve per-AIV INT64 hash execution rate from calibrated P11_simt (A5) or P07+P12 (A3)."""
    if _is_arch35_carrier(context):
        simt_rate = _primitive_band_p50(context, "P11_simt", "simt_warp_instructions_per_s_per_aiv")
        if simt_rate is not None and simt_rate > 0.0:
            return simt_rate
    p07_rate = _primitive_band_p50(context, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    if p07_rate is None or p07_rate <= 0.0:
        return None
    fp32_lanes = float(_primitive_param(context, "P07_vec_alu", "fp32_lanes", DEFAULT_FP32_VECTOR_LANES))
    scalar_32_rate = p07_rate / max(1.0, fp32_lanes)
    flag_ns = float(_primitive_band_p50(context, "P12_intracore_flag", "flag_ns") or 0.0)
    op_sec = ENGRAM_SCALAR_INT64_WORD_PAIRS / scalar_32_rate + HALF_SHARE * (flag_ns / NS_PER_SECOND)
    return (1.0 / op_sec) if op_sec > 0.0 else None


def _gdn_gating_per_aiv_rate(context, *, width: int, meta: Mapping[str, object]) -> float | None:
    """Resolve calibrated ``fused_gdn_gating_kernel`` per-AIV rate with P08 SFU + BLK_HEADS util."""
    p08_rate = _primitive_band_p50(context, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    p07_rate = _primitive_band_p50(context, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv") or p08_rate
    if p08_rate is None or p08_rate <= 0.0:
        return None
    fp32_lanes = float(_primitive_param(context, "P08_vec_sfu", "fp32_lanes", DEFAULT_FP32_VECTOR_LANES))
    raw_blk = meta.get("gdn_gating_blk_heads")
    blk_heads = int(raw_blk) if isinstance(raw_blk, int) and not isinstance(raw_blk, bool) and raw_blk > 0 else GDN_GATING_TRITON_BLK_HEADS
    if width > 0:
        blk_heads = min(width, blk_heads)
    simd_util = min(1.0, float(max(1, blk_heads)) / max(1.0, fp32_lanes))
    total_elem_ops = GDN_GATING_SFU_OPS_PER_ELEM + GDN_GATING_ALU_OPS_PER_ELEM
    harmonic_rate = total_elem_ops / (
        GDN_GATING_SFU_OPS_PER_ELEM / p08_rate + GDN_GATING_ALU_OPS_PER_ELEM / p07_rate
    )
    return harmonic_rate * simd_util


def _stamp_program_execution(op, updates: Mapping[str, object]):
    """Idempotently merge ``program_execution`` fields on ``op.metadata``."""
    meta = dict(getattr(op, "metadata", ()) or ())
    existing = meta.get("program_execution")
    merged = dict(existing) if isinstance(existing, Mapping) else {}
    changed = False
    for key, val in updates.items():
        if merged.get(key) != val:
            merged[key] = val
            changed = True
    if not changed:
        return op
    meta["program_execution"] = merged
    return replace(op, metadata=tuple(meta.items()))


def _indexed_gather_slice_geometry(op) -> tuple[int, int, int]:
    """Return ``(num_indices, slice_elems, index_bytes)`` honoring axis-0 state slices."""
    shape = tuple(getattr(op, "local_shape", ()) or getattr(op, "semantic_shape", ()) or ())
    meta = dict(getattr(op, "metadata", ()) or ())
    raw_idx_b = meta.get("index_dtype_bytes")
    if isinstance(raw_idx_b, int) and not isinstance(raw_idx_b, bool) and raw_idx_b > 0:
        idx_b = raw_idx_b
    else:
        idx_dt = str(meta.get("index_dtype") or "").strip().lower()
        idx_b = INT32_INDEX_BYTES if idx_dt in _INT32_INDEX_DTYPE_TOKENS else INT64_INDEX_BYTES
    family = str(getattr(op, "family", "") or "")
    if family in _AXIS0_STATE_GATHER_FAMILIES and len(shape) >= _MIN_ROW_SHAPE_RANK:
        dims = tuple(int(dim) for dim in shape)
        if all(dim > 0 for dim in dims):
            return int(dims[0]), int(prod(dims[1:])), idx_b
    rows, width = _op_rows_and_width(op)
    return rows, width, idx_b


def _prepare_indexed_gather(op):
    """Ensure indexed gathers account for index reads and 2x R+W payload idempotently."""
    meta = dict(getattr(op, "metadata", ()) or ())
    if meta.get("gather_index_bytes_accounted"):
        return op
    num_indices, slice_elems, idx_b = _indexed_gather_slice_geometry(op)
    if num_indices <= 0 or slice_elems <= 0:
        return op
    old_mte2 = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
    old_mte3 = float(getattr(op, "mte3_bytes", 0.0) or 0.0)
    old_hbm = float(getattr(op, "hbm_bytes", 0.0) or 0.0)
    if old_mte2 <= 0.0 and old_mte3 <= 0.0 and old_hbm <= 0.0:
        return op
    family = str(getattr(op, "family", "") or "")
    # Stateful axis-0 state_gather/state_scatter ops already carry explicit caller
    # read/write + index metadata (including fresh-prefill zero-prior reads).
    if family in _AXIS0_STATE_GATHER_FAMILIES and old_mte2 > 0.0 and old_mte3 > 0.0:
        meta["gather_index_bytes_accounted"] = True
        return replace(op, metadata=tuple(meta.items()))
    in_b = dtype_bytes(getattr(op, "dtype", None) or "bf16")
    out_fmt = str(meta.get("output_format") or getattr(op, "dtype", None) or "bf16")
    out_b = dtype_bytes(out_fmt)
    index_bytes = float(num_indices * idx_b)
    min_read = float(num_indices * slice_elems * in_b)
    min_write = float(num_indices * slice_elems * out_b)
    new_mte2 = old_mte2 + index_bytes if old_mte2 > 0.0 else (min_read + index_bytes)
    new_mte3 = max(old_mte3, min_write)
    delta_io = (new_mte2 - old_mte2) + (new_mte3 - old_mte3)
    new_hbm = max(old_hbm + delta_io, new_mte2 + new_mte3) if old_hbm >= old_mte2 + old_mte3 else (old_hbm + delta_io)
    meta["gather_index_bytes_accounted"] = True
    meta["gather_index_read_bytes"] = index_bytes
    return replace(
        op,
        mte2_bytes=new_mte2,
        mte3_bytes=new_mte3,
        hbm_bytes=new_hbm,
        metadata=tuple(meta.items()),
    )


def _lower_two_stage_boundary_program(
    context,
    first_name: str,
    second_name: str,
    first_work: Mapping[str, float],
    second_work: Mapping[str, float],
    *,
    per_stage_launch_ms: float = 0.0,
    inter_stage_gap_ms: float = 0.0,
) -> KernelProgram:
    """Lower two explicit sequential launch-boundary stages with exact work conservation."""
    w1 = {k: float(v) for k, v in first_work.items() if float(v) > 0.0}
    w2 = {k: float(v) for k, v in second_work.items() if float(v) > 0.0}

    def _make_stage(
        name: str,
        work: dict[str, float],
        *,
        after: tuple[str, ...] = (),
        stage_launch_ms: float = 0.0,
    ) -> Stage:
        if stage_launch_ms > 0.0:
            sub = KernelProgram((
                Stage("launch_overhead", latency=stage_launch_ms),
                Stage("exec", work, after=("launch_overhead",), caps=context.stage_caps_for(work), keep_empty=True),
            ))
            return Stage(name, after=after, program=sub)
        return Stage(name, work, after=after, caps=context.stage_caps_for(work), keep_empty=True)

    stages = (
        _make_stage(first_name, w1, stage_launch_ms=per_stage_launch_ms),
        _make_stage(
            second_name,
            w2,
            after=(first_name,),
            stage_launch_ms=per_stage_launch_ms + max(0.0, float(inter_stage_gap_ms)),
        ),
    )
    setup_ms = float(getattr(context, "setup_ms", 0.0) or 0.0)
    body = KernelProgram(stages, minimum_ms=0.0 if setup_ms > 0.0 else context.minimum_ms)
    if setup_ms > 0.0:
        return KernelProgram(
            (Stage("setup", latency=setup_ms), Stage("body", after=("setup",), program=body)),
            minimum_ms=context.minimum_ms,
        )
    return body


def _resolve_aiv_dispatch_setup_ms(context, *, active_aiv: int) -> float:
    """Resolve one AIV dispatch setup latency (ms), preserving positive precharged setup."""
    base_setup_ms = float(getattr(context, "setup_ms", 0.0) or 0.0)
    if base_setup_ms > 0.0:
        return base_setup_ms
    return _aiv_cold_dispatch_setup_ms(context, active_aiv=active_aiv)


def _tiled_reduce_capped_program(
    context,
    phases: tuple[Phase, ...],
    *,
    slots: int,
    cap: int,
    reduce_phase_name: str,
    p09_cap_ms: float | None,
    active_aiv: int,
) -> KernelProgram:
    """Lower reduction/quantization phases applying P09 cap strictly on the reduction phase."""
    vec_name = context.resource_names.get("vector")
    dispatch_setup_ms = _resolve_aiv_dispatch_setup_ms(context, active_aiv=active_aiv)
    apply_p09 = p09_cap_ms is not None and bool(vec_name)
    count = _tile_count(context, cap=cap)
    amounts = _phase_amounts(context, phases)
    if count <= 1:
        phase_caps = _phase_caps(context, amounts, pipelined=False)
        stages = []
        for phase, amount, base_caps in zip(phases, amounts, phase_caps):
            work = {name: val for name, val in amount.items() if val > 0.0}
            caps = dict(base_caps)
            if apply_p09 and phase.name == reduce_phase_name and vec_name in work:
                _apply_cap(caps, vec_name, p09_cap_ms)
            stages.append(Stage(phase.name, work, after=phase.after, caps=caps, keep_empty=True))
        body = KernelProgram(tuple(stages), minimum_ms=0.0 if dispatch_setup_ms > 0.0 else context.minimum_ms)
        if dispatch_setup_ms > 0.0:
            return KernelProgram(
                (Stage("setup", latency=dispatch_setup_ms), Stage("tiles", after=("setup",), program=body)),
                minimum_ms=context.minimum_ms,
            )
        return body

    eff_slots = max(1, int(slots))
    pipelined = eff_slots > 1
    head_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=0, tile_count=count)
    mid_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=1, tile_count=count)
    tail_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=count - 1, tile_count=count)

    def tile(index: int):
        tile_caps = head_caps if index == 0 else (tail_caps if index == count - 1 else mid_caps)
        frac = 1.0 / float(count)
        stages = []
        for phase, amount, base_caps in zip(phases, amounts, tile_caps):
            work = {name: val * frac for name, val in amount.items() if val > 0.0}
            caps = dict(base_caps)
            if apply_p09 and phase.name == reduce_phase_name and vec_name in work:
                _apply_cap(caps, vec_name, p09_cap_ms)
            stages.append(Stage(phase.name, work, after=phase.after, caps=caps, keep_empty=True))
        return stages

    pipeline = PipelineProgram(count, eff_slots, tile, minimum_ms=0.0)
    return KernelProgram(
        (Stage("setup", latency=dispatch_setup_ms), Stage("tiles", after=("setup",), program=pipeline)),
        minimum_ms=context.minimum_ms,
    )


def _quantization_group_geometry(op) -> tuple[int, int, int, int, int] | None:
    """Return ``(rows, width, group_size, groups_per_row, total_groups)`` for dynamic quantization."""
    recipe = str(getattr(op, "recipe", "") or "")
    metadata = dict(getattr(op, "metadata", ()) or ())
    if (recipe in PRECOMPUTED_SCALE_QUANT_RECIPES
            or bool(metadata.get("precomputed_scale", False))
            or str(metadata.get("activation_scheme", "") or "").strip().lower() == "static"):
        return None
    shape = tuple(getattr(op, "local_shape", ()) or getattr(op, "semantic_shape", ()) or ())
    if not shape:
        return None
    dims = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in dims):
        return None
    width = dims[-1]
    rows = 1
    for dim in dims[:-1]:
        rows *= dim
    raw_group = metadata.get("activation_group_size")
    if raw_group is None:
        raw_group = metadata.get("group_size")
    if raw_group is None:
        group_size = width
    else:
        group_size = int(raw_group)
        if group_size <= 0:
            return rows, width, rows * width, 1, 1
    if rows > 1 and group_size >= rows * width:
        return rows, width, rows * width, 1, 1
    eff_group = min(group_size, width)
    groups_per_row = max(1, (width + eff_group - 1) // eff_group)
    return rows, width, eff_group, groups_per_row, rows * groups_per_row


def _quantization_scale_write_bytes(op, total_elems: int, total_mte3: float) -> float:
    """Infer scale-tensor write bytes inside ``mte3`` when declared."""
    if total_mte3 <= 0.0:
        return 0.0
    metadata = dict(getattr(op, "metadata", ()) or ())
    scale_fmt = str(metadata.get("scale_format") or metadata.get("activation_scale_format") or "").strip().lower()
    scale_shape = metadata.get("scale_shape")
    if scale_fmt and scale_fmt != "none" and isinstance(scale_shape, (tuple, list)) and scale_shape:
        try:
            s_bytes = float(prod(int(dim) for dim in scale_shape) * dtype_bytes(scale_fmt))
        except (ModelingError, TypeError, ValueError):
            s_bytes = 0.0
        if 0.0 < s_bytes < total_mte3:
            return s_bytes
    out_fmt = str(metadata.get("output_format") or "").strip().lower()
    if out_fmt:
        try:
            payload = float(total_elems) * float(dtype_bytes(out_fmt))
        except (ModelingError, TypeError, ValueError):
            payload = 0.0
        if 0.0 < payload < total_mte3:
            return total_mte3 - payload
    return 0.0


def _group_aligned_pipeline(
    context,
    phases,
    *,
    slots: int,
    cap: int,
    geom: tuple[int, int, int, int, int],
    p09_cap_ms: float | None = None,
    active_aiv: int,
):
    """Run reduction-bearing quantization phases on complete group boundaries."""
    rows, width, group_size, groups_per_row, group_count = geom
    base_setup_ms = float(getattr(context, "setup_ms", 0.0) or 0.0)
    dispatch_setup_ms = _resolve_aiv_dispatch_setup_ms(context, active_aiv=active_aiv)
    resolved_context = (
        replace(context, setup_ms=dispatch_setup_ms)
        if dispatch_setup_ms > base_setup_ms
        else context
    )
    count = min(_tile_count(resolved_context, cap=cap), group_count)
    if count <= 1:
        return _tiled_reduce_capped_program(
            resolved_context, phases, slots=slots, cap=1,
            reduce_phase_name="absmax_reduce", p09_cap_ms=p09_cap_ms,
            active_aiv=active_aiv,
        )
    uniform_groups = (width % group_size == 0) if group_size < width else True
    if group_count % count == 0 and uniform_groups:
        return _tiled_reduce_capped_program(
            resolved_context, phases, slots=slots, cap=count,
            reduce_phase_name="absmax_reduce", p09_cap_ms=p09_cap_ms,
            active_aiv=active_aiv,
        )
    amounts = _phase_amounts(context, phases)
    eff_slots = max(1, int(slots))
    pipelined = eff_slots > 1
    head_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=0, tile_count=count)
    mid_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=1, tile_count=count)
    tail_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=count - 1, tile_count=count)
    total_elems = rows * width
    store_mte3 = next(
        (float(amount.get("mte3", 0.0)) for phase, amount in zip(phases, amounts) if phase.name == "scale_cast_store"),
        0.0,
    )
    scale_write_bytes = _quantization_scale_write_bytes(context.op, total_elems, store_mte3)
    base, rem = divmod(group_count, count)
    vec_name = context.resource_names.get("vector")

    def _prefix_elems(group_idx: int) -> int:
        if group_count == 1:
            return total_elems if group_idx >= 1 else 0
        row_idx, rem_group = divmod(group_idx, groups_per_row)
        return row_idx * width + min(rem_group * group_size, width)

    def tile(index: int):
        tile_caps = head_caps if index == 0 else (tail_caps if index == count - 1 else mid_caps)
        g0 = index * base + min(index, rem)
        g1 = (index + 1) * base + min(index + 1, rem)
        elem_share = float(_prefix_elems(g1) - _prefix_elems(g0)) / float(total_elems)
        group_share = float(g1 - g0) / float(group_count)
        store_io_share = (
            ((store_mte3 - scale_write_bytes) * elem_share + scale_write_bytes * group_share) / store_mte3
            if (0.0 < scale_write_bytes < store_mte3)
            else elem_share
        )
        stages = []
        for phase, amount, caps in zip(phases, amounts, tile_caps):
            work = {}
            for name, value in amount.items():
                if value <= 0.0:
                    continue
                if phase.name == "scale_cast_store" and name != vec_name:
                    work[name] = value * store_io_share
                else:
                    work[name] = value * elem_share
            stage_caps = dict(caps)
            if p09_cap_ms is not None and phase.name == "absmax_reduce" and vec_name and vec_name in work:
                _apply_cap(stage_caps, vec_name, p09_cap_ms)
            stages.append(Stage(phase.name, work, after=phase.after, caps=stage_caps, keep_empty=True))
        return stages

    pipeline = PipelineProgram(count, eff_slots, tile, minimum_ms=0.0)
    return KernelProgram(
        (Stage("setup", latency=dispatch_setup_ms), Stage("tiles", after=("setup",), program=pipeline)),
        minimum_ms=resolved_context.minimum_ms,
    )


def _arch35_int8_regbase_pipeline(
    context,
    ledger: dict[str, object],
    *,
    cap: int,
    extra_phases: tuple[Phase, ...],
) -> KernelProgram:
    """[Cohesive-Pipeline] Lower CANN arch35 INT8 regbase_perf from one row partition and private per-AIV gamma loads."""
    op = context.op
    rows = int(ledger["rows"])
    width = int(ledger["width"])
    dtype = str(ledger["dtype"])
    base_m = max(1, int(ledger["base_m"]))
    used_core_num = max(1, int(ledger["used_core_num"] or 1))
    m_per_core = max(1, int(ledger["m_per_core"] or rows))
    m_last_core = max(1, int(ledger["m_last_core"] or m_per_core))
    m_outer_cnt = max(1, int(ledger["m_outer_cnt"] or ((m_per_core + base_m - 1) // base_m)))
    stage_ops = dict(ledger["stage_ops"])
    total_ops = float(ledger["total_ops"])
    q_depths = dict(ledger["queue_depths"])
    y_depth = max(1, int(q_depths["outQueueY1"]))
    elem_bytes = dtype_bytes(dtype)

    gamma_bytes_per_core = int(ledger["gamma_bytes_per_core"])
    gamma_mte2_bytes = float(ledger["gamma_total_mte2_bytes"])
    meta = dict(getattr(op, "metadata", ()) or ())
    partition_meta = meta.get("arch35_regbase_partition")
    if (
        isinstance(partition_meta, dict)
        and int(partition_meta.get("used_core_num") or 0) == used_core_num
        and meta.get("arch35_regbase_gamma_hbm_bytes") is not None
    ):
        gamma_hbm_bytes = float(meta["arch35_regbase_gamma_hbm_bytes"])
    else:
        gamma_mte2_bytes, gamma_hbm_bytes = _arch35_regbase_gamma_traffic(
            context,
            op,
            gamma_bytes_per_core=gamma_bytes_per_core,
            used_core_num=used_core_num,
        )

    mte3_total = float(getattr(op, "mte3_bytes", 0.0) or 0.0)
    res_bytes = float(rows * width * elem_bytes)
    res_share = (res_bytes / mte3_total) if (0.0 < res_bytes < mte3_total) else 0.0
    quant_store_share = 1.0 - res_share

    hbm_name = context.resource_names.get("hbm")
    mte2_role = (
        "mte2_aiv"
        if (context.resource_names.get("mte2_aiv") in context.work)
        else ("mte2" if (context.resource_names.get("mte2") in context.work) else None)
    )
    mte2_name = context.resource_names.get(mte2_role) if mte2_role else None
    total_hbm_work = float(context.work.get(hbm_name, 0.0)) if hbm_name else 0.0
    write_hbm_work = total_hbm_work * io_weight(context, "hbm_write")
    read_hbm_work = max(0.0, total_hbm_work - write_hbm_work)
    issued_gamma_hbm = min(read_hbm_work, max(0.0, gamma_hbm_bytes))
    x_hbm_work = max(0.0, read_hbm_work - issued_gamma_hbm)

    total_mte2_work = float(context.work.get(mte2_name, 0.0)) if mte2_name else 0.0
    issued_gamma_mte2 = gamma_mte2_bytes if mte2_name else 0.0
    x_mte2_work = max(0.0, total_mte2_work - issued_gamma_mte2)

    gamma_work: dict[str, float] = {}
    if mte2_name and issued_gamma_mte2 > 0.0:
        gamma_work[mte2_name] = issued_gamma_mte2
    if hbm_name and issued_gamma_hbm > 0.0:
        gamma_work[hbm_name] = issued_gamma_hbm

    # Allocate remaining non-gamma work across tile phases with exact conservation.
    tile_context_work = dict(context.work)
    if mte2_name:
        tile_context_work[mte2_name] = x_mte2_work
    if hbm_name:
        tile_context_work[hbm_name] = x_hbm_work + write_hbm_work
    tile_context = replace(context, work=tile_context_work)
    tile_hbm_total = x_hbm_work + write_hbm_work
    tile_read_share = (x_hbm_work / tile_hbm_total) if tile_hbm_total > 0.0 else 0.0
    tile_write_share = (write_hbm_work / tile_hbm_total) if tile_hbm_total > 0.0 else 0.0

    tile_phases = (
        Phase("x_load", {IO_HBM_CATEGORY: tile_read_share, "mte2": 1.0}),
        Phase("x_add", {"vector": float(stage_ops["x_add"]) / total_ops}, after=("x_load",)),
        Phase(
            "residual_store",
            {IO_HBM_CATEGORY: tile_write_share * res_share, "mte3": res_share},
            after=("x_add",),
        ),
        Phase("square_reduce", {"vector": float(stage_ops["square_reduce"]) / total_ops}, after=("x_add",)),
        Phase("scale_reduce", {"vector": float(stage_ops["scale"]) / total_ops}, after=("square_reduce",)),
        Phase("quant_div_cast", {"vector": float(stage_ops["quant"]) / total_ops}, after=("scale_reduce",)),
        Phase(
            "quant_store",
            {IO_HBM_CATEGORY: tile_write_share * quant_store_share, "mte3": quant_store_share},
            after=("quant_div_cast",),
        ),
        *extra_phases,
    )
    tile_amounts = _phase_amounts(tile_context, tile_phases)

    count = max(1, min(int(cap), m_outer_cnt))
    tile_slices: list[tuple[float, int]] = []
    for index in range(count):
        if count == m_outer_cnt:
            r_reg = min(base_m, max(0, m_per_core - index * base_m))
            r_last = min(base_m, max(0, m_last_core - index * base_m))
        else:
            g0 = (index * m_outer_cnt) // count
            g1 = ((index + 1) * m_outer_cnt) // count
            r_reg = min(m_per_core, g1 * base_m) - min(m_per_core, g0 * base_m)
            r_last = min(m_last_core, g1 * base_m) - min(m_last_core, g0 * base_m)
        tile_rows = (used_core_num - 1) * r_reg + r_last
        tile_active = (used_core_num - 1 if r_reg > 0 else 0) + (1 if r_last > 0 else 0)
        tile_slices.append((float(tile_rows) / float(rows), max(1, tile_active)))

    vec_name = context.resource_names.get("vector")
    p09_reduce = _primitive_band_p50(context, "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
    p08_sfu = _primitive_band_p50(context, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")

    tile_amount_by_name = {phase.name: amount for phase, amount in zip(tile_phases, tile_amounts)}
    x_load_hbm = float(tile_amount_by_name["x_load"].get(hbm_name, 0.0)) if hbm_name else 0.0
    quant_store_hbm = float(tile_amount_by_name["quant_store"].get(hbm_name, 0.0)) if hbm_name else 0.0
    overlap_hbm_total = x_load_hbm + quant_store_hbm

    def _stage_caps(phase_name: str, work: dict[str, float], index: int, tile_active: int) -> dict[str, float]:
        share = None
        if count > 1 and hbm_name and overlap_hbm_total > 0.0 and hbm_name in work:
            if phase_name == "x_load" and index > 0 and quant_store_hbm > 0.0:
                share = {hbm_name: x_load_hbm / overlap_hbm_total}
            elif phase_name == "quant_store" and index < count - 1 and x_load_hbm > 0.0:
                share = {hbm_name: quant_store_hbm / overlap_hbm_total}
        caps = context.stage_caps_for(work, share=share)
        if phase_name == "square_reduce" and p09_reduce is not None and vec_name and vec_name in work:
            _apply_cap(caps, vec_name, min(p09_reduce * tile_active / MS_PER_SECOND, context.rates[vec_name]))
        elif phase_name == "quant_div_cast" and p08_sfu is not None and vec_name and vec_name in work:
            _apply_cap(caps, vec_name, min(p08_sfu * tile_active / MS_PER_SECOND, context.rates[vec_name]))
        return caps

    def _build_tile(index: int) -> list[Stage]:
        frac, tile_active = tile_slices[index]
        stages: list[Stage] = []
        for phase, amount in zip(tile_phases, tile_amounts):
            work = {name: value * frac for name, value in amount.items() if value > 0.0}
            caps = _stage_caps(phase.name, work, index, tile_active)
            placement = _regbase_stage_placement(context, work, tile_active)
            previous: tuple[str, ...] = ()
            previous_lags: tuple[tuple[str, int], ...] = ()
            if count > 1:
                if phase.name == "x_load":
                    # X1/X2/X and VECCALC TBufs are single-buffered (depth=1).
                    previous = ("residual_store", "quant_div_cast")
                elif phase.name == "quant_div_cast":
                    # Y1 and scale1 queues are double-buffered (depth=2).
                    previous_lags = (("quant_store", y_depth),)
            stages.append(
                Stage(
                    phase.name,
                    work,
                    after=phase.after,
                    previous=previous,
                    previous_lags=previous_lags,
                    caps=caps,
                    placement=placement,
                    keep_empty=True,
                )
            )
        return stages

    gamma_stage = Stage(
        "gamma_load",
        gamma_work,
        after=("setup",),
        caps=context.stage_caps_for(gamma_work),
        placement=_regbase_stage_placement(context, gamma_work, used_core_num),
        keep_empty=True,
    )
    if count <= 1:
        body = KernelProgram(tuple(_build_tile(0)), minimum_ms=0.0)
        return KernelProgram(
            (
                Stage("setup", latency=context.setup_ms),
                gamma_stage,
                Stage("tiles", after=("gamma_load",), program=body),
            ),
            minimum_ms=context.minimum_ms,
        )
    pipeline = PipelineProgram(count, y_depth, _build_tile, minimum_ms=0.0)
    return KernelProgram(
        (
            Stage("setup", latency=context.setup_ms),
            gamma_stage,
            Stage("tiles", after=("gamma_load",), program=pipeline),
        ),
        minimum_ms=context.minimum_ms,
    )


@dataclass(frozen=True)
class AIVTiledVectorAndGatherRecipe:
    """Class D: one finite AIV mechanism with declared submode phases."""

    tile_cap: int = AIV_TILE_CAP
    slots: int = PIPELINE_SLOTS
    traffic_rewrite_capable: bool = True

    def prepare(self, op, geometry):
        """Bind arch35 regbase partition, gather index bytes, engram hash work, and launch metadata."""
        ledger = _resolve_arch35_regbase_ledger(geometry, op)
        if ledger is not None:
            meta = dict(getattr(op, "metadata", ()) or ())
            used_core_num = max(1, int(ledger["used_core_num"] or 1))
            gamma_bytes_per_core = int(ledger["gamma_bytes_per_core"])
            gamma_mte2_bytes, gamma_hbm_bytes = _arch35_regbase_gamma_traffic(
                geometry,
                op,
                gamma_bytes_per_core=gamma_bytes_per_core,
                used_core_num=used_core_num,
            )
            prior_partition = meta.get("arch35_regbase_partition")
            if (
                meta.get("arch35_regbase_kernel") == ledger["kernel"]
                and isinstance(prior_partition, dict)
                and int(prior_partition.get("used_core_num") or 0) == used_core_num
                and int(prior_partition.get("total_aiv") or 0) == int(ledger["total_aiv"])
                and meta.get("arch35_regbase_gamma_mte2_bytes") == gamma_mte2_bytes
                and meta.get("arch35_regbase_gamma_hbm_bytes") == gamma_hbm_bytes
            ):
                return op, self
            raw_prior_mte2 = meta.get("arch35_regbase_gamma_mte2_bytes")
            raw_prior_hbm = meta.get("arch35_regbase_gamma_hbm_bytes")
            prior_gamma_mte2 = float(
                gamma_bytes_per_core if raw_prior_mte2 is None else raw_prior_mte2
            )
            prior_gamma_hbm = float(
                gamma_bytes_per_core if raw_prior_hbm is None else raw_prior_hbm
            )
            base_mte2 = max(0.0, float(getattr(op, "mte2_bytes", 0.0) or 0.0) - prior_gamma_mte2)
            base_hbm = max(0.0, float(getattr(op, "hbm_bytes", 0.0) or 0.0) - prior_gamma_hbm)
            meta.update({
                "arch35_regbase_kernel": ledger["kernel"],
                "arch35_regbase_tiling_mode": ledger["tiling_mode"],
                "arch35_regbase_base_m": ledger["base_m"],
                "arch35_queue_depths": ledger["queue_depths"],
                "arch35_queue_work": ledger["queue_work"],
                "arch35_regbase_ops_per_element": ledger["ops_per_element"],
                "arch35_regbase_partition": {
                    "total_aiv": int(ledger["total_aiv"]),
                    "m_per_core": int(ledger["m_per_core"]),
                    "used_core_num": used_core_num,
                    "m_last_core": int(ledger["m_last_core"]),
                    "m_outer_cnt": int(ledger["m_outer_cnt"]),
                    "m_last_outer_cnt": int(ledger["m_last_outer_cnt"]),
                },
                "arch35_regbase_gamma_mte2_bytes": gamma_mte2_bytes,
                "arch35_regbase_gamma_hbm_bytes": gamma_hbm_bytes,
            })
            updated = replace(
                op,
                vector_ops=float(ledger["total_ops"]),
                mte2_bytes=base_mte2 + gamma_mte2_bytes,
                hbm_bytes=base_hbm + gamma_hbm_bytes,
                metadata=tuple(meta.items()),
            )
            return updated, self

        family = str(getattr(op, "family", "") or "")
        if family == "engram_query":
            spec = _engram_query_spec(geometry, op)
            meta = dict(getattr(op, "metadata", ()) or ())
            if spec["tokens"] <= 0:
                return _stamp_program_execution(op, {"execution_class": "vector", "launch_count": 0}), self
            out_bytes = float(spec["tokens"] * spec["width"] * int(spec["hash_output_bytes"]))
            old_mte3 = float(getattr(op, "mte3_bytes", 0.0) or 0.0)
            old_mte2 = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
            old_hbm = float(getattr(op, "hbm_bytes", 0.0) or 0.0)
            new_mte3 = max(old_mte3, out_bytes)
            new_hbm = max(old_hbm + (new_mte3 - old_mte3), old_mte2 + new_mte3)
            meta["engram_query_plan"] = spec
            existing_pe = meta.get("program_execution")
            pe = dict(existing_pe) if isinstance(existing_pe, Mapping) else {}
            pe.update({
                "execution_class": "vector",
                "launch_count": int(spec["launch_count"]),
                "launch_boundaries": ("engram_req_index", "engram_hash_ids"),
                "launched_blocks": int(spec["active_aiv"]),
            })
            meta["program_execution"] = pe
            return replace(
                op,
                vector_ops=float(spec["total_ops"]),
                mte3_bytes=new_mte3,
                hbm_bytes=new_hbm,
                metadata=tuple(meta.items()),
            ), self

        updated = op
        if family in _INDEXED_GATHER_FAMILIES and not _is_gather_d(updated):
            updated = _prepare_indexed_gather(updated)

        if _is_arch22_two_launch_pad(geometry, updated):
            updated = _stamp_program_execution(updated, {
                "execution_class": "vector",
                "launch_count": 2,
                "launch_boundaries": ("pad_zero_fill", "pad_slice_copy"),
            })
        elif family in _DATA_MOVEMENT_AIV_FAMILIES or _is_gather_d(updated):
            has_work = (
                float(getattr(updated, "hbm_bytes", 0.0) or 0.0) > 0.0
                or float(getattr(updated, "mte2_bytes", 0.0) or 0.0) > 0.0
                or float(getattr(updated, "mte3_bytes", 0.0) or 0.0) > 0.0
                or float(getattr(updated, "vector_ops", 0.0) or 0.0) > 0.0
            )
            existing_pe = dict(getattr(updated, "metadata", ()) or ()).get("program_execution")
            if not isinstance(existing_pe, Mapping) or "execution_class" not in existing_pe:
                pe_updates: dict[str, object] = {"execution_class": "vector"}
                if not isinstance(existing_pe, Mapping) or "launch_count" not in existing_pe:
                    pe_updates["launch_count"] = 1 if has_work else 0
                updated = _stamp_program_execution(updated, pe_updates)
        return updated, self

    def bind_context(self, context):
        """Bind P01 DRAM/gather surfaces, Sort32/GatherD/engram/P08 caps, and row-owned AIV caps.

        [Cohesive-Pipeline]: Single canonical AIV service-cap binding pass combining
        P01 HBM/strided/gather ceilings, active-AIV scaling, GatherD UB spill,
        Sort32/MrgSort4, Engram/GDN/SFU caps, and L2 contention in one pass.
        """
        submode = self.submode(context.op)
        op = context.op
        hbm_bytes = float(getattr(op, "hbm_bytes", 0.0) or 0.0)
        read_bytes = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
        write_bytes = float(getattr(op, "mte3_bytes", 0.0) or 0.0)
        hbm_read = max(0.0, hbm_bytes - write_bytes)
        hbm_write = min(hbm_bytes, write_bytes)
        if submode == "write_only" or hbm_read <= 0.0 or hbm_write > HBM_RW_ASYMMETRY_RATIO * hbm_read:
            dram_rate = (
                _p01_hbm_rate_bps(context, "hbm_write_dram", "hbm_write_bytes_per_s")
                or _p01_hbm_rate_bps(context, "mte2_aiv_dram", "hbm_read_bytes_per_s")
            )
        elif hbm_write <= 0.0:
            dram_rate = _p01_hbm_rate_bps(context, "mte2_aiv_dram", "hbm_read_bytes_per_s")
        elif hbm_read > HBM_RW_ASYMMETRY_RATIO * hbm_write:
            dram_rate = (
                _p01_hbm_rate_bps(context, "hbm_rw21_dram", "hbm_rw21_bytes_per_s")
                or _p01_hbm_rate_bps(context, "mte2_aiv_dram", "hbm_read_bytes_per_s")
            )
        else:
            dram_rate = (
                _p01_hbm_rate_bps(context, "hbm_rw11_dram", "hbm_rw11_bytes_per_s")
                or _p01_hbm_rate_bps(context, "hbm_rw21_dram", "hbm_rw21_bytes_per_s")
                or _p01_hbm_rate_bps(context, "mte2_aiv_dram", "hbm_read_bytes_per_s")
            )
        updated_caps = dict(context.service_caps)
        changed = False
        hbm_name = context.resource_names.get("hbm")
        if dram_rate is not None and hbm_name:
            # Preserve declared physical bytes in Work; enforce sustainable
            # P01 DRAM ceilings via Stage.caps once without double billing.
            ceiling_ms = min(dram_rate / MS_PER_SECOND, context.rates[hbm_name])
            changed = _apply_cap(updated_caps, hbm_name, ceiling_ms) or changed

        meta = dict(getattr(op, "metadata", ()) or ())
        family = str(getattr(op, "family", "") or "")
        rows, width = _op_rows_and_width(op)
        is_gather_d = _is_gather_d(op)

        if hbm_name and rows > 0 and width > 0:
            elem_b = int(dtype_bytes(getattr(op, "dtype", None) or "bf16"))
            row_bytes = max(1, width * elem_b)
            if family in _INDEXED_GATHER_FAMILIES or is_gather_d:
                _, slice_elems, _ = _indexed_gather_slice_geometry(op)
                gather_row_bytes = row_bytes if is_gather_d else max(1, slice_elems * elem_b)
                cold_bw = resolve_gather_cold_bw(context.primitive_table, gather_row_bytes, scatter=True)
                if cold_bw is not None:
                    changed = _apply_cap(
                        updated_caps, hbm_name, min(cold_bw / MS_PER_SECOND, context.rates[hbm_name]),
                    ) or changed
            elif family == "pad" and not _is_arch35_carrier(context):
                if rows * width > ARCH22_PAD_MULTI_CORE_MIN_ELEMENTS:
                    cold_bw = resolve_gather_cold_bw(context.primitive_table, row_bytes, scatter=False)
                    if cold_bw is not None:
                        changed = _apply_cap(
                            updated_caps, hbm_name, min(cold_bw / MS_PER_SECOND, context.rates[hbm_name]),
                        ) or changed
            elif family in {"copy", "tensor_copy"}:
                layout_str = str(getattr(op, "layout", "") or "").strip().lower()
                is_strided_copy = (
                    str(meta.get("copy_semantics") or "").strip().lower() == "strided"
                    or (bool(layout_str) and layout_str != "contiguous")
                )
                copy_burst_bytes = row_bytes if is_strided_copy else max(1, rows * row_bytes)
                if is_strided_copy or copy_burst_bytes < CONTIGUOUS_COPY_FULL_BURST_BYTES:
                    cold_bw = resolve_gather_cold_bw(context.primitive_table, copy_burst_bytes, scatter=False)
                    if cold_bw is not None:
                        changed = _apply_cap(
                            updated_caps, hbm_name, min(cold_bw / MS_PER_SECOND, context.rates[hbm_name]),
                        ) or changed

        active_aiv, total_aiv = _active_aiv_counts(context, op, submode)
        if active_aiv < total_aiv:
            scale = float(active_aiv) / float(total_aiv)
            for role in ("vector", "mte2_aiv", "mte2", "mte3"):
                if role in context.resource_names:
                    rname = context.resource_names[role]
                    if rname in context.rates:
                        changed = _apply_cap(updated_caps, rname, context.rates[rname] * scale) or changed

        vec_name = context.resource_names.get("vector")
        if is_gather_d and rows > 0 and width > 0 and _gather_d_arch22_ub_spilled(context, op, rows=rows, width=width):
            spill_row_ms = _gather_d_arch22_spill_row_ms(context)
            if spill_row_ms is not None and spill_row_ms > 0.0:
                spill_total_ms = float(rows) * spill_row_ms
                if hbm_name and hbm_bytes > 0.0:
                    changed = _apply_cap(
                        updated_caps, hbm_name, min(hbm_bytes / spill_total_ms, context.rates[hbm_name]),
                    ) or changed
                elif vec_name and float(getattr(op, "vector_ops", 0.0) or 0.0) > 0.0:
                    vec_ops = float(getattr(op, "vector_ops", 0.0) or 0.0)
                    changed = _apply_cap(
                        updated_caps, vec_name, min(vec_ops / spill_total_ms, context.rates[vec_name]),
                    ) or changed

        if family in _TOPK_SORT_FAMILIES:
            t_rows, sort_width = _topk_rows_and_width(op)
            sort_ms = _topk_sort_duration_ms(
                context, op, rows=t_rows, sort_width=sort_width, active_aiv=active_aiv,
            )
            if sort_ms is not None and sort_ms > 0.0:
                vec_ops = float(getattr(op, "vector_ops", 0.0) or 0.0)
                if vec_name and vec_ops > 0.0:
                    changed = _apply_cap(
                        updated_caps, vec_name, min(vec_ops / sort_ms, context.rates[vec_name]),
                    ) or changed
                elif hbm_name and hbm_bytes > 0.0:
                    changed = _apply_cap(
                        updated_caps, hbm_name, min(hbm_bytes / sort_ms, context.rates[hbm_name]),
                    ) or changed

        if family == "engram_query" and vec_name:
            engram_rate = _engram_query_per_aiv_rate(context)
            if engram_rate is not None and engram_rate > 0.0:
                cap_ms = min(engram_rate * float(active_aiv) / MS_PER_SECOND, context.rates[vec_name])
                changed = _apply_cap(updated_caps, vec_name, cap_ms) or changed
        elif family == "gdn_gating" and vec_name:
            gdn_rate = _gdn_gating_per_aiv_rate(context, width=width, meta=meta)
            if gdn_rate is not None and gdn_rate > 0.0:
                cap_ms = min(gdn_rate * float(active_aiv) / MS_PER_SECOND, context.rates[vec_name])
                changed = _apply_cap(updated_caps, vec_name, cap_ms) or changed
        elif _is_sfu_op(op) and vec_name:
            p08_per_aiv = _primitive_band_p50(context, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
            if p08_per_aiv is not None:
                sfu_cap_ms = min(p08_per_aiv * active_aiv / MS_PER_SECOND, context.rates[vec_name])
                changed = _apply_cap(updated_caps, vec_name, sfu_cap_ms) or changed

        if submode in NON_STREAMING_VECTOR_SUBMODES and vec_name:
            op_factor = (
                BROADCAST_VECTOR_OP_FACTOR
                if submode == "broadcast_elementwise"
                else OUTER_REDUCE_VECTOR_OP_FACTOR
            )
            vec_cap_ms = context.rates[vec_name] / op_factor
            changed = _apply_cap(updated_caps, vec_name, vec_cap_ms) or changed
        l2_hit_bytes = max(0.0, read_bytes + write_bytes - hbm_bytes)
        if (
            l2_hit_bytes > 0.0
            and read_bytes > 0.0
            and submode in NON_STREAMING_VECTOR_SUBMODES
        ):
            l2_mode = "l2_die_bw" if submode == "outer_axis_reduction" else "l2_contiguous_bw"
            l2_bw = context.service_rate(l2_mode) or context.service_rate("l2_die_bw")
            mte2_role = (
                "mte2_aiv"
                if "mte2_aiv" in context.resource_names
                else ("mte2" if "mte2" in context.resource_names else None)
            )
            if l2_bw is not None and l2_bw > 0.0 and mte2_role is not None:
                # Shared die-wide L2 bandwidth bounds combined L2 read+write traffic.
                eff_mte2 = l2_bw * (read_bytes / (read_bytes + write_bytes))
                mte2_name = context.resource_names[mte2_role]
                mte2_cap_ms = min(eff_mte2 / MS_PER_SECOND, context.rates[mte2_name])
                changed = _apply_cap(updated_caps, mte2_name, mte2_cap_ms) or changed
        return replace(context, service_caps=updated_caps) if changed else context

    def build(self, op, geometry):
        return build_plan(self, op, geometry)

    @staticmethod
    def submode_from_family(family: str, recipe: str) -> str:
        if family in QUANT_FAMILIES:
            return "quantization"
        if family in NORM_FAMILIES or family in REDUCTION_FAMILIES:
            return "reduction"
        if recipe in SCATTER_RECIPES:
            return "atomic_scatter"
        if recipe in WRITE_ONLY_RECIPES:
            return "write_only"
        if family in RECURRENCE_FAMILIES:
            return "recurrence"
        if family in {"embedding", "routing", "engram_gather", "engram_query", "tensor_select"}:
            return "gather"
        return "streaming"

    @staticmethod
    def submode(op) -> str:
        family = str(getattr(op, "family", ""))
        recipe = str(getattr(op, "recipe", ""))
        metadata = dict(getattr(op, "metadata", ()) or ())
        declared_submode = str(metadata.get("vector_submode") or "")
        if declared_submode in NON_STREAMING_VECTOR_SUBMODES:
            return declared_submode
        if family in QUANT_FAMILIES:
            return "quantization"
        if family in NORM_FAMILIES or family in REDUCTION_FAMILIES:
            return "reduction"
        if recipe in SCATTER_RECIPES and int(metadata.get("top_k", 1) or 1) > 1:
            return "atomic_scatter"
        if recipe in WRITE_ONLY_RECIPES:
            return "write_only"
        if family in RECURRENCE_FAMILIES:
            return "recurrence"
        if family in {"embedding", "routing", "engram_gather", "engram_query", "tensor_select"}:
            return "gather"
        return "streaming"

    def lower(self, context):
        """Lower AIV vector, reduction, quantization, gather, engram, and pad kernels.

        [Cohesive-Pipeline]: Single canonical AIV lowering pipeline dispatching across
        verified vector submodes and multi-launch pad/engram boundary programs while
        strictly conserving declared resource work.
        """
        op = context.op
        family = str(getattr(op, "family", "") or "")
        submode = self.submode(op)
        if family == "engram_query":
            spec = _engram_query_spec(context, op)
            total_ops = float(spec["total_ops"])
            req_share = (float(spec["req_index_ops"]) / total_ops) if total_ops > 0.0 else 0.0
            vec_name = context.resource_names.get("vector")
            req_work: dict[str, float] = {}
            hash_work: dict[str, float] = {}
            for rname, val in context.work.items():
                amt = float(val)
                if amt <= 0.0:
                    continue
                if rname == vec_name:
                    req_work[rname] = amt * req_share
                    hash_work[rname] = amt * (1.0 - req_share)
                else:
                    hash_work[rname] = amt
            simt_launch_ns = (
                _primitive_band_p50(context, "P11_simt", "simt_launch_ns")
                if (_is_arch35_carrier(context) and int(spec["tokens"]) > 0)
                else None
            )
            simt_launch_ms = (simt_launch_ns / NS_PER_MS) if (simt_launch_ns is not None and simt_launch_ns > 0.0) else 0.0
            return _lower_two_stage_boundary_program(
                context,
                "engram_req_index",
                "engram_hash_ids",
                req_work,
                hash_work,
                per_stage_launch_ms=simt_launch_ms,
            )

        if _is_arch22_two_launch_pad(context, op):
            meta = dict(getattr(op, "metadata", ()) or ())
            rows, _ = _op_rows_and_width(op)
            pad_rows = int(meta.get("padding_rows") or 0)
            zero_write_share = (
                min(1.0, max(0.0, float(pad_rows) / float(rows)))
                if (rows > 0 and pad_rows > 0)
                else HALF_SHARE
            )
            hbm_name = context.resource_names.get("hbm")
            mte3_name = context.resource_names.get("mte3")
            vec_name = context.resource_names.get("vector")
            write_share = io_weight(context, "hbm_write")
            zero_work: dict[str, float] = {}
            copy_work: dict[str, float] = {}
            for rname, val in context.work.items():
                amt = float(val)
                if amt <= 0.0:
                    continue
                if rname == hbm_name:
                    z_hbm = amt * write_share * zero_write_share
                    zero_work[rname] = z_hbm
                    copy_work[rname] = max(0.0, amt - z_hbm)
                elif rname == mte3_name:
                    z_mte3 = amt * zero_write_share
                    zero_work[rname] = z_mte3
                    copy_work[rname] = max(0.0, amt - z_mte3)
                elif rname == vec_name:
                    zero_work[rname] = amt
                else:
                    copy_work[rname] = amt
            pad_launch_ms, pad_gap_ms = _arch22_pad_launch_overheads_ms(context, op)
            return _lower_two_stage_boundary_program(
                context, "pad_zero_fill", "pad_slice_copy", zero_work, copy_work,
                per_stage_launch_ms=pad_launch_ms,
                inter_stage_gap_ms=pad_gap_ms,
            )

        read_share = io_weight(context, "hbm_read")
        write_share = io_weight(context, "hbm_write")
        fp32_lanes = int(_primitive_param(context, "P07_vec_alu", "fp32_lanes", DEFAULT_FP32_VECTOR_LANES))
        reduce_share = (
            norm_reduce_ops_fraction(op, fp32_lanes=fp32_lanes)
            if submode in {"reduction", "quantization"}
            else HALF_SHARE
        )
        tail_vec_share = max(0.0, 1.0 - reduce_share)
        if submode == "write_only":
            phases = (
                Phase("tile_fill", {"vector": 1.0,
                                    IO_HBM_CATEGORY: 1.0,
                                    "mte3": 1.0}),
            )
        elif submode == "quantization":
            phases = (
                Phase("row_load", {IO_HBM_CATEGORY: read_share,
                                   "mte2": 1.0}),
                Phase("absmax_reduce", {"vector": reduce_share},
                      after=("row_load",)),
                Phase("scale_cast_store", {
                    "vector": tail_vec_share,
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("absmax_reduce",)),
            )
        elif submode == "reduction":
            phases = (
                Phase("row_load", {IO_HBM_CATEGORY: read_share,
                                   "mte2": 1.0}),
                Phase("statistics", {"vector": reduce_share},
                      after=("row_load",)),
                Phase("normalize_store", {
                    "vector": tail_vec_share,
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("statistics",)),
            )
        elif submode == "atomic_scatter":
            phases = (
                Phase("row_load", {IO_HBM_CATEGORY: read_share,
                                   "mte2": 1.0}),
                Phase("atomic_rmw", {"vector": HALF_SHARE},
                      after=("row_load",)),
                Phase("combine_store", {
                    "vector": HALF_SHARE,
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("atomic_rmw",)),
            )
        elif submode == "recurrence":
            phases = (
                Phase("history_load", {IO_HBM_CATEGORY: read_share,
                                       "mte2": 1.0}),
                Phase("window_update", {"vector": HALF_SHARE},
                      after=("history_load",)),
                Phase("history_store", {
                    "vector": HALF_SHARE,
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("window_update",)),
            )
        elif submode == "gather":
            phases = (
                Phase("index_load", {IO_HBM_CATEGORY: read_share,
                                     "mte2": 1.0}),
                Phase("gather_rows", {"vector": 1.0},
                      after=("index_load",)),
                Phase("gather_store", {
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("gather_rows",)),
            )
        else:
            phases = (
                Phase("tile_load", {IO_HBM_CATEGORY: read_share,
                                    "mte2": 1.0}),
                Phase("tile_compute", {"vector": 1.0,
                                       "cube": 1.0},
                      after=("tile_load",)),
                Phase("tile_store", {
                    IO_HBM_CATEGORY: write_share,
                    "mte3": 1.0,
                }, after=("tile_compute",)),
            )
        extra_phases: list[Phase] = []
        if any(float(value) > 0.0 for key, value in context.work.items()
               if "link" in str(key).split(":")):
            # A declared state/transfer payload still needs its physical link
            # service even when the value transform runs on AIV.
            extra_phases.append(Phase("link_service", {"link": 1.0}))
        for pipe in ("mte1", "fixpipe"):
            if any(float(value) > 0.0 and str(key).startswith(pipe)
                   for key, value in context.work.items()):
                # A fused/vector op that declares local operand staging keeps
                # that physical pipe service in its own phase.
                extra_phases.append(Phase(f"{pipe}_service", {pipe: 1.0}))

        regbase_ledger = _resolve_arch35_regbase_ledger(context, op)
        if regbase_ledger is not None:
            return _arch35_int8_regbase_pipeline(
                context,
                regbase_ledger,
                cap=self.tile_cap,
                extra_phases=tuple(extra_phases),
            )

        rows = _row_owned_row_count(op, submode)
        effective_cap = min(self.tile_cap, rows) if rows is not None else self.tile_cap

        phases = phases + tuple(extra_phases)
        slots = (
            max(self.slots, THREE_STAGE_PIPELINE_SLOTS)
            if (
                submode in _THREE_STAGE_DISJOINT_SUBMODES
                and len(phases) >= THREE_STAGE_PIPELINE_SLOTS
                and (submode in NON_STREAMING_VECTOR_SUBMODES or bool(context.service_caps))
            )
            else self.slots
        )
        p09_cap_ms: float | None = None
        active_aiv, _ = _active_aiv_counts(context, op, submode)
        if submode in {"reduction", "quantization"} and "vector" in context.resource_names:
            p09_rate = _primitive_band_p50(context, "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
            if p09_rate is not None:
                vec_name = context.resource_names["vector"]
                p09_cap_ms = min(p09_rate * float(active_aiv) / MS_PER_SECOND, context.rates[vec_name])

        if submode == "quantization":
            geom = _quantization_group_geometry(op)
            if geom is not None:
                return _group_aligned_pipeline(
                    context, phases, slots=slots, cap=effective_cap, geom=geom,
                    p09_cap_ms=p09_cap_ms, active_aiv=active_aiv,
                )
            return _tiled_reduce_capped_program(
                context, phases, slots=slots, cap=effective_cap,
                reduce_phase_name="absmax_reduce", p09_cap_ms=p09_cap_ms,
                active_aiv=active_aiv,
            )
        if submode == "reduction":
            return _tiled_reduce_capped_program(
                context, phases, slots=slots, cap=effective_cap,
                reduce_phase_name="statistics", p09_cap_ms=p09_cap_ms,
                active_aiv=active_aiv,
            )
        effective_ctx = context
        if family == "pad" and float(getattr(context, "setup_ms", 0.0) or 0.0) <= 0.0:
            pad_setup_ms = _aiv_cold_dispatch_setup_ms(context, active_aiv=active_aiv)
            if pad_setup_ms > 0.0:
                effective_ctx = replace(context, setup_ms=pad_setup_ms)
        if float(getattr(effective_ctx, "setup_ms", 0.0) or 0.0) > 0.0 and effective_ctx.minimum_ms > 0.0:
            prog = tiled_phased_program(
                replace(effective_ctx, minimum_ms=0.0), phases, slots=slots, cap=effective_cap,
            )
            return replace(prog, minimum_ms=effective_ctx.minimum_ms)
        return tiled_phased_program(
            effective_ctx, phases, slots=slots, cap=effective_cap)


AIVStreamingPipeline = AIVTiledVectorAndGatherRecipe
AIVDynamicQuantRecipe = AIVTiledVectorAndGatherRecipe
AIVAtomicScatterCombineRecipe = AIVTiledVectorAndGatherRecipe
