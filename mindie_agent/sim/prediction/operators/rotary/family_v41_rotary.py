# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit partial-RoPE native boundaries for shared-KV attention callers.

[Role] Declare independent Q, KV and post-attention inverse rotations using the
  existing graph builder and resource engine.
[Invariants] Only the rotary slice is read/written in place; NoPE is untouched.
  Each declaration is one invocation. A Q/KV aggregate must be replaced, never
  retained alongside these nodes. Negative sine is supplied by the caller.
  Coefficient sharing across a token's heads is an explicit analytic assumption,
  not proof of native tiling, cache hits or captured library identity.
[Timeouts & Locks] Constant arithmetic; no I/O, locks or device contexts.
[Side-Effect Policy] Appends one immutable operator to the caller's builder.
"""
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, Stage
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec, Work

from ..contracts import OperatorPlan

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
IMPLEMENTATION = "v41_partial_rotary"
NATIVE_KIND = "InplacePartialRotaryMul"
VLLM_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=VLLM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_host/rope_regbase_tiling_a_and_b.cpp",
        source_sha256="c460ce395d075ef4a95a7d16ed855b601cdd77c1bbeefde5d9a135e3b749191a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=VLLM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_kernel/rotary_position_embedding_reg_a_and_b_mixed.h",
        source_sha256="4af72e46cfdfc1be5cf4a55f4e8d10a8725ef3e38966b67b9fb9d27e9fa883ef",
    ),
)
_BF16_ELEMENT_BYTES = 2
_FP32_COEFFICIENT_BYTES = 4
_COS_SIN_TENSORS = 2
_UB_ALIGNMENT_BYTES = 32
_SBND_UB_BUFFER_FACTOR = 4
_A_AND_B_X_BUFFER_FACTOR = 4
_A_AND_B_COS_SIN_BUFFER_FACTOR = 2
_A_AND_B_MAX_COPY_BLOCK_COUNT = 4095
_A_AND_B_MAX_UB_FACTOR = _A_AND_B_MAX_COPY_BLOCK_COUNT // 2
_A_AND_B_BROADCAST_UB_BYTES = 1024
_A_AND_B_NO_BROADCAST_UB_BYTES = 1536
_A_AND_B_UB_QUEUE_COUNT = 4
_MS_PER_SECOND = 1000.0
_NS_PER_MS = 1_000_000.0
SOURCE = {
    "caller": {
        "repository": "vllm-ascend",
        "path": "vllm_ascend/attention/dsa_v41.py",
        "sha256": "56d3ce83098babf585289d3e078d1efff0442547f61fb0955a11f0b42bfc6ba3",
        "forward_q_kv_lines": [283, 305],
        "inverse_output_lines": [596, 611],
    },
    "slice_kernel": {
        "repository": "cann-recipes-infer",
        "path": "ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/rotate_interleaved_split_bsn_mixed.h",
        "sha256": "303cbd132566519a9cede7cc13156c62ea7462be26d71222425638bf0997b457",
        "copy_lines": [145, 216], "compute_lines": [284, 316],
    },
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


RECIPE_IDS = frozenset({"q_rotary", "kv_rotary", "output_inverse_rotary"})


def recipes():
    """Legacy implementation selector hook; recipe ownership is in the family registry."""
    return {}


def _partition_windows(total: int, ub_factor: int) -> tuple[int, ...]:
    windows = []
    left = total
    while left > 0:
        part = min(left, ub_factor)
        windows.append(part)
        left -= part
    return tuple(windows) or (1,)


def _owner_partition(tokens: int, heads: int, domain: int) -> dict[str, int]:
    """Single owner-partition helper shared by declaration and execution."""
    eff_domain = max(1, int(domain))
    if tokens > 1 and heads > 1:
        block_factor_bs = max(1, -(-tokens // eff_domain))
        block_num_bs = max(1, -(-tokens // block_factor_bs))
        if tokens <= eff_domain // 2:
            block_num_n = max(1, eff_domain // block_num_bs)
            block_factor_n = max(1, -(-heads // block_num_n))
            block_num_n = max(1, -(-heads // block_factor_n))
        else:
            block_num_n = 1
            block_factor_n = heads
        return {
            "block_factor": block_factor_bs,
            "block_num_bs": block_num_bs,
            "block_factor_n": block_factor_n,
            "block_num_n": block_num_n,
            "owners": block_num_bs * block_num_n,
            "coeff_groups": block_num_n,
        }
    if tokens > 1:
        block_factor = max(1, -(-tokens // eff_domain))
        owners = max(1, -(-tokens // block_factor))
        return {
            "block_factor": block_factor,
            "block_num_bs": owners,
            "block_factor_n": heads,
            "block_num_n": 1,
            "owners": owners,
            "coeff_groups": 1,
        }
    merged = tokens * heads
    block_factor = max(1, -(-merged // eff_domain))
    owners = max(1, -(-merged // block_factor))
    return {
        "block_factor": block_factor,
        "block_num_bs": 1,
        "block_factor_n": block_factor,
        "block_num_n": owners,
        "owners": owners,
        "coeff_groups": max(1, owners),
    }


def _rotary_width(op: OpSpec) -> tuple[int, int, int, int]:
    shape = op.local_shape or op.semantic_shape
    tokens, heads, head_dim = (shape[0], 1, shape[1]) if len(shape) == 2 else shape
    bytes_per_lane = tokens * heads * dtype_bytes(op.dtype or "bf16")
    rotary = round(op.mte3_bytes / bytes_per_lane) if op.mte3_bytes and bytes_per_lane else head_dim
    return tokens, heads, head_dim, rotary


def _rotary_coeff_bytes(op: OpSpec) -> int:
    tokens, heads, _, rotary = _rotary_width(op)
    if not op.hbm_bytes or not tokens or not rotary:
        return _FP32_COEFFICIENT_BYTES
    tensor_bytes = tokens * heads * rotary * dtype_bytes(op.dtype or "bf16")
    return round((op.hbm_bytes - tensor_bytes - op.mte3_bytes) / (_COS_SIN_TENSORS * tokens * rotary))


def _primitive_p50(context, primitive_id: str, metric: str) -> float | None:
    """Read the primitive table supplied by the legacy replay caller."""
    table = context.primitive_table
    if table is None or primitive_id not in table.primitives:
        return None
    band = table.cell(primitive_id).metrics.get(metric)
    return band.p50 if band is not None and band.p50 is not None and band.p50 > 0 else None


def _rotary_dispatch_ms(context, *, live_owners: int) -> float:
    """Calibrated additive P15 AIV first-issue + P13 multi-core barrier (ms)."""
    first_issue_ns = _primitive_p50(context, "P15_rts_stars", "aiv_first_issue_ns") or 0.0
    barrier_ns = (
        (_primitive_p50(context, "P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0)
        if live_owners > 1
        else 0.0
    )
    return (first_issue_ns + barrier_ns) / _NS_PER_MS


def _rotary_stage_caps(context, domain: int) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Build calibrated P01 RW2:1/RW1:1, P04 MTE3, and P07 ALU caps for 4-tensor RoPE."""
    read_caps: dict[str, float] = {}
    vec_caps: dict[str, float] = {}
    write_caps: dict[str, float] = {}
    hbm_name = context.resource_names.get("hbm")
    if hbm_name and hbm_name in context.rates:
        hbm_r = (
            _primitive_p50(context, "P01_datacopy", "hbm_rw21_bytes_per_s")
            or _primitive_p50(context, "P01_datacopy", "hbm_rw11_bytes_per_s")
            or _primitive_p50(context, "P01_datacopy", "hbm_read_bytes_per_s")
        )
        hbm_w = (
            _primitive_p50(context, "P01_datacopy", "hbm_rw11_bytes_per_s")
            or _primitive_p50(context, "P01_datacopy", "hbm_write_bytes_per_s")
        )
        if hbm_r is not None:
            read_caps[hbm_name] = min(hbm_r / _MS_PER_SECOND, context.rates[hbm_name])
        if hbm_w is not None:
            write_caps[hbm_name] = min(hbm_w / _MS_PER_SECOND, context.rates[hbm_name])
    mte3_name = context.resource_names.get("mte3")
    if mte3_name and mte3_name in context.rates:
        mte3_w = _primitive_p50(context, "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
        if mte3_w is not None:
            mte3_units = max(1, int(context.resource_units.get("mte3", domain)))
            write_caps[mte3_name] = min(mte3_w / _MS_PER_SECOND, context.rates[mte3_name] / float(mte3_units))
    vec_name = context.resource_names.get("vector")
    if vec_name and vec_name in context.rates:
        vec_alu = _primitive_p50(context, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
        if vec_alu is not None:
            vec_units = max(1, int(context.resource_units.get("vector", domain)))
            vec_caps[vec_name] = min(vec_alu / _MS_PER_SECOND, context.rates[vec_name] / float(vec_units))
    return read_caps, vec_caps, write_caps


def _host_tiling(op, domain, ub_size):
    """Retained Ascend950 RegBase dispatch for the measured V41 shapes.

    Decode: X[1,1,H,D], C[1,1,1,64] -> AAndB BROADCAST/NO_BROADCAST.
    Prefill: X[T,1,H,D] -> AB/SBND for Q/inverse; KV is AAndB NO_BROADCAST.
    The host tiler constants are source and machine geometry, not a case name.
    """
    tokens, heads, head_dim, rotary = _rotary_width(op)
    block = _UB_ALIGNMENT_BYTES
    elem_bytes = int(dtype_bytes(op.dtype or "bf16"))
    coeff_elem_bytes = _rotary_coeff_bytes(op)
    d_size_x = ((rotary * elem_bytes + block - 1) // block) * block
    d_size_cos = ((rotary * coeff_elem_bytes + block - 1) // block) * block
    part = _owner_partition(tokens, heads, domain)
    if tokens > 1 and heads > 1:
        block_factor_bs = part["block_factor"]
        block_num_bs = part["block_num_bs"]
        block_factor_n = part["block_factor_n"]
        block_num_n = part["block_num_n"]
        owners = part["owners"]
        base = ((ub_size // _SBND_UB_BUFFER_FACTOR) // block) * block // d_size_x
        effective = max(1, (d_size_cos + d_size_x - 1) // d_size_x)
        if base < 1 + effective:
            raise ModelingError(f"partial_rotary_ub_insufficient:{rotary}:{ub_size}")
        ub_n = max(1, min(block_factor_n, base - effective))
        ub_bs = max(1, min(base // (ub_n + effective), block_factor_bs))
        bs_windows = _partition_windows(block_factor_bs, ub_bs)
        n_windows = _partition_windows(block_factor_n, ub_n)
        windows = tuple(b_part * n_part for b_part in bs_windows for n_part in n_windows)
        return {
            "class": "RopeRegBaseTilingClassAB", "layout": "SBND",
            "tokens": tokens, "heads": heads, "head_dim": head_dim,
            "rotary_width": rotary, "merged_b": tokens,
            "core_num": domain, "block_factor": block_factor_bs,
            "block_num_bs": block_num_bs, "block_factor_n": block_factor_n,
            "block_num_n": block_num_n, "owners": owners,
            "coeff_groups": part["coeff_groups"],
            "ub_factor_n": ub_n, "ub_factor_bs": ub_bs,
            "ub_windows_bs": bs_windows, "ub_windows_n": n_windows,
            "ub_loops": len(windows), "ub_windows": windows,
            "ub_bytes": ub_size,
            "ub_bytes_owner": _SBND_UB_BUFFER_FACTOR * ub_bs * (ub_n * d_size_x + d_size_cos),
            "d_size_x": d_size_x, "d_size_cos": d_size_cos,
            "implemented": True,
        }
    if tokens > 1:
        block_factor = part["block_factor"]
        owners = part["owners"]
        unit_ub = _A_AND_B_X_BUFFER_FACTOR * (d_size_x + d_size_cos)
        num_avail = ub_size // unit_ub
        if num_avail < 1:
            raise ModelingError(f"partial_rotary_ub_insufficient:{rotary}:{ub_size}")
        ub_factor = min(block_factor, num_avail, _A_AND_B_MAX_UB_FACTOR)
        windows = _partition_windows(block_factor, ub_factor)
        return {
            "class": "RopeRegBaseTilingClassAAndB", "layout": "NO_BROADCAST",
            "tokens": tokens, "heads": heads, "head_dim": head_dim,
            "rotary_width": rotary, "merged_b": tokens,
            "core_num": domain, "block_factor": block_factor,
            "owners": owners, "coeff_groups": part["coeff_groups"],
            "ub_factor": ub_factor,
            "ub_loops": len(windows), "ub_windows": windows,
            "ub_bytes": ub_size, "ub_bytes_owner": unit_ub * ub_factor,
            "d_size_x": d_size_x, "d_size_cos": d_size_cos,
            "implemented": True,
        }
    broadcast = heads > 1
    merged = tokens * heads
    block_factor = part["block_factor"]
    owners = part["owners"]
    if broadcast:
        cos_ub = _A_AND_B_COS_SIN_BUFFER_FACTOR * d_size_cos
        x_unit_ub = _A_AND_B_X_BUFFER_FACTOR * d_size_x
        avail = ub_size - cos_ub
        if avail < x_unit_ub:
            raise ModelingError(f"partial_rotary_ub_insufficient:{rotary}:{ub_size}")
        ub_factor = min(block_factor, avail // x_unit_ub, _A_AND_B_MAX_UB_FACTOR)
        ub_bytes_owner = x_unit_ub * ub_factor + cos_ub
    else:
        unit_ub = _A_AND_B_X_BUFFER_FACTOR * (d_size_x + d_size_cos)
        num_avail = ub_size // unit_ub
        if num_avail < 1:
            raise ModelingError(f"partial_rotary_ub_insufficient:{rotary}:{ub_size}")
        ub_factor = min(block_factor, num_avail, _A_AND_B_MAX_UB_FACTOR)
        ub_bytes_owner = unit_ub * ub_factor
    windows = _partition_windows(block_factor, ub_factor)
    return {
        "class": "RopeRegBaseTilingClassAAndB",
        "layout": "BROADCAST_BSN" if broadcast else "NO_BROADCAST",
        "tokens": tokens, "heads": heads, "head_dim": head_dim,
        "rotary_width": rotary, "merged_b": merged,
        "core_num": domain, "block_factor": block_factor,
        "owners": owners, "coeff_groups": part["coeff_groups"],
        "ub_factor": ub_factor, "ub_loops": len(windows),
        "ub_windows": windows, "ub_bytes": ub_size,
        "ub_bytes_owner": ub_bytes_owner,
        "d_size_x": d_size_x, "d_size_cos": d_size_cos,
        "implemented": True,
    }


def _owner_slices(tiling: dict) -> tuple[tuple[int, int], ...]:
    """Return actual ``(owner_bs, owner_n)`` token/head counts per AIV owner."""
    tokens = int(tiling["tokens"])
    heads = int(tiling["heads"])
    owners = max(1, int(tiling["owners"]))
    if tokens <= 0 or heads <= 0:
        return tuple((0, 0) for _ in range(owners))
    if tiling["layout"] == "SBND":
        block_factor_bs = int(tiling["block_factor"])
        block_num_bs = int(tiling["block_num_bs"])
        block_factor_n = int(tiling["block_factor_n"])
        block_num_n = int(tiling["block_num_n"])
        slices: list[tuple[int, int]] = []
        for bs_idx in range(block_num_bs):
            owner_bs = max(0, min(block_factor_bs, tokens - bs_idx * block_factor_bs))
            for n_idx in range(block_num_n):
                owner_n = max(0, min(block_factor_n, heads - n_idx * block_factor_n))
                slices.append((owner_bs, owner_n))
        return tuple(slices)
    block_factor = int(tiling["block_factor"])
    if tokens > 1:
        return tuple(
            (max(0, min(block_factor, tokens - idx * block_factor)), heads)
            for idx in range(owners)
        )
    return tuple(
        (tokens, max(0, min(block_factor, heads - idx * block_factor)))
        for idx in range(owners)
    )


def _owner_iter_specs(
    tiling: dict, owner_bs: int, owner_n: int, coeff_groups: int,
) -> list[tuple[float, float]]:
    """Return per-UB-window ``(elem_share, coeff_share)`` fractions for one owner."""
    tokens = int(tiling["tokens"])
    heads = int(tiling["heads"])
    if owner_bs <= 0 or owner_n <= 0 or tokens <= 0 or heads <= 0:
        return [(0.0, 0.0)]
    total_rows = float(tokens * heads)
    coeff_denom = float(tokens * max(1, coeff_groups))
    if tiling["layout"] == "SBND":
        ub_bs = max(1, int(tiling["ub_factor_bs"]))
        ub_n = max(1, int(tiling["ub_factor_n"]))
        bs_windows = _partition_windows(owner_bs, ub_bs)
        n_windows = _partition_windows(owner_n, ub_n)
        return [
            ((b_part * n_part) / total_rows, (b_part / coeff_denom) if n_idx == 0 else 0.0)
            for b_part in bs_windows
            for n_idx, n_part in enumerate(n_windows)
        ]
    ub_factor = max(1, int(tiling["ub_factor"]))
    if tokens > 1:
        windows = _partition_windows(owner_bs, ub_factor)
        return [(window / total_rows, window / coeff_denom) for window in windows]
    windows = _partition_windows(owner_n, ub_factor)
    return [
        (window / total_rows, (1.0 / coeff_denom) if w_idx == 0 else 0.0)
        for w_idx, window in enumerate(windows)
    ]


def _cycle_work(op):
    """Native FP32-coefficient slice stage counts per source ComputeCastFp32."""
    tokens, heads, _head_dim, rotary = _rotary_width(op)
    elements = tokens * heads * rotary
    operations = {
        "cast_x": elements,
        "multiply": 2 * elements, "gather": elements,
        "interleaved_inversion": elements, "add": elements,
        "cast_out": elements,
        "coefficient_broadcast": 2 * tokens * max(0, heads - 1) * rotary,
        "gather_offset_setup": tokens * heads,
    }
    return elements, operations


def _window_work(physical, elem_share, coeff_share, tensor_bytes, coefficient_once, coeff_mte2_total):
    load, compute, store = {}, {}, {}
    for key, amount in physical.items():
        if not amount:
            continue
        match key:
            case _ if key.startswith("vector"):
                compute[key] = amount * elem_share
            case _ if key.startswith("mte3"):
                store[key] = amount * elem_share
            case _ if key.startswith("memory"):
                scale = amount / max(1, 2 * tensor_bytes + coefficient_once)
                load[key] = (tensor_bytes * elem_share + coefficient_once * coeff_share) * scale
                store[key] = tensor_bytes * elem_share * scale
            case _ if key.startswith("mte2"):
                scale = amount / max(1, tensor_bytes + coeff_mte2_total)
                load[key] = (tensor_bytes * elem_share + coeff_mte2_total * coeff_share) * scale
            case _:
                load[key] = amount * elem_share
    return load, compute, store


def build_partial(op, geometry):
    domain = max(1, int(dict(geometry.resource_units).get("vector", 1)))
    if "ub" not in dict(geometry.buffers):
        raise ModelingError("partial_rotary_requires_actual_ub_geometry")
    ub_size = int(dict(geometry.buffers)["ub"])
    tiling = _host_tiling(op, domain, ub_size)
    elements, operations = _cycle_work(op)
    elem_bytes = dtype_bytes(op.dtype or "bf16")
    coeff_elem_bytes = _rotary_coeff_bytes(op)
    tensor_bytes = elements * elem_bytes
    coefficient_once = (_COS_SIN_TENSORS * tiling["tokens"] * tiling["rotary_width"]
                        * coeff_elem_bytes)
    total_vector = sum(operations.values())
    coeff_groups = max(1, int(tiling.get("coeff_groups", 1)))
    mte2_issue = (tensor_bytes + _COS_SIN_TENSORS * tiling["tokens"] * coeff_groups
                  * tiling["rotary_width"] * coeff_elem_bytes)
    hbm_total = op.hbm_bytes if op.hbm_bytes > 0 else (2 * tensor_bytes + coefficient_once)
    mte3_total = op.mte3_bytes if op.mte3_bytes > 0 else tensor_bytes
    owners = max(1, int(tiling["owners"]))

    def lower(context):
        physical = dict(context.work)
        roles = ("vector", "mte2_aiv", "mte3")
        live_owners = owners
        read_caps, vec_caps, write_caps = _rotary_stage_caps(context, domain)
        dispatch_ms = _rotary_dispatch_ms(context, live_owners=live_owners)
        flag_mte2_v_ms = (_primitive_p50(context, "P12_intracore_flag", "flag_mte2_v_ns") or 0.0) / _NS_PER_MS
        flag_v_mte3_ms = (_primitive_p50(context, "P12_intracore_flag", "flag_v_mte3_ns") or 0.0) / _NS_PER_MS
        pipe_v_ms = (
            _primitive_p50(context, "P12_intracore_flag", "pipe_v_barrier_ns")
            or _primitive_p50(context, "P12_intracore_flag", "flag_ns")
            or 0.0
        ) / _NS_PER_MS
        owner_slices = _owner_slices(tiling)
        ub_pool = context.pool_names.get("ub")
        coeff_mte2_total = (
            _COS_SIN_TENSORS * tiling["tokens"] * coeff_groups * tiling["rotary_width"]
            * coeff_elem_bytes
        )
        programs = []
        for owner, (owner_bs, owner_n) in enumerate(owner_slices):
            placement = context.owned(owner, domain, roles)
            acquire = free = ()
            if ub_pool:
                ub_bytes = int(tiling.get("ub_bytes_owner", _A_AND_B_BROADCAST_UB_BYTES))
                alloc = context.allocate(f"ub:{owner}", "ub", ub_bytes, (owner,))
                acquire = (alloc,)
                free = (alloc,)
            iter_specs = _owner_iter_specs(tiling, owner_bs, owner_n, coeff_groups)
            loops = len(iter_specs)
            stages = []
            previous = ()
            for index, (elem_share, coeff_share) in enumerate(iter_specs):
                load, compute, store = _window_work(
                    physical, elem_share, coeff_share, tensor_bytes, coefficient_once, coeff_mte2_total,
                )
                load_name = f"ub_window_{index}_copy_in"
                compute_name = f"ub_window_{index}_compute"
                store_name = f"ub_window_{index}_copy_out"
                stages.append(Stage(load_name, load, after=previous,
                                    placement=placement,
                                    caps=read_caps or None,
                                    acquire=acquire if index == 0 else ()))
                stages.append(Stage(compute_name, compute, latency=flag_mte2_v_ms + pipe_v_ms,
                                    after=(load_name,),
                                    placement=placement,
                                    caps=vec_caps or None))
                stages.append(Stage(store_name, store, latency=flag_v_mte3_ms,
                                    after=(compute_name,), placement=placement,
                                    caps=write_caps or None,
                                    free=free if index == loops - 1 else ()))
                previous = (store_name,)
            programs.append(KernelProgram(tuple(stages)))
        body = ParallelProgram(tuple(programs))
        if dispatch_ms <= 0.0:
            return body
        return KernelProgram((
            Stage("dispatch", latency=dispatch_ms),
            Stage("rotary_body", after=("dispatch",), program=body),
        ))

    return OperatorPlan(Work(resources={
        "hbm": hbm_total, "mte2_aiv": mte2_issue,
        "mte3": mte3_total, "vector": total_vector,
    }), lower, {
        "execution_abstraction": "regbase_aandb_owner_ub_windows",
        "execution_class": "vector",
        "owner_schedule": "regbase_blockNumB_owners",
        "host_tiler": tiling,
        "issued_mte2_aiv_bytes": mte2_issue,
        "issued_mte3_bytes": mte3_total,
        "hbm_unique_bytes": hbm_total,
        "cycle_owner": {
            "fp32_coefficient_path": True,
            "cast_x": 1,
            "multiply": 2, "gather": 1, "interleaved_inversion": 1,
            "add": 1, "cast_out": 1,
            "vector_lane_operations": operations,
        },
        "native_BlockDim_not_selected": True,
    })


def validate(plan, *, fused_prolog):
    if (plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
            or not plan.qk_rope_head_dim or fused_prolog):
        raise ModelingError("partial_rotary_caller_requires_unfused_shared_kv_mqa")


def declare(builder, *, name, deps, tokens, heads, head_dim, rotary_width,
            inverse=False, vector_cores: int | None = None):
    """Append one BF16/FP32-coefficient in-place partial interleaved rotation.

    The caller selects this mechanism explicitly and supplies the full active
    tensor view. For Q/KV use independent dependencies and names ``q_rotary`` /
    ``kv_rotary``; output ``output_inverse_rotary`` depends on attention results.
    The shared vector resource counts semantic lanes, not ISA cycles: two
    multiplies, one add, two casts, one permutation and half-lane sign change.
    UB coefficient broadcast lanes are retained separately from HBM traffic.
    """
    dtype = builder.model.activation_dtype
    if (dtype != "bf16" or tokens < 0 or heads < 1 or head_dim < 1
            or rotary_width < 2 or rotary_width > head_dim or rotary_width % 2):
        raise ModelingError("partial_rotary_requires_bf16_even_slice_inside_head")
    elements = tokens * heads * rotary_width
    tensor_bytes = elements * dtype_bytes(dtype)
    # Without a bound target core count, declare the hardware-independent
    # compulsory minimum (1 coefficient load per token) so OpSpec.mte2_bytes
    # remains a sound lower bound across all AIV core counts; when target
    # vector_cores is given, derive exact groups via _owner_partition.
    groups = (
        _owner_partition(tokens, heads, vector_cores)["coeff_groups"]
        if vector_cores is not None
        else 1
    )
    coefficient_bytes = (_COS_SIN_TENSORS * tokens * groups * rotary_width
                         * dtype_bytes("fp32"))
    operations = {
        "multiply": 2 * elements, "add": elements,
        "cast": 2 * elements, "interleave_permutation": elements,
        "odd_lane_sign_change": elements // 2,
        "coefficient_broadcast": 2 * tokens * max(0, heads - 1) * rotary_width,
    }
    view = {
        "kind": "inplace_partial_rotary", "native_kind": NATIVE_KIND,
        "shape": (tokens, 1, heads, head_dim),
        "coefficient_shape": (tokens, 1, 1, rotary_width),
        "dtype": dtype, "coefficient_dtype": "fp32", "layout": "ND",
        "partial_slice": (head_dim - rotary_width, head_dim),
        "rotary_mode": "interleave", "inverse": bool(inverse),
        "sine_sign": "caller_negated" if inverse else "caller_forward",
    }
    metadata = (
        ("native_tensor_view", view), ("native_source", SOURCE),
        ("partial_inplace", True), ("interleaved", True), ("rotary_width", rotary_width),
        ("aclnn_symbol", "aclnnInplacePartialRotaryMul"),
        ("partial_rotary_work", {
            "rotated_elements": elements, "untouched_nope_elements": tokens * heads * (head_dim - rotary_width),
            "input_slice_bytes": tensor_bytes, "output_slice_bytes": tensor_bytes,
            "coefficient_bytes": coefficient_bytes, "vector_lane_operations": operations,
            "coefficient_load_scope": "once_per_token_shared_across_heads",
            "coefficient_sharing_is_analytic_assumption": False,
            "native_owner_split_and_reload_not_selected": False,
            "ub_bytes_per_owner": (_A_AND_B_BROADCAST_UB_BYTES if heads > 1
                                   else _A_AND_B_NO_BROADCAST_UB_BYTES),
            "ub_queue_count": _A_AND_B_UB_QUEUE_COUNT,
            "cos_sin_double_buffer": (1 if heads > 1 else 2),
            "q_in_out_double_buffer": 2,
            "ub_permutation_and_broadcast_are_vector_lane_work_not_hbm": True,
            "caller_negated_sine_preparation_outside_this_invocation": bool(inverse),
        }),
        ("implementation_assumption", "source_partial_slice_analytic_resource_work"),
        ("native_implementation", {
            "native_kind": NATIVE_KIND, "selection": IMPLEMENTATION,
            "conditions": {"scope": "one_inplace_partial_rotation",
                           "native_launch_count": 1, "capture_scalar_flags_proven": False},
        }),
    )
    result = builder.work(
        name, deps, (tokens, heads, head_dim), family="rotary", dtype=dtype,
        vector=sum(operations.values()), read=tensor_bytes + coefficient_bytes,
        write=tensor_bytes, metadata=metadata,
    )
    # Preserve the caller's invocation across generic fusion passes. This
    # boundary declares one kernel; its timing remains analytic resource work.
    # GM issue (MTE2) includes each owner's private cos/sin copy; HBM is the
    # unique tensor traffic plus one coefficient fetch, not a DRAM miss per
    # repeated broadcast owner.
    coefficient_once = 2 * tokens * rotary_width * dtype_bytes("fp32")
    builder.ops[-1] = replace(
        builder.ops[-1], source_boundary="kernel",
        hbm_bytes=2 * tensor_bytes + coefficient_once,
        mte2_bytes=tensor_bytes + coefficient_bytes,
        mte3_bytes=tensor_bytes,
    )
    return result
