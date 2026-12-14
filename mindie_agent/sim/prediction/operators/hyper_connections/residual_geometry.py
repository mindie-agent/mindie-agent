# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scratch storage and worker ownership for native residual kernels.

The attention paths implement the host decisions in vllm-ascend's
attn_res_fwd_parallel_plan.h, attn_res_fwd_legacy_plan.h and CANN's
block_attention_residuals_tiling.cpp. Text projection follows
ops-transformer/mhc/text_gated_residual/op_host/text_gated_residual_tiling.cpp.
"""

from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.ir.leaf_specs import AttnResParams

_BF16 = 2
_FP32 = 4
RESIDUAL_SLOT_BYTES = 32
_SLOT = RESIDUAL_SLOT_BYTES
_META = _SLOT // _FP32
_H_STEP = 64
_SMALL_H = 512
_MAX_ROWS = 128
_GLOBAL_LOW_OCCUPANCY = 4
_MAX_SCORES = 32
_MAX_OUTPUTS = 8
_BOOKKEEPING = 32 * 1024
_BAR_CAPACITY = 192 * 1024
_UB_PERIOD = 512
_UB_OFFSET = 256
_FULL_SCRATCH = 4 * _BF16 + 3 * _FP32
_SPLIT_SCRATCH = 3 * _BF16 + 3 * _FP32
_ROW_WORK_BYTES = 3 * _FP32
_RELOAD_ROWS = 3


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def _align(n: int, d: int) -> int:
    return _ceil(n, d) * d


@dataclass(frozen=True, slots=True)
class ResidualGrid:
    workers: int
    scratch: int
    workspace: int = 0
    score_splits: int = 1
    output_splits: int = 1
    group_size: int = 0
    cached_history: int = 0
    split_hidden: bool = False
    cache_gamma: bool = False

    @property
    def cooperative(self) -> bool:
        return self.workspace > 0


def _token_local_grid(tokens: int, hidden: int, workers: int, ub: int, reg: bool, params: AttnResParams) -> ResidualGrid:
    rows = params.valid_history + 1
    meta = _align(rows, _META)
    b16 = _align(hidden * _BF16, _SLOT)
    fp = _align(hidden * _FP32, _SLOT)
    retained = 2 * b16 + rows * b16
    reload = _RELOAD_ROWS * b16
    scores = _align(meta, _H_STEP) if reg and rows > _MAX_ROWS else meta
    scratch = meta if reg else max(meta, _H_STEP)
    if not params.fused_chain:
        # BlockAttentionResiduals has its own UB bound, even on larger dies.
        ub = min(ub, _BAR_CAPACITY)
        scores = scratch = meta
    else:
        # The prefix occupies a separate plane in both resident and reload paths.
        reload += b16
    fixed = _BOOKKEEPING + _ROW_WORK_BYTES * (fp // _FP32) + (scores + scratch + meta * _META + _META) * _FP32
    resident = retained + fixed <= ub
    if reg or not params.fused_chain:
        bound = _BOOKKEEPING + hidden * (_FULL_SCRATCH + _BF16 * params.fuse_add)
        resident &= bound + rows * (hidden * _BF16 + _FP32) <= ub
    used = fixed + (retained if resident else reload)
    if used > ub:
        if params.fused_chain:
            raise ValueError("hyper_connections_attn_res_ub_exceeded")
        # The CANN fallback slices the feature axis into DMA-aligned chunks.
        metadata = fixed - _ROW_WORK_BYTES * (fp // _FP32)
        width = (ub - metadata) // (_SPLIT_SCRATCH * _META * 2) * (_META * 2)
        if width <= 0:
            raise ValueError("hyper_connections_attn_res_ub_exceeded")
        used = metadata + width * _SPLIT_SCRATCH
    cache = params.optimize_prefill and params.output_norm and tokens > workers and used + b16 <= ub
    return ResidualGrid(workers, used + cache * b16, cached_history=rows - 1 if resident else 0, cache_gamma=cache)


def residual_grid(tokens: int, hidden: int, cores: int, ub: int, reg: bool, params: AttnResParams) -> ResidualGrid:
    """Assign workers to rows, to token groups, or to cooperative H slices."""
    rows = params.valid_history + 1
    if min(tokens, hidden, cores, ub) <= 0 or not 1 <= rows <= params.capacity + 1:
        raise ValueError("hyper_connections_invalid_attn_res_forward")
    if not params.fused_chain or rows <= 1 or rows > _MAX_ROWS or hidden < _SMALL_H or 2 * tokens > cores:
        return _token_local_grid(tokens, hidden, min(tokens, cores), ub, reg, params)
    tasks = tokens * rows
    logical_width = _align(hidden, _H_STEP)
    meta = _align(rows, _META)
    expanded = _align(meta, _H_STEP) if reg else max(_H_STEP, meta)
    fixed = _BOOKKEEPING + _SLOT + (2 * expanded + (meta + 2) * _META) * _FP32
    padding = _UB_OFFSET if not reg and logical_width * _FP32 % _UB_PERIOD == 0 else 0
    whole = fixed + _FULL_SCRATCH * logical_width + _SLOT * meta + padding
    if whole <= ub:
        waves = _ceil(rows, cores // tokens)
        group = _ceil(rows, waves)
        workers = min(cores, tasks)
        grouped = (tokens > cores // _GLOBAL_LOW_OCCUPANCY
                   or (waves <= _ceil(tasks, cores) and tokens * group < workers))
        if grouped:
            if group == 1:
                return _token_local_grid(tokens, hidden, min(tokens, cores), ub, reg, params)
            base = whole - reg * logical_width * _BF16
            saved = min(_ceil(rows, group) - 1, (ub - base) // (logical_width * _BF16))
            return ResidualGrid(tokens * group, base + saved * logical_width * _BF16, tasks * _SLOT,
                                group_size=group, cached_history=saved)
        return ResidualGrid(workers, whole, tasks * _SLOT)
    # Cooperating cores exchange full 32-byte scalar slots. RMS and score
    # slots coexist because writers may still be consuming the RMS result.
    output = min(_MAX_OUTPUTS, cores // tokens, hidden // _SMALL_H)
    maximum = min(_MAX_SCORES, hidden // _SMALL_H)
    for split in range(min(maximum, max(2, cores // tasks)), maximum + 1):
        width = _align(_ceil(hidden, min(split, output)), _H_STEP)
        required = fixed + width * _SPLIT_SCRATCH + max(meta, rows * split, output) * _SLOT
        if required <= ub:
            workers = max(min(cores, tasks * split), tokens * output)
            slots = tasks * split * (1 + (split > 1)) + params.output_norm * tokens * output
            return ResidualGrid(workers, required, slots * _SLOT, split, output, split_hidden=True)
    return _token_local_grid(tokens, hidden, min(tokens, cores), ub, reg, params)
