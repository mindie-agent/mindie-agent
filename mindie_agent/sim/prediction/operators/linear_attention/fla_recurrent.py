# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Geometry for the stable FLA recurrent kernel at 7b0b1b7.

The V2 host divides requests by value heads before assigning blocks. Arch22
takes consecutive tasks and Arch35 strides through the grid. Both skip empty
requests only after assigning blocks. Each state bank stores a full FP32 head.
"""

from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec

_DIM = 128
_FP32 = 4
_BF16 = 2
_QKV = 3
_BLOCK = 32
_BUFFERS = 2
_INPUTS_AND_OUTPUT = _QKV + 1
_ARCH22_WINDOW = 8
_ARCH35_WINDOW = 4
_ARCH35_STATE_BANKS = 3
_ARCH22_PARAM_BLOCKS = 10  # beta/gate, four temporaries, parameters, slots, metadata and control
_ARCH22_REDUCTION_ROWS = 3  # delta, output and reduction
_MAX_GROUP = 16


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def _resident_bytes(arch35: bool) -> int:
    state = _DIM * _DIM * _FP32
    if arch35:
        vectors = _INPUTS_AND_OUTPUT * _ARCH35_WINDOW * _DIM * _BF16
        scalars = 2 * _ARCH35_WINDOW * _BLOCK
        return _ARCH35_STATE_BANKS * state + _BUFFERS * (vectors + scalars)
    raw = _QKV * _ARCH22_WINDOW * _DIM * _BF16 + 2 * _BLOCK
    floating = (_QKV * _ARCH22_WINDOW + _ARCH22_REDUCTION_ROWS) * _DIM * _FP32
    return (_BUFFERS * (state + raw + _DIM * _BF16) + floating
            + _DIM * _BLOCK + _ARCH22_PARAM_BLOCKS * _BLOCK)


@dataclass(frozen=True, slots=True)
class FlaRecurrentGrid:
    assignments: tuple[tuple[int, ...], ...]
    ub_bytes: int
    window: int


def recurrent_grid(spec: RecurrentKernelSpec, *, aiv_count: int, ub_capacity: int, arch35: bool) -> FlaRecurrentGrid:
    g = spec.gdn.value
    lengths = spec.gdn_launch_lengths
    if (not lengths or aiv_count < 1 or g.dk != _DIM or g.dv != _DIM or g.hq != g.hk
            or g.hk < 1 or not g.hk <= g.hv <= _MAX_GROUP * g.hk or g.hv % g.hk
            or any(n < 0 for n in lengths) or tuple(n for n in lengths if n) != spec.lengths):
        raise ValueError("fla_gdn_invalid_recurrent_geometry")
    size = _resident_bytes(arch35)
    if size > ub_capacity:
        raise ValueError("fla_gdn_ub_capacity")
    tasks = len(lengths) * g.hv
    blocks = _ceil(tasks, _ceil(tasks, aiv_count))
    base, remainder = divmod(tasks, blocks)
    # Physical metadata contains graph padding. Index only the live states
    # when translating the assigned tasks back to the request declarations.
    if spec.cache_indices and len(spec.cache_indices) != len(spec.lengths):
        raise ValueError("fla_gdn_invalid_cache_indices")
    requests = (seq for seq, length in enumerate(lengths) if length)
    live = (seq for row, seq in enumerate(requests)
            if not spec.cache_indices or spec.cache_indices[row].value_or(0) >= 0)
    logical = {seq: i for i, seq in enumerate(live)}
    groups = []
    for i in range(blocks):
        first = i * base + min(i, remainder)
        owned = range(i, tasks, blocks) if arch35 else range(first, first + base + (i < remainder))
        groups.append(tuple(logical[t // g.hv] for t in owned if t // g.hv in logical))
    return FlaRecurrentGrid(tuple(groups), size, _ARCH35_WINDOW if arch35 else _ARCH22_WINDOW)
