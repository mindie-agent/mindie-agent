# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Aligned BF16 MX32 sender work from the shared arch35 quantization helper.

[Role] Supply the ordinary MC2 producer's explicit vector work ledger.
[Invariants] Count each routed row, not each original token. Source whole-vector
  operations are counted as element work, never inferred latency. Register
  loads/stores and scalar control have no invented service rate.
[Timeouts & Locks] Constant-time construction, no locks or source I/O.
[Side-Effect Policy] Pure work descriptions only.
"""
from mindie_agent.sim.schema.common import ModelingError
from .common import MX_GROUP_SIZE


_BF16_REGISTER_LANES = 128
MX32_TILE_ELEMS = 2 * _BF16_REGISTER_LANES
_EXPONENT_REDUCE_GROUP_LANES = 16
_EXPONENT_REDUCE_OPS_PER_TILE = (
    _BF16_REGISTER_LANES - _BF16_REGISTER_LANES // _EXPONENT_REDUCE_GROUP_LANES
)
_SCALE_REGISTER_CONSTANTS = 7
_SCALE_OPS_PER_GROUP = 13
_RESCALE_CAST_OPS_PER_ELEMENT = 5


SOURCE = {
    "repository": "cann/ops-transformer",
    "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "path": "mc2/common/op_kernel/quantize_functions.h",
    "sha256": "cecceda01dc86aeeb28728316c41749fcaa5c7a9b3a56826fdea2ab8dd0acc78",
    "symbols": ("ComputeMaxExp", "ComputeScale", "ComputeFp8Data"),
    "lines": ((80, 154), (198, 269), (362, 455)),
}


def mx32_work(width, input_dtype="bf16", payload_dtype="fp8_e4m3"):
    """Non-Clip BF16→E4M3, full 256-value iterations with group-32 E8M0.

    ComputeMaxExp ANDs two 128-lane registers, pairwise-maxes them, then
    reduces each 16-lane block (128 - 8 comparisons). ComputeScale has seven
    full-register constants and 13 masked element operations per scale.
    ComputeFp8Data performs one multiply, two rearrangements and two casts
    per input element. This is typed work, not exact instruction issue time.
    """
    if (input_dtype != "bf16" or payload_dtype not in {"fp8_e4m3", "fp4_e2m1", "fp4"}
            or width < MX32_TILE_ELEMS or width % MX32_TILE_ELEMS):
        raise ModelingError("mc2_mx32_requires_bf16_e4m3_or_fp4_and_width_multiple_256")
    # The retained source names the E4M3/F8 quantize path only.  FP4 shares
    # its max-exponent/group-scale construction; until the FP4 cast source is
    # retained, keep the same element rescale work as an explicit upper-bound
    # ledger rather than inventing a cheaper FP4 instruction count.
    iterations, scales = width // MX32_TILE_ELEMS, width // MX_GROUP_SIZE
    return {
        # The FP16-only invalid exponent constant has no BF16 consumer.
        "max_exponent": _BF16_REGISTER_LANES + iterations * (
            MX32_TILE_ELEMS + _BF16_REGISTER_LANES + _EXPONENT_REDUCE_OPS_PER_TILE
        ),
        "scale_construction": _SCALE_REGISTER_CONSTANTS * _BF16_REGISTER_LANES + _SCALE_OPS_PER_GROUP * scales,
        "rescale_cast": _RESCALE_CAST_OPS_PER_ELEMENT * width,
    }
