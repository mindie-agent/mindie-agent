# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Integer cache allocation sizes and primitive cache format constants."""
from __future__ import annotations

from fractions import Fraction

from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import is_wire_null

MX_GROUP_SIZE = 32


MXFP8_DTYPES = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3"})


MXFP4_DTYPES = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1"})


FRACTION_DENOM_LIMIT = 1024


_EXACT_DTYPE_RATIO: dict[str, tuple[int, int]] = {
    "fp32": (4, 1),
    "float32": (4, 1),
    "int32": (4, 1),
    "int64": (8, 1),
    "bf16": (2, 1),
    "bfloat16": (2, 1),
    "fp16": (2, 1),
    "float16": (2, 1),
    "fp8": (1, 1),
    "fp8_e4m3": (1, 1),
    "fp8_e5m2": (1, 1),
    "fp8_e8m0": (1, 1),
    "e8m0": (1, 1),
    "int8": (1, 1),
    "uint8": (1, 1),
    "w8a8": (1, 1),
    "bool": (1, 1),
    "int4": (1, 2),
    "w4a8": (1, 2),
    "w4a16": (1, 2),
    "fp4": (1, 2),
    "fp4_e2m1": (1, 2),
    "fp64": (8, 1),
    "float64": (8, 1),
}


LINEAR_ATTENTION_KINDS = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})


def _ceil_div(numerator: int, denominator: int) -> int:
    """Exact integer ceiling division ``ceil(numerator / denominator)``."""
    num = int(numerator)
    den = int(denominator)
    if den <= 0:
        raise ModelingError(f"cache_pool_divisor_invalid:{den}")
    if num <= 0:
        return 0
    return (num + den - 1) // den


def _align_up(value: int, alignment: int) -> int:
    """Exact integer round-up of ``value`` to a multiple of ``alignment``."""
    align = int(alignment)
    if align <= 0:
        raise ModelingError(f"cache_pool_alignment_invalid:{align}")
    val = int(value)
    if val <= 0:
        return 0
    return ((val + align - 1) // align) * align


def exact_element_bytes(elements: int, dtype: str) -> int:
    """Exact integer allocation bytes for ``elements`` values of ``dtype``.

    Fails closed with ``ModelingError('cache_dtype_missing')`` when ``dtype``
    is empty, and avoids float truncation for 4-bit and MX group-32 formats.
    """
    count = int(elements)
    if count <= 0:
        return 0
    if not dtype or not str(dtype).strip():
        raise ModelingError("cache_dtype_missing")
    key = str(dtype).strip().lower()
    if key in MXFP8_DTYPES:
        return count + _ceil_div(count, MX_GROUP_SIZE)
    if key in MXFP4_DTYPES:
        return _ceil_div(count, 2) + _ceil_div(count, MX_GROUP_SIZE)
    ratio = _EXACT_DTYPE_RATIO.get(key)
    if ratio is not None:
        return _ceil_div(count * ratio[0], ratio[1])
    frac = Fraction(float(dtype_bytes(key))).limit_denominator(FRACTION_DENOM_LIMIT)
    return _ceil_div(count * frac.numerator, frac.denominator)


def gbsa_cache_layout(runtime: Software) -> str:
    """Declared GQA/GBSA cache layout (``int8_fa3`` selects the C8 rows)."""
    for key, value in reversed(runtime.metadata):
        if key == "gbsa_cache_layout":
            return str(value) if value and not is_wire_null(value) else ""
    return ""
