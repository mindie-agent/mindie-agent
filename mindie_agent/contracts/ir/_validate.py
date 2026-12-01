# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import math


def require_nonempty_str(val: str, field: str) -> None:
    if not val or not val.strip():
        raise ValueError(f"{field}: must be a non-empty string")


def require_pos_int(val: int, field: str) -> None:
    if isinstance(val, bool) or val <= 0:
        raise ValueError(f"{field}: must be > 0, got {val!r}")


def require_nonneg_int(val: int, field: str) -> None:
    if isinstance(val, bool) or val < 0:
        raise ValueError(f"{field}: must be >= 0, got {val!r}")


def require_finite_nonneg(val: float, field: str) -> None:
    if isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field}: must be finite and >= 0.0, got {val!r}")


def require_finite_pos(val: float, field: str) -> None:
    if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{field}: must be finite and > 0.0, got {val!r}")


def require_finite_ratio(val: float, field: str) -> None:
    if isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{field}: must be finite in [0.0, 1.0], got {val!r}")


def require_sorted_unique_nonneg_ints(
    vals: tuple[int, ...], field: str, *, nonempty: bool = True
) -> None:
    if nonempty and not vals:
        raise ValueError(f"{field}: must be non-empty")
    for i, v in enumerate(vals):
        require_nonneg_int(v, f"{field}[{i}]")
        if i > 0 and v <= vals[i - 1]:
            raise ValueError(f"{field}: must be strictly sorted and unique, got {vals!r}")


def require_sha256_hex(val: str, field: str) -> None:
    if len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
        raise ValueError(f"{field}: must be 64-char lowercase hex SHA-256, got {val!r}")
