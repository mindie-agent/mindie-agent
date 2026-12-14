# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify a bound ordinal using the user and physical ID APIs of the loaded runtime.

[Role]
  Look up the current user device, then cross-check both directions of its
  physical mapping. The visible mask is never used as identity evidence.

[Invariants]
  Only inspect a runtime that the caller already loaded. Never initialize,
  enumerate or bind hardware. No replacement resolver after a failed call.

[Side-Effect Policy]
  Read three runtime facts on the calling thread, without writing files.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable


def _checked_id(api: str, rc: int, value: int) -> int:
    if rc != 0:
        raise RuntimeError(f"{api} failed with rc={rc}")
    if value < 0:
        raise ValueError(f"{api} returned an invalid device ID")
    return value


def cann_resolver() -> Callable[[int], int]:
    """Discover all required CANN entry points before attempting a mapping."""
    runtime = ctypes.CDLL("libascendcl.so", mode=os.RTLD_NOLOAD)
    current = runtime.aclrtGetDevice
    forward = runtime.aclrtGetPhyDevIdByUserDevId
    reverse = runtime.aclrtGetUserDevIdByPhyDevId
    device_ptr = ctypes.POINTER(ctypes.c_int32)
    current.argtypes = [device_ptr]
    current.restype = ctypes.c_int32
    for fn in (forward, reverse):
        fn.argtypes = [ctypes.c_int32, device_ptr]
        fn.restype = ctypes.c_int32

    def resolve(ordinal: int) -> int:
        bound = ctypes.c_int32(-1)
        rc = current(ctypes.byref(bound))
        if _checked_id("aclrtGetDevice", rc, bound.value) != ordinal:
            raise ValueError("bound device differs from the requested ordinal")
        physical = ctypes.c_int32(-1)
        rc = forward(ordinal, ctypes.byref(physical))
        die = _checked_id("aclrtGetPhyDevIdByUserDevId", rc, physical.value)
        user = ctypes.c_int32(-1)
        rc = reverse(die, ctypes.byref(user))
        if _checked_id("aclrtGetUserDevIdByPhyDevId", rc, user.value) != ordinal:
            raise ValueError("physical device mapping failed the reverse lookup")
        return die

    return resolve
