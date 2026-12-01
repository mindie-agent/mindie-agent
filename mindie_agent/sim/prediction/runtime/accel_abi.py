# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C11 engine arena ABI version, probe, and ctypes signatures."""

import ctypes
import math
import struct

ABI_VERSION = 2
MAX_R = 2048

#: Reference ``engine-arena/2`` golden probe cells (scalar sizes + binary64).
PROBE_GOLDEN = (
    2, 8, 4, 8, ctypes.sizeof(ctypes.c_void_p), 16, 12, 6, 3, 3,
    struct.unpack("<Q", struct.pack("<d", math.ulp(1.0)))[0],
    struct.unpack("<Q", struct.pack("<d", 5e-324))[0],
    struct.unpack("<Q", struct.pack("<d", math.nextafter(1.0, 2.0) - 1.0))[0],
    struct.unpack("<Q", struct.pack("<d", 1.0 / 3.0))[0],
    1, MAX_R,
)

def install_signatures(library: ctypes.CDLL) -> None:
    """Declare every ABI symbol once for this process-local shared library."""
    P = ctypes.POINTER
    library.msim_ctx_link.restype = ctypes.c_int32
    library.msim_ctx_link.argtypes = [
        ctypes.c_void_p, P(ctypes.c_int32), P(ctypes.c_int32),
        P(ctypes.c_uint64), ctypes.c_size_t, P(ctypes.c_int32), ctypes.c_size_t]
    library.msim_abi_version.restype = ctypes.c_uint32
    library.msim_abi_version.argtypes = ()
    library.msim_abi_probe.restype = ctypes.c_int32
    library.msim_abi_probe.argtypes = [P(ctypes.c_uint64), ctypes.c_size_t]
    library.msim_ctx_create.restype = ctypes.c_void_p
    library.msim_ctx_create.argtypes = ()
    library.msim_ctx_free.restype = None
    library.msim_ctx_free.argtypes = [ctypes.c_void_p]
    library.msim_ctx_reset.restype = ctypes.c_int32
    library.msim_ctx_reset.argtypes = [ctypes.c_void_p]
    library.msim_ctx_config.restype = ctypes.c_int32
    library.msim_ctx_config.argtypes = [
        ctypes.c_void_p, P(ctypes.c_double), P(ctypes.c_int32),
        P(ctypes.c_int32), ctypes.c_size_t, P(ctypes.c_int32), ctypes.c_size_t]
    library.msim_ctx_seed.restype = ctypes.c_int32
    library.msim_ctx_seed.argtypes = [
        ctypes.c_void_p, P(ctypes.c_double), P(ctypes.c_double), ctypes.c_size_t]
    library.msim_ctx_counters.restype = ctypes.c_int32
    library.msim_ctx_counters.argtypes = [
        ctypes.c_void_p, P(ctypes.c_double), P(ctypes.c_double), ctypes.c_size_t]
    library.msim_ctx_submit.restype = ctypes.c_int32
    library.msim_ctx_submit.argtypes = [
        ctypes.c_void_p, P(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t,
        P(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t,
        P(ctypes.c_uint32), ctypes.c_size_t, P(ctypes.c_int32), P(ctypes.c_int32),
        ctypes.c_size_t, P(ctypes.c_int32), ctypes.c_size_t,
        P(ctypes.c_int32), ctypes.c_size_t]
    for name in (
        "msim_ctx_deliver", "msim_ctx_drop",
        "msim_ctx_mark_external", "msim_ctx_mark_callback",
    ):
        fn = getattr(library, name)
        fn.restype = ctypes.c_int32
        fn.argtypes = [ctypes.c_void_p, P(ctypes.c_int32), ctypes.c_size_t,
                       P(ctypes.c_int32), ctypes.c_size_t]
    library.msim_ctx_activate.restype = ctypes.c_int32
    library.msim_ctx_activate.argtypes = [
        ctypes.c_void_p, P(ctypes.c_int32), ctypes.c_size_t, ctypes.c_double,
        P(ctypes.c_int32), ctypes.c_size_t]
    library.msim_ctx_export.restype = ctypes.c_int32
    library.msim_ctx_export.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, P(ctypes.c_double), ctypes.c_size_t]
    library.msim_ctx_run.restype = ctypes.c_int32
    library.msim_ctx_run.argtypes = [
        ctypes.c_void_p, P(ctypes.c_uint64), ctypes.c_size_t,
        P(ctypes.c_int32), ctypes.c_size_t, P(ctypes.c_double), ctypes.c_size_t,
        P(ctypes.c_uint64), ctypes.c_size_t, P(ctypes.c_double), ctypes.c_size_t,
        P(ctypes.c_uint64), ctypes.c_size_t]
    if hasattr(library, "msim_fast_single_tier_coupled"):
        library.msim_fast_single_tier_coupled.restype = ctypes.c_int32
        library.msim_fast_single_tier_coupled.argtypes = [
            ctypes.c_int32, P(ctypes.c_double), P(ctypes.c_int32),
            ctypes.c_int32, P(ctypes.c_uint8), P(ctypes.c_int32), P(ctypes.c_int32),
            ctypes.c_int32, P(ctypes.c_int32), P(ctypes.c_double), P(ctypes.c_double),
            P(ctypes.c_uint8), P(ctypes.c_uint8), P(ctypes.c_int32), P(ctypes.c_int32),
            P(ctypes.c_double), P(ctypes.c_int32),
        ]
