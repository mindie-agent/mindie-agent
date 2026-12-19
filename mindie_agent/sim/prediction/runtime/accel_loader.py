# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Locked ``ctypes`` loader for the optional C11 engine kernel.

[Role] Turn a cache status into one validated in-process library handle while
  holding the engine cache's cross-process advisory lock.
[Invariants] A path returned by ``build_accel`` is mapped before any concurrent
  publisher can prune it.  A stale path that vanished after a standalone build,
  or a file that no longer loads, is rebuilt once with ``force=True`` and
  mapped again.  ABI version, probe status and golden cells are checked before
  the handle is memoized.
[Timeouts & Locks] The cache lock is held across ``build_accel`` and
  ``ctypes.CDLL``; the loader nests inside an already-locked attach.  Lock
  timeouts raise ``TimeoutError`` and are never swallowed.
[Side-Effect Policy] Reads and maps one immutable cache library; a stale hit
  may publish a fresh generation under the cache directory.  No model,
  hardware or network access.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import TYPE_CHECKING

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json
from mindie_agent.sim.schema.json_wire import normalize_json_object

if TYPE_CHECKING:
    from _ctypes import CFuncPtr

from . import accel_build, accel_cache
from .accel_abi import (
    ABI_VERSION,
    PROBE_GOLDEN,
    MsimMatrixCandidate,
    MsimWavePlan,
    _FieldOffset,
    install_signatures,
)

_LOG = logging.getLogger(__name__)
ABI_PROBE_CELLS = 16
ABI_PROBE_RC = 0
_NATIVE_PROBE_STEP_LIMIT = 8
AUX_ABI_PROBE_CELLS = 7
AUX_ABI_WAVE_START = 4
AUX_ABI_WAVE_END = 6
AUX_ABI_MATRIX_CELL = 6
EXPECTED_ACCEL_CAPABILITIES = 15
MAX_LOADED_LIBRARIES = 8
_Attached = tuple[JsonObject, ctypes.CDLL]
_FrozenAttached = tuple[FrozenJsonMapping, ctypes.CDLL]
_AttachKey = tuple[str, str, str, str, str, str, str, int, int]
_ATTACH_LOCK = threading.RLock()
_LIBRARY_LOCK = threading.Lock()


def attach_cache_key() -> _AttachKey:
    env = os.environ
    return (
        str(accel_build.cache_root()), env.get("MINDIE_SIM_CC", ""),
        env.get("PATH", ""), env.get("SDKROOT", ""), env.get("CC", ""),
        env.get("MINDIE_SIM_CFLAGS", ""), env.get("MINDIE_SIM_ACCEL_FLAGS", ""),
        os.getpid(), accel_build._MEMO_GENERATION,
    )


class AccelUnavailable(RuntimeError):
    """Explicit native backend requested without a usable library."""
    def __init__(self, reason: str, status: Slot[JsonObject] = EMPTY_SLOT) -> None:
        super().__init__(f"accel_backend_unavailable:{reason}")
        self.reason = reason
        self.status = dict(status.value) if status.present else {}


def _build_reason(status: JsonObject) -> str:
    reason = status.get("reason")
    return reason if isinstance(reason, str) and reason else "native_build_unavailable"


def _cache_path(status: JsonObject) -> str:
    path = status.get("cache_path")
    return path if isinstance(path, str) else ""


def _rebuild_for_load(status: JsonObject, *, force: bool = True) -> JsonObject:
    """Rebuild once under the cache lock when a hit path went stale."""
    try:
        rebuilt: JsonObject = accel_build.build_accel(force=force)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        raise AccelUnavailable(f"build_unavailable:{error}", Slot.of(status)) from error
    if not rebuilt.get("ok"):
        raise AccelUnavailable(_build_reason(rebuilt), Slot.of(rebuilt))
    return rebuilt


def _check_library(library: ctypes.CDLL, status: JsonObject) -> None:
    try:
        install_signatures(library)
        abi_version: CFuncPtr = library.msim_abi_version
        version: int = abi_version()
        if version != ABI_VERSION:
            raise AccelUnavailable("abi_version_mismatch", Slot.of(status))
        probe = (ctypes.c_uint64 * ABI_PROBE_CELLS)()
        abi_probe: CFuncPtr = library.msim_abi_probe
        probe_status: int = abi_probe(probe, ABI_PROBE_CELLS)
        if probe_status != ABI_PROBE_RC:
            raise AccelUnavailable("abi_probe_failed", Slot.of(status))
        if tuple(int(x) for x in probe) != PROBE_GOLDEN:
            raise AccelUnavailable("abi_probe_mismatch", Slot.of(status))
        fp = (ctypes.c_uint64 * 2)()
        fp_probe: CFuncPtr = library.msim_fp_probe
        fp_status: int = fp_probe(fp, len(fp))
        if fp_status or any(int(cell) for cell in fp):
            raise AccelUnavailable("binary64_contraction_probe_failed", Slot.of(status))
        aux = (ctypes.c_uint64 * AUX_ABI_PROBE_CELLS)()
        aux_probe: CFuncPtr = library.msim_aux_abi_probe
        aux_status: int = aux_probe(aux, len(aux))
        if aux_status:
            raise AccelUnavailable("auxiliary_abi_probe_failed", Slot.of(status))
        wave_type: type[MsimWavePlan] = MsimWavePlan
        wave_wsig: _FieldOffset = wave_type.wave_wsig
        wave = (ctypes.sizeof(wave_type), wave_wsig.offset)
        matrix_type: type[MsimMatrixCandidate] = MsimMatrixCandidate
        capabilities: CFuncPtr = library.msim_accel_capabilities
        capability_bits: int = capabilities()
        if (tuple(aux[AUX_ABI_WAVE_START:AUX_ABI_WAVE_END]) != wave
                or aux[AUX_ABI_MATRIX_CELL] != ctypes.sizeof(matrix_type)
                or capability_bits != EXPECTED_ACCEL_CAPABILITIES):
            raise AccelUnavailable("auxiliary_abi_probe_mismatch", Slot.of(status))
    except TimeoutError:
        raise
    except OSError as error:
        raise AccelUnavailable(f"library_load_failed:{error}", Slot.of(status)) from error
    except ValueError as error:
        raise AccelUnavailable(f"abi_layout_mismatch:{error}", Slot.of(status)) from error
    except Exception as error:
        if isinstance(error, AttributeError):
            raise AccelUnavailable(f"abi_symbol_missing:{error}", Slot.of(status)) from error
        raise


@_bounded_lru_cache(maxsize=MAX_LOADED_LIBRARIES)
def _load_validated_library(path: str, loader: type[ctypes.CDLL]) -> ctypes.CDLL:
    library = loader(path)
    _check_library(library, {"cache_path": path})
    return library


def _map_library(path: str, status: JsonObject) -> ctypes.CDLL:
    try:
        with _LIBRARY_LOCK:
            return _load_validated_library(path, ctypes.CDLL)
    except AccelUnavailable as error:
        raise AccelUnavailable(error.reason, Slot.of(status)) from error


def load_library(status: JsonObject, *, read_only: bool = False) -> ctypes.CDLL:
    """Map under the cache lock, rebuilding a stale path once when writable."""
    path = _cache_path(status)
    if read_only:
        if not path:
            raise AccelUnavailable("library_missing", Slot.of(status))
        try:
            return _map_library(path, status)
        except TimeoutError:
            raise
        except OSError as error:
            raise AccelUnavailable(f"library_load_failed:{error}", Slot.of(status)) from error
    with accel_cache.cache_lock(accel_build.cache_root()):
        current = status
        for attempt in range(2):
            path = _cache_path(current)
            if path:
                try:
                    return _map_library(path, current)
                except TimeoutError:
                    raise
                except OSError as error:
                    if attempt:
                        raise AccelUnavailable(
                            f"library_load_failed:{error}", Slot.of(current)) from error
            elif attempt:
                raise AccelUnavailable("library_missing", Slot.of(current))
            current = _rebuild_for_load(current)
    raise AssertionError("accel_load_retry_exhausted")


@_bounded_lru_cache(maxsize=MAX_LOADED_LIBRARIES)
def _inspect_prebuilt(_key: _AttachKey) -> FrozenJsonMapping:
    status = freeze_json(accel_build.build_accel(check_only=True))
    assert isinstance(status, FrozenJsonMapping)
    return status


@_bounded_lru_cache(maxsize=MAX_LOADED_LIBRARIES)
def _attach_prebuilt(key: _AttachKey) -> Slot[_FrozenAttached]:
    status = _inspect_prebuilt(key)
    if not status.get("library_ready"):
        return EMPTY_SLOT
    return Slot.of((status, load_library(normalize_json_object(status), read_only=True)))


def reset_cached_attach() -> None:
    with _ATTACH_LOCK:
        _inspect_prebuilt.cache_clear()
        _attach_prebuilt.cache_clear()


def load_prebuilt_accel() -> Slot[_Attached]:
    """Process-local attach, then read-only cache inspection and mapping."""
    try:
        with _ATTACH_LOCK:
            entry = _attach_prebuilt(attach_cache_key())
        if not entry.present:
            return EMPTY_SLOT
        status, library = entry.value
        return Slot.of((normalize_json_object(status), library))
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        _LOG.debug("prebuilt_accel_unavailable: %s", exc)
        return EMPTY_SLOT


def toolchain_or_cache_ready() -> bool:
    """True when a validated library is cached or a local C compiler exists."""
    with _ATTACH_LOCK:
        status = _inspect_prebuilt(attach_cache_key())
    return bool(status.get("library_ready") or status.get("toolchain_ready"))


def probe_native_step(path: str, status: JsonObject) -> bool:
    """Verify one task against a discovered library without building or pruning."""
    from math import inf

    from .accel_tables import Arena

    library = ctypes.CDLL(path)
    _check_library(library, status)
    arena = Arena(library)
    try:
        arena.configure((1.0,), (1,), (0,))
        arena.submit(((1, 0, 0, 1, 0, 0.0, 0.0, 0.0, ((0, 1.0, inf, ()),)),))
        now, _, steps, completed, _ = arena.run(0.0, inf, inf, _NATIVE_PROBE_STEP_LIMIT)
        return now == 1.0 and steps > 0 and completed == 1
    finally:
        arena.close()


def load_accel_cdll(status: Slot[JsonObject] = EMPTY_SLOT, *, read_only: bool = False) -> _Attached:
    """Build (unless supplied) and map under one cache lock.

    This is the loader entry point for callers that do not already own a
    status; it removes the standalone ``build_accel`` -> ``CDLL`` window.
    """
    if read_only:
        if status.present:
            return status.value, load_library(status.value, read_only=True)
        entry = load_prebuilt_accel()
        if not entry.present:
            raise AccelUnavailable("library_not_built")
        return entry.value
    with accel_cache.cache_lock(accel_build.cache_root()):
        if status.present:
            current = status.value
        else:
            try:
                current = accel_build.build_accel()
            except TimeoutError:
                raise
            except (OSError, RuntimeError) as error:
                raise AccelUnavailable(f"build_unavailable:{error}") from error
        if not current.get("ok"):
            raise AccelUnavailable(_build_reason(current), Slot.of(current))
        return current, load_library(current)
