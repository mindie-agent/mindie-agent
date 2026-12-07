# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Client-side build/cache lifecycle for the optional C11 engine kernel.

[Role] Discover a real local C compiler, compile the shipped pure C11 sources
  with exact semantic flags, validate the produced library in a bounded
  subprocess, and publish it under an immutable content+generation address.
[Invariants] The wheel ships source only: no build-time native extension, no
  compiler download and no network.  The cache key hashes every shipped source
  byte, the resolved compiler binary/version, platform/pointer-width/endianness
  identity and every semantic flag; the caller's raw ``PATH`` is not an input,
  so every virtualenv resolving the same system compiler shares one artifact.
  A validated library path is never overwritten: each build publishes a fresh
  generation file plus an atomic readiness manifest.  Temporary names are unique
  per process, thread and monotonic tick, and failed publications remove their
  snapshot, temporary and candidate files.  A build failure never tombstones
  the key and never changes simulation semantics.
[Timeouts & Locks] One argv-list subprocess with no shell; compile budget 20 s,
  compiler probe 15 s, ABI validation 15 s.  Cache inspection, hit refresh,
  publication and retention share one cross-process advisory lock file with a
  bounded wait; a hit refreshes its mtime under that lock before pruning, and
  the loader keeps the lock across ``ctypes.CDLL``.  Publication is an atomic
  ``os.link`` into a fresh generation path; an existing library inode is never
  replaced.  Retention is bounded by ``MAX_CACHED_ARTIFACTS`` and evicts
  oldest-first via atomic rename; a mapped Windows library defers eviction
  without failing.
[Side-Effect Policy] Reads the packaged sources and environment; writes and
  prunes only the content-addressed cache directory.  No model, hardware or
  network access.
"""
from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import decode_json_object, encode_json, normalize_json_object

from . import accel_cache
from .accel_abi import ABI_VERSION, PROBE_GOLDEN
from .accel_cache import MAX_CACHED_ARTIFACTS, library_extension

_LOGGER = logging.getLogger(__name__)

SOURCE_NAMES = (
    "_engine_accel.c",
    "_engine_accel_abi.h",
    "_engine_accel_core.h",
    "_engine_accel_coupled.h",
    "_engine_accel_rates.h",
    "_engine_accel_submit.h",
    "_engine_accel_terms.h",
    "_engine_accel_matrix.h",
)
CACHE_SUBDIR = ("mindie", "sim", "engine")
COMPILE_TIMEOUT_SECONDS = 20.0
#: Cold clang/dyld launches can exceed 2 s under load; the probe is bounded but
#: must not flake into ``abi_probe_timeout`` on a busy host.
PROBE_TIMEOUT_SECONDS = 15.0
VALIDATE_TIMEOUT_SECONDS = 15.0
MAX_DIAGNOSTIC_BYTES = 2000
IDENTITY_MARKER_HEX = 16
INVALID_GENERATION = -1
GENERATION_PART = 0
_BASE_FLAGS = (
    "-std=c11", "-O2", "-fPIC", "-fno-fast-math", "-ffp-contract=off",
    "-fno-associative-math", "-fexcess-precision=standard",
)
_MSVC_FLAGS = ("/nologo", "/std:c11", "/O2", "/fp:strict", "/LD")
_MSVC_STEM = "cl"
MAX_BUILD_STATUS_ENTRIES = 32
MAX_COMPILER_IDENTITIES = 32
_MEMO_GENERATION = 0
_MEMO_LOCK = threading.Lock()
#: Retention and locking live in the small coordinator module; these aliases
#: preserve the established private API used by cache tests and diagnostics.
MAX_COMPILER_MARKERS = accel_cache.MAX_COMPILER_MARKERS
STALE_TEMP_SECONDS = accel_cache.STALE_TEMP_SECONDS
_artifact_paths = accel_cache.artifact_paths
_mtime_ns = accel_cache._mtime_ns
_keep_names = accel_cache._keep_names
_discard_path = accel_cache._discard_path
_prune_engine_cache = accel_cache.prune_engine_cache


def source_dir() -> Path:
    return Path(__file__).parent


def source_path() -> Path:
    return source_dir() / SOURCE_NAMES[0]


def source_snapshot() -> tuple[bytes, dict[str, bytes]]:
    """Exact bytes of every shipped source plus the documented digest."""
    digest = hashlib.sha256()
    files: dict[str, bytes] = {}
    for name in SOURCE_NAMES:
        data = (source_dir() / name).read_bytes()
        files[name] = data
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(name.encode())
        digest.update(data)
    return digest.digest(), files


def source_bytes() -> bytes:
    """Digest over every shipped source byte (the cache-key preimage)."""
    return source_snapshot()[0]


def _is_msvc(compiler: str) -> bool:
    return bool(compiler) and Path(compiler).stem.lower() == _MSVC_STEM


def compiler_flags(compiler: str = "") -> list[str]:
    """Exact deterministic flags; never ``-march=native`` or fast-math."""
    if _is_msvc(compiler):
        return list(_MSVC_FLAGS)
    flags = [f for f in _BASE_FLAGS if not (os.name == "nt" and f == "-fPIC")]
    if sys.platform == "darwin":
        flags.extend(("-dynamiclib", "-lm"))
    elif os.name == "nt":
        flags.append("-shared")
    else:
        flags.extend(("-shared", "-lm"))
    return flags


def cache_root() -> Path:
    """``MINDIE_CACHE_HOME`` -> ``MINDIE_DATA_HOME/cache`` -> ``XDG_CACHE_HOME``
    -> ``~/.cache``, under the documented ``mindie/sim/engine`` subpath."""
    base = os.environ.get("MINDIE_CACHE_HOME")
    if not base:
        data = os.environ.get("MINDIE_DATA_HOME")
        if data:
            base = str(Path(data).expanduser() / "cache")
    if not base:
        base = os.environ.get("XDG_CACHE_HOME")
    if not base:
        base = str(Path.home() / ".cache")
    return Path(base).expanduser().joinpath(*CACHE_SUBDIR)


def discover_compiler() -> tuple[Slot[str], str]:
    """Return ``(absolute_compiler, reason)`` using an explicit override first."""
    explicit = os.environ.get("MINDIE_SIM_CC")
    if explicit:
        found = shutil.which(explicit)
        if found is None:
            return EMPTY_SLOT, "compiler_unavailable:configured_override_missing"
        return Slot.of(found), ""
    candidates = ("gcc", "clang", "cc", _MSVC_STEM) if os.name == "nt" else ("cc", "clang", "gcc")
    for candidate in candidates:
        found = shutil.which(candidate)
        if found is not None:
            return Slot.of(found), ""
    return EMPTY_SLOT, "compiler_unavailable:no_c_toolchain"


def _unique_temp(directory: Path, prefix: str, suffix: str) -> Path:
    handle, name = tempfile.mkstemp(
        prefix=f"{prefix}-{os.getpid()}-{threading.get_ident()}-{time.monotonic_ns()}-",
        suffix=suffix, dir=str(directory))
    os.close(handle)
    return Path(name)


def _resolve_compiler(compiler: str) -> str:
    """Resolve a compiler name to the executable that PATH actually selects."""
    found = shutil.which(compiler) or compiler
    try:
        return str(Path(found).resolve())
    except TimeoutError:
        raise
    except OSError:
        return os.path.abspath(found)


def _compiler_context(compiler: str) -> tuple[str, str, str]:
    """Resolved binary, Stat footprint and SDK root for a toolchain identity.

    The caller's ``PATH`` is deliberately absent: distinct virtualenvs or
    benchmark slots that resolve the same system compiler must share one cache
    key.  Only the selected executable and explicit SDK root are inputs.
    """
    resolved = _resolve_compiler(compiler)
    try:
        stat = os.stat(resolved)
        footprint = f"{stat.st_size}:{stat.st_mtime_ns}"
    except TimeoutError:
        raise
    except OSError:
        footprint = "unknown"
    sdkroot = os.environ.get("SDKROOT", "")
    if sdkroot:
        sdkroot = os.path.normpath(os.path.abspath(
            os.path.expanduser(sdkroot)))
    return resolved, footprint, sdkroot


def _compiler_identity(compiler: str, *, persist: bool = False, probe: bool = True) -> str:
    key = (*_compiler_context(compiler), _platform_identity())
    marker_key = hashlib.sha256(
        "|".join(("compiler-identity-v3", *key)).encode()).hexdigest()[:IDENTITY_MARKER_HEX]
    marker = cache_root() / f"compiler-{marker_key}.id"
    try:
        stored = marker.read_text().strip()
    except FileNotFoundError:
        stored = ""
    except TimeoutError:
        raise
    except OSError as error:
        _LOGGER.warning("Compiler identity marker %s could not be read: %s", marker, error)
        stored = ""
    if stored:
        return stored
    if not probe:
        return ""
    identity = _probe_compiler_identity(key)
    if persist:
        temporary = None
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            temporary = _unique_temp(marker.parent, "identity", ".tmp")
            temporary.write_text(identity)
            os.replace(temporary, marker)
            temporary = None
        except TimeoutError:
            raise
        except OSError as error:
            _LOGGER.warning("Compiler identity marker %s could not be written: %s", marker, error)
        finally:
            if temporary is not None:
                _remove_temporary_file(temporary)
    return identity



@_bounded_lru_cache(maxsize=MAX_COMPILER_IDENTITIES)
def _probe_compiler_identity(key: tuple[str, str, str, str]) -> str:
    resolved, footprint, sdkroot, platform_identity = key
    version = "unknown"
    try:
        probe_argv = [resolved] if _is_msvc(resolved) else [resolved, "--version"]
        completed = run_owned(ProcessSpec(tuple(probe_argv), Deadline.from_timeout(PROBE_TIMEOUT_SECONDS)))
        if completed.timed_out:
            raise TimeoutError("accel_compiler_probe_timeout")
        lines = (completed.stdout or completed.stderr).decode(errors="replace").splitlines()
        if lines:
            version = lines[0].strip()[:160]
    except TimeoutError:
        raise
    except OSError:
        version = "unavailable"
    return f"{resolved}|{footprint}|{version}|{sdkroot}|{platform_identity}"


def _platform_identity() -> str:
    return "|".join((
        sys.platform, platform.machine(), str(sys.getsizeof(0)),
        sys.byteorder, library_extension(),
    ))


def cache_digest(source: bytes, compiler: str, flags: list[str],
                 identity: str = "") -> str:
    identity = identity or _compiler_identity(compiler)
    digest = hashlib.sha256()
    for part in (source, identity.encode(), " ".join(flags).encode(),
                 _platform_identity().encode()):
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.hexdigest()


def _bounded_detail(text: str | bytes) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return text[-MAX_DIAGNOSTIC_BYTES:]


def _flag_values(flags: Sequence[str]) -> list[JsonValue]:
    return list(flags)


def _failure(
    reason: str, *, compiler: str = "", identity: str = "", flags: Sequence[str] = (),
    digest: str = "", detail: str = "", check_only: bool = False,
) -> JsonObject:
    return {
        "ok": False, "backend": "python_fallback", "reason": reason,
        "detail": _bounded_detail(detail), "compiler": compiler or JsonNull.NULL,
        "compiler_identity": identity or JsonNull.NULL, "flags": _flag_values(flags),
        "digest": digest or JsonNull.NULL, "cache_path": JsonNull.NULL,
        "cache_hit": False, "check_only": check_only, "abi": 2,
        "toolchain_ready": bool(compiler), "library_ready": False,
    }


_VALIDATE_BODY = (
    "import ctypes,json,sys\n"
    "lib=ctypes.CDLL(sys.argv[1])\n"
    "lib.msim_abi_version.restype=ctypes.c_uint32\n"
    "probe=(ctypes.c_uint64*16)()\n"
    "lib.msim_abi_probe.restype=ctypes.c_int32\n"
    "lib.msim_abi_probe.argtypes=[ctypes.POINTER(ctypes.c_uint64),ctypes.c_size_t]\n"
    "rc=int(lib.msim_abi_probe(probe,16))\n"
    "print(json.dumps({'v':int(lib.msim_abi_version()),'rc':rc,"
    "'cells':[int(x) for x in probe]}))\n"
)


def _validate(path: Path) -> tuple[bool, str]:
    """Bounded out-of-process ABI/load validation before any in-process CDLL."""
    try:
        completed = run_owned(ProcessSpec((sys.executable, "-c", _VALIDATE_BODY, str(path)),
                                          Deadline.from_timeout(VALIDATE_TIMEOUT_SECONDS)))
    except TimeoutError:
        raise
    except OSError as error:
        return False, f"abi_probe_failed:{error}"
    if completed.timed_out:
        raise TimeoutError("accel_abi_probe_timeout")
    if completed.exit_code != 0:
        return False, f"abi_probe_failed:{_bounded_detail(completed.stderr)}"
    try:
        payload = decode_json_object(completed.stdout.strip().splitlines()[-1].decode())
    except (ValueError, IndexError) as error:
        return False, f"abi_probe_invalid:{error}"
    if payload.get("v") != 2 or payload.get("rc") != 0:
        return False, "abi_version_mismatch"
    cells = payload.get("cells")
    if not isinstance(cells, list):
        return False, "abi_probe_invalid"
    if tuple(cells) != PROBE_GOLDEN:
        return False, "abi_probe_mismatch"
    return True, ""


def _manifest_path(destination: Path) -> Path:
    return destination.with_suffix(destination.suffix + ".json")


def _manifest_generation(candidate: Path, digest: str) -> int:
    """Numeric generation from ``<digest>-<generation>.<ext>.json``."""
    prefix = digest + "-"
    if not candidate.name.startswith(prefix):
        return INVALID_GENERATION
    text = candidate.name[len(prefix):].partition(".")[GENERATION_PART]
    try:
        return int(text)
    except ValueError:
        return INVALID_GENERATION


def _read_manifest(digest: str) -> Slot[Path]:
    """Newest valid generation for ``digest``; malformed JSON is ignored.

    Sorting is numeric (generation 10 ahead of 9), never lexicographic, and a
    non-object payload such as ``[1]`` is treated as absent.
    """
    root = cache_root()
    def candidate_order(item: Path) -> tuple[int, str]:
        return _manifest_generation(item, digest), item.name

    candidates = sorted(root.glob(f"{digest}-*.json"), key=candidate_order, reverse=True)
    for candidate in candidates:
        payload = accel_cache.read_manifest_payload(candidate)
        if not payload.present:
            continue
        library = payload.value.get("library")
        if isinstance(library, str) and payload.value.get("digest") == digest:
            path = Path(library)
            if path.is_file():
                return Slot.of(path)
    return EMPTY_SLOT


def _touch_hit(path: Path) -> None:
    """Refresh a hit before pruning so it is never the oldest artifact."""
    accel_cache.touch_artifact(path)


def _remove_temporary_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except TimeoutError:
        raise
    except OSError as error:
        _LOGGER.warning("Accelerator cache temporary file %s could not be removed: %s", path, error)


def _publish(compiler: str, flags: list[str], destination_dir: Path,
             files: dict[str, bytes], digest: str) -> tuple[str, Slot[Path]]:
    """Compile an immutable snapshot and publish it under a fresh generation."""
    snapshot_dir = None
    temporary = None
    manifest_temp = None
    candidate = None
    published = False
    try:
        destination_dir.mkdir(parents=True, exist_ok=True)
        snapshot_dir = Path(tempfile.mkdtemp(
            prefix=f"src-{os.getpid()}-{threading.get_ident()}-",
            dir=str(destination_dir)))
    except TimeoutError:
        raise
    except OSError as error:
        return f"cache_directory_unwritable:{error}", EMPTY_SLOT
    try:
        for name, data in files.items():
            try:
                (snapshot_dir / name).write_bytes(data)
            except TimeoutError:
                raise
            except OSError as error:
                return f"cache_directory_unwritable:{error}", EMPTY_SLOT
        snapshot = snapshot_dir / SOURCE_NAMES[0]
        try:
            temporary = _unique_temp(destination_dir, "build", library_extension())
        except TimeoutError:
            raise
        except OSError as error:
            return f"cache_directory_unwritable:{error}", EMPTY_SLOT
        if _is_msvc(compiler):
            obj_path = snapshot_dir / "accel.obj"
            command = [
                compiler, *flags, str(snapshot),
                f"/Fe:{temporary}", f"/Fo:{obj_path}",
            ]
        else:
            command = [compiler, *flags, "-o", str(temporary), str(snapshot)]
        try:
            completed = run_owned(ProcessSpec(tuple(command), Deadline.from_timeout(COMPILE_TIMEOUT_SECONDS)))
        except TimeoutError:
            raise
        except OSError as error:
            return f"compiler_exec_failed:{error}", EMPTY_SLOT
        if completed.timed_out:
            raise TimeoutError("accel_compile_timeout")
        if completed.exit_code != 0:
            return _bounded_detail(completed.stderr or completed.stdout), EMPTY_SLOT
        valid, reason = _validate(temporary)
        if not valid:
            return reason, EMPTY_SLOT
        # Publication and retention are one metadata mutation: hold the
        # cross-process lock so a concurrent hit cannot observe a library that
        # is about to be pruned and another builder cannot race the manifest.
        with accel_cache.cache_lock(destination_dir):
            for generation in range(100001):
                target = destination_dir / (
                    f"{digest}"
                    f"-{generation}{library_extension()}")
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    continue
                except TimeoutError:
                    raise
                except OSError as error:
                    return f"publication_failed:{error}", EMPTY_SLOT
                candidate = target
                break
            if candidate is None:
                return "cache_generation_exhausted", EMPTY_SLOT
            try:
                os.unlink(temporary)
                temporary = None
            except TimeoutError:
                raise
            except OSError as error:
                return f"publication_failed:{error}", EMPTY_SLOT
            try:
                manifest = _manifest_path(candidate)
                payload = encode_json({"digest": digest, "library": str(candidate)})
                manifest_temp = _unique_temp(destination_dir, "manifest", ".tmp")
                manifest_temp.write_text(payload)
                os.replace(manifest_temp, manifest)
                manifest_temp = None
            except TimeoutError:
                raise
            except OSError as error:
                return f"publication_failed:{error}", EMPTY_SLOT
            published = True
            _prune_engine_cache(destination_dir, keep_key=Slot.of(candidate),
                                max_artifacts=MAX_CACHED_ARTIFACTS)
            return "", Slot.of(candidate)
    finally:
        if snapshot_dir is not None:
            try:
                shutil.rmtree(snapshot_dir)
            except TimeoutError:
                raise
            except OSError as error:
                _LOGGER.warning("Compiler source snapshot %s could not be removed: %s", snapshot_dir, error)
        if temporary is not None:
            _remove_temporary_file(temporary)
        if manifest_temp is not None:
            _remove_temporary_file(manifest_temp)
        if candidate is not None and not published:
            _discard_path(candidate)
            _discard_path(_manifest_path(candidate))


@_bounded_lru_cache(maxsize=MAX_BUILD_STATUS_ENTRIES)
def _ready_status(
    compiler: str, identity: str, flags: tuple[str, ...], digest: str, path: Path,
    *, cache_hit: bool, check_only: bool = False,
) -> FrozenJsonMapping:
    return FrozenJsonMapping({
        "ok": True, "backend": "c_native", "reason": JsonNull.NULL,
        "detail": "", "compiler": compiler, "compiler_identity": identity, "flags": flags,
        "digest": digest, "cache_path": str(path),
        "cache_hit": cache_hit, "check_only": check_only, "abi": ABI_VERSION,
        "toolchain_ready": True, "library_ready": True,
    })


def _publish_negative(path: Path, status: JsonObject) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = _unique_temp(path.parent, "negative", ".tmp")
        temporary.write_text(encode_json(status), encoding="utf-8")
        os.replace(temporary, path)
        temporary = None
    except TimeoutError:
        raise
    except OSError as error:
        _LOGGER.debug("Could not publish accelerator miss %s: %s", path, error)
    finally:
        if temporary is not None:
            _remove_temporary_file(temporary)


def build_accel(*, check_only: bool = False, force: bool = False, read_only: bool = False) -> JsonObject:
    """Compile/validate/load status for client Agents.

    ``check_only`` performs discovery and cache inspection but never invokes a
    compiler and never writes the cache.  ``force`` publishes a *new*
    generation instead of replacing a path that a process may have loaded.
    """
    global _MEMO_GENERATION
    check_only = check_only or read_only
    if force:
        _ready_status.cache_clear()
    try:
        data, files = source_snapshot()
    except TimeoutError:
        raise
    except OSError as error:
        return _failure("source_unavailable", detail=str(error), check_only=check_only)
    compiler = ""
    identity = ""
    try:
        root = cache_root()
        prebuilt = source_dir() / ("_engine_accel" + library_extension())
        if check_only and prebuilt.is_file():
            return {"ok": True, "backend": "c_native", "library_ready": True,
                    "cache_path": str(prebuilt), "cache_hit": False,
                    "check_only": True, "abi": ABI_VERSION}
        discovery, reason = discover_compiler()
        compiler = discovery.value_or("")
        path_digest = hashlib.sha256(os.fsencode(os.environ.get("PATH", ""))).hexdigest()
        signature = (data.hex(), ABI_VERSION, _platform_identity(), compiler_flags(compiler),
                     os.environ.get("MINDIE_SIM_CC"), path_digest,
                     _compiler_context(compiler) if compiler else None, str(source_dir()))
        negative_key = hashlib.sha256(repr(signature).encode()).hexdigest()
        negative = root / f"negative-{negative_key}.json"
        if not force:
            failure = accel_cache.read_manifest_payload(negative)
            if failure.present:
                return {**failure.value, "check_only": check_only}
        if compiler:
            identity = _compiler_identity(compiler, persist=not check_only, probe=not check_only)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        return _failure(
            "cache_unavailable", compiler=compiler, identity=identity,
            flags=compiler_flags(compiler), detail=str(error), check_only=check_only,
        )
    if not compiler:
        status = _failure(reason, check_only=check_only)
        if not check_only:
            _publish_negative(negative, status)
        return status
    flags = compiler_flags(compiler)
    digest_hex = cache_digest(data, compiler, flags, identity) if identity else ""
    try:
        existing = _read_manifest(digest_hex) if digest_hex else EMPTY_SLOT
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        return _failure(
            "cache_unavailable", identity=identity,
            flags=flags, digest=digest_hex, detail=str(error), check_only=check_only,
        )
    if check_only:
        if existing.present:
            return normalize_json_object(_ready_status(
                compiler, identity, tuple(flags), digest_hex, existing.value,
                cache_hit=True, check_only=True,
            ))
        return {
            "ok": True,
            "backend": "python_fallback",
            "reason": "library_not_built",
            "detail": "", "compiler": compiler,
            "compiler_identity": identity or JsonNull.NULL, "flags": _flag_values(flags),
            "digest": digest_hex or JsonNull.NULL,
            "cache_path": JsonNull.NULL,
            "cache_hit": False, "check_only": True, "abi": ABI_VERSION,
            "toolchain_ready": True, "library_ready": False,
        }
    if existing.present and not force:
        # A hit must become the newest entry before retention evicts the
        # oldest; a concurrent publisher cannot delete the hit between here
        # and a caller's ``ctypes.CDLL`` because both hold this same lock.
        with accel_cache.cache_lock(cache_root()):
            existing = _read_manifest(digest_hex)
            if existing.present:
                _touch_hit(existing.value)
                _prune_engine_cache(
                    cache_root(), keep_key=existing,
                    max_artifacts=MAX_CACHED_ARTIFACTS)
                return normalize_json_object(_ready_status(
                    compiler, identity, tuple(flags), digest_hex, existing.value, cache_hit=True,
                ))
    if not digest_hex:
        raise RuntimeError("accel_build_compiler_identity_missing")
    detail, candidate = _publish(compiler, flags, cache_root(), files, digest_hex)
    if not candidate.present:
        status = _failure("compile_failed", compiler=compiler, identity=identity,
                          flags=flags, digest=digest_hex, detail=detail)
        _publish_negative(negative, status)
        return status
    if negative.is_file():
        _remove_temporary_file(negative)
    with _MEMO_LOCK:
        _MEMO_GENERATION += 1
    return normalize_json_object(_ready_status(
        compiler, identity, tuple(flags), digest_hex, candidate.value, cache_hit=False,
    ))


def reset_build_memo() -> None:
    """Drop process memoization (tests that change HOME/cache only)."""
    global _MEMO_GENERATION
    with _MEMO_LOCK:
        _ready_status.cache_clear()
        _probe_compiler_identity.cache_clear()
        _MEMO_GENERATION += 1
