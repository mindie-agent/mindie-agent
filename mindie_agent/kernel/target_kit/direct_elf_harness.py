# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine-agnostic Direct-ELF launcher builder, typed ELF loader, and format-agnostic NPU AB/BA microbench."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import math
import os
import shutil
import statistics
import struct
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindie_agent.contracts.kernel import (
    CANONICAL_SKU_PROFILES,
    KERNEL_CODEC,
    UINT64_MAX,
    BuildPurpose,
    DeviceLoad,
    Dispatch,
    FieldKind,
    InvocationKey,
    LinearityPoint,
    ParameterABI,
    SkuHardwareProfile,
    Worker,
    require_sha256,
    resolve_scaffold_sku,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

if TYPE_CHECKING:
    from mindie_agent.kernel.attribution import ActiveLoadBuffer
    from mindie_agent.kernel.target_kit.overlay_stacker import KernelHitTracker

NATIVE_SOURCE_NAMES: tuple[str, ...] = (
    "acl_graph_elf_launcher.hpp",
    "acl_graph_elf_launcher.cpp",
    "cycle_timer.hpp",
    "sku_constants.hpp",
    "a5_tile_primitives.hpp",
    "schedule_skeletons.hpp",
    "a5_tiling_meta.hpp",
    "a5_cube_coroutine.hpp",
    "a5_resident_scheduler.hpp",
    "a5_epilogue_handoff.hpp",
    "a5_comm_fusion.hpp",
)

_A5_PROFILE = CANONICAL_SKU_PROFILES["Ascend950DT_9582"]
DEFAULT_A5_L2_BYTES: int = _A5_PROFILE.l2_bytes
DEFAULT_A5_HBM_PEAK_GBPS: float = _A5_PROFILE.hbm_peak_gbps
DEFAULT_A5_CUBE_PEAK_TFLOPS: float = _A5_PROFILE.cube_bf16_peak_tflops
_MAX_COLD_RING_BYTES: int = 1536 * 1024 * 1024
_MAX_COLD_RING_SLOTS: int = 16
_OUTPUT_KEYS: frozenset[str] = frozenset({"out", "output", "outputs"})
_MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE: int = -2

_UINT_STRUCT_FMTS: dict[int, str] = {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}
_SINT_STRUCT_FMTS: dict[int, str] = {1: "<b", 2: "<h", 4: "<i", 8: "<q"}
_FLOAT_STRUCT_FMTS: dict[int, str] = {2: "<e", 4: "<f", 8: "<d"}


@dataclass(frozen=True, slots=True)
class HardwareCeilingProfile:
    """Calibrated per-SKU physical ceilings projected from `contracts/kernel.py` SSOT."""

    sku: str
    hbm_peak_gbps: float
    l2_bytes: int
    cube_bf16_peak_tflops: float
    cube_fp8_peak_tflops: float
    aic_count: int
    aiv_count: int
    ub_bytes: int
    l0c_bytes: int
    l1_bytes: int = 0
    l0a_bytes: int = 0
    l0b_bytes: int = 0

    @classmethod
    def from_sku_profile(cls, prof: SkuHardwareProfile) -> HardwareCeilingProfile:
        return cls(
            sku=prof.sku,
            hbm_peak_gbps=prof.hbm_peak_gbps,
            l2_bytes=prof.l2_bytes,
            cube_bf16_peak_tflops=prof.cube_bf16_peak_tflops,
            cube_fp8_peak_tflops=prof.cube_fp8_peak_tflops,
            aic_count=prof.aic_count,
            aiv_count=prof.aiv_count,
            ub_bytes=prof.ub_bytes,
            l0c_bytes=prof.l0c_bytes,
            l1_bytes=prof.l1_bytes,
            l0a_bytes=prof.l0a_bytes,
            l0b_bytes=prof.l0b_bytes,
        )


SKU_HARDWARE_CEILINGS: dict[str, HardwareCeilingProfile] = {
    sku: HardwareCeilingProfile.from_sku_profile(prof)
    for sku, prof in CANONICAL_SKU_PROFILES.items()
}


def resolve_hardware_ceilings(sku: str) -> HardwareCeilingProfile:
    """Resolve calibrated per-SKU hardware ceilings from canonical SKU or family alias."""
    canonical = resolve_scaffold_sku(sku)
    return SKU_HARDWARE_CEILINGS[canonical]


def native_source_dir() -> Path:
    """Return the packaged clean-room Mulan PSL v2 native source directory."""
    return Path(__file__).resolve().parents[1] / "native"


def packaged_native_sources() -> tuple[Path, ...]:
    """Return verified packaged native template paths inside mindie_agent/kernel/native/."""
    root = native_source_dir()
    paths = tuple(root / name for name in NATIVE_SOURCE_NAMES)
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing packaged native kernel sources: {missing}")
    return paths


@dataclass(frozen=True, slots=True)
class LauncherBuildResult:
    library_path: Path
    source_sha256: str
    library_sha256: str
    compiler: str
    cache_hit: bool


def _compiler_fingerprint(resolved_cc: str, cwd: Path, timeout_s: float) -> str:
    """Hash compiler realpath and version banner so launcher cache invalidates on toolchain updates."""
    proc = run_owned(ProcessSpec((resolved_cc, "--version"), Deadline.from_timeout(min(timeout_s, 10.0)), cwd=cwd))
    if proc.exit_code != 0:
        err_text = (
            proc.stderr[-1024:].decode("utf-8", errors="replace")
            if isinstance(proc.stderr, bytes)
            else str(proc.stderr)[-1024:]
        )
        raise RuntimeError(f"compiler version query failed for {resolved_cc} ({proc.exit_code}): {err_text}")
    out_text = (
        proc.stdout.decode("utf-8", errors="replace")
        if isinstance(proc.stdout, bytes)
        else str(proc.stdout)
    )
    err_out = (
        proc.stderr.decode("utf-8", errors="replace")
        if isinstance(proc.stderr, bytes)
        else str(proc.stderr)
    )
    banner = (out_text.strip() or err_out.strip()).splitlines()[:2]
    material = f"{os.path.realpath(resolved_cc)}|{'|'.join(banner)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _native_dependency_digests(native_root: Path) -> tuple[str, str]:
    """Return (launcher_cpp_sha256, combined_source_and_headers_sha256)."""
    source = native_root / "acl_graph_elf_launcher.cpp"
    if not source.is_file():
        raise FileNotFoundError(f"missing packaged launcher source: {source}")
    src_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    hasher = hashlib.sha256()
    hasher.update(f"acl_graph_elf_launcher.cpp:{src_sha}\n".encode("ascii"))
    header_paths = sorted(
        p for p in native_root.iterdir()
        if p.is_file() and p.suffix in {".h", ".hpp"}
    )
    for hdr in header_paths:
        hdr_sha = hashlib.sha256(hdr.read_bytes()).hexdigest()
        hasher.update(f"{hdr.name}:{hdr_sha}\n".encode("ascii"))
    return src_sha, hasher.hexdigest()


def _discover_torch_npu_build_flags() -> tuple[tuple[str, ...], str]:
    """Locate torch and torch_npu headers/libraries for ACLGraph-safe OpCommand queue linkage."""
    torch_spec = importlib.util.find_spec("torch")
    npu_spec = importlib.util.find_spec("torch_npu")
    if torch_spec is None or not torch_spec.origin:
        raise FileNotFoundError("torch package not found; cannot enable torch_npu queue launcher build")
    if npu_spec is None or not npu_spec.origin:
        raise FileNotFoundError("torch_npu package not found; cannot enable torch_npu queue launcher build")

    torch_root = Path(torch_spec.origin).resolve().parent
    npu_root = Path(npu_spec.origin).resolve().parent
    torch_inc = torch_root / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = torch_root / "lib"
    npu_inc = npu_root / "include"
    npu_lib = npu_root / "lib"

    op_cmd_h = npu_inc / "torch_npu" / "csrc" / "framework" / "OpCommand.h"
    npu_stream_h = npu_inc / "torch_npu" / "csrc" / "core" / "npu" / "NPUStream.h"
    required = (torch_inc, torch_lib, npu_inc, npu_lib, op_cmd_h, npu_stream_h)
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing torch/torch_npu C++ build headers or libraries: {missing}")

    import torch

    cxx11_abi = 1 if bool(torch._C._GLIBCXX_USE_CXX11_ABI) else 0

    flags: list[str] = [
        "-DMINDIE_TORCH_NPU_QUEUE=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
        "-I",
        str(torch_inc),
    ]
    if torch_api_inc.is_dir():
        flags.extend(["-I", str(torch_api_inc)])
    flags.extend(["-I", str(npu_inc)])
    acl_third_party = npu_inc / "third_party" / "acl" / "inc"
    if acl_third_party.is_dir():
        flags.extend(["-I", str(acl_third_party)])
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if ascend_home:
        ascend_inc = Path(ascend_home).resolve() / "include"
        if ascend_inc.is_dir():
            flags.extend(["-I", str(ascend_inc)])

    flags.extend([
        "-L",
        str(npu_lib),
        "-L",
        str(torch_lib),
        f"-Wl,-rpath,{npu_lib}",
        f"-Wl,-rpath,{torch_lib}",
        "-ltorch_npu",
        "-lc10",
        "-ltorch_cpu",
    ])
    op_cmd_sha = hashlib.sha256(op_cmd_h.read_bytes()).hexdigest()[:16]
    stream_sha = hashlib.sha256(npu_stream_h.read_bytes()).hexdigest()[:16]
    key_material = f"tq:abi={cxx11_abi}:{torch_root}:{npu_root}:{op_cmd_sha}:{stream_sha}"
    return tuple(flags), hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:12]


def compile_native_launcher(
    output_dir: Path | str,
    *,
    compiler: str = "g++",
    timeout_s: float = 60.0,
    enable_torch_npu_queue: bool = False,
) -> LauncherBuildResult:
    """Compile acl_graph_elf_launcher.cpp on the target host into a cache-keyed shared library."""
    native_root = native_source_dir()
    source = native_root / "acl_graph_elf_launcher.cpp"
    src_sha, deps_sha = _native_dependency_digests(native_root)

    resolved_out = Path(output_dir).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    resolved_cc = shutil.which(compiler)
    if not resolved_cc:
        raise FileNotFoundError(f"C++ compiler not found on target host: {compiler}")

    extra_flags: tuple[str, ...] = ()
    env_tag = "raw"
    if enable_torch_npu_queue:
        extra_flags, env_tag = _discover_torch_npu_build_flags()

    cc_fp = _compiler_fingerprint(resolved_cc, resolved_out, timeout_s)
    cache_material = f"{deps_sha}|{cc_fp}|{env_tag}|{' '.join(extra_flags)}"
    cache_hash = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()[:20]
    prefix = "tq_" if enable_torch_npu_queue else ""

    lib_path = resolved_out / f"libmindie_acl_elf_{prefix}{cache_hash}.so"
    if lib_path.is_file():
        return LauncherBuildResult(
            lib_path, src_sha, hashlib.sha256(lib_path.read_bytes()).hexdigest(), resolved_cc, True,
        )

    stage = resolved_out / f".tmp_{prefix}{cache_hash}_{os.getpid()}_{uuid.uuid4().hex[:12]}.so"
    argv = (
        resolved_cc, "-O2", "-std=c++17", "-shared", "-fPIC",
        "-I", str(native_root),
        str(source),
        *extra_flags,
        "-ldl",
        "-o", str(stage),
    )
    proc = run_owned(ProcessSpec(argv, Deadline.from_timeout(timeout_s), cwd=resolved_out))
    if proc.exit_code != 0 or not stage.is_file():
        stage.unlink(missing_ok=True)
        err_text = (
            proc.stderr[-2048:].decode("utf-8", errors="replace")
            if isinstance(proc.stderr, bytes)
            else str(proc.stderr)[-2048:]
        )
        raise RuntimeError(f"failed to compile native launcher ({proc.exit_code}): {err_text}")
    os.replace(stage, lib_path)
    return LauncherBuildResult(
        lib_path, src_sha, hashlib.sha256(lib_path.read_bytes()).hexdigest(), resolved_cc, False,
    )


class _MindieElfLoadReceipt(ctypes.Structure):
    """Binary-compatible mirror of MindieElfLoadReceipt in acl_graph_elf_launcher.cpp."""

    _fields_ = (
        ("load_rc", ctypes.c_int32),
        ("lookup_rc", ctypes.c_int32),
        ("module_generation", ctypes.c_uint64),
        ("function_generation", ctypes.c_uint64),
        ("func_handle", ctypes.c_void_p),
    )


def _extract_device_pointer(value: Any, field_name: str) -> int:
    """Resolve an integer device pointer or torch.Tensor.data_ptr() cleanly."""
    if type(value) is bool:
        raise TypeError(f"ABI pointer parameter {field_name!r} cannot be a boolean")
    if type(value) is int:
        ptr = value
    else:
        try:
            ptr = int(value.data_ptr())
        except AttributeError as exc:
            raise TypeError(
                f"ABI pointer parameter {field_name!r} expects int or tensor with data_ptr(), got {type(value).__name__}"
            ) from exc
    if not 0 <= ptr <= UINT64_MAX:
        raise ValueError(f"ABI pointer parameter {field_name!r} out of uint64 range: {ptr}")
    return ptr


def pack_abi_args(abi: ParameterABI, values: Mapping[str, object]) -> bytes:
    """Pack named tensor pointers and scalar parameters into an exact LP64 ParameterABI host buffer."""
    expected = {field.name for field in abi.fields}
    supplied = set(values.keys())
    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)
    if missing or extra:
        raise ValueError(f"ABI parameter mismatch: missing={missing}, unexpected={extra}")

    buf = bytearray(abi.size)
    for field in abi.fields:
        val = values[field.name]
        match field.kind:
            case FieldKind.POINTER:
                ptr = _extract_device_pointer(val, field.name)
                struct.pack_into("<Q", buf, field.offset, ptr)
            case FieldKind.UNSIGNED:
                if type(val) is not int:
                    raise TypeError(f"ABI unsigned parameter {field.name!r} requires int, got {type(val).__name__}")
                upper = (1 << (field.size * 8)) - 1
                if not 0 <= val <= upper:
                    raise ValueError(f"ABI unsigned parameter {field.name!r}={val} outside [0, {upper}]")
                struct.pack_into(_UINT_STRUCT_FMTS[field.size], buf, field.offset, val)
            case FieldKind.SIGNED:
                if type(val) is not int:
                    raise TypeError(f"ABI signed parameter {field.name!r} requires int, got {type(val).__name__}")
                lo = -(1 << (field.size * 8 - 1))
                hi = (1 << (field.size * 8 - 1)) - 1
                if not lo <= val <= hi:
                    raise ValueError(f"ABI signed parameter {field.name!r}={val} outside [{lo}, {hi}]")
                struct.pack_into(_SINT_STRUCT_FMTS[field.size], buf, field.offset, val)
            case FieldKind.FLOAT:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError(f"ABI float parameter {field.name!r} requires float, got {type(val).__name__}")
                struct.pack_into(_FLOAT_STRUCT_FMTS[field.size], buf, field.offset, float(val))
    return bytes(buf)


def _resolve_abi(abi: ParameterABI | Path | str) -> ParameterABI:
    match abi:
        case ParameterABI():
            return abi
        case Path() | str():
            abi_path = Path(abi).resolve()
            if not abi_path.is_file():
                raise FileNotFoundError(f"ParameterABI wire file not found: {abi_path}")
            loaded = KERNEL_CODEC.loads(abi_path.read_bytes(), expect=ParameterABI)
            if not isinstance(loaded, ParameterABI):
                raise TypeError(f"expected ParameterABI in {abi_path}")
            return loaded
        case _:
            raise TypeError(f"abi must be ParameterABI or path to abi.json, got {type(abi).__name__}")


def measure_elf_bytes_sha256(elf_path: Path | str) -> tuple[str, int]:
    """Read actual ELF bytes from disk and return `(sha256_hex, size_bytes)`."""
    resolved = Path(elf_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Direct-ELF binary not found: {resolved}")
    hasher = hashlib.sha256()
    size = 0
    with resolved.open("rb") as fp:
        while chunk := fp.read(1 << 20):
            hasher.update(chunk)
            size += len(chunk)
    if size <= 0:
        raise ValueError(f"Direct-ELF binary is empty: {resolved}")
    digest = hasher.hexdigest()
    require_sha256(digest)
    return digest, size


@dataclass(frozen=True, slots=True)
class ElfLoadEvidence:
    """Measured runtime Direct-ELF load evidence bound to actual loaded bytes and generations."""

    elf_path: str
    entry: str
    loaded_elf_sha256: str
    elf_size_bytes: int
    abi_sha256: str
    module_generation: int
    function_generation: int
    load_rc: int
    lookup_rc: int
    loaded_ns: int
    unloaded_ns: int | None = None
    worker: Worker | None = None

    def __post_init__(self) -> None:
        require_sha256(self.loaded_elf_sha256)
        require_sha256(self.abi_sha256)
        if type(self.elf_size_bytes) is not int or self.elf_size_bytes <= 0:
            raise ValueError("elf_size_bytes must be a positive integer")

    def to_device_load(
        self,
        worker: Worker | None = None,
        *,
        unloaded_ns: int | None = None,
    ) -> DeviceLoad:
        target_worker = worker if worker is not None else self.worker
        if target_worker is None:
            raise ValueError("worker is required to materialize DeviceLoad")
        closed_ns = unloaded_ns if unloaded_ns is not None else self.unloaded_ns
        if closed_ns is None:
            raise ValueError("unloaded_ns is required to materialize a closed DeviceLoad")
        return DeviceLoad(
            worker=target_worker,
            entry=self.entry,
            device_sha256=self.loaded_elf_sha256,
            abi_sha256=self.abi_sha256,
            module_generation=self.module_generation,
            function_generation=self.function_generation,
            load_rc=self.load_rc,
            lookup_rc=self.lookup_rc,
            loaded_ns=self.loaded_ns,
            unloaded_ns=closed_ns,
        )


@dataclass(frozen=True, slots=True)
class ElfSubmissionEvent:
    """One measured device submission event propagating real loaded ELF SHA-256 and generations."""

    entry: str
    loaded_elf_sha256: str
    abi_sha256: str
    module_generation: int
    function_generation: int
    block_dim: int
    start_ns: int
    end_ns: int
    in_graph_capture: bool = False
    stream_id: int = 0
    task_id: int = 0
    invocation_key: InvocationKey | None = None

    def __post_init__(self) -> None:
        require_sha256(self.loaded_elf_sha256)
        require_sha256(self.abi_sha256)
        if type(self.end_ns) is not int or type(self.start_ns) is not int or self.end_ns <= self.start_ns:
            raise ValueError("ElfSubmissionEvent requires start_ns < end_ns")

    def to_dispatch(self, key: InvocationKey | None = None) -> Dispatch:
        target_key = key if key is not None else self.invocation_key
        if target_key is None:
            raise ValueError("invocation_key is required to materialize Dispatch")
        return Dispatch(
            key=target_key,
            module_generation=self.module_generation,
            function_generation=self.function_generation,
            stream_id=self.stream_id,
            task_id=self.task_id,
            start_ns=self.start_ns,
            end_ns=self.end_ns,
        )

    def to_receipt_dict(self) -> dict[str, object]:
        return {
            "entry": self.entry,
            "loaded_artifact_sha256": self.loaded_elf_sha256,
            "abi_sha256": self.abi_sha256,
            "module_generation": self.module_generation,
            "function_generation": self.function_generation,
            "block_dim": self.block_dim,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "in_graph_capture": self.in_graph_capture,
            "stream_id": self.stream_id,
            "task_id": self.task_id,
        }


class LoadedElfKernel:
    """Typed target-side Direct-ELF callable backed by libmindie_acl_elf and ParameterABI."""

    __slots__ = (
        "_abi",
        "_active_load_buffer",
        "_block_dim",
        "_closed",
        "_elf_path",
        "_elf_size_bytes",
        "_entry",
        "_func_handle",
        "_function_generation",
        "_hit_tracker",
        "_kernel_id",
        "_launcher_path",
        "_lib",
        "_load_rc",
        "_loaded_elf_sha256",
        "_loaded_ns",
        "_lookup_rc",
        "_module_generation",
        "_submission_events",
        "_unloaded_ns",
        "_use_torch_npu_queue",
        "_worker",
    )

    def __init__(
        self,
        *,
        elf_path: Path,
        entry: str,
        abi: ParameterABI,
        launcher_path: Path,
        lib: ctypes.CDLL,
        func_handle: int,
        module_generation: int,
        function_generation: int,
        block_dim: int,
        use_torch_npu_queue: bool,
        loaded_elf_sha256: str | None = None,
        elf_size_bytes: int | None = None,
        load_rc: int = 0,
        lookup_rc: int = 0,
        loaded_ns: int | None = None,
        worker: Worker | None = None,
        kernel_id: str | None = None,
        hit_tracker: KernelHitTracker | None = None,
        active_load_buffer: ActiveLoadBuffer | None = None,
    ) -> None:
        self._elf_path = elf_path
        self._entry = entry
        self._abi = abi
        self._launcher_path = launcher_path
        self._lib = lib
        self._func_handle = func_handle
        self._module_generation = module_generation
        self._function_generation = function_generation
        self._block_dim = block_dim
        self._use_torch_npu_queue = use_torch_npu_queue
        if loaded_elf_sha256 is None or elf_size_bytes is None:
            measured_sha, measured_size = measure_elf_bytes_sha256(elf_path)
            self._loaded_elf_sha256 = measured_sha
            self._elf_size_bytes = measured_size
        else:
            require_sha256(loaded_elf_sha256)
            self._loaded_elf_sha256 = loaded_elf_sha256
            self._elf_size_bytes = elf_size_bytes
        self._load_rc = load_rc
        self._lookup_rc = lookup_rc
        self._loaded_ns = time.monotonic_ns() if loaded_ns is None else loaded_ns
        self._unloaded_ns: int | None = None
        self._worker = worker
        self._kernel_id = kernel_id or entry
        self._hit_tracker = hit_tracker
        self._active_load_buffer = active_load_buffer
        self._submission_events: list[ElfSubmissionEvent] = []
        self._closed = False
        if self._active_load_buffer is not None and self._worker is not None:
            self._active_load_buffer.record_load(
                self._worker,
                logical_entry=self._kernel_id,
                physical_entry=self._entry,
                device_sha256=self._loaded_elf_sha256,
                abi_sha256=self._abi.digest,
                module_generation=self._module_generation,
                function_generation=self._function_generation,
                load_rc=self._load_rc,
                lookup_rc=self._lookup_rc,
                loaded_ns=self._loaded_ns,
            )

    @property
    def elf_path(self) -> Path:
        return self._elf_path

    @property
    def entry(self) -> str:
        return self._entry

    @property
    def abi(self) -> ParameterABI:
        return self._abi

    @property
    def launcher_path(self) -> Path:
        return self._launcher_path

    @property
    def block_dim(self) -> int:
        return self._block_dim

    @property
    def module_generation(self) -> int:
        return self._module_generation

    @property
    def function_generation(self) -> int:
        return self._function_generation

    @property
    def loaded_elf_sha256(self) -> str:
        return self._loaded_elf_sha256

    @property
    def elf_size_bytes(self) -> int:
        return self._elf_size_bytes

    @property
    def loaded_ns(self) -> int:
        return self._loaded_ns

    @property
    def unloaded_ns(self) -> int | None:
        return self._unloaded_ns

    @property
    def submission_events(self) -> tuple[ElfSubmissionEvent, ...]:
        return tuple(self._submission_events)

    def load_evidence(self) -> ElfLoadEvidence:
        return ElfLoadEvidence(
            elf_path=str(self._elf_path),
            entry=self._entry,
            loaded_elf_sha256=self._loaded_elf_sha256,
            elf_size_bytes=self._elf_size_bytes,
            abi_sha256=self._abi.digest,
            module_generation=self._module_generation,
            function_generation=self._function_generation,
            load_rc=self._load_rc,
            lookup_rc=self._lookup_rc,
            loaded_ns=self._loaded_ns,
            unloaded_ns=self._unloaded_ns,
            worker=self._worker,
        )

    @property
    def use_torch_npu_queue(self) -> bool:
        return self._use_torch_npu_queue

    @property
    def closed(self) -> bool:
        return self._closed

    def pack_args(self, *args: object, **kwargs: object) -> bytes:
        """Bind positional (in ABI field order) and keyword parameters and pack into host bytes."""
        if len(args) > len(self._abi.fields):
            raise TypeError(
                f"{self._entry} expects at most {len(self._abi.fields)} positional argument(s), got {len(args)}"
            )
        bound: dict[str, object] = {}
        for field, val in zip(self._abi.fields[:len(args)], args, strict=True):
            bound[field.name] = val
        for key, val in kwargs.items():
            if key in bound:
                raise TypeError(f"{self._entry} got multiple values for ABI parameter {key!r}")
            bound[key] = val
        return pack_abi_args(self._abi, bound)

    def _record_submission(
        self,
        *,
        block_dim: int,
        start_ns: int,
        end_ns: int,
        in_graph_capture: bool = False,
        stream_id: int = 0,
        task_id: int = 0,
        invocation_key: InvocationKey | None = None,
        shape: tuple[int, ...] = (),
        bucket: int | None = None,
    ) -> ElfSubmissionEvent:
        event = ElfSubmissionEvent(
            entry=self._entry,
            loaded_elf_sha256=self._loaded_elf_sha256,
            abi_sha256=self._abi.digest,
            module_generation=self._module_generation,
            function_generation=self._function_generation,
            block_dim=block_dim,
            start_ns=start_ns,
            end_ns=max(start_ns + 1, end_ns),
            in_graph_capture=in_graph_capture,
            stream_id=stream_id,
            task_id=task_id,
            invocation_key=invocation_key,
        )
        self._submission_events.append(event)
        if self._hit_tracker is not None:
            self._hit_tracker.record(
                self._kernel_id,
                shape=shape,
                backend="direct_elf",
                phase="graph_capture" if in_graph_capture else "runtime_exec",
                loaded_artifact_sha256=self._loaded_elf_sha256,
                entry=self._entry,
                abi_sha256=self._abi.digest,
                module_generation=self._module_generation,
                function_generation=self._function_generation,
                bucket=bucket if bucket is not None else (invocation_key.bucket if invocation_key is not None else None),
                submission_event=event.to_receipt_dict(),
            )
        return event

    def _dispatch_packed(
        self,
        packed: bytes,
        *,
        block_dim: int,
        acl_stream: int | None,
        op_name: str | None,
        replicated_shards: int,
        shard_stride: int,
        in_graph_capture: bool = False,
        invocation_key: InvocationKey | None = None,
        shape: tuple[int, ...] = (),
        bucket: int | None = None,
    ) -> int:
        if self._closed:
            raise RuntimeError(f"cannot launch unloaded Direct-ELF kernel {self._entry!r}")
        if type(block_dim) is not int or block_dim < 1:
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")
        if type(replicated_shards) is not int or replicated_shards < 0:
            raise ValueError(f"replicated_shards must be a non-negative integer, got {replicated_shards!r}")
        if type(shard_stride) is not int or shard_stride < 0:
            raise ValueError(f"shard_stride must be a non-negative integer, got {shard_stride!r}")

        start_ns = time.monotonic_ns()
        buf = ctypes.create_string_buffer(packed, len(packed))
        func_ptr = ctypes.c_void_p(self._func_handle)
        mod_gen = ctypes.c_uint64(self._module_generation)
        if self._use_torch_npu_queue and acl_stream is None:
            name_bytes = (op_name or self._entry).encode("utf-8")
            if replicated_shards > 0:
                rc = int(self._lib.mindie_elf_launch_replicated_torch_npu_checked(
                    func_ptr, mod_gen, block_dim, buf, len(packed), replicated_shards, shard_stride, name_bytes,
                ))
            else:
                rc = int(self._lib.mindie_elf_launch_torch_npu_checked(
                    func_ptr, mod_gen, block_dim, buf, len(packed), name_bytes,
                ))
        else:
            stream_ptr = ctypes.c_void_p(0 if acl_stream is None else int(acl_stream))
            if replicated_shards > 0:
                rc = int(self._lib.mindie_elf_launch_replicated_checked(
                    func_ptr, mod_gen, block_dim, buf, len(packed), replicated_shards, shard_stride, stream_ptr,
                ))
            else:
                rc = int(self._lib.mindie_elf_launch_checked(
                    func_ptr, mod_gen, block_dim, buf, len(packed), stream_ptr,
                ))
        end_ns = time.monotonic_ns()
        if rc != 0:
            raise RuntimeError(
                f"Direct-ELF launch failed for entry {self._entry!r} "
                f"(mod_gen={self._module_generation}, rc={rc})"
            )
        self._record_submission(
            block_dim=block_dim,
            start_ns=start_ns,
            end_ns=end_ns,
            in_graph_capture=in_graph_capture,
            stream_id=0 if acl_stream is None else int(acl_stream),
            invocation_key=invocation_key,
            shape=shape,
            bucket=bucket,
        )
        return 0

    def launch(
        self,
        *args: object,
        block_dim: int | None = None,
        acl_stream: int | None = None,
        op_name: str | None = None,
        replicated_shards: int = 0,
        shard_stride: int = 0,
        in_graph_capture: bool = False,
        invocation_key: InvocationKey | None = None,
        shape: tuple[int, ...] = (),
        bucket: int | None = None,
        **kwargs: object,
    ) -> int:
        """Pack ABI arguments and dispatch the loaded Direct-ELF entry onto the active stream."""
        packed = self.pack_args(*args, **kwargs)
        return self._dispatch_packed(
            packed,
            block_dim=self._block_dim if block_dim is None else block_dim,
            acl_stream=acl_stream,
            op_name=op_name,
            replicated_shards=replicated_shards,
            shard_stride=shard_stride,
            in_graph_capture=in_graph_capture,
            invocation_key=invocation_key,
            shape=shape,
            bucket=bucket,
        )

    def __call__(self, *args: object, **kwargs: object) -> None:
        """Invoke with default block_dim so any ABI field names (even 'block_dim') pass cleanly."""
        packed = self.pack_args(*args, **kwargs)
        self._dispatch_packed(
            packed,
            block_dim=self._block_dim,
            acl_stream=None,
            op_name=None,
            replicated_shards=0,
            shard_stride=0,
        )

    def close(self) -> int:
        """Unload the device module generation once and mark this handle closed."""
        if self._closed:
            return 0
        self._closed = True
        rc = int(self._lib.mindie_elf_unload(ctypes.c_uint64(self._module_generation)))
        self._unloaded_ns = max(self._loaded_ns + 1, time.monotonic_ns())
        if rc != 0:
            raise RuntimeError(
                f"mindie_elf_unload failed for entry {self._entry!r} "
                f"(mod_gen={self._module_generation}, rc={rc})"
            )
        if self._active_load_buffer is not None and self._worker is not None:
            self._active_load_buffer.record_unload(self._worker, self._module_generation, self._unloaded_ns)
        return 0

    def __enter__(self) -> LoadedElfKernel:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _bind_launcher_ctypes(lib: ctypes.CDLL, *, require_torch_npu_queue: bool) -> None:
    lib.mindie_elf_runtime_available.argtypes = ()
    lib.mindie_elf_runtime_available.restype = ctypes.c_int32
    lib.mindie_elf_torch_npu_queue_available.argtypes = ()
    lib.mindie_elf_torch_npu_queue_available.restype = ctypes.c_int32
    lib.mindie_elf_load_entry.argtypes = (
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_MindieElfLoadReceipt),
    )
    lib.mindie_elf_load_entry.restype = ctypes.c_int32
    lib.mindie_elf_load_from_data.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_MindieElfLoadReceipt),
    )
    lib.mindie_elf_load_from_data.restype = ctypes.c_int32
    lib.mindie_elf_launch_checked.argtypes = (
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    )
    lib.mindie_elf_launch_checked.restype = ctypes.c_int32
    lib.mindie_elf_launch_replicated_checked.argtypes = (
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p,
    )
    lib.mindie_elf_launch_replicated_checked.restype = ctypes.c_int32
    lib.mindie_elf_unload.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_unload.restype = ctypes.c_int32

    if require_torch_npu_queue:
        if int(lib.mindie_elf_torch_npu_queue_available()) != 1:
            raise RuntimeError(
                "loaded launcher library was compiled without MINDIE_TORCH_NPU_QUEUE=1; "
                "recompile with enable_torch_npu_queue=True or pass enable_torch_npu_queue=False"
            )
        lib.mindie_elf_launch_torch_npu_checked.argtypes = (
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p,
        )
        lib.mindie_elf_launch_torch_npu_checked.restype = ctypes.c_int32
        lib.mindie_elf_launch_replicated_torch_npu_checked.argtypes = (
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_size_t, ctypes.c_char_p,
        )
        lib.mindie_elf_launch_replicated_torch_npu_checked.restype = ctypes.c_int32


def load_direct_elf_kernel(
    elf_path: Path | str,
    entry: str,
    abi: ParameterABI | Path | str,
    *,
    launcher_so: Path | str | None = None,
    build_dir: Path | str | None = None,
    block_dim: int = 1,
    enable_torch_npu_queue: bool = True,
    compiler: str = "g++",
    timeout_s: float = 60.0,
    worker: Worker | None = None,
    kernel_id: str | None = None,
    hit_tracker: KernelHitTracker | None = None,
    active_load_buffer: ActiveLoadBuffer | None = None,
) -> LoadedElfKernel:
    """Load a linked Direct-ELF entry into a typed, context-managed Python callable."""
    resolved_elf = Path(elf_path).resolve()
    if not resolved_elf.is_file():
        raise FileNotFoundError(f"Direct-ELF binary not found: {resolved_elf}")
    if type(entry) is not str or not entry.strip():
        raise ValueError("entry must be a non-empty kernel symbol name")
    if type(block_dim) is not int or block_dim < 1:
        raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")
    abi_obj = _resolve_abi(abi)

    if launcher_so is not None:
        lib_path = Path(launcher_so).resolve()
        if not lib_path.is_file():
            raise FileNotFoundError(f"native launcher shared library not found: {lib_path}")
    else:
        cache_dir = Path(build_dir).resolve() if build_dir is not None else (resolved_elf.parent / ".mindie_launcher")
        built = compile_native_launcher(
            cache_dir,
            compiler=compiler,
            timeout_s=timeout_s,
            enable_torch_npu_queue=enable_torch_npu_queue,
        )
        lib_path = built.library_path

    lib = ctypes.CDLL(str(lib_path))
    _bind_launcher_ctypes(lib, require_torch_npu_queue=enable_torch_npu_queue)
    if int(lib.mindie_elf_runtime_available()) != 1:
        raise RuntimeError(
            "AscendCL runtime (libascendcl.so with Direct-ELF symbols) is unavailable in this process"
        )

    elf_bytes = resolved_elf.read_bytes()
    if not elf_bytes:
        raise ValueError(f"Direct-ELF binary is empty: {resolved_elf}")
    measured_elf_sha256 = hashlib.sha256(elf_bytes).hexdigest()
    measured_elf_size = len(elf_bytes)
    elf_buf = ctypes.create_string_buffer(elf_bytes, measured_elf_size)
    entry_bytes = entry.strip().encode("utf-8")
    abi_bytes = abi_obj.digest.encode("ascii")

    loaded_ns = time.monotonic_ns()
    receipt = _MindieElfLoadReceipt()
    rc = int(lib.mindie_elf_load_from_data(
        ctypes.cast(elf_buf, ctypes.c_void_p),
        measured_elf_size,
        entry_bytes,
        abi_bytes,
        ctypes.byref(receipt),
    ))
    if rc == _MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE and int(receipt.load_rc) == _MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE:
        receipt = _MindieElfLoadReceipt()
        rc = int(lib.mindie_elf_load_entry(
            str(resolved_elf).encode("utf-8"),
            entry_bytes,
            abi_bytes,
            ctypes.byref(receipt),
        ))
        if rc == 0 and receipt.func_handle:
            try:
                post_sha, post_size = measure_elf_bytes_sha256(resolved_elf)
            except BaseException:
                lib.mindie_elf_unload(ctypes.c_uint64(int(receipt.module_generation)))
                raise
            if post_sha != measured_elf_sha256 or post_size != measured_elf_size:
                lib.mindie_elf_unload(ctypes.c_uint64(int(receipt.module_generation)))
                raise RuntimeError(
                    f"Direct-ELF TOCTOU detected while loading {resolved_elf}: "
                    f"pre-load sha256={measured_elf_sha256} ({measured_elf_size}B) != "
                    f"post-load sha256={post_sha} ({post_size}B); "
                    f"unloaded generation {int(receipt.module_generation)}"
                )
    if rc != 0 or not receipt.func_handle:
        raise RuntimeError(
            f"failed to load Direct-ELF entry {entry!r} from {resolved_elf}: "
            f"rc={rc}, load_rc={receipt.load_rc}, lookup_rc={receipt.lookup_rc}"
        )

    return LoadedElfKernel(
        elf_path=resolved_elf,
        entry=entry.strip(),
        abi=abi_obj,
        launcher_path=lib_path,
        lib=lib,
        func_handle=int(receipt.func_handle),
        module_generation=int(receipt.module_generation),
        function_generation=int(receipt.function_generation),
        block_dim=block_dim,
        use_torch_npu_queue=enable_torch_npu_queue,
        loaded_elf_sha256=measured_elf_sha256,
        elf_size_bytes=measured_elf_size,
        load_rc=int(receipt.load_rc),
        lookup_rc=int(receipt.lookup_rc),
        loaded_ns=loaded_ns,
        worker=worker,
        kernel_id=kernel_id,
        hit_tracker=hit_tracker,
        active_load_buffer=active_load_buffer,
    )


def _require_npu_runtime() -> tuple[Any, Any]:
    """Lazily import torch and torch_npu only inside NPU-execution entrypoints."""
    import torch
    import torch_npu

    npu_backend: Any = vars(torch).get("npu")
    if npu_backend is None or not bool(npu_backend.is_available()):
        raise RuntimeError("Ascend NPU device is not available in current torch_npu runtime")
    return torch, torch_npu


def _try_acl_l2_flush() -> tuple[bool, int | None, str | None]:
    """Attempt native AscendCL L2 cache flush via libascendcl.so without hardcoding SDK headers."""
    try:
        lib = ctypes.CDLL("libascendcl.so")
    except TimeoutError:
        raise
    except OSError as exc:
        return False, None, f"libascendcl.so unavailable: {exc}"
    try:
        fn = lib.aclrtDeviceL2CacheFlush
    except AttributeError:
        return False, None, "aclrtDeviceL2CacheFlush symbol not exported"
    fn.argtypes = (ctypes.c_void_p,)
    fn.restype = ctypes.c_int32
    rc = int(fn(None))
    if rc != 0:
        return False, rc, f"aclrtDeviceL2CacheFlush returned {rc}"
    return True, 0, None


def _evict_l2_cache(
    torch_mod: Any,
    eviction_pair: tuple[Any, Any] | None,
    *,
    use_acl_flush: bool = True,
    sync_after: bool = False,
) -> tuple[bool, int | None]:
    """Evict device L2 cache outside timed brackets via ACL flush and/or 3x L2 async streaming copy."""
    flushed = False
    acl_rc: int | None = None
    if use_acl_flush:
        ok, acl_rc, _err = _try_acl_l2_flush()
        flushed = ok
    if eviction_pair is not None:
        src, dst = eviction_pair
        dst.copy_(src)
        flushed = True
    if sync_after:
        torch_mod.npu.synchronize()
    return flushed, acl_rc


def _make_l2_eviction_pair(torch_mod: Any, l2_bytes: int) -> tuple[Any, Any]:
    """Allocate a pair of NPU uint8 buffers whose copy traffic exceeds 3x L2 capacity."""
    half_bytes = max(32 * 1024 * 1024, (3 * l2_bytes) // 2)
    src = torch_mod.ones(half_bytes, device="npu", dtype=torch_mod.uint8)
    dst = torch_mod.empty_like(src)
    return src, dst


def _invoke_with_inputs(fn: Callable[..., Any], inputs: Any) -> Any:
    """Invoke a benchmark target regardless of whether setup_inputs_fn returns dict, tuple, or tensor."""
    match inputs:
        case None:
            return fn()
        case Mapping():
            return fn(**inputs)
        case tuple() | list():
            return fn(*inputs)
        case _:
            return fn(inputs)


def _iter_tensors(obj: Any, torch_mod: Any) -> list[Any]:
    """Recursively collect all torch.Tensor instances from an arbitrary container in deterministic order."""
    if isinstance(obj, torch_mod.Tensor):
        return [obj]
    match obj:
        case Mapping():
            out: list[Any] = []
            for k in sorted(obj.keys(), key=str):
                out.extend(_iter_tensors(obj[k], torch_mod))
            return out
        case tuple() | list():
            out = []
            for item in obj:
                out.extend(_iter_tensors(item, torch_mod))
            return out
        case _:
            return []


def _iter_non_output_tensors(inputs: Any, torch_mod: Any) -> list[Any]:
    """Collect input tensors excluding explicit top-level out/output/outputs entries."""
    if isinstance(inputs, Mapping):
        out: list[Any] = []
        for k in sorted(inputs.keys(), key=str):
            if k not in _OUTPUT_KEYS:
                out.extend(_iter_tensors(inputs[k], torch_mod))
        return out
    return _iter_tensors(inputs, torch_mod)


def _iter_explicit_output_tensors(inputs: Any, torch_mod: Any) -> list[Any]:
    """Collect explicit pre-allocated output tensors under top-level out/output/outputs keys."""
    if not isinstance(inputs, Mapping):
        return []
    out: list[Any] = []
    for key in ("out", "output", "outputs"):
        if key in inputs:
            out.extend(_iter_tensors(inputs[key], torch_mod))
    return out


def _tensor_byte_interval(tensor: Any) -> tuple[int, int] | None:
    """Return half-open [start, end) device byte span reachable by tensor, or None if empty."""
    if int(tensor.numel()) == 0:
        return None
    elem = int(tensor.element_size())
    storage = tensor.untyped_storage()
    base = int(storage.data_ptr())
    start = base + int(tensor.storage_offset()) * elem
    span = elem
    for dim_size, dim_stride in zip(tensor.shape, tensor.stride(), strict=True):
        if int(dim_size) > 1:
            span += (int(dim_size) - 1) * int(dim_stride) * elem
    return start, start + span


def _tensors_alias(a: Any, b: Any) -> bool:
    """Return True if two tensors on the same device have overlapping reachable byte spans."""
    if str(a.device) != str(b.device):
        return False
    ia = _tensor_byte_interval(a)
    ib = _tensor_byte_interval(b)
    if ia is None or ib is None:
        return False
    return ia[0] < ib[1] and ib[0] < ia[1]


def _clone_storage(storage: Any, device: Any, torch_mod: Any) -> Any:
    """Clone one backing UntypedStorage on CPU or NPU preserving every byte."""
    nbytes = int(storage.nbytes())
    if nbytes == 0:
        return torch_mod.empty(0, dtype=torch_mod.uint8, device=device).untyped_storage()
    with torch_mod.no_grad():
        src_view = torch_mod.empty(0, dtype=torch_mod.uint8, device=device).set_(storage, 0, (nbytes,), (1,))
        dst_flat = torch_mod.empty(nbytes, dtype=torch_mod.uint8, device=device)
        dst_flat.copy_(src_view)
        return dst_flat.untyped_storage()


def _clone_tensor_with_map(tensor: Any, torch_mod: Any, storage_map: dict[tuple[str, int, int], Any]) -> Any:
    """Clone a tensor's backing storage once per alias group and reconstruct exact view layout."""
    storage = tensor.untyped_storage()
    key = (str(tensor.device), int(storage.data_ptr()), int(storage.nbytes()))
    cloned_storage = storage_map.get(key)
    if cloned_storage is None:
        cloned_storage = _clone_storage(storage, tensor.device, torch_mod)
        storage_map[key] = cloned_storage
    with torch_mod.no_grad():
        view = torch_mod.empty(0, dtype=tensor.dtype, device=tensor.device)
        view.set_(cloned_storage, int(tensor.storage_offset()), tuple(tensor.shape), tuple(tensor.stride()))
        return view


def _clone_tensor_preserve_layout(tensor: Any, torch_mod: Any) -> Any:
    """Clone one tensor preserving its exact shape, stride, and storage_offset."""
    return _clone_tensor_with_map(tensor, torch_mod, {})


def _clone_container(obj: Any, torch_mod: Any) -> Any:
    """Deep-clone every torch.Tensor preserving exact physical strides, offsets, and alias groups."""
    storage_map: dict[tuple[str, int, int], Any] = {}

    def _walk(item: Any) -> Any:
        if isinstance(item, torch_mod.Tensor):
            return _clone_tensor_with_map(item, torch_mod, storage_map)
        match item:
            case dict():
                return {k: _walk(v) for k, v in item.items()}
            case tuple():
                return tuple(_walk(v) for v in item)
            case list():
                return [_walk(v) for v in item]
            case _:
                return item

    return _walk(obj)


def _unique_writable_view(tensor: Any) -> Any:
    """Slice broadcast (stride==0, size>1) dimensions to index 0 for safe in-place updates."""
    if tensor.ndim == 0 or not any(
        int(s) > 1 and int(st) == 0 for s, st in zip(tensor.shape, tensor.stride(), strict=True)
    ):
        return tensor
    slices = tuple(
        0 if (int(s) > 1 and int(st) == 0) else slice(None)
        for s, st in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return tensor[slices]


def _copy_container_inplace(dst: Any, src: Any, torch_mod: Any) -> None:
    """Copy tensor contents in-place into fixed-address graph input buffers preserving strides."""
    if isinstance(dst, torch_mod.Tensor) and isinstance(src, torch_mod.Tensor):
        with torch_mod.no_grad():
            _unique_writable_view(dst).copy_(_unique_writable_view(src))
        return
    match (dst, src):
        case (Mapping(), Mapping()):
            for k in dst:
                _copy_container_inplace(dst[k], src[k], torch_mod)
        case (tuple() | list(), tuple() | list()):
            for d_item, s_item in zip(dst, src, strict=True):
                _copy_container_inplace(d_item, s_item, torch_mod)


def _perturb_container(obj: Any, torch_mod: Any) -> Any:
    """Create a deterministically distinct input snapshot while preserving exact strides and alias groups."""
    cloned = _clone_container(obj, torch_mod)
    seen_views: set[tuple[str, int, int, tuple[int, ...], tuple[int, ...]]] = set()

    def _perturb_inplace(item: Any, *, skip_output: bool) -> None:
        if isinstance(item, torch_mod.Tensor):
            if skip_output or int(item.numel()) == 0:
                return
            view_key = (
                str(item.device),
                int(item.untyped_storage().data_ptr()),
                int(item.storage_offset()),
                tuple(item.shape),
                tuple(item.stride()),
            )
            if view_key in seen_views:
                return
            seen_views.add(view_key)
            writable = _unique_writable_view(item)
            with torch_mod.no_grad():
                if writable.is_floating_point() and int(writable.element_size()) >= 2:
                    writable.mul_(0.75).add_(0.125)
                elif writable.dtype == torch_mod.bool:
                    writable.logical_not_()
            return
        match item:
            case Mapping():
                for k in sorted(item.keys(), key=str):
                    _perturb_inplace(item[k], skip_output=(skip_output or k in _OUTPUT_KEYS))
            case tuple() | list():
                for sub in item:
                    _perturb_inplace(sub, skip_output=skip_output)

    _perturb_inplace(cloned, skip_output=False)
    return cloned


def _tensor_layout_signature(obj: Any, torch_mod: Any) -> list[tuple[tuple[int, ...], tuple[int, ...], str, int]]:
    return [
        (tuple(t.shape), tuple(t.stride()), str(t.dtype), int(t.storage_offset()))
        for t in _iter_tensors(obj, torch_mod)
    ]


def _assert_matching_layouts(base_inputs: Any, cand_inputs: Any, torch_mod: Any, *, context: str) -> None:
    """Fail fast if baseline and candidate inputs differ in shape, stride, dtype, or storage_offset."""
    base_sig = _tensor_layout_signature(base_inputs, torch_mod)
    cand_sig = _tensor_layout_signature(cand_inputs, torch_mod)
    if base_sig != cand_sig:
        raise RuntimeError(
            f"baseline vs candidate input layout mismatch ({context}): "
            f"baseline={base_sig}, candidate={cand_sig}"
        )


def _integer_poison_sentinel(tensor: Any) -> int:
    return 0x5A if int(tensor.element_size()) == 1 else 0x5A5A


def _poison_tensor(tensor: Any, torch_mod: Any) -> None:
    """Fill an output tensor with NaN (floating point) or sentinel pattern (integers) in-place."""
    with torch_mod.no_grad():
        writable = _unique_writable_view(tensor)
        if writable.is_floating_point():
            writable.fill_(float("nan"))
        elif writable.dtype == torch_mod.bool:
            writable.fill_(False)
        else:
            writable.fill_(_integer_poison_sentinel(writable))


def _extract_outputs(ret: Any, inputs: Any, torch_mod: Any) -> list[Any]:
    """Resolve output tensors from a kernel return value or explicit out/output input entries."""
    tensors = _iter_tensors(ret, torch_mod)
    if tensors:
        return tensors
    return _iter_explicit_output_tensors(inputs, torch_mod)


def _poison_non_aliased_explicit_outputs(inputs: Any, torch_mod: Any) -> list[Any]:
    """Poison explicit pre-allocated output tensors that do not alias any non-output input."""
    explicit_outs = _iter_explicit_output_tensors(inputs, torch_mod)
    if not explicit_outs:
        return []
    non_out_inputs = _iter_non_output_tensors(inputs, torch_mod)
    poisoned: list[Any] = []
    for out_t in explicit_outs:
        if any(_tensors_alias(out_t, inp) for inp in non_out_inputs):
            continue
        _poison_tensor(out_t, torch_mod)
        poisoned.append(out_t)
    return poisoned


def _check_poison_integrity(
    cand_outputs: Sequence[Any],
    ref_outputs: Sequence[Any] | None,
    torch_mod: Any,
    *,
    check_integer_sentinels: bool,
) -> tuple[bool, int, str | None]:
    """Verify no floating NaN/Inf or stale integer sentinel remains in candidate outputs."""
    bad_count = 0
    for idx, ct in enumerate(cand_outputs):
        if ct.is_floating_point():
            nf = int((~torch_mod.isfinite(ct)).sum().item())
            if nf > 0:
                bad_count += nf
                return False, bad_count, f"output[{idx}] contains {nf} non-finite NaN/Inf element(s)"
        elif check_integer_sentinels and ct.dtype != torch_mod.bool:
            sentinel = _integer_poison_sentinel(ct)
            ref_t = ref_outputs[idx] if (ref_outputs is not None and idx < len(ref_outputs)) else None
            if ref_t is not None and tuple(ref_t.shape) == tuple(ct.shape):
                stale = int(((ct == sentinel) & (ref_t != sentinel)).sum().item())
            else:
                stale = int(ct.numel()) if (int(ct.numel()) > 0 and bool((ct == sentinel).all().item())) else 0
            if stale > 0:
                bad_count += stale
                return (
                    False,
                    bad_count,
                    f"output[{idx}] retained {stale} poisoned integer sentinel element(s) (0x{sentinel:X})",
                )
    return True, 0, None


def _unique_storage_bytes(containers: Sequence[Any], torch_mod: Any) -> int:
    """Return total unique backing storage bytes across all tensors in containers."""
    seen: set[tuple[str, int]] = set()
    total = 0
    for container in containers:
        for t in _iter_tensors(container, torch_mod):
            storage = t.untyped_storage()
            key = (str(t.device), int(storage.data_ptr()))
            if key not in seen:
                seen.add(key)
                total += int(storage.nbytes())
    return total


def _unique_working_set_bytes(containers: Sequence[Any], torch_mod: Any) -> int:
    """Return total unique tensor working-set bytes capped per unique backing storage."""
    per_storage_cap: dict[tuple[str, int], int] = {}
    per_storage_views: dict[tuple[str, int], dict[tuple[int, tuple[int, ...], tuple[int, ...], int], int]] = {}
    for container in containers:
        for t in _iter_tensors(container, torch_mod):
            storage = t.untyped_storage()
            s_key = (str(t.device), int(storage.data_ptr()))
            per_storage_cap[s_key] = int(storage.nbytes())
            v_key = (int(t.storage_offset()), tuple(t.shape), tuple(t.stride()), int(t.element_size()))
            views = per_storage_views.setdefault(s_key, {})
            views[v_key] = int(t.numel()) * int(t.element_size())
    total = 0
    for s_key, cap in per_storage_cap.items():
        total += min(cap, sum(per_storage_views[s_key].values()))
    return total


def _compute_parity_metrics(
    base_tensors: Sequence[Any],
    cand_tensors: Sequence[Any],
    torch_mod: Any,
) -> tuple[float, float, float, int]:
    """Compute (rel_l2, cosine, max_abs, nan_or_inf_count) in float32, counting non-finite on BOTH sides."""
    if len(base_tensors) != len(cand_tensors) or not base_tensors:
        raise ValueError(
            f"output tensor count mismatch: baseline={len(base_tensors)}, candidate={len(cand_tensors)}"
        )
    nonfinite = 0
    sq_diff = 0.0
    sq_base = 0.0
    sq_cand = 0.0
    dot_val = 0.0
    max_abs = 0.0

    for bt, ct in zip(base_tensors, cand_tensors, strict=True):
        if tuple(bt.shape) != tuple(ct.shape):
            raise ValueError(f"output shape mismatch: baseline={tuple(bt.shape)}, candidate={tuple(ct.shape)}")
        bf = bt.detach().to(dtype=torch_mod.float32).reshape(-1)
        cf = ct.detach().to(dtype=torch_mod.float32).reshape(-1)
        b_nf = int((~torch_mod.isfinite(bf)).sum().item())
        c_nf = int((~torch_mod.isfinite(cf)).sum().item())
        nonfinite += b_nf + c_nf
        if b_nf > 0 or c_nf > 0:
            continue
        diff = cf - bf
        if int(diff.numel()) > 0:
            cur_max = float(diff.abs().max().item())
            if cur_max > max_abs:
                max_abs = cur_max
            sq_diff += float(torch_mod.dot(diff, diff).item())
            sq_base += float(torch_mod.dot(bf, bf).item())
            sq_cand += float(torch_mod.dot(cf, cf).item())
            dot_val += float(torch_mod.dot(bf, cf).item())

    if nonfinite > 0 or not all(math.isfinite(v) for v in (sq_diff, sq_base, sq_cand, dot_val, max_abs)):
        return float("nan"), float("nan"), float("nan"), nonfinite
    if sq_base == 0.0 and sq_cand == 0.0:
        return 0.0, 1.0, max_abs, 0
    if sq_base == 0.0:
        return float("inf") if sq_diff > 0.0 else 0.0, 0.0, max_abs, 0
    if sq_cand == 0.0:
        return 1.0, 0.0, max_abs, 0
    if sq_diff == 0.0 and max_abs == 0.0:
        return 0.0, 1.0, 0.0, 0
    rel_l2 = math.sqrt(max(0.0, sq_diff)) / math.sqrt(sq_base)
    cosine = dot_val / (math.sqrt(sq_base) * math.sqrt(sq_cand))
    cosine = max(-1.0, min(1.0, cosine))
    return rel_l2, cosine, max_abs, 0


def _evaluate_numeric_policy(
    rel_l2: float,
    cosine: float,
    max_abs: float,
    nonfinite: int,
    *,
    rel_l2_tol: float,
    cosine_tol: float,
    max_abs_tol: float | None,
    label: str,
) -> list[str]:
    """Evaluate a numerical comparison against the unified tolerance policy."""
    errs: list[str] = []
    if nonfinite > 0 or not all(math.isfinite(v) for v in (rel_l2, cosine, max_abs)):
        errs.append(f"{label} detected {nonfinite} non-finite element(s)")
        return errs
    if rel_l2 > rel_l2_tol:
        errs.append(f"{label} rel_l2 {rel_l2:.6g} exceeds tol {rel_l2_tol:.6g}")
    if cosine < cosine_tol:
        errs.append(f"{label} cosine {cosine:.8f} below tol {cosine_tol:.8f}")
    if max_abs_tol is not None and max_abs > max_abs_tol:
        errs.append(f"{label} max_abs {max_abs:.6g} exceeds tol {max_abs_tol:.6g}")
    return errs


@dataclass(frozen=True, slots=True)
class UniversalBenchConfig:
    """Configuration for format-agnostic Ascend NPU interleaved AB/BA microbenchmarking."""

    l_star_us: float | None = None
    compulsory_hbm_bytes: int = 0
    total_flops: int = 0
    blocks: int = 6
    replays_per_block: int = 20
    use_npu_graph: bool = True
    cold_l2: bool = True
    poison_outputs: bool = True
    check_parity: bool = True
    rel_l2_tol: float = 5e-3
    cosine_tol: float = 0.9999
    hbm_peak_gbps: float = DEFAULT_A5_HBM_PEAK_GBPS
    cube_peak_tflops: float = DEFAULT_A5_CUBE_PEAK_TFLOPS
    l2_bytes: int = DEFAULT_A5_L2_BYTES
    warmup_iters: int = 5
    graph_replay_checks: int = 10
    name: str = "kernel_bench"
    backend: str = "direct_elf"
    region: str = ""
    max_abs_tol: float | None = None
    build_purpose: str | None = None

    @classmethod
    def for_sku(cls, sku: str, **kwargs: Any) -> UniversalBenchConfig:
        """Build a UniversalBenchConfig pre-populated with calibrated per-SKU HBM, Cube, and L2 ceilings."""
        profile = resolve_hardware_ceilings(sku)
        kwargs.setdefault("hbm_peak_gbps", profile.hbm_peak_gbps)
        kwargs.setdefault("cube_peak_tflops", profile.cube_bf16_peak_tflops)
        kwargs.setdefault("l2_bytes", profile.l2_bytes)
        return cls(**kwargs)

    def __post_init__(self) -> None:
        if type(self.blocks) is not int or self.blocks < 2 or self.blocks % 2 != 0:
            raise ValueError("blocks must be an even integer >= 2 for balanced AB/BA ordering")
        if type(self.replays_per_block) is not int or self.replays_per_block < 1:
            raise ValueError("replays_per_block must be a positive integer")
        if type(self.warmup_iters) is not int or self.warmup_iters < 0:
            raise ValueError("warmup_iters must be a non-negative integer")
        if type(self.graph_replay_checks) is not int or self.graph_replay_checks < 2:
            raise ValueError("graph_replay_checks must be an integer >= 2")
        if type(self.compulsory_hbm_bytes) is not int or self.compulsory_hbm_bytes < 0:
            raise ValueError("compulsory_hbm_bytes must be a non-negative integer")
        if type(self.total_flops) is not int or self.total_flops < 0:
            raise ValueError("total_flops must be a non-negative integer")
        if type(self.l2_bytes) is not int or self.l2_bytes < 1:
            raise ValueError("l2_bytes must be a positive integer")
        if self.l_star_us is not None and (not math.isfinite(self.l_star_us) or self.l_star_us <= 0):
            raise ValueError("l_star_us must be a positive finite float when provided")
        if not math.isfinite(self.rel_l2_tol) or self.rel_l2_tol < 0:
            raise ValueError("rel_l2_tol must be finite and non-negative")
        if not math.isfinite(self.cosine_tol) or not -1.0 <= self.cosine_tol <= 1.0:
            raise ValueError("cosine_tol must lie in [-1.0, 1.0]")
        if self.max_abs_tol is not None and (not math.isfinite(self.max_abs_tol) or self.max_abs_tol < 0):
            raise ValueError("max_abs_tol must be finite and non-negative when provided")
        if not math.isfinite(self.hbm_peak_gbps) or self.hbm_peak_gbps <= 0:
            raise ValueError("hbm_peak_gbps must be positive and finite")
        if not math.isfinite(self.cube_peak_tflops) or self.cube_peak_tflops <= 0:
            raise ValueError("cube_peak_tflops must be positive and finite")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.build_purpose is not None:
            if not isinstance(self.build_purpose, str) or not self.build_purpose.strip():
                raise ValueError("build_purpose must be a non-empty BuildPurpose string when provided")
            BuildPurpose(self.build_purpose.strip().lower())


@dataclass(frozen=True, slots=True)
class BenchBlockSample:
    """One paired AB or BA timing block in either cold-L2 or warm-L2 mode."""

    block_index: int
    order: str
    mode: str
    baseline_us: float
    candidate_us: float
    speedup_x: float


@dataclass(frozen=True, slots=True)
class UniversalBenchReceipt:
    """JSON-serializable receipt emitted by run_universal_abba_bench for kernel verify ingestion."""

    schema: str
    name: str
    passed: bool
    failure_reasons: tuple[str, ...]
    blocks: int
    replays_per_block: int
    use_npu_graph: bool
    cold_l2: bool
    cold_l2_strategy: str
    baseline_cold_us: float | None
    candidate_cold_us: float | None
    speedup_cold_x: float | None
    baseline_warm_us: float | None
    candidate_warm_us: float | None
    speedup_warm_x: float | None
    baseline_median_us: float
    candidate_median_us: float
    speedup_x: float
    ab_block_ratios: tuple[float, ...]
    ba_block_ratios: tuple[float, ...]
    order_effect_pct: float
    block_timings: tuple[BenchBlockSample, ...]
    l_star_us: float | None
    compulsory_hbm_bytes: int
    total_flops: int
    achieved_hbm_gbps: float | None
    mbu: float | None
    achieved_tflops: float | None
    mfu: float | None
    poison_check_passed: bool
    parity_checked: bool
    parity_passed: bool
    rel_l2: float | None
    cosine: float | None
    max_abs: float | None
    nan_or_inf_count: int
    graph_replay_checked: bool
    graph_replay_deterministic: bool
    eager_vs_graph_max_abs: float | None
    device_name: str
    backend: str = "direct_elf"
    region: str = ""
    poison_verified: bool = False
    achieved_cold_l2: bool = False
    ring_unique_bytes: int = 0
    graph_replay_passed: bool = True
    eager_vs_graph_rel_l2: float | None = None
    eager_vs_graph_cosine: float | None = None
    kernel_identity: str = ""
    checked_outputs: int = 0
    graph_replay_checks: int | None = None
    graph_replay_nonfinite: int = 0
    build_purpose: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = asdict(self)
        if self.build_purpose is not None:
            if not isinstance(self.build_purpose, str) or not self.build_purpose.strip():
                raise ValueError("UniversalBenchReceipt.build_purpose must be a non-empty BuildPurpose string")
            data["build_purpose"] = BuildPurpose(self.build_purpose.strip().lower()).value
        else:
            data.pop("build_purpose", None)
        data["kernel_name"] = self.name
        data["region"] = self.region or self.name
        data["backend"] = self.backend
        data["kernel_identity"] = self.kernel_identity or f"{self.backend}:{self.name}@{self.device_name}"
        primary_mode = "cold_l2" if self.cold_l2 else (
            self.block_timings[0].mode if self.block_timings else "warm_l2_graph"
        )
        pairs = [
            {
                "order": sample.order,
                "baseline_us": sample.baseline_us,
                "candidate_us": sample.candidate_us,
            }
            for sample in self.block_timings
            if sample.mode == primary_mode
        ]
        timing: dict[str, object] = {
            "baseline_us": self.baseline_median_us,
            "candidate_us": self.candidate_median_us,
            "speedup_x": self.speedup_x,
            "order_effect_pct": self.order_effect_pct,
            "achieved_cold_l2": self.achieved_cold_l2,
            "ring_unique_bytes": self.ring_unique_bytes,
        }
        if len(pairs) >= 2:
            timing["pairs"] = pairs
        data["timing"] = timing
        if self.parity_checked:
            parity: dict[str, object] = {
                "passed": self.parity_passed and self.poison_check_passed,
                "nonfinite": self.nan_or_inf_count,
                "poison_verified": self.poison_verified,
            }
            if self.checked_outputs > 0:
                parity["checked_outputs"] = self.checked_outputs
            if self.rel_l2 is not None and math.isfinite(self.rel_l2):
                parity["relative_l2"] = self.rel_l2
            if self.cosine is not None and math.isfinite(self.cosine):
                parity["cosine"] = self.cosine
            if self.max_abs is not None and math.isfinite(self.max_abs):
                parity["max_abs"] = self.max_abs
            data["parity"] = parity
        if self.graph_replay_checked:
            graph_doc: dict[str, object] = {
                "passed": self.graph_replay_passed and self.graph_replay_deterministic,
                "deterministic": self.graph_replay_deterministic,
                "nonfinite": self.graph_replay_nonfinite,
                "eager_vs_graph_max_abs": self.eager_vs_graph_max_abs,
            }
            if self.graph_replay_checks is not None and self.graph_replay_checks > 0:
                graph_doc["replays"] = self.graph_replay_checks
            if self.eager_vs_graph_rel_l2 is not None and math.isfinite(self.eager_vs_graph_rel_l2):
                graph_doc["eager_vs_graph_rel_l2"] = self.eager_vs_graph_rel_l2
            if self.eager_vs_graph_cosine is not None and math.isfinite(self.eager_vs_graph_cosine):
                graph_doc["eager_vs_graph_cosine"] = self.eager_vs_graph_cosine
            data["graph_replay"] = graph_doc
        return data


def _serialize_linearity_points(linearity: Any) -> list[dict[str, object]]:
    """Serialize linearity evidence into the exact list schema consumed by evaluate_universal_bench()."""
    match linearity:
        case Mapping():
            raw_pts = linearity.get("points")
            if not isinstance(raw_pts, Sequence) or isinstance(raw_pts, (str, bytes)):
                raise TypeError("linearity mapping must contain a 'points' sequence")
            return _serialize_linearity_points(raw_pts)
        case str() | bytes():
            raise TypeError(f"linearity must be a sequence, mapping, or LinearitySweepSummary, got {type(linearity).__name__}")
        case Sequence():
            out: list[dict[str, object]] = []
            for item in linearity:
                match item:
                    case LinearityPoint():
                        out.append({
                            "context": item.context,
                            "batch": item.batch,
                            "measured_us": item.measured_us,
                            "baseline_us": item.baseline_us,
                            "floor_us": item.floor_us,
                            "fell_back": item.fell_back,
                            "variant": item.variant,
                            "baseline_measured": item.baseline_measured,
                        })
                    case Mapping():
                        out.append(dict(item))
                    case _:
                        raise TypeError(f"unsupported linearity point element: {type(item).__name__}")
            return out
        case _:
            return list(linearity.to_universal_points())


def _serialize_structured_section(obj: Any, label: str) -> dict[str, object]:
    match obj:
        case Mapping():
            return dict(obj)
        case _ if is_dataclass(obj) and not isinstance(obj, type):
            return dict(asdict(obj))
        case _:
            try:
                return dict(obj.to_dict())
            except AttributeError as exc:
                raise TypeError(f"{label} must be a mapping, dataclass, or expose to_dict()") from exc


def _parse_build_purpose_value(raw: object, label: str) -> BuildPurpose:
    match raw:
        case BuildPurpose():
            return raw
        case str() if raw.strip():
            return BuildPurpose(raw.strip().lower())
        case _:
            raise ValueError(f"{label} must be a non-empty BuildPurpose value")


def compose_universal_receipt(
    bench_receipt: UniversalBenchReceipt | Mapping[str, object],
    *,
    linearity: object | None = None,
    quality_k3: object | None = None,
    physics: Mapping[str, object] | None = None,
    build_purpose: BuildPurpose | str | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Compose a unified mindie-universal-bench/1 JSON payload ready for evaluate_universal_bench()."""
    match bench_receipt:
        case UniversalBenchReceipt():
            doc: dict[str, object] = bench_receipt.to_dict()
        case Mapping():
            doc = dict(bench_receipt)
        case _:
            raise TypeError(f"bench_receipt must be UniversalBenchReceipt or Mapping, got {type(bench_receipt).__name__}")

    raw_doc_purpose = doc.get("build_purpose")
    raw_doc_alias = doc.get("purpose")
    if raw_doc_purpose is not None and raw_doc_alias is not None and raw_doc_purpose != raw_doc_alias:
        raise ValueError("conflicting build_purpose and purpose fields in bench_receipt")
    existing_raw_purpose = raw_doc_purpose if raw_doc_purpose is not None else raw_doc_alias

    resolved_purpose = (
        _parse_build_purpose_value(build_purpose, "build_purpose")
        if build_purpose is not None
        else None
    )
    existing_purpose = (
        _parse_build_purpose_value(existing_raw_purpose, "bench_receipt build_purpose")
        if existing_raw_purpose is not None
        else None
    )

    if resolved_purpose is not None and existing_purpose is not None and resolved_purpose != existing_purpose:
        raise ValueError(
            f"conflicting build_purpose={resolved_purpose.value!r} and "
            f"bench_receipt build_purpose={existing_purpose.value!r}"
        )
    final_purpose = resolved_purpose or existing_purpose
    if final_purpose is None:
        raise ValueError(
            "compose_universal_receipt requires an explicit build_purpose "
            "(missing or empty purpose is forbidden; pass build_purpose='release' or diagnostic tag)"
        )
    doc["build_purpose"] = final_purpose.value

    if linearity is not None:
        doc["linearity"] = _serialize_linearity_points(linearity)

    if quality_k3 is not None:
        doc["quality_k3"] = _serialize_structured_section(quality_k3, "quality_k3")

    if physics is not None:
        if not isinstance(physics, Mapping):
            raise TypeError(f"physics must be a mapping, got {type(physics).__name__}")
        if "l_star_us" in physics and "measured_us" in physics and "scorecard" not in physics:
            doc["scorecard"] = dict(physics)
        else:
            for key, val in physics.items():
                if key == "schema":
                    continue
                doc[key] = _serialize_structured_section(val, f"physics.{key}") if (
                    is_dataclass(val) and not isinstance(val, type)
                ) else val

    if extra is not None:
        if not isinstance(extra, Mapping):
            raise TypeError(f"extra must be a mapping, got {type(extra).__name__}")
        for key, val in extra.items():
            if key == "schema" and val != doc.get("schema"):
                raise ValueError(f"extra cannot override schema from {doc.get('schema')!r} to {val!r}")
            if key in {"build_purpose", "purpose"}:
                extra_purpose = _parse_build_purpose_value(val, f"extra[{key!r}]")
                if extra_purpose != final_purpose:
                    raise ValueError(
                        f"extra[{key!r}]={extra_purpose.value!r} conflicts with "
                        f"build_purpose={final_purpose.value!r}"
                    )
                continue
            doc[key] = val

    return doc


def _capture_single_graph(
    torch_mod: Any,
    fn: Callable[..., Any],
    inputs: Any,
    warmup_iters: int,
) -> tuple[Any, Any, Any]:
    """Capture one invocation of fn on fixed-address inputs into a torch.npu.NPUGraph."""
    stream = torch_mod.npu.Stream()
    with torch_mod.npu.stream(stream):
        for _ in range(max(2, warmup_iters)):
            _invoke_with_inputs(fn, inputs)
    stream.synchronize()
    graph = torch_mod.npu.NPUGraph()
    with torch_mod.npu.graph(graph, stream=stream):
        captured_ret = _invoke_with_inputs(fn, inputs)
    torch_mod.npu.synchronize()
    return graph, captured_ret, stream


def _time_graph_replays_us(
    torch_mod: Any,
    graph: Any,
    replays: int,
    prefix_pair: tuple[Any, Any] | None = None,
) -> float:
    """Measure per-replay device time (us) using NPU timing events with optional async queue prefix."""
    if prefix_pair is not None:
        prefix_pair[1].copy_(prefix_pair[0])
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(replays)


def _time_cold_ring_graphs_us(
    torch_mod: Any,
    graphs: Sequence[Any],
    eviction_pair: tuple[Any, Any] | None,
    *,
    use_acl_flush: bool,
    passes: int = 1,
    flush_each_pass: bool = False,
) -> float:
    """Measure per-slot cold-L2 device time (us), flushing outside timing before reuse when ring fits in L2."""
    if flush_each_pass:
        pass_samples_us: list[float] = []
        for _ in range(passes):
            _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
            start = torch_mod.npu.Event(enable_timing=True)
            end = torch_mod.npu.Event(enable_timing=True)
            start.record()
            for g in graphs:
                g.replay()
            end.record()
            torch_mod.npu.synchronize()
            pass_samples_us.append(float(start.elapsed_time(end)) * 1000.0 / float(len(graphs)))
        return float(statistics.median(pass_samples_us))

    if eviction_pair is not None or use_acl_flush:
        _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    for _ in range(passes):
        for g in graphs:
            g.replay()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(len(graphs) * passes)


def _time_cold_ring_us(
    torch_mod: Any,
    fn: Callable[..., Any],
    ring: Sequence[Any],
    replays: int,
    eviction_pair: tuple[Any, Any] | None,
    *,
    use_acl_flush: bool,
) -> float:
    """Measure median per-call cold-L2 eager device time (us) across rotated input ring slots."""
    samples_us: list[float] = []
    ring_len = len(ring)
    for i in range(replays):
        slot_inputs = ring[i % ring_len]
        if eviction_pair is not None or use_acl_flush:
            _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
        start = torch_mod.npu.Event(enable_timing=True)
        end = torch_mod.npu.Event(enable_timing=True)
        start.record()
        _invoke_with_inputs(fn, slot_inputs)
        end.record()
        torch_mod.npu.synchronize()
        samples_us.append(float(start.elapsed_time(end)) * 1000.0)
    return float(statistics.median(samples_us))


def _summarize_abba_blocks(
    blocks: Sequence[BenchBlockSample],
) -> tuple[float, float, float, tuple[float, ...], tuple[float, ...], float]:
    """Compute paired-block timing summary aligned with evaluate_universal_bench()."""
    baseline_med = float(statistics.median(b.baseline_us for b in blocks))
    candidate_med = float(statistics.median(b.candidate_us for b in blocks))
    speedup_x = baseline_med / max(candidate_med, 1e-9)
    all_ratios = [b.speedup_x for b in blocks]
    ab_ratios = tuple(b.speedup_x for b in blocks if b.order == "AB")
    ba_ratios = tuple(b.speedup_x for b in blocks if b.order == "BA")
    ab_med = float(statistics.median(ab_ratios))
    ba_med = float(statistics.median(ba_ratios))
    all_med = float(statistics.median(all_ratios))
    order_effect_pct = abs(ab_med - ba_med) / max(all_med, 1e-12) * 100.0
    return baseline_med, candidate_med, speedup_x, ab_ratios, ba_ratios, order_effect_pct


def run_universal_abba_bench(
    baseline_fn: Callable[..., Any],
    candidate_fn: Callable[..., Any],
    *,
    setup_inputs_fn: Callable[[], Any],
    alt_setup_inputs_fn: Callable[[], Any] | None = None,
    l_star_us: float | None = None,
    compulsory_hbm_bytes: int = 0,
    total_flops: int = 0,
    blocks: int = 6,
    replays_per_block: int = 20,
    use_npu_graph: bool = True,
    cold_l2: bool = True,
    poison_outputs: bool = True,
    check_parity: bool = True,
    rel_l2_tol: float = 5e-3,
    cosine_tol: float = 0.9999,
    max_abs_tol: float | None = None,
    hbm_peak_gbps: float = DEFAULT_A5_HBM_PEAK_GBPS,
    cube_peak_tflops: float = DEFAULT_A5_CUBE_PEAK_TFLOPS,
    l2_bytes: int = DEFAULT_A5_L2_BYTES,
    warmup_iters: int = 5,
    graph_replay_checks: int = 10,
    name: str = "kernel_bench",
    backend: str = "direct_elf",
    region: str = "",
    build_purpose: BuildPurpose | str | None = None,
    config: UniversalBenchConfig | None = None,
) -> UniversalBenchReceipt:
    """Format-agnostic Ascend NPU AB/BA benchmark (Direct-ELF, .so, Triton, TileLang, aclnn)."""
    norm_purpose: str | None = None
    if build_purpose is not None:
        if isinstance(build_purpose, BuildPurpose):
            norm_purpose = build_purpose.value
        elif isinstance(build_purpose, str) and build_purpose.strip():
            norm_purpose = BuildPurpose(build_purpose.strip().lower()).value
        else:
            raise ValueError("build_purpose must be a non-empty BuildPurpose value")
    if config is not None:
        if norm_purpose is not None:
            if config.build_purpose is not None and config.build_purpose != norm_purpose:
                raise ValueError(
                    f"conflicting build_purpose={norm_purpose!r} and "
                    f"config.build_purpose={config.build_purpose!r}"
                )
            cfg = replace(config, build_purpose=norm_purpose)
        else:
            cfg = config
    else:
        cfg = UniversalBenchConfig(
            l_star_us=l_star_us,
            compulsory_hbm_bytes=compulsory_hbm_bytes,
            total_flops=total_flops,
            blocks=blocks,
            replays_per_block=replays_per_block,
            use_npu_graph=use_npu_graph,
            cold_l2=cold_l2,
            poison_outputs=poison_outputs,
            check_parity=check_parity,
            rel_l2_tol=rel_l2_tol,
            cosine_tol=cosine_tol,
            max_abs_tol=max_abs_tol,
            hbm_peak_gbps=hbm_peak_gbps,
            cube_peak_tflops=cube_peak_tflops,
            l2_bytes=l2_bytes,
            warmup_iters=warmup_iters,
            graph_replay_checks=graph_replay_checks,
            name=name,
            backend=backend,
            region=region,
            build_purpose=norm_purpose,
        )
    torch_mod, _torch_npu = _require_npu_runtime()
    device_idx = int(torch_mod.npu.current_device())
    device_name = str(torch_mod.npu.get_device_name(device_idx))
    failures: list[str] = []

    # 1. Parity + explicit-output poison check on layout-preserved isolated clones.
    ref_inputs = setup_inputs_fn()
    base_inputs = _clone_container(ref_inputs, torch_mod)
    cand_inputs = _clone_container(ref_inputs, torch_mod)
    _assert_matching_layouts(base_inputs, cand_inputs, torch_mod, context="parity_inputs")

    base_ret = _invoke_with_inputs(baseline_fn, base_inputs)
    torch_mod.npu.synchronize()
    base_outputs = _extract_outputs(base_ret, base_inputs, torch_mod)

    poison_check_passed = True
    poison_verified = False
    poisoned_explicit: list[Any] = []
    if cfg.poison_outputs:
        poisoned_explicit = _poison_non_aliased_explicit_outputs(cand_inputs, torch_mod)
        if poisoned_explicit:
            torch_mod.npu.synchronize()

    cand_ret = _invoke_with_inputs(candidate_fn, cand_inputs)
    torch_mod.npu.synchronize()
    cand_outputs = _extract_outputs(cand_ret, cand_inputs, torch_mod)

    rel_l2: float | None = None
    cosine: float | None = None
    max_abs: float | None = None
    nan_or_inf_count = 0
    parity_passed = True

    if cand_outputs:
        explicit_hit = bool(poisoned_explicit) and all(
            any(_tensors_alias(ct, pt) for ct in cand_outputs) for pt in poisoned_explicit
        )
        p_ok, p_bad, p_msg = _check_poison_integrity(
            cand_outputs,
            base_outputs if base_outputs else None,
            torch_mod,
            check_integer_sentinels=cfg.poison_outputs and explicit_hit,
        )
        nan_or_inf_count = max(nan_or_inf_count, p_bad if (p_msg and "non-finite" in p_msg) else 0)
        if cfg.poison_outputs:
            poison_verified = explicit_hit and p_ok
            if not p_ok:
                poison_check_passed = False
                failures.append(f"output poison check failed: {p_msg}")
    elif cfg.poison_outputs and poisoned_explicit:
        poison_check_passed = False
        failures.append("output poison check failed: candidate produced no observable outputs")

    if cfg.check_parity:
        if not base_outputs or not cand_outputs:
            parity_passed = False
            failures.append("parity requested but baseline or candidate produced no output tensors")
        else:
            rel_l2, cosine, max_abs, nf = _compute_parity_metrics(base_outputs, cand_outputs, torch_mod)
            nan_or_inf_count = max(nan_or_inf_count, nf)
            parity_errs = _evaluate_numeric_policy(
                rel_l2,
                cosine,
                max_abs,
                nf,
                rel_l2_tol=cfg.rel_l2_tol,
                cosine_tol=cfg.cosine_tol,
                max_abs_tol=cfg.max_abs_tol,
                label="parity",
            )
            if parity_errs:
                parity_passed = False
                failures.extend(parity_errs)

    # 2. Warm-L2 NPUGraph capture + alternating fixed-address replay check against eager reference.
    graph_replay_checked = False
    graph_replay_deterministic = True
    graph_replay_passed = True
    graph_replay_nonfinite = 0
    eager_vs_graph_max_abs: float | None = None
    eager_vs_graph_rel_l2: float | None = None
    eager_vs_graph_cosine: float | None = None
    graph_base: Any = None
    graph_cand: Any = None
    graph_base_inputs: Any = None
    graph_cand_inputs: Any = None

    if cfg.use_npu_graph:
        graph_base_inputs = _clone_container(ref_inputs, torch_mod)
        graph_cand_inputs = _clone_container(ref_inputs, torch_mod)
        _assert_matching_layouts(graph_base_inputs, graph_cand_inputs, torch_mod, context="graph_inputs")

        graph_base, _gb_ret, _sb = _capture_single_graph(
            torch_mod, baseline_fn, graph_base_inputs, cfg.warmup_iters,
        )
        graph_cand, gc_ret, _sc = _capture_single_graph(
            torch_mod, candidate_fn, graph_cand_inputs, cfg.warmup_iters,
        )
        gc_outputs = _extract_outputs(gc_ret, graph_cand_inputs, torch_mod)

        snap_a = _clone_container(ref_inputs, torch_mod)
        if alt_setup_inputs_fn is not None:
            snap_b = _clone_container(alt_setup_inputs_fn(), torch_mod)
            _assert_matching_layouts(snap_a, snap_b, torch_mod, context="alt_setup_inputs_fn")
        else:
            snap_b = _perturb_container(ref_inputs, torch_mod)

        eager_a_in = _clone_container(snap_a, torch_mod)
        eager_a_out = [
            _clone_tensor_preserve_layout(t, torch_mod)
            for t in _extract_outputs(_invoke_with_inputs(candidate_fn, eager_a_in), eager_a_in, torch_mod)
        ]
        eager_b_in = _clone_container(snap_b, torch_mod)
        eager_b_out = [
            _clone_tensor_preserve_layout(t, torch_mod)
            for t in _extract_outputs(_invoke_with_inputs(candidate_fn, eager_b_in), eager_b_in, torch_mod)
        ]
        torch_mod.npu.synchronize()

        if alt_setup_inputs_fn is not None and cfg.check_parity and eager_b_out:
            alt_base_in = _clone_container(snap_b, torch_mod)
            alt_base_out = _extract_outputs(_invoke_with_inputs(baseline_fn, alt_base_in), alt_base_in, torch_mod)
            torch_mod.npu.synchronize()
            if not alt_base_out:
                parity_passed = False
                failures.append("alt_setup_inputs_fn baseline produced no output tensors")
            else:
                b_rl2, b_cos, b_mabs, b_nf = _compute_parity_metrics(alt_base_out, eager_b_out, torch_mod)
                alt_errs = _evaluate_numeric_policy(
                    b_rl2,
                    b_cos,
                    b_mabs,
                    b_nf,
                    rel_l2_tol=cfg.rel_l2_tol,
                    cosine_tol=cfg.cosine_tol,
                    max_abs_tol=cfg.max_abs_tol,
                    label="alt_snapshot_parity",
                )
                if alt_errs:
                    parity_passed = False
                    failures.extend(alt_errs)

        graph_replay_checked = True
        if not gc_outputs or not eager_a_out or not eager_b_out:
            graph_replay_deterministic = False
            graph_replay_passed = False
            failures.append("NPUGraph replay validation requires non-empty captured and eager reference outputs")
        else:
            graph_non_out_inputs = _iter_non_output_tensors(graph_cand_inputs, torch_mod)
            poisonable_gc_indices = tuple(
                i for i, out_t in enumerate(gc_outputs)
                if not any(_tensors_alias(out_t, inp) for inp in graph_non_out_inputs)
            )
            first_a: list[Any] | None = None
            first_b: list[Any] | None = None
            worst_evg_abs = 0.0
            worst_evg_rel_l2 = 0.0
            worst_evg_cos = 1.0
            evg_numeric_failed = False

            for step in range(cfg.graph_replay_checks):
                is_a = (step % 2) == 0
                _copy_container_inplace(graph_cand_inputs, snap_a if is_a else snap_b, torch_mod)
                if cfg.poison_outputs:
                    for idx_p in poisonable_gc_indices:
                        _poison_tensor(gc_outputs[idx_p], torch_mod)
                torch_mod.npu.synchronize()
                graph_cand.replay()
                torch_mod.npu.synchronize()
                observed = [_clone_tensor_preserve_layout(t, torch_mod) for t in gc_outputs]
                ref_pair = eager_a_out if is_a else eager_b_out

                if cfg.poison_outputs and poisonable_gc_indices:
                    obs_poisoned = [observed[i] for i in poisonable_gc_indices]
                    ref_poisoned = [ref_pair[i] for i in poisonable_gc_indices]
                    gp_ok, _gp_bad, gp_msg = _check_poison_integrity(
                        obs_poisoned, ref_poisoned, torch_mod, check_integer_sentinels=True,
                    )
                    if not gp_ok:
                        poison_check_passed = False
                        graph_replay_passed = False
                        failures.append(f"NPUGraph replay {step} poison check failed: {gp_msg}")

                if is_a:
                    if first_a is None:
                        first_a = observed
                    elif any(not torch_mod.equal(x, y) for x, y in zip(first_a, observed, strict=True)):
                        graph_replay_deterministic = False
                        graph_replay_passed = False
                else:
                    if first_b is None:
                        first_b = observed
                    elif any(not torch_mod.equal(x, y) for x, y in zip(first_b, observed, strict=True)):
                        graph_replay_deterministic = False
                        graph_replay_passed = False

                g_rl2, g_cos, g_abs, g_nf = _compute_parity_metrics(ref_pair, observed, torch_mod)
                graph_replay_nonfinite += g_nf
                g_errs = _evaluate_numeric_policy(
                    g_rl2,
                    g_cos,
                    g_abs,
                    g_nf,
                    rel_l2_tol=cfg.rel_l2_tol,
                    cosine_tol=cfg.cosine_tol,
                    max_abs_tol=cfg.max_abs_tol,
                    label=f"NPUGraph replay {step}",
                )
                if g_errs:
                    graph_replay_passed = False
                    if not evg_numeric_failed:
                        failures.extend(g_errs)
                        evg_numeric_failed = True
                worst_evg_abs = max(worst_evg_abs, g_abs) if math.isfinite(g_abs) else float("nan")
                worst_evg_rel_l2 = max(worst_evg_rel_l2, g_rl2) if math.isfinite(g_rl2) else float("nan")
                worst_evg_cos = min(worst_evg_cos, g_cos) if math.isfinite(g_cos) else float("nan")

            eager_vs_graph_max_abs = worst_evg_abs
            eager_vs_graph_rel_l2 = worst_evg_rel_l2
            eager_vs_graph_cosine = worst_evg_cos
            if not graph_replay_deterministic:
                failures.append(f"NPUGraph {cfg.graph_replay_checks}x alternating replay was non-deterministic")

        _copy_container_inplace(graph_base_inputs, ref_inputs, torch_mod)
        _copy_container_inplace(graph_cand_inputs, ref_inputs, torch_mod)
        del snap_a, snap_b, eager_a_in, eager_b_in, eager_a_out, eager_b_out
        torch_mod.npu.synchronize()

    # 3. Interleaved AB/BA timing blocks (Cold-L2 + Warm-L2).
    block_samples: list[BenchBlockSample] = []
    cold_l2_strategy = "none"
    achieved_cold_l2 = False
    ring_unique_bytes = 0
    baseline_cold_us: float | None = None
    candidate_cold_us: float | None = None
    speedup_cold_x: float | None = None
    baseline_warm_us: float | None = None
    candidate_warm_us: float | None = None
    speedup_warm_x: float | None = None

    if cfg.cold_l2:
        alloc_bytes_per_slot = max(_unique_storage_bytes((ref_inputs,), torch_mod), 1)
        work_bytes_per_slot = max(_unique_working_set_bytes((ref_inputs,), torch_mod), 1)
        target_ring_bytes = 3 * cfg.l2_bytes
        desired_slots = max(1, math.ceil(target_ring_bytes / work_bytes_per_slot))
        # Respect _MAX_COLD_RING_BYTES strictly without forcing ring_len >= 2 when 1 pair already exceeds cap.
        max_slots_by_mem = _MAX_COLD_RING_BYTES // (alloc_bytes_per_slot * 2)
        ring_len = max(1, min(desired_slots, max_slots_by_mem, _MAX_COLD_RING_SLOTS))

        ring_base: list[Any] = []
        seen_storage_ptrs: set[tuple[str, int]] = set()
        for _ in range(ring_len):
            slot = setup_inputs_fn()
            slot_ptrs = {
                (str(t.device), int(t.untyped_storage().data_ptr()))
                for t in _iter_tensors(slot, torch_mod)
            }
            if slot_ptrs & seen_storage_ptrs:
                slot = _clone_container(slot, torch_mod)
                slot_ptrs = {
                    (str(t.device), int(t.untyped_storage().data_ptr()))
                    for t in _iter_tensors(slot, torch_mod)
                }
            seen_storage_ptrs.update(slot_ptrs)
            ring_base.append(slot)
        ring_cand = [_clone_container(item, torch_mod) for item in ring_base]
        for slot_idx, (b_slot, c_slot) in enumerate(zip(ring_base, ring_cand, strict=True)):
            _assert_matching_layouts(b_slot, c_slot, torch_mod, context=f"cold_ring[{slot_idx}]")

        ring_unique_bytes = min(
            _unique_working_set_bytes(ring_base, torch_mod),
            _unique_working_set_bytes(ring_cand, torch_mod),
        )
        ring_exceeds_l2 = ring_len >= 2 and ring_unique_bytes >= 2 * cfg.l2_bytes
        flush_each_pass = not ring_exceeds_l2

        acl_ok, _acl_rc, _acl_err = _try_acl_l2_flush()
        eviction_pair: tuple[Any, Any] | None = (
            None if (acl_ok and ring_exceeds_l2) else _make_l2_eviction_pair(torch_mod, cfg.l2_bytes)
        )
        achieved_cold_l2 = ring_exceeds_l2 or acl_ok or (eviction_pair is not None)

        strategy_parts = [f"cold_ring(slots={ring_len},unique_bytes={ring_unique_bytes})"]
        if cfg.use_npu_graph:
            strategy_parts.append("npu_graph_ring_per_pass_flush" if flush_each_pass else "npu_graph_streaming_ring")
        if acl_ok:
            strategy_parts.append("aclrtDeviceL2CacheFlush")
        if eviction_pair is not None:
            strategy_parts.append("eviction_3x_l2")
        cold_l2_strategy = "+".join(strategy_parts)

        cold_blocks: list[BenchBlockSample] = []
        if cfg.use_npu_graph:
            s_base = torch_mod.npu.Stream()
            with torch_mod.npu.stream(s_base):
                for _ in range(max(2, cfg.warmup_iters)):
                    _invoke_with_inputs(baseline_fn, ring_base[0])
            s_base.synchronize()
            ring_base_graphs: list[Any] = []
            for slot in ring_base:
                g = torch_mod.npu.NPUGraph()
                with torch_mod.npu.graph(g, stream=s_base):
                    _invoke_with_inputs(baseline_fn, slot)
                ring_base_graphs.append(g)

            s_cand = torch_mod.npu.Stream()
            with torch_mod.npu.stream(s_cand):
                for _ in range(max(2, cfg.warmup_iters)):
                    _invoke_with_inputs(candidate_fn, ring_cand[0])
            s_cand.synchronize()
            ring_cand_graphs: list[Any] = []
            for slot in ring_cand:
                g = torch_mod.npu.NPUGraph()
                with torch_mod.npu.graph(g, stream=s_cand):
                    _invoke_with_inputs(candidate_fn, slot)
                ring_cand_graphs.append(g)
            torch_mod.npu.synchronize()

            passes = max(1, math.ceil(cfg.replays_per_block / ring_len))
            for idx in range(cfg.blocks):
                order = "AB" if idx % 2 == 0 else "BA"
                if order == "AB":
                    b_us = _time_cold_ring_graphs_us(
                        torch_mod,
                        ring_base_graphs,
                        eviction_pair,
                        use_acl_flush=acl_ok,
                        passes=passes,
                        flush_each_pass=flush_each_pass,
                    )
                    c_us = _time_cold_ring_graphs_us(
                        torch_mod,
                        ring_cand_graphs,
                        eviction_pair,
                        use_acl_flush=acl_ok,
                        passes=passes,
                        flush_each_pass=flush_each_pass,
                    )
                else:
                    c_us = _time_cold_ring_graphs_us(
                        torch_mod,
                        ring_cand_graphs,
                        eviction_pair,
                        use_acl_flush=acl_ok,
                        passes=passes,
                        flush_each_pass=flush_each_pass,
                    )
                    b_us = _time_cold_ring_graphs_us(
                        torch_mod,
                        ring_base_graphs,
                        eviction_pair,
                        use_acl_flush=acl_ok,
                        passes=passes,
                        flush_each_pass=flush_each_pass,
                    )
                cold_blocks.append(BenchBlockSample(idx, order, "cold_l2", b_us, c_us, b_us / max(c_us, 1e-9)))
            del ring_base_graphs, ring_cand_graphs
        else:
            for _ in range(cfg.warmup_iters):
                _invoke_with_inputs(baseline_fn, ring_base[0])
                _invoke_with_inputs(candidate_fn, ring_cand[0])
            torch_mod.npu.synchronize()

            cold_replays = max(3, min(cfg.replays_per_block, 15))
            for idx in range(cfg.blocks):
                order = "AB" if idx % 2 == 0 else "BA"
                if order == "AB":
                    b_us = _time_cold_ring_us(
                        torch_mod, baseline_fn, ring_base, cold_replays, eviction_pair, use_acl_flush=acl_ok,
                    )
                    c_us = _time_cold_ring_us(
                        torch_mod, candidate_fn, ring_cand, cold_replays, eviction_pair, use_acl_flush=acl_ok,
                    )
                else:
                    c_us = _time_cold_ring_us(
                        torch_mod, candidate_fn, ring_cand, cold_replays, eviction_pair, use_acl_flush=acl_ok,
                    )
                    b_us = _time_cold_ring_us(
                        torch_mod, baseline_fn, ring_base, cold_replays, eviction_pair, use_acl_flush=acl_ok,
                    )
                cold_blocks.append(BenchBlockSample(idx, order, "cold_l2", b_us, c_us, b_us / max(c_us, 1e-9)))
        block_samples.extend(cold_blocks)
        baseline_cold_us, candidate_cold_us, speedup_cold_x, _, _, _ = _summarize_abba_blocks(cold_blocks)
        del ring_base, ring_cand, eviction_pair

    if cfg.use_npu_graph and graph_base is not None and graph_cand is not None:
        warm_blocks: list[BenchBlockSample] = []
        for idx in range(cfg.blocks):
            order = "AB" if idx % 2 == 0 else "BA"
            if order == "AB":
                b_us = _time_graph_replays_us(torch_mod, graph_base, cfg.replays_per_block)
                c_us = _time_graph_replays_us(torch_mod, graph_cand, cfg.replays_per_block)
            else:
                c_us = _time_graph_replays_us(torch_mod, graph_cand, cfg.replays_per_block)
                b_us = _time_graph_replays_us(torch_mod, graph_base, cfg.replays_per_block)
            warm_blocks.append(BenchBlockSample(idx, order, "warm_l2_graph", b_us, c_us, b_us / max(c_us, 1e-9)))
        block_samples.extend(warm_blocks)
        baseline_warm_us, candidate_warm_us, speedup_warm_x, _, _, _ = _summarize_abba_blocks(warm_blocks)
    elif not cfg.cold_l2:
        for _ in range(cfg.warmup_iters):
            _invoke_with_inputs(baseline_fn, base_inputs)
            _invoke_with_inputs(candidate_fn, cand_inputs)
        torch_mod.npu.synchronize()
        warm_blocks = []
        for idx in range(cfg.blocks):
            order = "AB" if idx % 2 == 0 else "BA"
            if order == "AB":
                b_us = _time_cold_ring_us(
                    torch_mod, baseline_fn, (base_inputs,), cfg.replays_per_block, None, use_acl_flush=False,
                )
                c_us = _time_cold_ring_us(
                    torch_mod, candidate_fn, (cand_inputs,), cfg.replays_per_block, None, use_acl_flush=False,
                )
            else:
                c_us = _time_cold_ring_us(
                    torch_mod, candidate_fn, (cand_inputs,), cfg.replays_per_block, None, use_acl_flush=False,
                )
                b_us = _time_cold_ring_us(
                    torch_mod, baseline_fn, (base_inputs,), cfg.replays_per_block, None, use_acl_flush=False,
                )
            warm_blocks.append(BenchBlockSample(idx, order, "warm_l2_eager", b_us, c_us, b_us / max(c_us, 1e-9)))
        block_samples.extend(warm_blocks)
        baseline_warm_us, candidate_warm_us, speedup_warm_x, _, _, _ = _summarize_abba_blocks(warm_blocks)

    primary_mode = "cold_l2" if cfg.cold_l2 else block_samples[0].mode
    primary_blocks = [b for b in block_samples if b.mode == primary_mode]
    (
        baseline_median_us,
        candidate_median_us,
        speedup_x,
        ab_ratios,
        ba_ratios,
        order_effect_pct,
    ) = _summarize_abba_blocks(primary_blocks)

    achieved_hbm_gbps: float | None = None
    mbu: float | None = None
    achieved_tflops: float | None = None
    mfu: float | None = None
    derived_l_star = cfg.l_star_us

    if cfg.compulsory_hbm_bytes > 0:
        achieved_hbm_gbps = cfg.compulsory_hbm_bytes / (candidate_median_us * 1e3)
        mbu = achieved_hbm_gbps / cfg.hbm_peak_gbps
        hbm_floor_us = cfg.compulsory_hbm_bytes / (cfg.hbm_peak_gbps * 1e3)
        if derived_l_star is None:
            derived_l_star = hbm_floor_us

    if cfg.total_flops > 0:
        achieved_tflops = cfg.total_flops / (candidate_median_us * 1e6)
        mfu = achieved_tflops / cfg.cube_peak_tflops
        cube_floor_us = cfg.total_flops / (cfg.cube_peak_tflops * 1e6)
        if derived_l_star is None:
            derived_l_star = cube_floor_us
        elif cfg.l_star_us is None:
            derived_l_star = max(derived_l_star, cube_floor_us)

    return UniversalBenchReceipt(
        schema="mindie-universal-bench/1",
        name=cfg.name,
        passed=not failures,
        failure_reasons=tuple(failures),
        blocks=cfg.blocks,
        replays_per_block=cfg.replays_per_block,
        use_npu_graph=cfg.use_npu_graph,
        cold_l2=cfg.cold_l2,
        cold_l2_strategy=cold_l2_strategy,
        baseline_cold_us=baseline_cold_us,
        candidate_cold_us=candidate_cold_us,
        speedup_cold_x=speedup_cold_x,
        baseline_warm_us=baseline_warm_us,
        candidate_warm_us=candidate_warm_us,
        speedup_warm_x=speedup_warm_x,
        baseline_median_us=baseline_median_us,
        candidate_median_us=candidate_median_us,
        speedup_x=speedup_x,
        ab_block_ratios=ab_ratios,
        ba_block_ratios=ba_ratios,
        order_effect_pct=order_effect_pct,
        block_timings=tuple(block_samples),
        l_star_us=derived_l_star,
        compulsory_hbm_bytes=cfg.compulsory_hbm_bytes,
        total_flops=cfg.total_flops,
        achieved_hbm_gbps=achieved_hbm_gbps,
        mbu=mbu,
        achieved_tflops=achieved_tflops,
        mfu=mfu,
        poison_check_passed=poison_check_passed,
        parity_checked=cfg.check_parity,
        parity_passed=parity_passed,
        rel_l2=rel_l2,
        cosine=cosine,
        max_abs=max_abs,
        nan_or_inf_count=nan_or_inf_count,
        graph_replay_checked=graph_replay_checked,
        graph_replay_deterministic=graph_replay_deterministic,
        eager_vs_graph_max_abs=eager_vs_graph_max_abs,
        device_name=device_name,
        backend=cfg.backend,
        region=cfg.region or cfg.name,
        poison_verified=poison_verified,
        achieved_cold_l2=achieved_cold_l2,
        ring_unique_bytes=ring_unique_bytes,
        graph_replay_passed=graph_replay_passed,
        eager_vs_graph_rel_l2=eager_vs_graph_rel_l2,
        eager_vs_graph_cosine=eager_vs_graph_cosine,
        kernel_identity=f"{cfg.backend}:{cfg.name}@{device_name}",
        checked_outputs=len(cand_outputs),
        graph_replay_checks=cfg.graph_replay_checks if graph_replay_checked else None,
        graph_replay_nonfinite=graph_replay_nonfinite,
        build_purpose=cfg.build_purpose,
    )
