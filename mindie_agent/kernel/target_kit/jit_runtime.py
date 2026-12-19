# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""In-process generational JIT hot-swap runtime shared by `mindie kernel jit` and serving overlays.

[Role] Owns the single-worker generational state machine (`prepare -> load -> warm -> capture ->
validate -> ready -> active -> draining -> retired`), 4-tier cache (build key -> loaded instance ->
captured graph -> immutable active selection), dual-residency HBM budget check, isolated shadow
validation (alternating inputs, strides, poisoned buffers, stale finite output detection),
step-boundary CAS publish, multi-rank coordination, async drain before unload, and safe rollback.
[Invariants]
- Strictly in-process inside the worker that owns the ACL context and captured graphs; never
  injects across PIDs, passes raw pointers across processes, or starts a workstation daemon.
- Fork/restart automatically invalidates all loaded instances and captured graphs.
- Tier-1 build keys ALWAYS delegate to `mindie_agent.kernel.build:build_key`.
- A generation with `GraphPinStatus.PIN_FAILED`, failed validation, or `purpose != "release"`
  NEVER enters the serving benefit ledger; failed validation or pin failure NEVER publishes
  and NEVER corrupts the currently active generation or its captured graph.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from mindie_agent.contracts.factor_contrast import SpecializedSourceSet
from mindie_agent.contracts.jit import (
    ActiveSelection,
    ActiveSelectionKey,
    DualResidencyHbmEstimate,
    GraphBinding,
    GraphPinStatus,
    HbmSwapStrategy,
    JitBuildIdentity,
    JitCandidateSpec,
    JitGenerationState,
    LauncherCapabilityProbe,
    LoadedInstanceKey,
    LoadedInstanceRecord,
    MultiRankCommitDecision,
    MultiRankCommitProposal,
    PhysicalSymbolMapping,
    ShadowValidationCaseResult,
    ShadowValidationReport,
    WindowedLoadSnapshot,
    validate_generation_transition,
)
from mindie_agent.contracts.kernel import (
    UINT64_MAX,
    BuildArtifact,
    BuildMode,
    BuildPurpose,
    CapturedTask,
    DeviceLoad,
    Dispatch,
    ExpectedInvocation,
    FieldKind,
    InvocationKey,
    KernelBackend,
    LoadLog,
    ParameterABI,
    Role,
    Worker,
    require_sha256,
    resolve_scaffold_sku,
)
from mindie_agent.kernel.attribution import (
    ActiveLoadBuffer,
    read_tasks,
    validate_physical_symbol_elf,
)
from mindie_agent.kernel.build import (
    DIRECT_ELF_LINK_FLAGS,
    BuildInputs,
    validate_device_elf,
    validate_entries,
)
from mindie_agent.kernel.build import (
    build_key as canonical_build_key,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    compile_native_launcher,
    pack_abi_args,
)

# Process-local shared launcher handle registry so multiple modules never load duplicate .so copies
# that would issue colliding module_generation IDs.
_LAUNCHER_CACHE_LOCK = threading.Lock()
_LAUNCHER_CDLL_CACHE: dict[Path, tuple[ctypes.CDLL, str]] = {}

# Process-local worker runtime registry used by serving overlays inside the worker process.
_WORKER_RUNTIME_LOCK = threading.Lock()
_WORKER_REG_SEQ: int = 0
_WORKER_RUNTIMES: dict[str, tuple[WorkerRuntimeRegistration, JitRuntime]] = {}

_MINDIE_PIN_STATUS_BY_CODE: Mapping[int, GraphPinStatus] = {
    0: GraphPinStatus.NOT_CAPTURING,
    1: GraphPinStatus.PINNED,
    2: GraphPinStatus.PIN_FAILED,
}

_STATUS_UNWRITTEN_SENTINEL: int = 0xBAD0_0001
_STRIDE_GAP_SENTINEL: float = -777.25
_STRIDE_GAP_CORRUPT_BIT: int = 0x1000
_UNLOAD_STATE_SUCCEEDED: int = 2


@dataclass(frozen=True, slots=True)
class WorkerRuntimeRegistration:
    """Generation-qualified ownership token for an active in-worker JitRuntime."""

    worker_id: str
    process_generation: str
    registration_generation: int


@dataclass(frozen=True, slots=True)
class NativeShadowAbiLayout:
    """Explicitly validated ABI binding map for DirectElfNativeBackend shadow verification."""

    input_field: str
    output_field: str
    count_field: str
    status_field: str
    stride_field: str | None = None
    stride_is_pointer: bool = False


def parse_stride_pattern(stride_pattern: str) -> int:
    """Resolve a declared shadow validation stride pattern into an exact element stride."""
    if stride_pattern == "contiguous":
        return 1
    if stride_pattern == "strided_2x":
        return 2
    raise ValueError(f"unsupported native shadow stride_pattern: {stride_pattern!r}")


def parse_native_shadow_abi(
    abi: ParameterABI,
    *,
    status_buffer_port: str = "status_out",
) -> NativeShadowAbiLayout:
    """Strictly validate and bind ParameterABI fields by name and FieldKind (rejecting unknown shapes)."""
    by_name = {f.name: f for f in abi.fields}
    allowed = {"input", "output", "count", status_buffer_port, "stride"}
    unknown = sorted(set(by_name) - allowed)
    if unknown:
        raise ValueError(
            f"unsupported native shadow ABI shape: unrecognized parameter(s) {unknown}; "
            f"supported fields are input(PTR), output(PTR), count(UINT/SINT), "
            f"{status_buffer_port}(PTR), and optional stride(PTR/UINT/SINT)"
        )
    for req_ptr in ("input", "output", status_buffer_port):
        if req_ptr not in by_name:
            raise ValueError(
                f"unsupported native shadow ABI shape: missing required pointer parameter {req_ptr!r}"
            )
        if by_name[req_ptr].kind is not FieldKind.POINTER:
            raise ValueError(
                f"unsupported native shadow ABI shape: parameter {req_ptr!r} must be FieldKind.POINTER, "
                f"got {by_name[req_ptr].kind.value!r}"
            )
    if "count" not in by_name:
        raise ValueError("unsupported native shadow ABI shape: missing required 'count' parameter")
    if by_name["count"].kind not in (FieldKind.UNSIGNED, FieldKind.SIGNED):
        raise ValueError(
            f"unsupported native shadow ABI shape: 'count' must be UNSIGNED/SIGNED, got {by_name['count'].kind.value!r}"
        )
    stride_field: str | None = None
    stride_is_pointer = False
    if "stride" in by_name:
        stride_field = "stride"
        skind = by_name["stride"].kind
        if skind is FieldKind.POINTER:
            stride_is_pointer = True
        elif skind in (FieldKind.UNSIGNED, FieldKind.SIGNED):
            stride_is_pointer = False
        else:
            raise ValueError(
                f"unsupported native shadow ABI shape: 'stride' must be POINTER or UNSIGNED/SIGNED, "
                f"got {skind.value!r}"
            )
    return NativeShadowAbiLayout(
        input_field="input",
        output_field="output",
        count_field="count",
        status_field=status_buffer_port,
        stride_field=stride_field,
        stride_is_pointer=stride_is_pointer,
    )


def build_native_shadow_abi_values(
    layout: NativeShadowAbiLayout,
    *,
    input_buf: object,
    output_buf: object,
    count: int,
    status_buf: object,
    stride_val: int = 1,
    stride_buf: object | None = None,
) -> dict[str, object]:
    """Assemble exact named ABI argument values from a validated NativeShadowAbiLayout."""
    if stride_val > 1 and layout.stride_field is None:
        raise ValueError(
            f"ABI lacks 'stride' field required to honestly execute non-contiguous stride={stride_val}"
        )
    values: dict[str, object] = {
        layout.input_field: input_buf,
        layout.output_field: output_buf,
        layout.count_field: count,
        layout.status_field: status_buf,
    }
    if layout.stride_field is not None:
        if layout.stride_is_pointer:
            if stride_buf is None:
                raise ValueError("pointer-typed ABI 'stride' field requires a device stride buffer")
            values[layout.stride_field] = stride_buf
        else:
            values[layout.stride_field] = stride_val
    return values


def resolve_physical_device_id(logical_device_id: int) -> int:
    """Map logical torch_npu device index to physical Ascend die ID via ASCEND_RT_VISIBLE_DEVICES."""
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not raw:
        return logical_device_id
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if 0 <= logical_device_id < len(parts) and parts[logical_device_id].isdigit():
        return int(parts[logical_device_id])
    return logical_device_id


def select_profiler_op_summary_csv(
    trace_root: Path,
    *,
    expected_device_id: int | None = None,
) -> bytes | None:
    """Select and identity-verify one captured op_summary*.csv from a fresh profiler output tree."""
    root = trace_root.resolve()
    if not root.is_dir():
        return None
    raw_candidates = sorted(root.rglob("op_summary*.csv"))
    verified: list[tuple[Path, str, bytes]] = []
    for cand in raw_candidates:
        if cand.is_symlink() or not cand.is_file():
            continue
        data = cand.read_bytes()
        if not data.strip():
            continue
        sha = hashlib.sha256(data).hexdigest()
        tasks = read_tasks(data, sha)
        if not tasks:
            continue
        if expected_device_id is not None and any(t.device_id != expected_device_id for t in tasks):
            continue
        verified.append((cand, sha, data))
    if not verified:
        return None
    # Prefer canonical ASCEND_PROFILER_OUTPUT when both canonical and mirrored subdirs exist.
    ascend_out = [item for item in verified if "ASCEND_PROFILER_OUTPUT" in item[0].parts]
    chosen = ascend_out if ascend_out else verified
    unique_by_sha: dict[str, bytes] = {}
    for _path, sha, data in chosen:
        unique_by_sha[sha] = data
    if len(unique_by_sha) > 1:
        paths = [str(item[0]) for item in chosen]
        raise ValueError(f"ambiguous profiler op_summary CSVs in single-step trace directory: {paths}")
    return next(iter(unique_by_sha.values()))


def _require_npu_torch() -> tuple[Any, Any]:
    """Lazily import torch and torch_npu only inside NPU-execution methods."""
    import torch
    import torch_npu  # noqa: F401

    npu_backend: Any = vars(torch).get("npu")
    if npu_backend is None or not bool(npu_backend.is_available()):
        raise RuntimeError("Ascend NPU device is not available in current torch_npu runtime")
    return torch, npu_backend


def _lookup_int(table: Mapping[Any, int], key: Any, default: int) -> int:
    if key in table:
        return table[key]
    return default


def _lookup_pin_status(code: int) -> GraphPinStatus:
    if code in _MINDIE_PIN_STATUS_BY_CODE:
        return _MINDIE_PIN_STATUS_BY_CODE[code]
    return GraphPinStatus.PIN_FAILED


class _MindieElfLoadReceipt(ctypes.Structure):
    _fields_ = (
        ("load_rc", ctypes.c_int32),
        ("lookup_rc", ctypes.c_int32),
        ("module_generation", ctypes.c_uint64),
        ("function_generation", ctypes.c_uint64),
        ("func_handle", ctypes.c_void_p),
    )


class _MindieElfCapabilities(ctypes.Structure):
    _fields_ = (
        ("runtime_available", ctypes.c_int32),
        ("load_from_data_available", ctypes.c_int32),
        ("capture_get_info_available", ctypes.c_int32),
        ("destroy_register_callback_available", ctypes.c_int32),
        ("torch_npu_queue_available", ctypes.c_int32),
        ("graph_hot_swap_supported", ctypes.c_int32),
        ("launcher_abi_version", ctypes.c_uint32),
    )


class _MindieElfUnloadStatus(ctypes.Structure):
    _fields_ = (
        ("module_generation", ctypes.c_uint64),
        ("state", ctypes.c_int32),
        ("unload_rc", ctypes.c_int32),
        ("monotonic_ns", ctypes.c_int64),
        ("realtime_ns", ctypes.c_int64),
    )


def _bind_jit_launcher_ctypes(lib: ctypes.CDLL) -> None:
    lib.mindie_elf_runtime_available.argtypes = ()
    lib.mindie_elf_runtime_available.restype = ctypes.c_int32
    lib.mindie_elf_torch_npu_queue_available.argtypes = ()
    lib.mindie_elf_torch_npu_queue_available.restype = ctypes.c_int32
    lib.mindie_elf_probe_capabilities.argtypes = (ctypes.POINTER(_MindieElfCapabilities),)
    lib.mindie_elf_probe_capabilities.restype = ctypes.c_int32
    lib.mindie_elf_load_entry.argtypes = (
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_MindieElfLoadReceipt),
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
    lib.mindie_elf_pin_capturing_stream.argtypes = (
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    lib.mindie_elf_pin_capturing_stream.restype = ctypes.c_int32
    lib.mindie_elf_launch_checked_ex.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    )
    lib.mindie_elf_launch_checked_ex.restype = ctypes.c_int32
    lib.mindie_elf_module_refcount.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_module_refcount.restype = ctypes.c_int32
    lib.mindie_elf_bound_graph_count.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_bound_graph_count.restype = ctypes.c_int32
    lib.mindie_elf_pin_module.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_pin_module.restype = ctypes.c_int32
    lib.mindie_elf_unpin_module.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_unpin_module.restype = ctypes.c_int32
    lib.mindie_elf_unload.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_unload.restype = ctypes.c_int32
    lib.mindie_elf_pending_reclaim_count.argtypes = ()
    lib.mindie_elf_pending_reclaim_count.restype = ctypes.c_int32
    lib.mindie_elf_drain_reclaim_queue.argtypes = (ctypes.POINTER(ctypes.c_uint32),)
    lib.mindie_elf_drain_reclaim_queue.restype = ctypes.c_int32
    lib.mindie_elf_get_physical_unload_ns.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_get_physical_unload_ns.restype = ctypes.c_int64
    lib.mindie_elf_get_physical_unload_realtime_ns.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_get_physical_unload_realtime_ns.restype = ctypes.c_int64
    lib.mindie_elf_get_unload_status.argtypes = (
        ctypes.c_uint64,
        ctypes.POINTER(_MindieElfUnloadStatus),
    )
    lib.mindie_elf_get_unload_status.restype = ctypes.c_int32
    lib.mindie_elf_get_last_launch_ids.argtypes = (
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    )
    lib.mindie_elf_get_last_launch_ids.restype = ctypes.c_int32
    if bool(lib.mindie_elf_torch_npu_queue_available()):
        lib.mindie_elf_get_current_npu_stream.argtypes = (ctypes.c_int32,)
        lib.mindie_elf_get_current_npu_stream.restype = ctypes.c_void_p
        lib.mindie_elf_launch_torch_npu_checked.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
        )
        lib.mindie_elf_launch_torch_npu_checked.restype = ctypes.c_int32


def load_shared_launcher(
    launcher_so: Path | str | None = None,
    *,
    build_dir: Path | str | None = None,
    compiler: str = "g++",
    enable_torch_npu_queue: bool = False,
) -> tuple[ctypes.CDLL, Path, str]:
    """Load or compile the singleton process-local launcher library and return `(cdll, path, sha256)`."""
    if launcher_so is not None:
        lib_path = Path(launcher_so).resolve()
        if not lib_path.is_file():
            raise FileNotFoundError(f"native launcher shared library not found: {lib_path}")
    else:
        target_dir = Path(build_dir).resolve() if build_dir is not None else Path.cwd() / ".mindie_jit_launcher"
        built = compile_native_launcher(
            target_dir,
            compiler=compiler,
            enable_torch_npu_queue=enable_torch_npu_queue,
        )
        lib_path = built.library_path.resolve()

    with _LAUNCHER_CACHE_LOCK:
        if lib_path in _LAUNCHER_CDLL_CACHE:
            lib, lib_sha = _LAUNCHER_CDLL_CACHE[lib_path]
            return lib, lib_path, lib_sha
        lib_sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
        lib = ctypes.CDLL(str(lib_path))
        _bind_jit_launcher_ctypes(lib)
        _LAUNCHER_CDLL_CACHE[lib_path] = (lib, lib_sha)
        return lib, lib_path, lib_sha


def probe_native_launcher_capabilities(
    launcher_so: Path | str | None = None,
    *,
    build_dir: Path | str | None = None,
    compiler: str = "g++",
    enable_torch_npu_queue: bool = False,
) -> LauncherCapabilityProbe:
    """Probe target-SDK ACLGraph pin/destroy-callback capability via the compiled native launcher."""
    try:
        lib, _path, _sha = load_shared_launcher(
            launcher_so,
            build_dir=build_dir,
            compiler=compiler,
            enable_torch_npu_queue=enable_torch_npu_queue,
        )
    except TimeoutError:
        raise
    except (OSError, FileNotFoundError, RuntimeError, AttributeError) as exc:
        return LauncherCapabilityProbe(
            runtime_available=False,
            load_from_data_available=False,
            capture_get_info_available=False,
            destroy_register_callback_available=False,
            torch_npu_queue_available=False,
            launcher_abi_version=0,
            graph_hot_swap_supported=False,
            reason=f"launcher unavailable: {exc}",
        )

    caps = _MindieElfCapabilities()
    rc = int(lib.mindie_elf_probe_capabilities(ctypes.byref(caps)))
    if rc != 0:
        return LauncherCapabilityProbe(
            runtime_available=False,
            load_from_data_available=False,
            capture_get_info_available=False,
            destroy_register_callback_available=False,
            torch_npu_queue_available=False,
            launcher_abi_version=0,
            graph_hot_swap_supported=False,
            reason=f"mindie_elf_probe_capabilities failed with rc={rc}",
        )

    runtime_ok = caps.runtime_available == 1
    load_data_ok = caps.load_from_data_available == 1
    capture_ok = caps.capture_get_info_available == 1
    destroy_cb_ok = caps.destroy_register_callback_available == 1
    tq_ok = caps.torch_npu_queue_available == 1
    graph_ok = caps.graph_hot_swap_supported == 1 and runtime_ok and capture_ok and destroy_cb_ok
    if graph_ok:
        reason = "target SDK supports Direct-ELF loading and ACLGraph destroy-callback pinning"
    elif not runtime_ok:
        reason = "libascendcl.so Direct-ELF symbols unavailable on this host"
    elif not capture_ok:
        reason = "aclmdlRICaptureGetInfo missing; graph hot-swap rejected fail-closed"
    elif not destroy_cb_ok:
        reason = "aclmdlRIDestroyRegisterCallback missing; graph hot-swap rejected fail-closed"
    else:
        reason = "launcher capability probe reported graph hot-swap unsupported"

    return LauncherCapabilityProbe(
        runtime_available=runtime_ok,
        load_from_data_available=load_data_ok,
        capture_get_info_available=capture_ok,
        destroy_register_callback_available=destroy_cb_ok,
        torch_npu_queue_available=tq_ok,
        launcher_abi_version=int(caps.launcher_abi_version),
        graph_hot_swap_supported=graph_ok,
        reason=reason,
    )


def compute_jit_build_key(
    *,
    source: Path,
    preprocessed: bytes,
    dependencies: Sequence[Path],
    compiler_id: str,
    linker_id: str,
    sdk: str,
    abi: ParameterABI,
    mode: BuildMode,
    compile_flags: Sequence[str],
    physical_entry: str,
    sku: str,
    template_version: str,
    constexpr_digest: str,
    purpose: str,
    backend: str,
    lowering_version: str,
    environment: Sequence[tuple[str, str | None]] = (),
    link_flags: Sequence[str] = DIRECT_ELF_LINK_FLAGS,
) -> str:
    """Compute a Tier-1 JIT build key strictly through S04's canonical `mindie_agent.kernel.build:build_key`."""
    canonical_sku = resolve_scaffold_sku(sku)
    require_sha256(constexpr_digest)
    inputs = BuildInputs(
        source=source,
        preprocessed=preprocessed,
        dependencies=tuple(dependencies),
        compiler=compiler_id,
        linker=linker_id,
        sdk=sdk,
        abi_sha256=abi.digest,
        mode=mode,
        compile_flags=tuple(compile_flags),
        link_flags=tuple(link_flags),
        environment=tuple(environment),
        entries=(physical_entry,),
        sku=canonical_sku,
        purpose=BuildPurpose(purpose),
        template_version=template_version,
        constexpr_defines=(f"MINDIE_JIT_CONSTEXPR={constexpr_digest}",),
        backend=KernelBackend(backend),
        lowering=lowering_version,
    )
    return canonical_build_key(inputs)


def evaluate_dual_residency_hbm(
    *,
    hbm_budget_bytes: int,
    current_used_bytes: int,
    active_a_bytes: int,
    candidate_b_bytes: int,
    baseline_weights_bytes: int,
    graph_pool_bytes: int,
    workspace_bytes: int,
    shadow_state_bytes: int,
    capture_temp_bytes: int,
    has_rollback_baseline: bool,
    allow_drain_then_swap: bool = False,
    retained_resident_bytes: int = 0,
) -> DualResidencyHbmEstimate:
    """Evaluate total-resident peak HBM before loading B while active A and retained generations stay resident."""
    peak = (
        current_used_bytes
        + active_a_bytes
        + retained_resident_bytes
        + candidate_b_bytes
        + baseline_weights_bytes
        + graph_pool_bytes
        + workspace_bytes
        + shadow_state_bytes
        + capture_temp_bytes
    )
    strategy: HbmSwapStrategy
    if peak <= hbm_budget_bytes:
        strategy = "dual_resident"
    elif allow_drain_then_swap and not has_rollback_baseline and (peak - active_a_bytes) <= hbm_budget_bytes:
        strategy = "drain_then_swap"
    else:
        # Never unload the sole rollback baseline A before B is validated.
        strategy = "reject_hot_swap"
    return DualResidencyHbmEstimate(
        hbm_budget_bytes=hbm_budget_bytes,
        current_used_bytes=current_used_bytes,
        active_a_bytes=active_a_bytes,
        candidate_b_bytes=candidate_b_bytes,
        baseline_weights_bytes=baseline_weights_bytes,
        graph_pool_bytes=graph_pool_bytes,
        workspace_bytes=workspace_bytes,
        shadow_state_bytes=shadow_state_bytes,
        capture_temp_bytes=capture_temp_bytes,
        strategy=strategy,
        retained_resident_bytes=retained_resident_bytes,
    )


class JitBuildCache:
    """Tier-1 content-addressed disk cache tracking entry byte sizes, active refs, and quarantine."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._quarantine_dir = self._root / ".quarantine"
        self._lock = threading.Lock()
        self._active_refs: dict[str, int] = {}
        self._sizes: dict[str, int] = {}
        self._identities: dict[str, JitBuildIdentity] = {}

    @property
    def root(self) -> Path:
        return self._root

    def _entry_dir(self, build_key: str) -> Path:
        require_sha256(build_key)
        return self._root / build_key

    def publish_bytes(
        self,
        identity: JitBuildIdentity,
        elf_bytes: bytes,
        abi: ParameterABI,
        mapping: PhysicalSymbolMapping,
    ) -> tuple[Path, bool]:
        """Validate ELF bytes, verify digest, and atomically publish into the Tier-1 cache."""
        actual_sha = hashlib.sha256(elf_bytes).hexdigest()
        if actual_sha != identity.artifact_sha256:
            raise ValueError("ELF bytes SHA-256 disagrees with JitBuildIdentity.artifact_sha256")
        validate_physical_symbol_elf(elf_bytes, mapping, abi)

        target = self._entry_dir(identity.build_key)
        with self._lock:
            if target.is_dir():
                existing = target / "kernel.elf"
                if existing.is_file() and hashlib.sha256(existing.read_bytes()).hexdigest() == actual_sha:
                    self._sizes[identity.build_key] = len(elf_bytes)
                    self._identities[identity.build_key] = identity
                    return existing, True
                self._quarantine_locked(identity.build_key, "corrupt_existing_cache_entry")

            stage = self._root / f".stage-{identity.build_key[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            stage.mkdir(mode=0o700, parents=True, exist_ok=False)
            elf_stage = stage / "kernel.elf"
            elf_stage.write_bytes(elf_bytes)
            elf_stage.chmod(0o600)
            try:
                stage.rename(target)
            except TimeoutError:
                raise
            except OSError:
                shutil.rmtree(stage, ignore_errors=True)
                existing = target / "kernel.elf"
                if existing.is_file() and hashlib.sha256(existing.read_bytes()).hexdigest() == actual_sha:
                    self._sizes[identity.build_key] = len(elf_bytes)
                    self._identities[identity.build_key] = identity
                    return existing, True
                raise
            self._sizes[identity.build_key] = len(elf_bytes)
            self._identities[identity.build_key] = identity
            return target / "kernel.elf", False

    def read_verified(
        self,
        build_key: str,
        expected_sha256: str,
        abi: ParameterABI,
        mapping: PhysicalSymbolMapping,
    ) -> bytes | None:
        """Read cached ELF bytes only after re-verifying SHA-256, symbol & ABI; quarantine corruption."""
        target = self._entry_dir(build_key)
        elf_path = target / "kernel.elf"
        with self._lock:
            if not target.is_dir():
                return None
            if not elf_path.is_file() or elf_path.is_symlink():
                self._quarantine_locked(build_key, "missing_or_symlink_elf")
                return None
            data = elf_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected_sha256:
                self._quarantine_locked(build_key, "sha256_mismatch")
                return None
            try:
                validate_physical_symbol_elf(data, mapping, abi)
            except ValueError:
                self._quarantine_locked(build_key, "invalid_elf_or_symbol")
                raise
            self._sizes[build_key] = len(data)
            return data

    def _quarantine_locked(self, build_key: str, reason: str) -> Path | None:
        target = self._entry_dir(build_key)
        if not target.exists():
            return None
        self._quarantine_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest = self._quarantine_dir / f"{build_key[:16]}-{reason}-{uuid.uuid4().hex[:8]}"
        target.rename(dest)
        self._sizes.pop(build_key, None)
        return dest

    def retain(self, build_key: str) -> None:
        with self._lock:
            self._active_refs[build_key] = _lookup_int(self._active_refs, build_key, 0) + 1

    def release(self, build_key: str) -> None:
        with self._lock:
            current = _lookup_int(self._active_refs, build_key, 0)
            if current <= 0:
                raise ValueError(f"cannot release build cache key {build_key!r} with zero active refs")
            if current == 1:
                del self._active_refs[build_key]
            else:
                self._active_refs[build_key] = current - 1

    def evict_unused(self, build_key: str) -> bool:
        """Evict a disk cache entry only when no in-process generation still references it."""
        target = self._entry_dir(build_key)
        with self._lock:
            if build_key in self._active_refs and self._active_refs[build_key] > 0:
                raise RuntimeError(f"refusing to evict build_key {build_key!r} while in-process refs are active")
            if not target.exists():
                return False
            shutil.rmtree(target)
            self._sizes.pop(build_key, None)
            self._identities.pop(build_key, None)
            return True

    def total_cached_bytes(self) -> int:
        with self._lock:
            return sum(self._sizes.values())


@dataclass(frozen=True, slots=True)
class ShadowValidationCase:
    """One deterministic shadow-copy input case with independent expected reference outputs."""

    case_id: str
    inputs: tuple[float, ...]
    expected_outputs: tuple[float, ...]
    stride_pattern: str = "contiguous"
    poison_value: float = float("nan")
    allow_inplace_alias: bool = False

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not self.inputs or not self.expected_outputs:
            raise ValueError("ShadowValidationCase requires non-empty inputs and expected_outputs")
        if any(not math.isfinite(v) for v in (*self.inputs, *self.expected_outputs)):
            raise ValueError("ShadowValidationCase inputs and expected_outputs must be finite")


def _check_deadline_ns(deadline_ns: int | None, stage: str) -> None:
    if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
        raise TimeoutError(f"JIT operation exceeded monotonic deadline at stage {stage!r}")


@dataclass(frozen=True, slots=True)
class TargetHbmCostMeasurement:
    """Measured target-side HBM footprint used for production admission when plan costs are unset."""

    current_used_bytes: int
    candidate_resident_bytes: int
    graph_pool_bytes: int
    shadow_state_bytes: int
    capture_temp_bytes: int
    source: str

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("TargetHbmCostMeasurement.source must be non-empty")
        for label, val in (
            ("current_used_bytes", self.current_used_bytes),
            ("candidate_resident_bytes", self.candidate_resident_bytes),
            ("shadow_state_bytes", self.shadow_state_bytes),
        ):
            if type(val) is not int or val <= 0:
                raise ValueError(f"TargetHbmCostMeasurement.{label} must be a positive integer, got {val!r}")
        for label, val in (
            ("graph_pool_bytes", self.graph_pool_bytes),
            ("capture_temp_bytes", self.capture_temp_bytes),
        ):
            if type(val) is not int or val < 0:
                raise ValueError(f"TargetHbmCostMeasurement.{label} must be a non-negative integer, got {val!r}")


@dataclass(frozen=True, slots=True)
class ShadowExecutionOutcome:
    """Raw device execution observation from one shadow validation or step launch."""

    status_error_bits: int
    status_address_generation: int
    stream_id: int
    task_id: int
    start_ns: int
    end_ns: int
    duration_ns: int
    block_dim: int = 1
    host_orchestration_ns: int = 0


@dataclass(frozen=True, slots=True)
class LoadedNativeHandle:
    """Loaded Tier-2 module/function handle returned by an execution backend."""

    physical_entry: str
    device_sha256: str
    abi_sha256: str
    launcher_abi_sha256: str
    module_generation: int
    function_generation: int
    func_handle: int
    load_rc: int
    lookup_rc: int
    loaded_ns: int
    block_dim: int = 1


@dataclass(frozen=True, slots=True)
class CapturedGraphHandle:
    """Captured Tier-3 ACLGraph handle with explicit pin status and binding."""

    graph_generation: int
    model_id: int
    pin_status: GraphPinStatus
    eager_fallback_detected: bool
    binding: GraphBinding
    stream_id: int
    task_id: int
    sequence: int = 0
    native_graph_obj: object = None


@dataclass(frozen=True, slots=True)
class StreamCompletionEvent:
    """Cross-stream completion marker awaited before retiring a drained generation."""

    stream_id: int
    event_id: int
    recorded_ns: int
    completed: bool = False


class JitExecutionBackend(Protocol):
    """Real execution backend protocol implemented by DirectElfNativeBackend and ControlledElfBackend."""

    def probe_capabilities(self) -> LauncherCapabilityProbe: ...

    def load_image(
        self,
        *,
        elf_bytes: bytes,
        elf_path: Path | None,
        physical_entry: str,
        abi: ParameterABI,
        expected_artifact_sha256: str | None = None,
        block_dim: int = 1,
    ) -> LoadedNativeHandle: ...

    def capture_graph(
        self,
        handle: LoadedNativeHandle,
        *,
        stream_id: int,
        block_dim: int,
        port_address_generations: tuple[tuple[str, int], ...],
        fixed_scalars: tuple[tuple[str, str], ...],
        status_buffer_port: str,
        status_address_generation: int,
        workspace_bytes: int,
        role: Role,
        phase: str,
        bucket: int,
        weight_layout: str,
        concurrent_slot: int,
    ) -> CapturedGraphHandle: ...

    def execute_shadow_case(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        case: ShadowValidationCase,
        *,
        output_buffer: list[float],
        readonly_input_copy: list[float],
    ) -> ShadowExecutionOutcome: ...

    def execute_step(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        *,
        stream_id: int,
        inputs: Sequence[float],
    ) -> tuple[list[float], ShadowExecutionOutcome]: ...

    def record_stream_event(self, stream_id: int) -> StreamCompletionEvent: ...

    def wait_stream_events(self, events: Sequence[StreamCompletionEvent]) -> None: ...

    def release_graph(self, graph: CapturedGraphHandle) -> None: ...

    def drain_reclaim_queue(self) -> int: ...

    def request_unload(self, module_generation: int) -> None: ...

    def module_refcount(self, module_generation: int) -> int: ...

    def physical_unload_ns(self, module_generation: int) -> int | None: ...

    def collect_device_trace_csv(self) -> bytes | None: ...

    def measure_target_hbm_costs(
        self,
        *,
        elf_bytes: bytes,
        capture_graph: bool,
    ) -> TargetHbmCostMeasurement | None: ...


@dataclass(slots=True)
class _NativeGraphSlot:
    """Owned device tensors and captured ACLGraph state with exclusive per-slot serialization lock."""

    graph: Any
    sample_in: Any
    sample_out: Any
    status_buf: Any
    status_ptr: int
    status_addr_gen: int
    stride_buf: Any | None
    captured_stride: int
    stream: Any
    layout: NativeShadowAbiLayout
    bound_count: int
    block_dim: int = 1
    slot_lock: threading.Lock = field(default_factory=threading.Lock)
    released: bool = False


class DirectElfNativeBackend:
    """Live Ascend NPU backend powered by compiled `acl_graph_elf_launcher.cpp` + lazy `torch_npu`."""

    def __init__(
        self,
        *,
        launcher_so: Path | str | None = None,
        build_dir: Path | str | None = None,
        compiler: str = "g++",
        enable_torch_npu_queue: bool = True,
        device_id: int = 0,
        capture_buffer_elems: int = 16,
    ) -> None:
        if type(capture_buffer_elems) is not int or capture_buffer_elems < 1:
            raise ValueError(f"capture_buffer_elems must be a positive integer, got {capture_buffer_elems!r}")
        self._lib, self._lib_path, self._lib_sha = load_shared_launcher(
            launcher_so,
            build_dir=build_dir,
            compiler=compiler,
            enable_torch_npu_queue=enable_torch_npu_queue,
        )
        self._enable_torch_npu_queue = enable_torch_npu_queue
        self._device_id = device_id
        self._capture_buffer_elems = capture_buffer_elems
        self._context_initialized = False
        self._graph_gen_counter = 0
        self._event_counter = 0
        self._addr_gen_counter = 0
        self._lock = threading.Lock()
        self._abis_by_gen: dict[int, ParameterABI] = {}
        self._handles_by_gen: dict[int, LoadedNativeHandle] = {}
        self._block_dims_by_gen: dict[int, int] = {}
        self._native_graphs: dict[int, _NativeGraphSlot] = {}
        self._tensor_addr_gens: dict[tuple[int, int], int] = {}
        self._profiler_attribution_mode = False

    @property
    def profiler_attribution_mode(self) -> bool:
        return self._profiler_attribution_mode

    @contextmanager
    def profiler_attribution_guard(self) -> Iterator[None]:
        """Enable CNTVCT/CLOCK_REALTIME attribution window guard strictly inside profiler passes."""
        prev = self._profiler_attribution_mode
        self._profiler_attribution_mode = True
        try:
            yield
        finally:
            self._profiler_attribution_mode = prev

    def measure_target_hbm_costs(
        self,
        *,
        elf_bytes: bytes,
        capture_graph: bool,
    ) -> TargetHbmCostMeasurement:
        """Measure actual device HBM occupancy and transient buffer footprints on live Ascend NPU."""
        _torch_mod, npu_mod = self._ensure_npu_context()
        free_b, total_b = npu_mod.mem_get_info(self._device_id)
        used_b = max(4096, int(total_b) - int(free_b))
        page_aligned_elf = max(4096, ((len(elf_bytes) + 4095) // 4096) * 4096)
        shadow_elems = self._capture_buffer_elems * 2
        shadow_bytes = max(4096, ((shadow_elems * 4 * 2 + 64 + 4095) // 4096) * 4096)
        graph_pool = shadow_bytes if capture_graph else 0
        capture_temp = shadow_bytes if capture_graph else 0
        return TargetHbmCostMeasurement(
            current_used_bytes=used_b,
            candidate_resident_bytes=page_aligned_elf,
            graph_pool_bytes=graph_pool,
            shadow_state_bytes=shadow_bytes,
            capture_temp_bytes=capture_temp,
            source="torch_npu.mem_get_info",
        )

    def _allocate_addr_gen(self, tensor: Any) -> int:
        ptr = int(tensor.data_ptr())
        key = (id(tensor), ptr)
        with self._lock:
            self._addr_gen_counter += 1
            gen = self._addr_gen_counter
            self._tensor_addr_gens[key] = gen
            return gen

    def _lookup_addr_gen(self, tensor: Any) -> int:
        ptr = int(tensor.data_ptr())
        key = (id(tensor), ptr)
        with self._lock:
            existing = self._tensor_addr_gens.get(key)
            if existing is not None:
                return existing
            self._addr_gen_counter += 1
            gen = self._addr_gen_counter
            self._tensor_addr_gens[key] = gen
            return gen

    def _ensure_npu_context(self) -> tuple[Any, Any]:
        torch_mod, npu_mod = _require_npu_torch()
        npu_mod.set_device(self._device_id)
        if not self._context_initialized:
            npu_mod.init()
            self._context_initialized = True
        return torch_mod, npu_mod

    def probe_capabilities(self) -> LauncherCapabilityProbe:
        return probe_native_launcher_capabilities(
            self._lib_path,
            enable_torch_npu_queue=self._enable_torch_npu_queue,
        )

    def _verify_immutable_elf_path(self, elf_path: Path, expected_sha: str) -> tuple[int, int, int, int]:
        if elf_path.is_symlink() or not elf_path.is_file():
            raise ValueError(f"fallback ELF path must be an immutable regular non-symlink file: {elf_path}")
        st = elf_path.stat()
        if st.st_mode & 0o022 or (os.name == "posix" and st.st_uid != os.getuid()):
            raise ValueError(f"untrusted fallback ELF file permissions or owner: {elf_path}")
        disk_sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
        if disk_sha != expected_sha:
            raise ValueError(
                f"fallback ELF file digest {disk_sha} disagrees with authoritative artifact_sha256 {expected_sha}"
            )
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

    def load_image(
        self,
        *,
        elf_bytes: bytes,
        elf_path: Path | None,
        physical_entry: str,
        abi: ParameterABI,
        expected_artifact_sha256: str | None = None,
        block_dim: int = 1,
    ) -> LoadedNativeHandle:
        if type(block_dim) is not int or block_dim < 1:
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")
        actual_sha = hashlib.sha256(elf_bytes).hexdigest()
        if expected_artifact_sha256 is not None:
            require_sha256(expected_artifact_sha256)
            if actual_sha != expected_artifact_sha256:
                raise ValueError(
                    f"ELF bytes digest {actual_sha} disagrees with authoritative "
                    f"artifact_sha256 {expected_artifact_sha256}"
                )
        target_sha = expected_artifact_sha256 if expected_artifact_sha256 is not None else actual_sha

        caps = self.probe_capabilities()
        if not caps.runtime_available:
            raise RuntimeError(f"cannot load Direct-ELF image: {caps.reason}")
        self._ensure_npu_context()
        receipt = _MindieElfLoadReceipt()
        entry_b = physical_entry.encode("utf-8")
        abi_b = abi.digest.encode("ascii")
        loaded_ns = time.time_ns()
        if caps.load_from_data_available:
            buf = ctypes.create_string_buffer(elf_bytes, len(elf_bytes))
            rc = int(
                self._lib.mindie_elf_load_from_data(
                    ctypes.byref(buf), len(elf_bytes), entry_b, abi_b, ctypes.byref(receipt)
                )
            )
        elif elf_path is not None and elf_path.is_file():
            # Fallback file loading: require immutable regular file verified before AND after load.
            before_stat = self._verify_immutable_elf_path(elf_path, target_sha)
            rc = int(
                self._lib.mindie_elf_load_entry(
                    str(elf_path).encode("utf-8"), entry_b, abi_b, ctypes.byref(receipt)
                )
            )
            if rc == 0 and receipt.func_handle:
                try:
                    after_stat = self._verify_immutable_elf_path(elf_path, target_sha)
                    if after_stat != before_stat:
                        raise ValueError(f"fallback ELF file mutated during load: {elf_path}")
                except Exception:
                    self._lib.mindie_elf_unload(ctypes.c_uint64(int(receipt.module_generation)))
                    raise
        else:
            raise RuntimeError("aclrtBinaryLoadFromData unavailable and no immutable ELF path provided")
        if rc != 0 or not receipt.func_handle:
            raise RuntimeError(
                f"Direct-ELF load failed for {physical_entry!r}: "
                f"rc={rc}, load_rc={receipt.load_rc}, lookup_rc={receipt.lookup_rc}"
            )
        handle = LoadedNativeHandle(
            physical_entry=physical_entry,
            device_sha256=target_sha,
            abi_sha256=abi.digest,
            launcher_abi_sha256=self._lib_sha,
            module_generation=int(receipt.module_generation),
            function_generation=int(receipt.function_generation),
            func_handle=int(receipt.func_handle),
            load_rc=int(receipt.load_rc),
            lookup_rc=int(receipt.lookup_rc),
            loaded_ns=loaded_ns,
            block_dim=block_dim,
        )
        with self._lock:
            self._abis_by_gen[handle.module_generation] = abi
            self._handles_by_gen[handle.module_generation] = handle
            self._block_dims_by_gen[handle.module_generation] = block_dim
        return handle

    def capture_graph(
        self,
        handle: LoadedNativeHandle,
        *,
        stream_id: int,
        block_dim: int,
        port_address_generations: tuple[tuple[str, int], ...],
        fixed_scalars: tuple[tuple[str, str], ...],
        status_buffer_port: str,
        status_address_generation: int,
        workspace_bytes: int,
        role: Role,
        phase: str,
        bucket: int,
        weight_layout: str,
        concurrent_slot: int,
    ) -> CapturedGraphHandle:
        abi = self._abis_by_gen[handle.module_generation]
        layout = parse_native_shadow_abi(abi, status_buffer_port=status_buffer_port)
        fixed_map = dict(fixed_scalars)
        cap_stride = int(fixed_map["stride"]) if "stride" in fixed_map else 1
        if cap_stride < 1:
            raise ValueError(f"invalid capture stride {cap_stride}")
        if cap_stride > 1 and layout.stride_field is None:
            raise ValueError(f"ABI lacks 'stride' field required to capture stride={cap_stride}")

        caps = self.probe_capabilities()
        if not caps.graph_hot_swap_supported:
            with self._lock:
                self._graph_gen_counter += 1
                gen = self._graph_gen_counter
            binding = GraphBinding(
                artifact_sha256=handle.device_sha256,
                module_generation=handle.module_generation,
                function_generation=handle.function_generation,
                graph_generation=gen,
                role=role,
                phase=phase,
                bucket=bucket,
                weight_layout=weight_layout,
                concurrent_slot=concurrent_slot,
                block_dim=block_dim,
                port_address_generations=port_address_generations,
                fixed_scalars=fixed_scalars,
                status_buffer_port=status_buffer_port,
                status_address_generation=status_address_generation,
                workspace_bytes=workspace_bytes,
                model_id=None,
                pin_status=GraphPinStatus.PIN_FAILED,
            )
            return CapturedGraphHandle(
                graph_generation=gen,
                model_id=0,
                pin_status=GraphPinStatus.PIN_FAILED,
                eager_fallback_detected=False,
                binding=binding,
                stream_id=stream_id,
                task_id=gen,
            )

        torch_mod, npu_mod = _require_npu_torch()
        dev = f"npu:{self._device_id}"
        stream = npu_mod.Stream(device=self._device_id)
        graph = npu_mod.NPUGraph()
        buf_elems = self._capture_buffer_elems
        max_stride = max(cap_stride, 2 if layout.stride_is_pointer else cap_stride)
        sample_in = torch_mod.zeros(buf_elems * max_stride, device=dev, dtype=torch_mod.float32)
        sample_out = torch_mod.zeros(buf_elems * max_stride, device=dev, dtype=torch_mod.float32)
        status_buf = torch_mod.full((2,), _STATUS_UNWRITTEN_SENTINEL, device=dev, dtype=torch_mod.int64)
        actual_status_gen = self._allocate_addr_gen(status_buf)
        stride_buf = (
            torch_mod.tensor([cap_stride], device=dev, dtype=torch_mod.int64)
            if layout.stride_is_pointer
            else None
        )
        abi_vals = build_native_shadow_abi_values(
            layout,
            input_buf=sample_in,
            output_buf=sample_out,
            count=buf_elems,
            status_buf=status_buf,
            stride_val=cap_stride,
            stride_buf=stride_buf,
        )
        packed = pack_abi_args(abi, abi_vals)
        arg_buf = ctypes.create_string_buffer(packed, len(packed))
        use_queue = self._enable_torch_npu_queue and bool(self._lib.mindie_elf_torch_npu_queue_available())
        if use_queue:
            before_bound = int(self._lib.mindie_elf_bound_graph_count(ctypes.c_uint64(handle.module_generation)))
            pin_out = ctypes.c_int32(2)
            acl_rc_out = ctypes.c_int32(0)
            rc = 0
            with npu_mod.graph(graph):
                raw_stream = self._lib.mindie_elf_get_current_npu_stream(0)
                pin_rc = int(
                    self._lib.mindie_elf_pin_capturing_stream(
                        ctypes.c_uint64(handle.module_generation),
                        ctypes.c_void_p(raw_stream),
                        ctypes.byref(pin_out),
                        ctypes.byref(acl_rc_out),
                    )
                )
                pin_status = _lookup_pin_status(pin_out.value)
                if pin_rc != 0:
                    pin_status = GraphPinStatus.PIN_FAILED
                if pin_status is not GraphPinStatus.PIN_FAILED:
                    rc = int(
                        self._lib.mindie_elf_launch_torch_npu_checked(
                            ctypes.c_void_p(handle.func_handle),
                            ctypes.c_uint64(handle.module_generation),
                            ctypes.c_uint32(block_dim),
                            arg_buf,
                            len(packed),
                            handle.physical_entry.encode("utf-8"),
                        )
                    )
            npu_mod.synchronize(self._device_id)
            after_bound = int(self._lib.mindie_elf_bound_graph_count(ctypes.c_uint64(handle.module_generation)))
            if rc != 0 or (pin_status is GraphPinStatus.PINNED and after_bound <= before_bound):
                pin_status = GraphPinStatus.PIN_FAILED
        else:
            pin_out = ctypes.c_int32(0)
            with npu_mod.stream(stream), npu_mod.graph(graph, stream=stream):
                raw_stream = ctypes.c_void_p(int(stream.npu_stream))
                rc = int(
                    self._lib.mindie_elf_launch_checked_ex(
                        ctypes.c_void_p(handle.func_handle),
                        ctypes.c_uint64(handle.module_generation),
                        ctypes.c_uint32(block_dim),
                        arg_buf,
                        len(packed),
                        raw_stream,
                        ctypes.byref(pin_out),
                    )
                )
            npu_mod.synchronize(self._device_id)
            pin_status = _lookup_pin_status(pin_out.value)
            if rc != 0:
                pin_status = GraphPinStatus.PIN_FAILED
        with self._lock:
            self._graph_gen_counter += 1
            gen = self._graph_gen_counter
            if pin_status is not GraphPinStatus.PIN_FAILED:
                self._native_graphs[gen] = _NativeGraphSlot(
                    graph=graph,
                    sample_in=sample_in,
                    sample_out=sample_out,
                    status_buf=status_buf,
                    status_ptr=int(status_buf.data_ptr()),
                    status_addr_gen=actual_status_gen,
                    stride_buf=stride_buf,
                    captured_stride=cap_stride,
                    stream=stream,
                    layout=layout,
                    bound_count=buf_elems,
                    block_dim=block_dim,
                )
        captured_stream_id = stream_id
        captured_task_id = 0
        if pin_status is not GraphPinStatus.PIN_FAILED:
            out_sid = ctypes.c_uint32(0)
            out_tid = ctypes.c_uint32(0)
            ids_rc = int(
                self._lib.mindie_elf_get_last_launch_ids(
                    ctypes.c_uint64(handle.module_generation),
                    ctypes.byref(out_sid),
                    ctypes.byref(out_tid),
                )
            )
            if ids_rc == 1:
                captured_stream_id = int(out_sid.value)
                captured_task_id = int(out_tid.value)
        binding = GraphBinding(
            artifact_sha256=handle.device_sha256,
            module_generation=handle.module_generation,
            function_generation=handle.function_generation,
            graph_generation=gen,
            role=role,
            phase=phase,
            bucket=bucket,
            weight_layout=weight_layout,
            concurrent_slot=concurrent_slot,
            block_dim=block_dim,
            port_address_generations=port_address_generations,
            fixed_scalars=fixed_scalars,
            status_buffer_port=status_buffer_port,
            status_address_generation=actual_status_gen,
            workspace_bytes=workspace_bytes,
            model_id=None,
            pin_status=pin_status,
        )
        return CapturedGraphHandle(
            graph_generation=gen,
            model_id=0,
            pin_status=pin_status,
            eager_fallback_detected=(pin_status is GraphPinStatus.NOT_CAPTURING),
            binding=binding,
            stream_id=captured_stream_id,
            task_id=captured_task_id,
        )

    def execute_shadow_case(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        case: ShadowValidationCase,
        *,
        output_buffer: list[float],
        readonly_input_copy: list[float],
    ) -> ShadowExecutionOutcome:
        stride = parse_stride_pattern(case.stride_pattern)
        n = len(case.inputs)
        if len(output_buffer) < n or len(readonly_input_copy) < n:
            raise ValueError("output_buffer and readonly_input_copy must cover all case inputs")

        native_slot: _NativeGraphSlot | None = None
        if graph is not None:
            with self._lock:
                native_slot = self._native_graphs.get(graph.graph_generation)
            if native_slot is None:
                raise RuntimeError(f"captured graph_generation={graph.graph_generation} is unavailable or released")
            if stride > 1 and native_slot.layout.stride_field is None:
                raise ValueError(
                    f"ABI lacks 'stride' field required to honestly replay stride_pattern={case.stride_pattern!r}"
                )
            if not native_slot.layout.stride_is_pointer and stride != native_slot.captured_stride:
                raise ValueError(
                    f"captured graph stride={native_slot.captured_stride} cannot honestly replay "
                    f"stride_pattern={case.stride_pattern!r} (stride={stride})"
                )
            if n > native_slot.bound_count or native_slot.bound_count * stride > int(native_slot.sample_in.numel()):
                raise ValueError(
                    f"shadow case {case.case_id!r} (n={n}, bound_count={native_slot.bound_count}, stride={stride}) "
                    f"exceeds captured buffer capacity ({int(native_slot.sample_in.numel())} elems)"
                )
        else:
            abi = self._abis_by_gen[handle.module_generation]
            eager_layout = parse_native_shadow_abi(abi)
            if stride > 1 and eager_layout.stride_field is None:
                raise ValueError(
                    f"ABI lacks 'stride' field required to honestly execute stride_pattern={case.stride_pattern!r}"
                )

        torch_mod, npu_mod = _require_npu_torch()
        dev = f"npu:{self._device_id}"

        observed_stream_id = graph.stream_id if graph is not None else 0
        observed_task_id = graph.task_id if graph is not None else 1
        observed_error_bits = 0
        observed_status_gen = 0
        t_total0 = time.perf_counter_ns()

        if native_slot is not None:
            # R2-17: Serialize the complete populate -> replay -> completion -> read sequence per graph slot.
            with native_slot.slot_lock:
                if native_slot.released:
                    raise RuntimeError(
                        f"captured graph_generation={graph.graph_generation if graph is not None else -1} was released"
                    )
                observed_block_dim = native_slot.block_dim
                native_slot.sample_in.fill_(_STRIDE_GAP_SENTINEL)
                native_slot.sample_out.fill_(_STRIDE_GAP_SENTINEL)
                active_in_view = native_slot.sample_in[: native_slot.bound_count * stride : stride]
                active_out_view = native_slot.sample_out[: native_slot.bound_count * stride : stride]
                active_in_view.zero_()
                active_out_view.zero_()
                view_in = native_slot.sample_in[: n * stride : stride]
                view_out = native_slot.sample_out[: n * stride : stride]
                view_in.copy_(torch_mod.tensor(case.inputs, dtype=torch_mod.float32, device=dev))
                view_out.copy_(torch_mod.tensor(output_buffer[:n], dtype=torch_mod.float32, device=dev))
                if native_slot.stride_buf is not None:
                    native_slot.stride_buf.fill_(stride)
                native_slot.status_buf.fill_(_STATUS_UNWRITTEN_SENTINEL)
                npu_mod.synchronize(self._device_id)
                if self._profiler_attribution_mode:
                    # Guard against CANN CNTVCT vs CLOCK_REALTIME skew ONLY inside dedicated profiler passes.
                    time.sleep(0.0005)
                    t0 = time.time_ns()
                    time.sleep(0.0005)
                    t_exec0 = time.perf_counter_ns()
                    native_slot.graph.replay()
                    npu_mod.synchronize(self._device_id)
                    t_exec1 = time.perf_counter_ns()
                    time.sleep(0.0005)
                    t1 = max(t0 + 1, time.time_ns())
                    time.sleep(0.0005)
                    exec_duration_ns = max(1, t_exec1 - t_exec0)
                else:
                    # R2-21: Uninstrumented timed dispatch with zero sleeps and independent device event timing.
                    t0 = time.time_ns()
                    start_ev = npu_mod.Event(enable_timing=True)
                    end_ev = npu_mod.Event(enable_timing=True)
                    t_exec0 = time.perf_counter_ns()
                    start_ev.record()
                    native_slot.graph.replay()
                    end_ev.record()
                    npu_mod.synchronize(self._device_id)
                    t_exec1 = time.perf_counter_ns()
                    t1 = max(t0 + 1, time.time_ns())
                    exec_duration_ns = max(1, t_exec1 - t_exec0)
                    elapsed_ms = float(start_ev.elapsed_time(end_ev))
                    if math.isfinite(elapsed_ms) and elapsed_ms > 0.0:
                        exec_duration_ns = max(1, int(round(elapsed_ms * 1_000_000.0)))

                out_host = view_out.cpu().tolist()
                in_host = view_in.cpu().tolist()
                for i in range(n):
                    output_buffer[i] = float(out_host[i])
                    readonly_input_copy[i] = float(in_host[i])
                if stride > 1:
                    bound_span = native_slot.bound_count * stride
                    for gap_off in range(1, stride):
                        gap_in = native_slot.sample_in[gap_off:bound_span:stride].cpu().tolist()
                        if any(float(v) != _STRIDE_GAP_SENTINEL for v in gap_in):
                            readonly_input_copy[0] = float("nan")
                        gap_out = native_slot.sample_out[gap_off:bound_span:stride].cpu().tolist()
                        if any(float(v) != _STRIDE_GAP_SENTINEL for v in gap_out):
                            observed_error_bits |= _STRIDE_GAP_CORRUPT_BIT
                status_host = native_slot.status_buf.cpu().tolist()
                observed_error_bits |= int(status_host[0]) & 0xFFFFFFFFFFFFFFFF
                observed_status_gen = self._lookup_addr_gen(native_slot.status_buf)
        else:
            with self._lock:
                abi = self._abis_by_gen[handle.module_generation]
                launch_block_dim = self._block_dims_by_gen.get(handle.module_generation, handle.block_dim)
            observed_block_dim = launch_block_dim
            layout = parse_native_shadow_abi(abi)
            total_elems = n * stride
            raw_in = torch_mod.full((total_elems,), _STRIDE_GAP_SENTINEL, dtype=torch_mod.float32, device=dev)
            raw_out = torch_mod.full((total_elems,), _STRIDE_GAP_SENTINEL, dtype=torch_mod.float32, device=dev)
            view_in = raw_in[::stride]
            view_out = raw_out[::stride]
            view_in.copy_(torch_mod.tensor(case.inputs, dtype=torch_mod.float32, device=dev))
            view_out.copy_(torch_mod.tensor(output_buffer[:n], dtype=torch_mod.float32, device=dev))
            status_buf = torch_mod.full((2,), _STATUS_UNWRITTEN_SENTINEL, dtype=torch_mod.int64, device=dev)
            observed_status_gen = self._allocate_addr_gen(status_buf)
            stride_buf = (
                torch_mod.tensor([stride], dtype=torch_mod.int64, device=dev)
                if layout.stride_is_pointer
                else None
            )
            abi_vals = build_native_shadow_abi_values(
                layout,
                input_buf=raw_in,
                output_buf=raw_out,
                count=n,
                status_buf=status_buf,
                stride_val=stride,
                stride_buf=stride_buf,
            )
            packed = pack_abi_args(abi, abi_vals)
            arg_buf = ctypes.create_string_buffer(packed, len(packed))
            use_queue = self._enable_torch_npu_queue and bool(self._lib.mindie_elf_torch_npu_queue_available())
            npu_mod.synchronize(self._device_id)
            if self._profiler_attribution_mode:
                time.sleep(0.0005)
                t0 = time.time_ns()
                time.sleep(0.0005)
                t_exec0 = time.perf_counter_ns()
                if use_queue:
                    rc = int(
                        self._lib.mindie_elf_launch_torch_npu_checked(
                            ctypes.c_void_p(handle.func_handle),
                            ctypes.c_uint64(handle.module_generation),
                            ctypes.c_uint32(launch_block_dim),
                            arg_buf,
                            len(packed),
                            handle.physical_entry.encode("utf-8"),
                        )
                    )
                else:
                    pin_out = ctypes.c_int32(0)
                    stream = npu_mod.current_stream(self._device_id)
                    rc = int(
                        self._lib.mindie_elf_launch_checked_ex(
                            ctypes.c_void_p(handle.func_handle),
                            ctypes.c_uint64(handle.module_generation),
                            ctypes.c_uint32(launch_block_dim),
                            arg_buf,
                            len(packed),
                            ctypes.c_void_p(int(stream.npu_stream)),
                            ctypes.byref(pin_out),
                        )
                    )
                npu_mod.synchronize(self._device_id)
                t_exec1 = time.perf_counter_ns()
                time.sleep(0.0005)
                t1 = max(t0 + 1, time.time_ns())
                time.sleep(0.0005)
                exec_duration_ns = max(1, t_exec1 - t_exec0)
            else:
                t0 = time.time_ns()
                start_ev = npu_mod.Event(enable_timing=True)
                end_ev = npu_mod.Event(enable_timing=True)
                t_exec0 = time.perf_counter_ns()
                start_ev.record()
                if use_queue:
                    rc = int(
                        self._lib.mindie_elf_launch_torch_npu_checked(
                            ctypes.c_void_p(handle.func_handle),
                            ctypes.c_uint64(handle.module_generation),
                            ctypes.c_uint32(launch_block_dim),
                            arg_buf,
                            len(packed),
                            handle.physical_entry.encode("utf-8"),
                        )
                    )
                else:
                    pin_out = ctypes.c_int32(0)
                    stream = npu_mod.current_stream(self._device_id)
                    rc = int(
                        self._lib.mindie_elf_launch_checked_ex(
                            ctypes.c_void_p(handle.func_handle),
                            ctypes.c_uint64(handle.module_generation),
                            ctypes.c_uint32(launch_block_dim),
                            arg_buf,
                            len(packed),
                            ctypes.c_void_p(int(stream.npu_stream)),
                            ctypes.byref(pin_out),
                        )
                    )
                end_ev.record()
                npu_mod.synchronize(self._device_id)
                t_exec1 = time.perf_counter_ns()
                t1 = max(t0 + 1, time.time_ns())
                exec_duration_ns = max(1, t_exec1 - t_exec0)
                elapsed_ms = float(start_ev.elapsed_time(end_ev))
                if math.isfinite(elapsed_ms) and elapsed_ms > 0.0:
                    exec_duration_ns = max(1, int(round(elapsed_ms * 1_000_000.0)))
            if rc != 0:
                raise RuntimeError(f"Direct-ELF shadow launch failed rc={rc}")
            out_sid = ctypes.c_uint32(0)
            out_tid = ctypes.c_uint32(0)
            if (
                int(
                    self._lib.mindie_elf_get_last_launch_ids(
                        ctypes.c_uint64(handle.module_generation),
                        ctypes.byref(out_sid),
                        ctypes.byref(out_tid),
                    )
                )
                == 1
            ):
                observed_stream_id = int(out_sid.value)
                observed_task_id = int(out_tid.value)
            out_host = view_out.cpu().tolist()
            in_host = view_in.cpu().tolist()
            for i in range(n):
                output_buffer[i] = float(out_host[i])
                readonly_input_copy[i] = float(in_host[i])
            if stride > 1:
                for gap_off in range(1, stride):
                    gap_in = raw_in[gap_off::stride].cpu().tolist()
                    if any(float(v) != _STRIDE_GAP_SENTINEL for v in gap_in):
                        readonly_input_copy[0] = float("nan")
                    gap_out = raw_out[gap_off::stride].cpu().tolist()
                    if any(float(v) != _STRIDE_GAP_SENTINEL for v in gap_out):
                        observed_error_bits |= _STRIDE_GAP_CORRUPT_BIT
            status_host = status_buf.cpu().tolist()
            observed_error_bits |= int(status_host[0]) & 0xFFFFFFFFFFFFFFFF

        total_host_ns = max(0, time.perf_counter_ns() - t_total0)
        host_orch_ns = max(0, total_host_ns - exec_duration_ns)
        return ShadowExecutionOutcome(
            status_error_bits=observed_error_bits,
            status_address_generation=observed_status_gen,
            stream_id=observed_stream_id,
            task_id=observed_task_id,
            start_ns=t0,
            end_ns=t1,
            duration_ns=exec_duration_ns,
            block_dim=observed_block_dim,
            host_orchestration_ns=host_orch_ns,
        )

    def execute_step(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        *,
        stream_id: int,
        inputs: Sequence[float],
    ) -> tuple[list[float], ShadowExecutionOutcome]:
        out = [0.0 for _ in inputs]
        case = ShadowValidationCase("live_step", tuple(float(x) for x in inputs), tuple(0.0 for _ in inputs))
        outcome = self.execute_shadow_case(
            handle, graph, case, output_buffer=out, readonly_input_copy=list(case.inputs)
        )
        return out, outcome

    def record_stream_event(self, stream_id: int) -> StreamCompletionEvent:
        _torch_mod, npu_mod = _require_npu_torch()
        npu_mod.synchronize(self._device_id)
        with self._lock:
            self._event_counter += 1
            eid = self._event_counter
        return StreamCompletionEvent(stream_id=stream_id, event_id=eid, recorded_ns=time.time_ns(), completed=True)

    def wait_stream_events(self, events: Sequence[StreamCompletionEvent]) -> None:
        if not events:
            return
        _torch_mod, npu_mod = _require_npu_torch()
        npu_mod.synchronize(self._device_id)

    def release_graph(self, graph: CapturedGraphHandle) -> None:
        with self._lock:
            native_slot = self._native_graphs.pop(graph.graph_generation, None)
        if native_slot is not None:
            import gc

            with native_slot.slot_lock:
                native_slot.released = True
            del native_slot
            gc.collect()
            _torch_mod, npu_mod = _require_npu_torch()
            npu_mod.synchronize(self._device_id)
            self.drain_reclaim_queue()

    def drain_reclaim_queue(self) -> int:
        reclaimed = ctypes.c_uint32(0)
        rc = int(self._lib.mindie_elf_drain_reclaim_queue(ctypes.byref(reclaimed)))
        if rc != 0:
            raise RuntimeError(f"mindie_elf_drain_reclaim_queue failed with rc={rc}")
        return int(reclaimed.value)

    def request_unload(self, module_generation: int) -> None:
        rc = int(self._lib.mindie_elf_unload(ctypes.c_uint64(module_generation)))
        if rc != 0:
            raise RuntimeError(f"mindie_elf_unload failed for mod_gen={module_generation} (rc={rc})")

    def module_refcount(self, module_generation: int) -> int:
        return int(self._lib.mindie_elf_module_refcount(ctypes.c_uint64(module_generation)))

    def unload_status(self, module_generation: int) -> tuple[int, int, int | None]:
        """Return `(state, unload_rc, realtime_ns_or_None)` from explicit native unload tracking."""
        st = _MindieElfUnloadStatus()
        rc = int(self._lib.mindie_elf_get_unload_status(ctypes.c_uint64(module_generation), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"mindie_elf_get_unload_status failed for mod_gen={module_generation} (rc={rc})")
        real_ns = int(st.realtime_ns) if st.state == _UNLOAD_STATE_SUCCEEDED and st.realtime_ns >= 0 else None
        return int(st.state), int(st.unload_rc), real_ns

    def physical_unload_ns(self, module_generation: int) -> int | None:
        state, _rc, real_ns = self.unload_status(module_generation)
        if state != _UNLOAD_STATE_SUCCEEDED or real_ns is None:
            return None
        return real_ns

    def physical_device_id(self, device_id: int | None = None) -> int:
        """Resolve physical Ascend die ID recorded by CANN/torch_npu.profiler for a logical device."""
        target_dev = self._device_id if device_id is None else device_id
        return resolve_physical_device_id(target_dev)

    def run_with_device_profiler(
        self,
        run_body: Callable[[], None],
        *,
        output_dir: Path,
        device_id: int | None = None,
        deadline_ns: int | None = None,
    ) -> bytes | None:
        """Execute `run_body` under a bounded torch_npu.profiler capture and return verified op_summary.csv bytes."""
        _check_deadline_ns(deadline_ns, "profiler_start")
        _torch_mod, npu_mod = _require_npu_torch()
        import torch_npu

        target_dev = self._device_id if device_id is None else device_id
        prof_dir = output_dir.resolve()
        prof_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(prof_dir.iterdir()):
            raise ValueError(f"profiler output directory must be fresh and empty: {prof_dir}")
        profiler = torch_npu.profiler
        # Redirect both Python sys.stdout and OS fd 1 (profiler worker children) to stderr
        # so `--json` CLI invocations emit pure JSON without torch_npu.profiler log lines.
        sys.stdout.flush()
        saved_stdout_fd = os.dup(1)
        try:
            os.dup2(2, 1)
            with (
                self.profiler_attribution_guard(),
                redirect_stdout(sys.stderr),
                profiler.profile(
                    activities=[profiler.ProfilerActivity.NPU],
                    experimental_config=profiler._ExperimentalConfig(
                        profiler_level=profiler.ProfilerLevel.Level1,
                        data_simplification=False,
                    ),
                    schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                    on_trace_ready=profiler.tensorboard_trace_handler(str(prof_dir)),
                ) as capture,
            ):
                run_body()
                npu_mod.synchronize(target_dev)
                capture.step()
        finally:
            sys.stdout.flush()
            os.dup2(saved_stdout_fd, 1)
            os.close(saved_stdout_fd)
        _check_deadline_ns(deadline_ns, "profiler_finalize")
        return select_profiler_op_summary_csv(
            prof_dir,
            expected_device_id=self.physical_device_id(target_dev),
        )

    def collect_device_trace_csv(self) -> bytes | None:
        """Live NPU runs collect device traces via `run_with_device_profiler` or an explicit external op_summary.csv."""
        return None


KernelEvalFn = Callable[[Sequence[float], list[float], list[float], str], int]


@dataclass(slots=True)
class _ControlledModuleSlot:
    handle: LoadedNativeHandle
    refcount: int = 1
    unload_requested: bool = False
    bound_graphs: set[int] = field(default_factory=set)
    unloaded_ns: int | None = None


@dataclass(slots=True)
class _ControlledGraphSlot:
    """Mutable shared graph buffers + per-slot serialization lock mirroring native ACLGraph slots."""

    graph_generation: int
    block_dim: int
    slot_lock: threading.Lock = field(default_factory=threading.Lock)
    released: bool = False
    shared_in: list[float] = field(default_factory=list)
    shared_out: list[float] = field(default_factory=list)
    shared_ro: list[float] = field(default_factory=list)
    active_executors: int = 0
    max_concurrent_executors: int = 0


class ControlledElfBackend:
    """Deterministic zero-mock in-process Direct-ELF backend over real ELF64 artifacts and real refcounts."""

    def __init__(
        self,
        *,
        capabilities: LauncherCapabilityProbe | None = None,
        kernel_fns: Mapping[str, KernelEvalFn] | None = None,
        fail_pin_entries: frozenset[str] = frozenset(),
        eager_fallback_entries: frozenset[str] = frozenset(),
        status_gen_override_by_entry: Mapping[str, int] | None = None,
        stale_status_gen_override_by_entry: Mapping[str, int] | None = None,
        eager_block_dim_override_by_entry: Mapping[str, int] | None = None,
        override_executed_entry_by_physical: Mapping[str, str] | None = None,
        drop_trace_entries: frozenset[str] = frozenset(),
        fail_unload_entries: frozenset[str] = frozenset(),
        omit_unload_timestamp_entries: frozenset[str] = frozenset(),
        emit_device_trace: bool = True,
        device_id: int = 0,
        launcher_abi_sha256: str | None = None,
        start_tick_ns: int = 10_000,
        target_hbm_measurement: TargetHbmCostMeasurement | None = None,
    ) -> None:
        self._capabilities = (
            capabilities
            if capabilities is not None
            else LauncherCapabilityProbe(
                runtime_available=True,
                load_from_data_available=True,
                capture_get_info_available=True,
                destroy_register_callback_available=True,
                torch_npu_queue_available=True,
                launcher_abi_version=2,
                graph_hot_swap_supported=True,
                reason="controlled deterministic Direct-ELF runtime",
            )
        )
        self._kernel_fns: dict[str, KernelEvalFn] = dict(kernel_fns) if kernel_fns is not None else {}
        self._fail_pin_entries = fail_pin_entries
        self._eager_fallback_entries = eager_fallback_entries
        self._status_gen_override = dict(status_gen_override_by_entry) if status_gen_override_by_entry is not None else {}
        self._stale_status_gen_override = (
            dict(stale_status_gen_override_by_entry) if stale_status_gen_override_by_entry is not None else {}
        )
        self._eager_block_dim_override = (
            dict(eager_block_dim_override_by_entry) if eager_block_dim_override_by_entry is not None else {}
        )
        self._override_executed_entry = (
            dict(override_executed_entry_by_physical) if override_executed_entry_by_physical is not None else {}
        )
        self._drop_trace_entries = drop_trace_entries
        self._fail_unload_entries = fail_unload_entries
        self._omit_unload_timestamp_entries = omit_unload_timestamp_entries
        self._emit_device_trace = emit_device_trace
        self._device_id = device_id
        self._launcher_abi_sha256 = (
            launcher_abi_sha256
            if launcher_abi_sha256 is not None
            else hashlib.sha256(b"mindie-acl-graph-elf-launcher/2").hexdigest()
        )
        self._target_hbm_measurement = target_hbm_measurement
        self._lock = threading.Lock()
        self._gen_counter = 0
        self._graph_counter = 0
        self._event_counter = 0
        self._eager_task_counter = 100
        self._clock_ns = start_tick_ns
        self._slots: dict[int, _ControlledModuleSlot] = {}
        self._graph_slots: dict[int, _ControlledGraphSlot] = {}
        self._is_mix_by_gen: dict[int, bool] = {}
        self._device_trace_rows: list[str] = []
        self._pending_reclaim: list[tuple[int, int]] = []
        self._pending_events: dict[int, StreamCompletionEvent] = {}
        self._released_graph_ids: set[int] = set()

    def measure_target_hbm_costs(
        self,
        *,
        elf_bytes: bytes,
        capture_graph: bool,
    ) -> TargetHbmCostMeasurement | None:
        del elf_bytes, capture_graph
        return self._target_hbm_measurement

    def graph_slot_max_concurrency(self, graph_generation: int) -> int:
        with self._lock:
            slot = self._graph_slots.get(graph_generation)
            return slot.max_concurrent_executors if slot is not None else 0

    def _tick(self, delta_ns: int = 1_000) -> int:
        self._clock_ns += delta_ns
        return self._clock_ns

    def register_kernel_fn(self, physical_entry: str, fn: KernelEvalFn) -> None:
        with self._lock:
            self._kernel_fns[physical_entry] = fn

    def probe_capabilities(self) -> LauncherCapabilityProbe:
        return self._capabilities

    def load_image(
        self,
        *,
        elf_bytes: bytes,
        elf_path: Path | None,
        physical_entry: str,
        abi: ParameterABI,
        expected_artifact_sha256: str | None = None,
        block_dim: int = 1,
    ) -> LoadedNativeHandle:
        if type(block_dim) is not int or block_dim < 1:
            raise ValueError(f"block_dim must be a positive integer, got {block_dim!r}")
        actual_sha = hashlib.sha256(elf_bytes).hexdigest()
        if expected_artifact_sha256 is not None:
            require_sha256(expected_artifact_sha256)
            if actual_sha != expected_artifact_sha256:
                raise ValueError(
                    f"ELF bytes digest {actual_sha} disagrees with authoritative "
                    f"artifact_sha256 {expected_artifact_sha256}"
                )
        if not self._capabilities.runtime_available:
            raise RuntimeError(f"runtime unavailable: {self._capabilities.reason}")
        elf_info = validate_device_elf(elf_bytes, (physical_entry,), abi)
        is_mix = physical_entry in validate_entries(elf_info.metadata, (physical_entry,))
        with self._lock:
            self._gen_counter += 1
            mod_gen = self._gen_counter
            fn_gen = mod_gen
            loaded_ns = self._tick(1_000)
            handle = LoadedNativeHandle(
                physical_entry=physical_entry,
                device_sha256=actual_sha,
                abi_sha256=abi.digest,
                launcher_abi_sha256=self._launcher_abi_sha256,
                module_generation=mod_gen,
                function_generation=fn_gen,
                func_handle=0x10000 + mod_gen * 16,
                load_rc=0,
                lookup_rc=0,
                loaded_ns=loaded_ns,
                block_dim=block_dim,
            )
            self._slots[mod_gen] = _ControlledModuleSlot(handle=handle)
            self._is_mix_by_gen[mod_gen] = is_mix
            return handle

    def capture_graph(
        self,
        handle: LoadedNativeHandle,
        *,
        stream_id: int,
        block_dim: int,
        port_address_generations: tuple[tuple[str, int], ...],
        fixed_scalars: tuple[tuple[str, str], ...],
        status_buffer_port: str,
        status_address_generation: int,
        workspace_bytes: int,
        role: Role,
        phase: str,
        bucket: int,
        weight_layout: str,
        concurrent_slot: int,
    ) -> CapturedGraphHandle:
        with self._lock:
            slot = self._slots[handle.module_generation]
            if slot.unload_requested:
                raise RuntimeError(f"cannot capture graph for unloading module_generation={handle.module_generation}")
            self._graph_counter += 1
            graph_gen = self._graph_counter
            model_id = 20 + graph_gen
            pin_failed = (
                not self._capabilities.graph_hot_swap_supported
                or handle.physical_entry in self._fail_pin_entries
            )
            eager_fb = handle.physical_entry in self._eager_fallback_entries
            if pin_failed:
                # Immediate fail-closed rollback: bound_graphs and refcount stay untouched!
                pin_status = GraphPinStatus.PIN_FAILED
            elif eager_fb:
                pin_status = GraphPinStatus.NOT_CAPTURING
            else:
                slot.bound_graphs.add(graph_gen)
                slot.refcount += 1
                pin_status = GraphPinStatus.PINNED
            if pin_status is not GraphPinStatus.PIN_FAILED:
                self._graph_slots[graph_gen] = _ControlledGraphSlot(
                    graph_generation=graph_gen,
                    block_dim=block_dim,
                )

            binding = GraphBinding(
                artifact_sha256=handle.device_sha256,
                module_generation=handle.module_generation,
                function_generation=handle.function_generation,
                graph_generation=graph_gen,
                role=role,
                phase=phase,
                bucket=bucket,
                weight_layout=weight_layout,
                concurrent_slot=concurrent_slot,
                block_dim=block_dim,
                port_address_generations=port_address_generations,
                fixed_scalars=fixed_scalars,
                status_buffer_port=status_buffer_port,
                status_address_generation=status_address_generation,
                workspace_bytes=workspace_bytes,
                model_id=model_id,
                pin_status=pin_status,
            )
            return CapturedGraphHandle(
                graph_generation=graph_gen,
                model_id=model_id,
                pin_status=pin_status,
                eager_fallback_detected=eager_fb,
                binding=binding,
                stream_id=stream_id,
                task_id=7,
            )

    def _run_kernel(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        inputs: Sequence[float],
        output_buffer: list[float],
        readonly_input_copy: list[float],
        stride_pattern: str,
    ) -> ShadowExecutionOutcome:
        t_host0 = time.perf_counter_ns()
        graph_slot: _ControlledGraphSlot | None = None
        with self._lock:
            if handle.module_generation not in self._slots:
                raise RuntimeError(f"stale or unloaded module_generation={handle.module_generation}")
            slot = self._slots[handle.module_generation]
            if slot.refcount <= 0 or slot.unloaded_ns is not None:
                raise RuntimeError(f"retired module_generation={handle.module_generation} rejected")
            if graph is not None and graph.graph_generation in self._released_graph_ids:
                raise RuntimeError(f"destroyed graph_generation={graph.graph_generation} rejected")
            if graph is None and slot.unload_requested:
                raise RuntimeError(f"module_generation={handle.module_generation} is unloading")
            if graph is not None:
                graph_slot = self._graph_slots.get(graph.graph_generation)
            fn = self._kernel_fns.get(handle.physical_entry)

        is_stale_finite = all(math.isfinite(v) for v in output_buffer)
        if graph_slot is not None:
            # R2-17: Serialize the complete populate -> replay -> completion -> read sequence per graph slot.
            with graph_slot.slot_lock:
                if graph_slot.released:
                    raise RuntimeError(f"destroyed graph_generation={graph_slot.graph_generation} rejected")
                graph_slot.active_executors += 1
                graph_slot.max_concurrent_executors = max(
                    graph_slot.max_concurrent_executors,
                    graph_slot.active_executors,
                )
                try:
                    graph_slot.shared_in = [float(v) for v in inputs]
                    graph_slot.shared_out = list(output_buffer)
                    graph_slot.shared_ro = list(readonly_input_copy)
                    with self._lock:
                        start_ns = self._tick(1_000)
                        end_ns = self._tick(2_000)
                        assert graph is not None
                        launch_stream = graph.stream_id
                        launch_task = graph.task_id
                    if fn is not None:
                        status_bits = int(
                            fn(
                                tuple(graph_slot.shared_in),
                                graph_slot.shared_out,
                                graph_slot.shared_ro,
                                stride_pattern,
                            )
                        )
                    else:
                        for idx, val in enumerate(graph_slot.shared_in):
                            graph_slot.shared_out[idx] = float(val) * 2.0 + 1.0
                        status_bits = 0
                    output_buffer[:] = graph_slot.shared_out
                    readonly_input_copy[:] = graph_slot.shared_ro
                finally:
                    graph_slot.active_executors -= 1
            observed_block_dim = graph_slot.block_dim
        else:
            with self._lock:
                start_ns = self._tick(1_000)
                end_ns = self._tick(2_000)
                if graph is not None:
                    launch_stream = graph.stream_id
                    launch_task = graph.task_id
                else:
                    self._eager_task_counter += 1
                    launch_stream = 3
                    launch_task = self._eager_task_counter
            if fn is not None:
                status_bits = int(fn(inputs, output_buffer, readonly_input_copy, stride_pattern))
            else:
                for idx, val in enumerate(inputs):
                    output_buffer[idx] = float(val) * 2.0 + 1.0
                status_bits = 0
            observed_block_dim = (
                graph.binding.block_dim
                if graph is not None
                else _lookup_int(self._eager_block_dim_override, handle.physical_entry, handle.block_dim)
            )

        expected_status_gen = graph.binding.status_address_generation if graph is not None else 1
        if is_stale_finite and handle.physical_entry in self._stale_status_gen_override:
            actual_status_gen = self._stale_status_gen_override[handle.physical_entry]
        else:
            actual_status_gen = _lookup_int(self._status_gen_override, handle.physical_entry, expected_status_gen)
        host_orch_ns = max(0, time.perf_counter_ns() - t_host0)
        return ShadowExecutionOutcome(
            status_error_bits=status_bits,
            status_address_generation=actual_status_gen,
            stream_id=launch_stream,
            task_id=launch_task,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ns=1_125,
            block_dim=observed_block_dim,
            host_orchestration_ns=host_orch_ns,
        )

    def _record_trace_row(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        outcome: ShadowExecutionOutcome,
    ) -> None:
        if self._emit_device_trace and handle.physical_entry not in self._drop_trace_entries:
            with self._lock:
                override = self._override_executed_entry.get(handle.physical_entry)
                actual_entry = override if override is not None else handle.physical_entry
                task_type = "MIX_AIC" if self._is_mix_by_gen[handle.module_generation] else "AI_CORE"
                model_str = str(graph.model_id) if graph is not None else "4294967295"
                start_us = (outcome.start_ns + 23) / 1000.0
                dur_us = outcome.duration_ns / 1000.0
                self._device_trace_rows.append(
                    f"{self._device_id},{outcome.task_id},{outcome.stream_id},"
                    f"{actual_entry},{task_type},{start_us:.3f},{dur_us:.3f},{model_str}"
                )

    def execute_shadow_case(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        case: ShadowValidationCase,
        *,
        output_buffer: list[float],
        readonly_input_copy: list[float],
    ) -> ShadowExecutionOutcome:
        outcome = self._run_kernel(handle, graph, case.inputs, output_buffer, readonly_input_copy, case.stride_pattern)
        self._record_trace_row(handle, graph, outcome)
        return outcome

    def execute_step(
        self,
        handle: LoadedNativeHandle,
        graph: CapturedGraphHandle | None,
        *,
        stream_id: int,
        inputs: Sequence[float],
    ) -> tuple[list[float], ShadowExecutionOutcome]:
        out = [0.0 for _ in inputs]
        ro_in = [float(v) for v in inputs]
        outcome = self._run_kernel(handle, graph, inputs, out, ro_in, "contiguous")
        self._record_trace_row(handle, graph, outcome)
        return out, outcome

    def record_stream_event(self, stream_id: int) -> StreamCompletionEvent:
        with self._lock:
            self._event_counter += 1
            ev = StreamCompletionEvent(
                stream_id=stream_id,
                event_id=self._event_counter,
                recorded_ns=self._tick(500),
                completed=False,
            )
            self._pending_events[ev.event_id] = ev
            return ev

    def wait_stream_events(self, events: Sequence[StreamCompletionEvent]) -> None:
        with self._lock:
            for ev in events:
                if ev.event_id in self._pending_events:
                    self._pending_events[ev.event_id] = StreamCompletionEvent(
                        stream_id=ev.stream_id,
                        event_id=ev.event_id,
                        recorded_ns=ev.recorded_ns,
                        completed=True,
                    )
            self._tick(500)

    def release_graph(self, graph: CapturedGraphHandle) -> None:
        with self._lock:
            self._released_graph_ids.add(graph.graph_generation)
            graph_slot = self._graph_slots.get(graph.graph_generation)
            if graph.pin_status is GraphPinStatus.PINNED:
                # Mirror deferred reclaim callback: enqueue only, do NOT unload inline.
                self._pending_reclaim.append((graph.binding.module_generation, graph.graph_generation))
        if graph_slot is not None:
            with graph_slot.slot_lock:
                graph_slot.released = True

    def _finalize_slot_unload_locked(self, slot: _ControlledModuleSlot) -> None:
        entry = slot.handle.physical_entry
        if entry in self._fail_unload_entries:
            slot.unloaded_ns = None
            raise RuntimeError(
                f"injected physical unload failure for {entry!r} (mod_gen={slot.handle.module_generation})"
            )
        if entry in self._omit_unload_timestamp_entries:
            slot.unloaded_ns = None
            return
        slot.unloaded_ns = self._tick(1_000)

    def drain_reclaim_queue(self) -> int:
        with self._lock:
            batch = list(self._pending_reclaim)
            self._pending_reclaim.clear()
            last_err: Exception | None = None
            for mod_gen, graph_gen in batch:
                if mod_gen not in self._slots:
                    continue
                slot = self._slots[mod_gen]
                if graph_gen not in slot.bound_graphs:
                    continue
                slot.bound_graphs.remove(graph_gen)
                slot.refcount -= 1
                if slot.refcount == 0:
                    try:
                        self._finalize_slot_unload_locked(slot)
                    except RuntimeError as exc:
                        last_err = exc
            if last_err is not None:
                raise last_err
            return len(batch)

    def request_unload(self, module_generation: int) -> None:
        with self._lock:
            if module_generation not in self._slots:
                raise ValueError(f"unknown module_generation={module_generation}")
            slot = self._slots[module_generation]
            if slot.unload_requested:
                raise ValueError(f"unload already requested for module_generation={module_generation}")
            slot.unload_requested = True
            slot.refcount -= 1
            if slot.refcount == 0:
                self._finalize_slot_unload_locked(slot)

    def module_refcount(self, module_generation: int) -> int:
        with self._lock:
            if module_generation not in self._slots:
                return 0
            return self._slots[module_generation].refcount

    def physical_unload_ns(self, module_generation: int) -> int | None:
        with self._lock:
            if module_generation not in self._slots:
                return None
            return self._slots[module_generation].unloaded_ns

    def collect_device_trace_csv(self) -> bytes | None:
        """Export the backend's independently recorded device-execution trace CSV for offline tests."""
        if not self._emit_device_trace:
            return None
        with self._lock:
            lines = [
                "Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID",
                *self._device_trace_rows,
            ]
        return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(slots=True)
class GenerationHandle:
    """Mutable in-worker lifecycle handle for one JIT generation."""

    candidate: JitCandidateSpec
    symbol_mapping: PhysicalSymbolMapping
    build_identity: JitBuildIdentity
    loaded_instance: LoadedInstanceRecord
    native_handle: LoadedNativeHandle
    hbm_estimate: DualResidencyHbmEstimate
    state: JitGenerationState
    state_history: list[JitGenerationState]
    graph_handle: CapturedGraphHandle | None = None
    validation_report: ShadowValidationReport | None = None
    in_flight_requests: int = 0
    pending_stream_events: list[StreamCompletionEvent] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    closed_load: DeviceLoad | None = None
    load_ms: float = 0.0
    warm_ms: float = 0.0
    recapture_ms: float = 0.0
    resolved_hbm_bytes: int = 0
    graph_pool_bytes: int = 0
    pending_shadow_state_bytes: int = 0
    pending_capture_temp_bytes: int = 0
    unload_requested: bool = False
    retiring: bool = False
    selection_key: ActiveSelectionKey | None = None
    prepare_invocations: list[tuple[ExpectedInvocation, Dispatch]] = field(default_factory=list)

    @property
    def resident_hbm_bytes(self) -> int:
        cand_hbm = self.resolved_hbm_bytes if self.resolved_hbm_bytes > 0 else (self.candidate.estimated_hbm_bytes or 0)
        return cand_hbm + self.candidate.workspace_bytes + self.graph_pool_bytes

    @property
    def active_transient_hbm_bytes(self) -> int:
        return self.pending_shadow_state_bytes + self.pending_capture_temp_bytes

    @property
    def total_reserved_hbm_bytes(self) -> int:
        return self.resident_hbm_bytes + self.active_transient_hbm_bytes

    def transition(self, next_state: JitGenerationState) -> None:
        validate_generation_transition(self.state, next_state)
        self.state = next_state
        self.state_history.append(next_state)


class _LeaseState(StrEnum):
    """Single-use step-lease lifecycle blocking duplicate backend dispatch and premature retirement."""

    ACQUIRED = "acquired"
    EXECUTING = "executing"
    EXECUTED = "executed"
    COMMITTED = "committed"
    INDETERMINATE = "indeterminate"
    RELEASING = "releasing"
    RELEASED = "released"


@dataclass(slots=True)
class _LeaseRecord:
    lease: StepExecutionLease
    state: _LeaseState = _LeaseState.ACQUIRED


@dataclass(frozen=True, slots=True)
class StepExecutionLease:
    """Immutable step-boundary execution snapshot holding an active request reference on one generation."""

    step: int
    selection: ActiveSelection
    handle: GenerationHandle
    lease_id: int = 0
    runtime_id: str = ""


class MultiRankSwapCoordinator:
    """Coordinates group-wide multi-rank publish at one agreed effective_step with zero partial fallback."""

    def evaluate_proposals(
        self,
        *,
        expected_ranks: Sequence[int],
        expected_plan_sha256: str,
        expected_logical_variant: str,
        expected_shards_by_rank: Mapping[int, str],
        proposals: Sequence[MultiRankCommitProposal],
        proposed_effective_step: int,
        epoch: int,
    ) -> MultiRankCommitDecision:
        require_sha256(expected_plan_sha256)
        if type(proposed_effective_step) is not int or proposed_effective_step < 0:
            raise ValueError(f"proposed_effective_step must be a non-negative integer, got {proposed_effective_step!r}")
        if type(epoch) is not int or epoch < 0:
            raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
        if not expected_ranks:
            raise ValueError("expected_ranks must be non-empty")
        expected_set = set(expected_ranks)
        if len(expected_set) != len(expected_ranks):
            raise ValueError("expected_ranks must not contain duplicates")
        if set(expected_shards_by_rank) != expected_set:
            raise ValueError("expected_shards_by_rank keys must exactly match expected_ranks")
        by_rank: dict[int, MultiRankCommitProposal] = {}
        for prop in proposals:
            if prop.rank not in expected_set:
                raise ValueError(f"unexpected proposal from non-member rank {prop.rank}")
            if prop.rank in by_rank:
                raise ValueError(f"duplicate proposal from rank {prop.rank}")
            by_rank[prop.rank] = prop

        missing = tuple(sorted(expected_set - set(by_rank)))
        timed_out: list[int] = []
        uncertain: list[int] = []
        mismatched: list[int] = []

        for rank in sorted(expected_set & set(by_rank)):
            prop = by_rank[rank]
            if prop.uncertain:
                uncertain.append(rank)
                continue
            if prop.timed_out:
                timed_out.append(rank)
                continue
            expected_shard = expected_shards_by_rank.get(rank)
            if (
                not prop.ready
                or prop.plan_sha256 != expected_plan_sha256
                or prop.logical_variant != expected_logical_variant
                or prop.expected_shard_id != expected_shard
                or prop.group_epoch != epoch
                or prop.effective_step != proposed_effective_step
                or prop.error is not None
            ):
                mismatched.append(rank)

        if uncertain:
            return MultiRankCommitDecision(
                committed=False,
                group_frozen=True,
                effective_step=None,
                epoch=epoch,
                plan_sha256=expected_plan_sha256,
                participating_ranks=tuple(sorted(expected_set)),
                missing_ranks=missing,
                mismatched_ranks=tuple(mismatched),
                timed_out_ranks=tuple(timed_out),
                uncertain_ranks=tuple(uncertain),
                reason="uncertain publish outcome: group frozen until per-rank reconciliation completes",
            )
        if missing or timed_out or mismatched:
            return MultiRankCommitDecision(
                committed=False,
                group_frozen=False,
                effective_step=None,
                epoch=epoch,
                plan_sha256=expected_plan_sha256,
                participating_ranks=tuple(sorted(expected_set)),
                missing_ranks=missing,
                mismatched_ranks=tuple(mismatched),
                timed_out_ranks=tuple(timed_out),
                uncertain_ranks=(),
                reason=(
                    "aborted before publish due to missing, timed-out, or mismatched rank proposals "
                    "(plan, variant, shard, group_epoch, or effective_step disagreement)"
                ),
            )
        return MultiRankCommitDecision(
            committed=True,
            group_frozen=False,
            effective_step=proposed_effective_step,
            epoch=epoch + 1,
            plan_sha256=expected_plan_sha256,
            participating_ranks=tuple(sorted(expected_set)),
            missing_ranks=(),
            mismatched_ranks=(),
            timed_out_ranks=(),
            uncertain_ranks=(),
            reason="all expected ranks agreed on plan, logical variant, shard identity, group_epoch, and effective_step",
        )


def run_shadow_validation(
    *,
    backend: JitExecutionBackend,
    handle: LoadedNativeHandle,
    graph: CapturedGraphHandle | None,
    cases: Sequence[ShadowValidationCase],
    tolerance: float = 1e-5,
    expected_block_dim: int | None = None,
    deadline_ns: int | None = None,
    on_launch: Callable[[CapturedGraphHandle | None, ShadowExecutionOutcome], None] | None = None,
) -> ShadowValidationReport:
    """Validate candidate on isolated shadow buffers with ONE shared outcome validator across every replay."""
    if len(cases) < 2:
        raise ValueError("shadow validation requires at least 2 alternating input cases")
    if len({c.expected_outputs for c in cases}) < 2:
        raise ValueError("shadow validation cases must have at least 2 distinct expected outputs to detect stale results")

    resolved_block_dim = (
        expected_block_dim
        if expected_block_dim is not None
        else (graph.binding.block_dim if graph is not None else handle.block_dim)
    )
    if type(resolved_block_dim) is not int or resolved_block_dim < 1:
        raise ValueError(f"expected_block_dim must be a positive integer, got {resolved_block_dim!r}")

    eager_fallback = graph is not None and graph.eager_fallback_detected
    all_poison_cleared = True
    any_stale_detected = False
    any_aliasing_violation = False
    status_gen_matched = True
    geometry_matched = True
    combined_status_bits = 0
    worst_err = 0.0
    case_results: list[ShadowValidationCaseResult] = []
    failure_reasons: list[str] = []

    if eager_fallback:
        failure_reasons.append("eager fallback detected during ACLGraph capture")
    if graph is not None and graph.binding.block_dim != resolved_block_dim:
        geometry_matched = False
        failure_reasons.append(
            f"captured graph block_dim={graph.binding.block_dim} disagrees with expected block_dim={resolved_block_dim}"
        )

    def _validate_single_replay(
        *,
        case: ShadowValidationCase,
        active_graph: CapturedGraphHandle | None,
        label: str,
        output_buffer: list[float],
        readonly_input_copy: list[float],
        check_poison: bool,
        prev_finite: tuple[float, ...] | None,
    ) -> tuple[float, bool, bool, bool, bool, bool, int]:
        """Shared outcome validator invoked identically on EVERY eager, graph, and stale-buffer replay."""
        nonlocal all_poison_cleared, any_stale_detected, any_aliasing_violation
        nonlocal status_gen_matched, geometry_matched, combined_status_bits, worst_err

        _check_deadline_ns(deadline_ns, f"shadow_validate:{case.case_id}:{label}:pre")
        outcome = backend.execute_shadow_case(
            handle,
            active_graph,
            case,
            output_buffer=output_buffer,
            readonly_input_copy=readonly_input_copy,
        )
        _check_deadline_ns(deadline_ns, f"shadow_validate:{case.case_id}:{label}:post")
        if on_launch is not None:
            on_launch(active_graph, outcome)

        aliasing_ok = True
        if not case.allow_inplace_alias and readonly_input_copy != list(case.inputs):
            aliasing_ok = False
            any_aliasing_violation = True
            failure_reasons.append(f"{case.case_id}: {label} mutated read-only input (aliasing violation)")

        sgen_ok = True
        if active_graph is not None:
            if outcome.status_address_generation != active_graph.binding.status_address_generation:
                sgen_ok = False
                status_gen_matched = False
                failure_reasons.append(
                    f"{case.case_id}: {label} status buffer address_generation mismatch "
                    f"({outcome.status_address_generation} != {active_graph.binding.status_address_generation})"
                )
        elif outcome.status_address_generation < 1:
            sgen_ok = False
            status_gen_matched = False
            failure_reasons.append(
                f"{case.case_id}: {label} invalid status buffer address_generation={outcome.status_address_generation}"
            )

        geom_ok = True
        if outcome.block_dim != resolved_block_dim:
            geom_ok = False
            geometry_matched = False
            failure_reasons.append(
                f"{case.case_id}: {label} launch block_dim mismatch ({outcome.block_dim} != {resolved_block_dim})"
            )

        combined_status_bits |= outcome.status_error_bits
        if outcome.status_error_bits != 0:
            failure_reasons.append(f"{case.case_id}: {label} status_error_bits={outcome.status_error_bits}")

        poison_ok = True
        if check_poison:
            poison_ok = all(
                math.isfinite(val) and (math.isnan(case.poison_value) or val != case.poison_value)
                for val in output_buffer
            )
            if not poison_ok:
                all_poison_cleared = False
                failure_reasons.append(f"{case.case_id}: {label} output retained poison sentinel")

        err = (
            max(abs(a - b) for a, b in zip(output_buffer, case.expected_outputs, strict=True))
            if all(math.isfinite(v) for v in output_buffer)
            else float("inf")
        )
        if math.isfinite(err):
            worst_err = max(worst_err, err)

        stale_flag = False
        if not check_poison and prev_finite is not None and case.expected_outputs != prev_finite:
            if tuple(output_buffer) == prev_finite:
                stale_flag = True
                any_stale_detected = True
                failure_reasons.append(f"{case.case_id}: {label} stale finite output retained from prior step")
            elif not math.isfinite(err) or err > tolerance:
                stale_flag = True
                any_stale_detected = True
                failure_reasons.append(f"{case.case_id}: {label} stale-buffer replay mismatch err={err:.3e}")

        return err, poison_ok, stale_flag, aliasing_ok, sgen_ok, geom_ok, outcome.status_error_bits

    # Persistent shadow output buffer across alternating replays to detect stale finite output!
    stale_check_buf: list[float] | None = None
    prev_finite_outputs: tuple[float, ...] | None = None

    for case in cases:
        n_out = len(case.expected_outputs)
        case_status_bits = 0
        case_aliasing_ok = True
        case_sgen_ok = True
        case_geom_ok = geometry_matched

        # 1. Poisoned eager shadow test
        eager_buf = [case.poison_value for _ in range(n_out)]
        ro_in_eager = list(case.inputs)
        (
            eager_err,
            poison_cleared_eager,
            _stale_e,
            alias_e,
            sgen_e,
            geom_e,
            bits_e,
        ) = _validate_single_replay(
            case=case,
            active_graph=None,
            label="eager",
            output_buffer=eager_buf,
            readonly_input_copy=ro_in_eager,
            check_poison=True,
            prev_finite=None,
        )
        case_status_bits |= bits_e
        case_aliasing_ok = case_aliasing_ok and alias_e
        case_sgen_ok = case_sgen_ok and sgen_e
        case_geom_ok = case_geom_ok and geom_e

        graph_err: float | None = None
        stale_detected = False
        poison_cleared_graph = True
        stale_err_ok = True

        if graph is not None:
            # 2a. Poisoned graph replay
            graph_poison_buf = [case.poison_value for _ in range(n_out)]
            ro_in_graph = list(case.inputs)
            (
                graph_err,
                poison_cleared_graph,
                _stale_g,
                alias_g,
                sgen_g,
                geom_g,
                bits_g,
            ) = _validate_single_replay(
                case=case,
                active_graph=graph,
                label="graph",
                output_buffer=graph_poison_buf,
                readonly_input_copy=ro_in_graph,
                check_poison=True,
                prev_finite=None,
            )
            case_status_bits |= bits_g
            case_aliasing_ok = case_aliasing_ok and alias_g
            case_sgen_ok = case_sgen_ok and sgen_g
            case_geom_ok = case_geom_ok and geom_g

            # 2b. Stale finite output test: reuse previous case's valid finite buffer WITHOUT clearing!
            if stale_check_buf is None or len(stale_check_buf) != n_out:
                stale_check_buf = list(graph_poison_buf)
            else:
                ro_stale = list(case.inputs)
                (
                    stale_err,
                    _poison_s,
                    stale_detected,
                    alias_s,
                    sgen_s,
                    geom_s,
                    bits_s,
                ) = _validate_single_replay(
                    case=case,
                    active_graph=graph,
                    label="stale_graph",
                    output_buffer=stale_check_buf,
                    readonly_input_copy=ro_stale,
                    check_poison=False,
                    prev_finite=prev_finite_outputs,
                )
                case_status_bits |= bits_s
                case_aliasing_ok = case_aliasing_ok and alias_s
                case_sgen_ok = case_sgen_ok and sgen_s
                case_geom_ok = case_geom_ok and geom_s
                stale_err_ok = math.isfinite(stale_err) and stale_err <= tolerance
            prev_finite_outputs = tuple(graph_poison_buf) if all(math.isfinite(v) for v in graph_poison_buf) else None
        else:
            # Eager-only stale finite output check when running without graph capture
            if stale_check_buf is None or len(stale_check_buf) != n_out:
                stale_check_buf = list(eager_buf)
            else:
                ro_stale = list(case.inputs)
                (
                    stale_err,
                    _poison_s,
                    stale_detected,
                    alias_s,
                    sgen_s,
                    geom_s,
                    bits_s,
                ) = _validate_single_replay(
                    case=case,
                    active_graph=None,
                    label="stale_eager",
                    output_buffer=stale_check_buf,
                    readonly_input_copy=ro_stale,
                    check_poison=False,
                    prev_finite=prev_finite_outputs,
                )
                case_status_bits |= bits_s
                case_aliasing_ok = case_aliasing_ok and alias_s
                case_sgen_ok = case_sgen_ok and sgen_s
                case_geom_ok = case_geom_ok and geom_s
                stale_err_ok = math.isfinite(stale_err) and stale_err <= tolerance
            prev_finite_outputs = tuple(eager_buf) if all(math.isfinite(v) for v in eager_buf) else None

        case_poison_ok = poison_cleared_eager and poison_cleared_graph
        case_err_ok = (
            math.isfinite(eager_err)
            and eager_err <= tolerance
            and stale_err_ok
            and (graph_err is None or (math.isfinite(graph_err) and graph_err <= tolerance))
        )
        case_passed = (
            case_poison_ok
            and not stale_detected
            and case_aliasing_ok
            and case_sgen_ok
            and case_geom_ok
            and case_status_bits == 0
            and case_err_ok
            and not eager_fallback
        )
        if not case_err_ok:
            failure_reasons.append(f"{case.case_id}: numerical mismatch eager_err={eager_err} graph_err={graph_err}")

        case_results.append(
            ShadowValidationCaseResult(
                case_id=case.case_id,
                passed=case_passed,
                stride_pattern=case.stride_pattern,
                poison_cleared=case_poison_ok,
                stale_output_detected=stale_detected,
                eager_vs_ref_max_abs_err=eager_err if math.isfinite(eager_err) else 1e30,
                graph_vs_ref_max_abs_err=(
                    None if graph_err is None else (graph_err if math.isfinite(graph_err) else 1e30)
                ),
                status_error_bits=case_status_bits,
                reason="ok" if case_passed else "; ".join(failure_reasons[-2:]),
            )
        )

    overall_passed = (
        not eager_fallback
        and all_poison_cleared
        and not any_stale_detected
        and not any_aliasing_violation
        and status_gen_matched
        and geometry_matched
        and combined_status_bits == 0
        and all(c.passed for c in case_results)
    )
    return ShadowValidationReport(
        passed=overall_passed,
        eager_fallback_detected=eager_fallback,
        poison_cleared=all_poison_cleared,
        stale_output_detected=any_stale_detected,
        aliasing_violation=any_aliasing_violation,
        status_buffer_generation_matched=status_gen_matched,
        status_error_bits=combined_status_bits,
        max_abs_error=worst_err,
        cases=tuple(case_results),
        failure_reason=None if overall_passed else "; ".join(dict.fromkeys(failure_reasons)),
        launch_geometry_matched=geometry_matched,
    )


class JitRuntime:
    """In-process generational JIT hot-swap runtime with 4-tier cache and strict drain/rollback."""

    def __init__(
        self,
        *,
        worker: Worker,
        sku: str,
        cache_root: Path,
        hbm_budget_bytes: int,
        backend: JitExecutionBackend,
        default_selection_key: ActiveSelectionKey,
        require_graph_pin_support: bool = True,
    ) -> None:
        self._owner_pid = os.getpid()
        self._process_generation = f"pid-{self._owner_pid}-{uuid.uuid4().hex[:12]}"
        self._runtime_id = f"rt-{self._process_generation}-{uuid.uuid4().hex[:12]}"
        self._worker = worker
        self._sku = resolve_scaffold_sku(sku)
        if self._sku != sku:
            raise ValueError(f"JitRuntime requires exact canonical SKU, got {sku!r}")
        self._hbm_budget_bytes = hbm_budget_bytes
        self._backend = backend
        self._default_selection_key = default_selection_key
        self._require_graph_pin_support = require_graph_pin_support
        self._lock = threading.RLock()

        # 4-tier caches
        self._tier1_cache = JitBuildCache(cache_root)
        self._tier2_loaded: dict[LoadedInstanceKey, GenerationHandle] = {}
        self._tier3_graphs: dict[tuple[object, ...], CapturedGraphHandle] = {}
        self._tier4_selections: dict[ActiveSelectionKey, ActiveSelection] = {}
        self._tier4_epochs: dict[ActiveSelectionKey, int] = {default_selection_key: 0}
        self._active_handles: dict[ActiveSelectionKey, GenerationHandle] = {}
        self._pending_activations: dict[ActiveSelectionKey, tuple[ActiveSelection, GenerationHandle, bool]] = {}
        self._last_acquired_step: dict[ActiveSelectionKey, int] = {}
        self._rollback_baselines: dict[ActiveSelectionKey, GenerationHandle] = {}

        # Active load buffering & recorded evidence
        self._load_buffer = ActiveLoadBuffer()
        self._all_handles: list[GenerationHandle] = []
        self._captures_log: list[CapturedTask] = []
        self._dispatches_log: list[Dispatch] = []
        self._expected_log: list[ExpectedInvocation] = []
        self._artifacts_by_key: dict[str, BuildArtifact] = {}
        self._elf_bytes_by_sha: dict[str, bytes] = {}
        self._symbol_mappings: dict[str, PhysicalSymbolMapping] = {}
        self._committed_steps: set[tuple[ActiveSelectionKey, int]] = set()
        self._indeterminate_steps: set[tuple[ActiveSelectionKey, int]] = set()
        self._reserved_steps: dict[tuple[ActiveSelectionKey, int], int] = {}
        self._leases: dict[int, _LeaseRecord] = {}
        self._lease_counter = 0
        self._aux_step_counter = 10_000_000
        self._hbm_res_counter = 0
        self._pending_hbm_reservations: dict[int, int] = {}
        self._graph_slot_locks: dict[int, threading.Lock] = {}
        self._group_frozen = False
        self._coordinator = MultiRankSwapCoordinator()

    @property
    def runtime_id(self) -> str:
        return self._runtime_id

    @property
    def process_generation(self) -> str:
        return self._process_generation

    @property
    def worker(self) -> Worker:
        return self._worker

    @property
    def build_cache(self) -> JitBuildCache:
        return self._tier1_cache

    @property
    def load_buffer(self) -> ActiveLoadBuffer:
        return self._load_buffer

    @property
    def group_frozen(self) -> bool:
        return self._group_frozen

    def _assert_same_process(self) -> None:
        if os.getpid() != self._owner_pid:
            self._tier2_loaded.clear()
            self._tier3_graphs.clear()
            self._tier4_selections.clear()
            self._active_handles.clear()
            self._pending_activations.clear()
            raise RuntimeError(
                f"JIT runtime invalidated across fork/process boundary (owner={self._owner_pid}, current={os.getpid()})"
            )

    def probe_capabilities(self) -> LauncherCapabilityProbe:
        self._assert_same_process()
        return self._backend.probe_capabilities()

    def current_epoch(self, selection_key: ActiveSelectionKey | None = None) -> int:
        self._assert_same_process()
        key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            return _lookup_int(self._tier4_epochs, key, 0)

    def current_selection(self, selection_key: ActiveSelectionKey | None = None) -> ActiveSelection | None:
        self._assert_same_process()
        key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            return self._tier4_selections.get(key)

    def pending_selection(self, selection_key: ActiveSelectionKey | None = None) -> ActiveSelection | None:
        """Return an agreed future selection waiting for `step >= effective_step`, if any."""
        self._assert_same_process()
        key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            pending = self._pending_activations.get(key)
            return pending[0] if pending is not None else None

    def is_lease_open(self, lease_or_id: int | StepExecutionLease) -> bool:
        """Return True iff `lease_or_id` currently represents a live un-released step lease owned by this runtime."""
        with self._lock:
            if isinstance(lease_or_id, StepExecutionLease):
                if lease_or_id.runtime_id != self._runtime_id:
                    return False
                rec = self._leases.get(lease_or_id.lease_id)
                return rec is not None and rec.lease is lease_or_id and rec.state is not _LeaseState.RELEASED
            rec = self._leases.get(lease_or_id)
            return rec is not None and rec.state is not _LeaseState.RELEASED

    def lease_state(self, lease_id: int) -> str | None:
        """Return the current lifecycle state string for an active lease, or None if released/unknown."""
        with self._lock:
            rec = self._leases.get(lease_id)
            return rec.state.value if rec is not None else None

    def is_step_indeterminate(
        self,
        step: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
    ) -> bool:
        """Return True iff `step` failed after backend submission began and requires completion/checkpoint recovery."""
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            return (sel_key, step) in self._indeterminate_steps

    def indeterminate_steps(self) -> frozenset[tuple[ActiveSelectionKey, int]]:
        with self._lock:
            return frozenset(self._indeterminate_steps)

    def resolve_indeterminate_step(
        self,
        step: int,
        *,
        committed: bool,
        selection_key: ActiveSelectionKey | None = None,
    ) -> None:
        """Explicitly reconcile an indeterminate submission after completion or checkpoint recovery."""
        self._assert_same_process()
        if type(committed) is not bool:
            raise ValueError("committed must be a boolean")
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        step_key = (sel_key, step)
        with self._lock:
            if step_key not in self._indeterminate_steps:
                raise ValueError(f"step {step} is not in indeterminate submission state")
            res_id = self._reserved_steps.get(step_key)
            if res_id is not None:
                rec = self._leases.get(res_id)
                if rec is not None and rec.state not in (_LeaseState.RELEASED, _LeaseState.INDETERMINATE):
                    raise RuntimeError(f"cannot resolve indeterminate step {step} while lease_id={res_id} is {rec.state.value}")
                if rec is not None and rec.state is _LeaseState.INDETERMINATE:
                    raise RuntimeError(
                        f"release_step must complete stream completion handoff for lease_id={res_id} before resolving step {step}"
                    )
            self._indeterminate_steps.remove(step_key)
            self._reserved_steps.pop(step_key, None)
            if committed:
                self._committed_steps.add(step_key)

    def _resolve_owned_lease_locked(self, lease: StepExecutionLease) -> _LeaseRecord:
        if not isinstance(lease, StepExecutionLease):
            raise ValueError(f"expected StepExecutionLease, got {type(lease).__name__}")
        if lease.runtime_id != self._runtime_id:
            raise ValueError(
                f"foreign step lease_id={lease.lease_id}: runtime_id {lease.runtime_id!r} != {self._runtime_id!r}"
            )
        rec = self._leases.get(lease.lease_id)
        if rec is None or rec.state is _LeaseState.RELEASED:
            raise ValueError(f"step lease_id={lease.lease_id} already released or unknown")
        if rec.lease is not lease:
            raise ValueError(
                f"step lease_id={lease.lease_id} identity mismatch: caller supplied a replaced/forged lease object"
            )
        return rec

    def _get_graph_slot_lock(self, graph_generation: int) -> threading.Lock:
        with self._lock:
            lock = self._graph_slot_locks.get(graph_generation)
            if lock is None:
                lock = threading.Lock()
                self._graph_slot_locks[graph_generation] = lock
            return lock

    @contextmanager
    def step_lease(
        self,
        step: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
        stream_id: int = 3,
    ) -> Iterator[StepExecutionLease]:
        """Exception-safe step lease context manager guaranteeing release on abnormal exit."""
        lease = self.acquire(step, selection_key=selection_key)
        try:
            yield lease
        finally:
            if self.is_lease_open(lease):
                self.release_step(lease, stream_id=stream_id)

    def _resolve_production_hbm_costs(
        self,
        *,
        candidate: JitCandidateSpec,
        elf_bytes: bytes,
        current_used_hbm_bytes: int | None,
        graph_pool_bytes: int | None,
        shadow_state_bytes: int | None,
        capture_temp_bytes: int | None,
        capture_graph: bool,
    ) -> tuple[int, int, int, int, int]:
        """Require explicit positive validated cost inputs or live target-side HBM measurement."""
        explicit_zero: list[str] = []
        if candidate.estimated_hbm_bytes is not None and candidate.estimated_hbm_bytes <= 0:
            explicit_zero.append("candidate.estimated_hbm_bytes")
        if current_used_hbm_bytes is not None and (
            type(current_used_hbm_bytes) is not int or current_used_hbm_bytes <= 0
        ):
            explicit_zero.append("current_used_hbm_bytes")
        if shadow_state_bytes is not None and (type(shadow_state_bytes) is not int or shadow_state_bytes <= 0):
            explicit_zero.append("shadow_state_bytes")
        if capture_graph:
            if graph_pool_bytes is not None and (type(graph_pool_bytes) is not int or graph_pool_bytes <= 0):
                explicit_zero.append("graph_pool_bytes")
            if capture_temp_bytes is not None and (type(capture_temp_bytes) is not int or capture_temp_bytes <= 0):
                explicit_zero.append("capture_temp_bytes")
        if explicit_zero:
            raise ValueError(
                "production HBM admission rejects zero or non-positive cost field(s): "
                f"{', '.join(explicit_zero)}"
            )

        cand_b = candidate.estimated_hbm_bytes
        cur_used = current_used_hbm_bytes
        shadow_b = shadow_state_bytes
        gpool_b = graph_pool_bytes if capture_graph else 0
        cap_tmp_b = capture_temp_bytes if capture_graph else 0

        needs_measure = (
            cand_b is None
            or cur_used is None
            or shadow_b is None
            or (capture_graph and (gpool_b is None or cap_tmp_b is None))
        )
        if needs_measure:
            measured = self._backend.measure_target_hbm_costs(
                elf_bytes=elf_bytes,
                capture_graph=capture_graph,
            )
            if measured is not None:
                if cand_b is None:
                    cand_b = measured.candidate_resident_bytes
                if cur_used is None:
                    cur_used = measured.current_used_bytes
                if shadow_b is None:
                    shadow_b = measured.shadow_state_bytes
                if capture_graph:
                    if gpool_b is None:
                        gpool_b = measured.graph_pool_bytes
                    if cap_tmp_b is None:
                        cap_tmp_b = measured.capture_temp_bytes

        missing: list[str] = []
        if cand_b is None or cand_b <= 0:
            missing.append("candidate.estimated_hbm_bytes")
        if cur_used is None or cur_used <= 0:
            missing.append("current_used_hbm_bytes")
        if shadow_b is None or shadow_b <= 0:
            missing.append("shadow_state_bytes")
        if capture_graph:
            if gpool_b is None or gpool_b <= 0:
                missing.append("graph_pool_bytes")
            if cap_tmp_b is None or cap_tmp_b <= 0:
                missing.append("capture_temp_bytes")
        if missing:
            raise ValueError(
                "production HBM admission requires explicit positive cost estimates or target-side measurement; "
                f"unset/missing: {', '.join(missing)}"
            )
        assert cand_b is not None and cur_used is not None and shadow_b is not None
        assert gpool_b is not None and cap_tmp_b is not None
        return cand_b, cur_used, gpool_b, shadow_b, cap_tmp_b

    def prepare(
        self,
        candidate: JitCandidateSpec,
        *,
        elf_bytes: bytes,
        abi: ParameterABI,
        build_key: str,
        expected_artifact_sha256: str | None = None,
        selection_key: ActiveSelectionKey | None = None,
        current_used_hbm_bytes: int | None = None,
        baseline_weights_bytes: int = 0,
        graph_pool_bytes: int | None = None,
        shadow_state_bytes: int | None = None,
        capture_temp_bytes: int | None = None,
        port_address_generations: tuple[tuple[str, int], ...] = (("input", 1), ("output", 1)),
        fixed_scalars: tuple[tuple[str, str], ...] = (("count", "16"),),
        status_buffer_port: str = "status_out",
        status_address_generation: int = 1,
        capture_graph: bool = True,
        allow_drain_then_swap: bool = False,
        weight_layout: str = "ND",
        stream_id: int = 3,
        template_version: str = "1",
        lowering_version: str = "direct_elf/1",
        deadline_ns: int | None = None,
        record_aux_invocations: bool = True,
    ) -> GenerationHandle:
        """Prepare -> Load -> Warm -> Capture one candidate without touching the active generation."""
        self._assert_same_process()
        _check_deadline_ns(deadline_ns, "prepare_start")
        if candidate.sku != self._sku:
            raise ValueError(f"candidate SKU {candidate.sku!r} does not match runtime SKU {self._sku!r}")

        sel_key = selection_key if selection_key is not None else self._default_selection_key
        mapping = candidate.symbol_mapping
        actual_sha = hashlib.sha256(elf_bytes).hexdigest()
        if expected_artifact_sha256 is not None:
            require_sha256(expected_artifact_sha256)
            if actual_sha != expected_artifact_sha256:
                raise ValueError(
                    f"ELF bytes SHA-256 ({actual_sha}) disagrees with authoritative "
                    f"build artifact_sha256 ({expected_artifact_sha256})"
                )
        elf_sha = expected_artifact_sha256 if expected_artifact_sha256 is not None else actual_sha
        validate_physical_symbol_elf(elf_bytes, mapping, abi)

        (
            resolved_cand_hbm,
            resolved_current_used,
            effective_graph_pool,
            resolved_shadow_bytes,
            effective_capture_temp,
        ) = self._resolve_production_hbm_costs(
            candidate=candidate,
            elf_bytes=elf_bytes,
            current_used_hbm_bytes=current_used_hbm_bytes,
            graph_pool_bytes=graph_pool_bytes,
            shadow_state_bytes=shadow_state_bytes,
            capture_temp_bytes=capture_temp_bytes,
            capture_graph=capture_graph,
        )

        build_identity = JitBuildIdentity(
            build_key=build_key,
            sku=candidate.sku,
            template_version=template_version,
            constexpr_digest=candidate.constexpr_digest,
            purpose=candidate.purpose,
            backend=candidate.backend,
            lowering_version=lowering_version,
            logical_entry=candidate.logical_entry,
            physical_entry=mapping.physical_entry,
            artifact_sha256=elf_sha,
            abi_sha256=abi.digest,
        )

        # R2-24: Synchronized total-resident + concurrent-transient HBM peak check.
        # Reserve the COMPLETE preparation peak (resident + shadow + capture temps) until released!
        with self._lock:
            active_handle = self._active_handles.get(sel_key)
            active_a_bytes = active_handle.resident_hbm_bytes if active_handle is not None else 0
            active_a_transient = active_handle.active_transient_hbm_bytes if active_handle is not None else 0
            retained_resident_bytes = (
                active_a_transient
                + sum(
                    h.total_reserved_hbm_bytes
                    for h in self._all_handles
                    if h is not active_handle and h.state is not JitGenerationState.RETIRED
                )
                + sum(self._pending_hbm_reservations.values())
            )
            has_rollback = active_handle is not None
            hbm_est = evaluate_dual_residency_hbm(
                hbm_budget_bytes=self._hbm_budget_bytes,
                current_used_bytes=resolved_current_used,
                active_a_bytes=active_a_bytes,
                retained_resident_bytes=retained_resident_bytes,
                candidate_b_bytes=resolved_cand_hbm,
                baseline_weights_bytes=baseline_weights_bytes,
                graph_pool_bytes=effective_graph_pool,
                workspace_bytes=candidate.workspace_bytes,
                shadow_state_bytes=resolved_shadow_bytes,
                capture_temp_bytes=effective_capture_temp,
                has_rollback_baseline=has_rollback,
                allow_drain_then_swap=allow_drain_then_swap,
            )
            if hbm_est.strategy == "reject_hot_swap":
                raise MemoryError(
                    f"dual-residency HBM peak {hbm_est.peak_bytes} B exceeds budget {hbm_est.hbm_budget_bytes} B "
                    f"(active={active_a_bytes} B, retained={retained_resident_bytes} B, "
                    f"incoming={resolved_cand_hbm} B, shadow={resolved_shadow_bytes} B, "
                    f"capture_temp={effective_capture_temp} B); "
                    "rejecting hot-swap to preserve resident rollback baseline"
                )
            self._hbm_res_counter += 1
            hbm_res_id = self._hbm_res_counter
            self._pending_hbm_reservations[hbm_res_id] = (
                resolved_cand_hbm
                + candidate.workspace_bytes
                + effective_graph_pool
                + resolved_shadow_bytes
                + effective_capture_temp
            )

        gen_handle: GenerationHandle | None = None
        try:
            _check_deadline_ns(deadline_ns, "prepare_load")
            # Tier-1 cache publish & verify
            elf_path, _cache_hit = self._tier1_cache.publish_bytes(build_identity, elf_bytes, abi, mapping)
            self._tier1_cache.retain(build_key)

            # Tier-2 load with atomic rollback on load_image / record_load failure so neither cache ref nor module leaks.
            t_load0 = time.perf_counter()
            native: LoadedNativeHandle | None = None
            try:
                native = self._backend.load_image(
                    elf_bytes=elf_bytes,
                    elf_path=elf_path,
                    physical_entry=mapping.physical_entry,
                    abi=abi,
                    expected_artifact_sha256=elf_sha,
                    block_dim=candidate.block_dim,
                )
                if native.device_sha256 != elf_sha:
                    raise ValueError(
                        f"loaded handle device_sha256 ({native.device_sha256}) disagrees with "
                        f"authoritative artifact_sha256 ({elf_sha})"
                    )
                inst_key = LoadedInstanceKey(
                    process_generation=self._process_generation,
                    device_id=self._worker.device,
                    context_id=self._worker.context,
                    device_sha256=native.device_sha256,
                    physical_entry=mapping.physical_entry,
                    abi_sha256=abi.digest,
                    launcher_abi_sha256=native.launcher_abi_sha256,
                )
                inst_rec = LoadedInstanceRecord(
                    key=inst_key,
                    logical_entry=candidate.logical_entry,
                    build_key=build_key,
                    module_generation=native.module_generation,
                    function_generation=native.function_generation,
                    loaded_ns=native.loaded_ns,
                )

                # Buffer unclosed active load event (closed only at true physical unload timestamp).
                self._load_buffer.record_load(
                    self._worker,
                    logical_entry=candidate.logical_entry,
                    physical_entry=mapping.physical_entry,
                    device_sha256=native.device_sha256,
                    abi_sha256=abi.digest,
                    module_generation=native.module_generation,
                    function_generation=native.function_generation,
                    load_rc=native.load_rc,
                    lookup_rc=native.lookup_rc,
                    loaded_ns=native.loaded_ns,
                )
            except Exception:
                if native is not None:
                    self._backend.request_unload(native.module_generation)
                    self._backend.drain_reclaim_queue()
                self._tier1_cache.release(build_key)
                raise
            load_ms = (time.perf_counter() - t_load0) * 1000.0

            gen_handle = GenerationHandle(
                candidate=candidate,
                symbol_mapping=mapping,
                build_identity=build_identity,
                loaded_instance=inst_rec,
                native_handle=native,
                hbm_estimate=hbm_est,
                state=JitGenerationState.PREPARE,
                state_history=[JitGenerationState.PREPARE],
                load_ms=load_ms,
                resolved_hbm_bytes=resolved_cand_hbm,
                graph_pool_bytes=effective_graph_pool,
                pending_shadow_state_bytes=resolved_shadow_bytes,
                pending_capture_temp_bytes=effective_capture_temp,
                selection_key=sel_key,
            )
            gen_handle.transition(JitGenerationState.LOAD)
            with self._lock:
                # Atomically transfer transient+resident reservation from pending dict onto gen_handle.
                self._tier2_loaded[inst_key] = gen_handle
                self._all_handles.append(gen_handle)
                self._pending_hbm_reservations.pop(hbm_res_id, None)
                self._symbol_mappings[mapping.physical_entry] = mapping
                self._elf_bytes_by_sha[elf_sha] = elf_bytes
                build_purpose = BuildPurpose(candidate.purpose)
                build_mode = BuildMode.SANITIZER if build_purpose is BuildPurpose.SANITIZER else BuildMode.RELEASE
                self._artifacts_by_key[build_key] = BuildArtifact(
                    build_key=build_key,
                    artifact_sha256=elf_sha,
                    entries=(mapping.physical_entry,),
                    abi=abi,
                    mode=build_mode,
                    sku=candidate.sku,
                    purpose=build_purpose,
                )
        finally:
            with self._lock:
                self._pending_hbm_reservations.pop(hbm_res_id, None)

        assert gen_handle is not None

        # Warm on isolated shadow input before graph capture.
        gen_handle.transition(JitGenerationState.WARM)
        t_warm0 = time.perf_counter()
        warm_out = [float("nan"), float("nan")]
        try:
            _check_deadline_ns(deadline_ns, "prepare_warm_pre")
            warm_outcome = self._backend.execute_shadow_case(
                gen_handle.native_handle,
                None,
                ShadowValidationCase("warm_probe", (1.0, 2.0), (1.0, 2.0)),
                output_buffer=warm_out,
                readonly_input_copy=[1.0, 2.0],
            )
            if record_aux_invocations:
                self._record_aux_launch(gen_handle, phase="jit_warm", graph=None, outcome=warm_outcome)
            _check_deadline_ns(deadline_ns, "prepare_warm_post")
        except TimeoutError as exc:
            gen_handle.warm_ms = (time.perf_counter() - t_warm0) * 1000.0
            gen_handle.error_code = "STAGE_TIMEOUT"
            gen_handle.error_message = str(exc)
            gen_handle.transition(JitGenerationState.FAILED)
            self.retire(gen_handle)
            raise
        except Exception as exc:
            gen_handle.warm_ms = (time.perf_counter() - t_warm0) * 1000.0
            gen_handle.error_code = "WARM_FAILED"
            gen_handle.error_message = str(exc)
            gen_handle.transition(JitGenerationState.FAILED)
            self.retire(gen_handle)
            raise
        gen_handle.warm_ms = (time.perf_counter() - t_warm0) * 1000.0

        # Capture Tier-3 graph & verify pin status (exception-safe cleanup; release capture temp on exit!).
        gen_handle.transition(JitGenerationState.CAPTURE)
        if capture_graph:
            t_cap0 = time.perf_counter()
            try:
                _check_deadline_ns(deadline_ns, "prepare_capture_pre")
                caps = self._backend.probe_capabilities()
                if self._require_graph_pin_support and not caps.graph_hot_swap_supported:
                    gen_handle.recapture_ms = (time.perf_counter() - t_cap0) * 1000.0
                    gen_handle.error_code = "GRAPH_PIN_CAPABILITY_UNAVAILABLE"
                    gen_handle.error_message = caps.reason
                    with self._lock:
                        gen_handle.pending_shadow_state_bytes = 0
                    gen_handle.transition(JitGenerationState.FAILED)
                    return gen_handle

                captured = self._backend.capture_graph(
                    gen_handle.native_handle,
                    stream_id=stream_id,
                    block_dim=candidate.block_dim,
                    port_address_generations=port_address_generations,
                    fixed_scalars=fixed_scalars,
                    status_buffer_port=status_buffer_port,
                    status_address_generation=status_address_generation,
                    workspace_bytes=candidate.workspace_bytes,
                    role=sel_key.role,
                    phase=sel_key.phase,
                    bucket=sel_key.bucket,
                    weight_layout=weight_layout,
                    concurrent_slot=sel_key.concurrent_slot,
                )
                gen_handle.recapture_ms = (time.perf_counter() - t_cap0) * 1000.0
                gen_handle.graph_handle = captured
                if captured.pin_status is GraphPinStatus.PIN_FAILED:
                    gen_handle.error_code = "GRAPH_PIN_FAILED"
                    gen_handle.error_message = (
                        f"ACLGraph pin failed for {mapping.physical_entry!r} "
                        f"(mod_gen={gen_handle.native_handle.module_generation}); rolled back and publish blocked"
                    )
                    with self._lock:
                        gen_handle.pending_shadow_state_bytes = 0
                    gen_handle.transition(JitGenerationState.FAILED)
                    return gen_handle
                with self._lock:
                    self._tier3_graphs[captured.binding.cache_key()] = captured
                _check_deadline_ns(deadline_ns, "prepare_capture_post")
            except TimeoutError as exc:
                gen_handle.recapture_ms = (time.perf_counter() - t_cap0) * 1000.0
                gen_handle.error_code = "STAGE_TIMEOUT"
                gen_handle.error_message = str(exc)
                if gen_handle.state is not JitGenerationState.FAILED:
                    gen_handle.transition(JitGenerationState.FAILED)
                self.retire(gen_handle)
                raise
            except Exception as exc:
                gen_handle.recapture_ms = (time.perf_counter() - t_cap0) * 1000.0
                gen_handle.error_code = "CAPTURE_FAILED"
                gen_handle.error_message = str(exc)
                if gen_handle.state is not JitGenerationState.FAILED:
                    gen_handle.transition(JitGenerationState.FAILED)
                self.retire(gen_handle)
                raise
            finally:
                with self._lock:
                    gen_handle.pending_capture_temp_bytes = 0
        else:
            gen_handle.recapture_ms = 0.0
            with self._lock:
                gen_handle.pending_capture_temp_bytes = 0
        return gen_handle

    def _record_aux_launch(
        self,
        handle: GenerationHandle,
        *,
        phase: str,
        graph: CapturedGraphHandle | None,
        outcome: ShadowExecutionOutcome,
    ) -> None:
        sel_key = handle.selection_key if handle.selection_key is not None else self._default_selection_key
        with self._lock:
            self._aux_step_counter += 1
            aux_step = self._aux_step_counter
        inv_key = InvocationKey(
            worker=self._worker,
            role=sel_key.role,
            phase=sel_key.phase,
            bucket=sel_key.bucket,
            step=aux_step,
            layer=0,
            region=f"{sel_key.region}__{phase}",
            graph_generation=graph.graph_generation if graph is not None else None,
            entry_ordinal=0,
        )
        expected = ExpectedInvocation(
            key=inv_key,
            build_key=handle.build_identity.build_key,
            entry=handle.symbol_mapping.physical_entry,
        )
        dispatch = Dispatch(
            key=inv_key,
            module_generation=handle.native_handle.module_generation,
            function_generation=handle.native_handle.function_generation,
            stream_id=outcome.stream_id,
            task_id=outcome.task_id,
            start_ns=outcome.start_ns,
            end_ns=outcome.end_ns,
        )
        handle.prepare_invocations.append((expected, dispatch))

    def validate(
        self,
        handle: GenerationHandle,
        cases: Sequence[ShadowValidationCase],
        *,
        tolerance: float = 1e-5,
        deadline_ns: int | None = None,
        record_aux_invocations: bool = True,
    ) -> ShadowValidationReport:
        """Run isolated shadow validation (alternating inputs, strides, poison & stale-output checks)."""
        self._assert_same_process()
        if handle.state is JitGenerationState.FAILED:
            raise ValueError(f"cannot validate already-failed generation: {handle.error_message}")
        handle.transition(JitGenerationState.VALIDATE)
        try:
            _check_deadline_ns(deadline_ns, "validate_start")
            report = run_shadow_validation(
                backend=self._backend,
                handle=handle.native_handle,
                graph=handle.graph_handle,
                cases=cases,
                tolerance=tolerance,
                expected_block_dim=handle.candidate.block_dim,
                deadline_ns=deadline_ns,
                on_launch=(
                    (
                        lambda g, out: self._record_aux_launch(
                            handle,
                            phase="jit_shadow_validate",
                            graph=g,
                            outcome=out,
                        )
                    )
                    if record_aux_invocations
                    else None
                ),
            )
            _check_deadline_ns(deadline_ns, "validate_end")
        except TimeoutError as exc:
            handle.error_code = "STAGE_TIMEOUT"
            handle.error_message = str(exc)
            if handle.state is not JitGenerationState.FAILED:
                handle.transition(JitGenerationState.FAILED)
            self.retire(handle)
            raise
        except Exception as exc:
            handle.error_code = "VALIDATE_EXCEPTION"
            handle.error_message = str(exc)
            if handle.state is not JitGenerationState.FAILED:
                handle.transition(JitGenerationState.FAILED)
            self.retire(handle)
            raise
        finally:
            with self._lock:
                handle.pending_shadow_state_bytes = 0
        handle.validation_report = report
        if report.passed:
            handle.transition(JitGenerationState.READY)
        else:
            handle.error_code = "SHADOW_VALIDATION_FAILED"
            handle.error_message = (
                report.failure_reason if report.failure_reason is not None else "shadow validation rejected candidate"
            )
            handle.transition(JitGenerationState.FAILED)
        return report

    def _activate_handle_locked(
        self,
        sel_key: ActiveSelectionKey,
        selection: ActiveSelection,
        handle: GenerationHandle,
        *,
        log_capture: bool,
    ) -> None:
        prev = self._active_handles.get(sel_key)
        if prev is not None and prev is not handle and prev.state is JitGenerationState.ACTIVE:
            prev.transition(JitGenerationState.DRAINING)
            self._rollback_baselines[sel_key] = prev
        if handle.state is not JitGenerationState.ACTIVE:
            handle.transition(JitGenerationState.ACTIVE)
        self._active_handles[sel_key] = handle
        self._tier4_selections[sel_key] = selection
        if log_capture and handle.graph_handle is not None:
            self._captures_log.append(
                CapturedTask(
                    worker=self._worker,
                    graph_generation=handle.graph_handle.graph_generation,
                    model_id=handle.graph_handle.model_id,
                    sequence=handle.graph_handle.sequence,
                    module_generation=handle.native_handle.module_generation,
                    function_generation=handle.native_handle.function_generation,
                    stream_id=handle.graph_handle.stream_id,
                    task_id=handle.graph_handle.task_id,
                )
            )

    def _schedule_or_activate_locked(
        self,
        sel_key: ActiveSelectionKey,
        selection: ActiveSelection,
        handle: GenerationHandle,
        *,
        log_capture: bool,
    ) -> None:
        last_step = self._last_acquired_step.get(sel_key)
        if last_step is not None and selection.effective_step <= last_step:
            raise ValueError(
                f"effective_step {selection.effective_step} must be greater than last acquired step {last_step}"
            )
        prev = self._active_handles.get(sel_key)
        prev_sel = self._tier4_selections.get(sel_key)
        if prev is not None and prev_sel is not None:
            if selection.effective_step < prev_sel.effective_step:
                raise ValueError(
                    f"effective_step {selection.effective_step} precedes current active effective_step "
                    f"{prev_sel.effective_step}"
                )
            if sel_key in self._pending_activations:
                raise RuntimeError(f"a pending activation is already scheduled for selection slot {sel_key}")
            boundary = (last_step + 1) if last_step is not None else prev_sel.effective_step
            if selection.effective_step > boundary:
                # Keep new selection pending until step >= effective_step!
                self._pending_activations[sel_key] = (selection, handle, log_capture)
                self._tier4_epochs[sel_key] = selection.epoch
                return
        self._activate_handle_locked(sel_key, selection, handle, log_capture=log_capture)
        self._tier4_epochs[sel_key] = selection.epoch

    def activate(
        self,
        handle: GenerationHandle,
        expected_epoch: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
        effective_step: int = 0,
        multi_rank_proposals: Sequence[MultiRankCommitProposal] | None = None,
        expected_ranks: Sequence[int] | None = None,
        expected_shards_by_rank: Mapping[int, str] | None = None,
        plan_sha256: str | None = None,
    ) -> ActiveSelection:
        """Atomically publish a READY generation at step boundary via CAS on expected_epoch."""
        self._assert_same_process()
        if handle.state is not JitGenerationState.READY:
            raise ValueError(f"only READY generations can be activated, got state={handle.state.value!r}")
        if handle.validation_report is None or not handle.validation_report.passed:
            raise ValueError("cannot activate generation without passed shadow validation")
        if handle.graph_handle is not None and handle.graph_handle.pin_status is GraphPinStatus.PIN_FAILED:
            raise ValueError("cannot activate generation whose ACLGraph pin failed")
        if handle.candidate.expect_validation_failure:
            raise ValueError(
                f"cannot activate candidate {handle.candidate.candidate_id!r} marked expect_validation_failure=True"
            )
        if BuildPurpose(handle.candidate.purpose) is not BuildPurpose.RELEASE or not handle.build_identity.is_release_eligible:
            raise ValueError(
                f"cannot publish non-release JIT generation (purpose={handle.candidate.purpose!r}); "
                "diagnostic builds must never publish or enter accepted benefit"
            )

        sel_key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            if self._group_frozen:
                raise RuntimeError("group is frozen due to uncertain multi-rank publish; reconcile ranks first")
            if handle.retiring:
                raise RuntimeError("cannot activate a generation that is currently retiring")
            cur_epoch = _lookup_int(self._tier4_epochs, sel_key, 0)
            if cur_epoch != expected_epoch:
                raise ValueError(f"CAS epoch mismatch: expected {expected_epoch}, current {cur_epoch}")

            if multi_rank_proposals is not None:
                if expected_ranks is None or expected_shards_by_rank is None or plan_sha256 is None:
                    raise ValueError("multi-rank activation requires expected_ranks, expected_shards_by_rank, and plan_sha256")
                decision = self._coordinator.evaluate_proposals(
                    expected_ranks=expected_ranks,
                    expected_plan_sha256=plan_sha256,
                    expected_logical_variant=handle.candidate.candidate_id,
                    expected_shards_by_rank=expected_shards_by_rank,
                    proposals=multi_rank_proposals,
                    proposed_effective_step=effective_step,
                    epoch=cur_epoch,
                )
                if decision.group_frozen:
                    self._group_frozen = True
                if not decision.committed:
                    raise RuntimeError(f"multi-rank publish aborted: {decision.reason}")
                assert decision.effective_step is not None
                effective_step = decision.effective_step

            new_epoch = cur_epoch + 1
            selection = ActiveSelection(
                key=sel_key,
                epoch=new_epoch,
                effective_step=effective_step,
                candidate_id=handle.candidate.candidate_id,
                logical_entry=handle.candidate.logical_entry,
                physical_entry=handle.symbol_mapping.physical_entry,
                build_key=handle.build_identity.build_key,
                artifact_sha256=handle.build_identity.artifact_sha256,
                module_generation=handle.native_handle.module_generation,
                function_generation=handle.native_handle.function_generation,
                graph_generation=(
                    handle.graph_handle.graph_generation if handle.graph_handle is not None else None
                ),
                graph_binding=handle.graph_handle.binding if handle.graph_handle is not None else None,
            )
            self._schedule_or_activate_locked(sel_key, selection, handle, log_capture=True)
            return selection

    def reactivate_resident(
        self,
        handle: GenerationHandle,
        expected_epoch: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
        effective_step: int = 0,
    ) -> ActiveSelection:
        """Atomically re-publish a still-resident validated generation without reloading its ELF."""
        self._assert_same_process()
        if handle.state not in (JitGenerationState.DRAINING, JitGenerationState.READY):
            raise ValueError(
                f"reactivate_resident requires a DRAINING or READY resident generation, got {handle.state.value!r}"
            )
        if handle.validation_report is None or not handle.validation_report.passed:
            raise ValueError("cannot reactivate resident generation without passed shadow validation")
        if handle.graph_handle is not None and handle.graph_handle.pin_status is GraphPinStatus.PIN_FAILED:
            raise ValueError("cannot reactivate resident generation whose ACLGraph pin failed")
        if handle.candidate.expect_validation_failure:
            raise ValueError(
                f"cannot activate candidate {handle.candidate.candidate_id!r} marked expect_validation_failure=True"
            )
        if BuildPurpose(handle.candidate.purpose) is not BuildPurpose.RELEASE or not handle.build_identity.is_release_eligible:
            raise ValueError(
                f"cannot publish non-release JIT generation (purpose={handle.candidate.purpose!r}); "
                "diagnostic builds must never publish or enter accepted benefit"
            )

        sel_key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            if self._group_frozen:
                raise RuntimeError("group is frozen due to uncertain multi-rank publish; reconcile ranks first")
            if handle.retiring:
                raise RuntimeError("cannot reactivate a generation that is currently retiring")
            if self._tier2_loaded.get(handle.loaded_instance.key) is not handle:
                raise RuntimeError("requested generation is no longer resident in Tier-2 loaded table")
            cur_epoch = _lookup_int(self._tier4_epochs, sel_key, 0)
            if cur_epoch != expected_epoch:
                raise ValueError(f"CAS epoch mismatch: expected {expected_epoch}, current {cur_epoch}")
            new_epoch = cur_epoch + 1
            selection = ActiveSelection(
                key=sel_key,
                epoch=new_epoch,
                effective_step=effective_step,
                candidate_id=handle.candidate.candidate_id,
                logical_entry=handle.candidate.logical_entry,
                physical_entry=handle.symbol_mapping.physical_entry,
                build_key=handle.build_identity.build_key,
                artifact_sha256=handle.build_identity.artifact_sha256,
                module_generation=handle.native_handle.module_generation,
                function_generation=handle.native_handle.function_generation,
                graph_generation=(
                    handle.graph_handle.graph_generation if handle.graph_handle is not None else None
                ),
                graph_binding=handle.graph_handle.binding if handle.graph_handle is not None else None,
            )
            self._schedule_or_activate_locked(sel_key, selection, handle, log_capture=False)
            return selection

    def acquire(
        self,
        step: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
    ) -> StepExecutionLease:
        """Atomically reserve `(selection, step)`, enforce effective_step boundary, and pin request refcount."""
        self._assert_same_process()
        if type(step) is not int or step < 0:
            raise ValueError(f"step must be a non-negative integer, got {step!r}")
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        step_key = (sel_key, step)
        with self._lock:
            if self._group_frozen:
                raise RuntimeError("cannot admit new steps while group is frozen")
            if step_key in self._committed_steps:
                raise RuntimeError(f"step {step} already committed and must NEVER be re-committed")
            if step_key in self._indeterminate_steps:
                raise RuntimeError(
                    f"step {step} has indeterminate submission outcome; checkpoint recovery required before retry"
                )
            if step_key in self._reserved_steps:
                raise RuntimeError(
                    f"step {step} is already reserved by active lease_id={self._reserved_steps[step_key]} "
                    "and must NEVER be submitted twice"
                )
            # Promote a pending future selection iff step >= pending.effective_step!
            pending = self._pending_activations.get(sel_key)
            if pending is not None and step >= pending[0].effective_step:
                pending_sel, pending_handle, log_cap = pending
                del self._pending_activations[sel_key]
                self._activate_handle_locked(sel_key, pending_sel, pending_handle, log_capture=log_cap)

            if sel_key not in self._tier4_selections or sel_key not in self._active_handles:
                raise RuntimeError(f"no active JIT generation bound for selection slot {sel_key}")
            selection = self._tier4_selections[sel_key]
            handle = self._active_handles[sel_key]
            if step < selection.effective_step:
                raise RuntimeError(
                    f"stale or out-of-window step {step} precedes active effective_step {selection.effective_step}"
                )
            if handle.state is not JitGenerationState.ACTIVE:
                raise RuntimeError(f"active slot handle is in state {handle.state.value!r}, not ACTIVE")
            self._lease_counter += 1
            lease_id = self._lease_counter
            lease = StepExecutionLease(
                step=step,
                selection=selection,
                handle=handle,
                lease_id=lease_id,
                runtime_id=self._runtime_id,
            )
            self._leases[lease_id] = _LeaseRecord(lease=lease, state=_LeaseState.ACQUIRED)
            self._reserved_steps[step_key] = lease_id
            prev_last = self._last_acquired_step.get(sel_key)
            self._last_acquired_step[sel_key] = step if prev_last is None else max(prev_last, step)
            handle.in_flight_requests += 1
            return lease

    def execute_leased_step(
        self,
        lease: StepExecutionLease,
        *,
        inputs: Sequence[float],
        stream_id: int = 3,
        layer: int = 0,
        entry_ordinal: int = 0,
        commit: bool = True,
        record_attribution: bool = True,
    ) -> tuple[list[float], ShadowExecutionOutcome]:
        """Execute one single-use leased step on the pinned generation with strict lease ownership & preflight."""
        self._assert_same_process()
        # R2-23: Validate ALL host-known arguments BEFORE touching lease state or calling backend!
        if type(stream_id) is not int or not 0 <= stream_id <= UINT64_MAX:
            raise ValueError(f"stream_id must be an unsigned 64-bit integer, got {stream_id!r}")
        if type(commit) is not bool:
            raise ValueError("commit must be a boolean")
        if type(record_attribution) is not bool:
            raise ValueError("record_attribution must be a boolean")
        if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence) or not inputs:
            raise ValueError("inputs must be a non-empty sequence of finite floats")
        if any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in inputs):
            raise ValueError("inputs must contain finite numeric values")

        with self._lock:
            # R2-01: Verify runtime_id and exact `rec.lease is lease` identity; derive ALL fields from rec.lease!
            rec = self._resolve_owned_lease_locked(lease)
            owned = rec.lease
            step_key = (owned.selection.key, owned.step)
            if rec.state is not _LeaseState.ACQUIRED:
                raise RuntimeError(
                    f"step lease_id={owned.lease_id} (step={owned.step}) in state {rec.state.value!r} "
                    "cannot dispatch more than once"
                )
            if step_key in self._committed_steps:
                raise RuntimeError(f"committed step {owned.step} must NEVER be re-submitted")
            if step_key in self._indeterminate_steps:
                raise RuntimeError(
                    f"indeterminate step {owned.step} must NEVER be re-submitted before checkpoint recovery"
                )
            sel = owned.selection
            handle = owned.handle
            # Construct InvocationKey and ExpectedInvocation BEFORE setting EXECUTING or calling backend!
            inv_key = InvocationKey(
                worker=self._worker,
                role=sel.key.role,
                phase=sel.key.phase,
                bucket=sel.key.bucket,
                step=owned.step,
                layer=layer,
                region=sel.key.region,
                graph_generation=sel.graph_generation,
                entry_ordinal=entry_ordinal,
            )
            expected_inv = ExpectedInvocation(key=inv_key, build_key=sel.build_key, entry=sel.physical_entry)
            rec.state = _LeaseState.EXECUTING

        graph_slot_lock = (
            self._get_graph_slot_lock(handle.graph_handle.graph_generation)
            if handle.graph_handle is not None
            else None
        )
        backend_returned = False
        recorded_ok = False
        try:
            if graph_slot_lock is not None:
                with graph_slot_lock:
                    outputs, outcome = self._backend.execute_step(
                        handle.native_handle,
                        handle.graph_handle,
                        stream_id=stream_id,
                        inputs=inputs,
                    )
            else:
                outputs, outcome = self._backend.execute_step(
                    handle.native_handle,
                    handle.graph_handle,
                    stream_id=stream_id,
                    inputs=inputs,
                )
            backend_returned = True
            dispatch_rec = (
                Dispatch(
                    key=inv_key,
                    module_generation=sel.module_generation,
                    function_generation=sel.function_generation,
                    stream_id=outcome.stream_id,
                    task_id=outcome.task_id,
                    start_ns=outcome.start_ns,
                    end_ns=outcome.end_ns,
                )
                if record_attribution
                else None
            )
            with self._lock:
                rec_post = self._leases.get(owned.lease_id)
                if rec_post is None or rec_post.lease is not owned or rec_post.state is not _LeaseState.EXECUTING:
                    raise RuntimeError(f"lease_id={owned.lease_id} transitioned unexpectedly during execution")
                if dispatch_rec is not None:
                    self._expected_log.append(expected_inv)
                    self._dispatches_log.append(dispatch_rec)
                rec_post.state = _LeaseState.EXECUTED
                if commit:
                    if step_key in self._committed_steps:
                        raise RuntimeError(f"committed step {owned.step} must NEVER be re-committed")
                    self._committed_steps.add(step_key)
                    rec_post.state = _LeaseState.COMMITTED
                recorded_ok = True
        finally:
            if not recorded_ok:
                with self._lock:
                    rec_err = self._leases.get(owned.lease_id)
                    if rec_err is not None and rec_err.lease is owned and rec_err.state is _LeaseState.EXECUTING:
                        if not backend_returned:
                            # R2-01: Backend raised after submission began -> preserve INDETERMINATE reservation!
                            rec_err.state = _LeaseState.INDETERMINATE
                            self._indeterminate_steps.add(step_key)
                        elif commit:
                            # R2-23: Backend completed execution, then post-submission failed -> preserve commitment!
                            self._committed_steps.add(step_key)
                            rec_err.state = _LeaseState.COMMITTED
                        else:
                            rec_err.state = _LeaseState.INDETERMINATE
                            self._indeterminate_steps.add(step_key)
        return outputs, outcome

    def commit_step(self, lease: StepExecutionLease) -> None:
        """Mark step irreversibly committed; attempting to commit the same step twice fails closed."""
        self._assert_same_process()
        with self._lock:
            rec = self._resolve_owned_lease_locked(lease)
            owned = rec.lease
            step_key = (owned.selection.key, owned.step)
            if rec.state in (_LeaseState.RELEASING, _LeaseState.RELEASED):
                raise ValueError(f"cannot commit released or unknown step lease_id={owned.lease_id}")
            if rec.state is _LeaseState.EXECUTING:
                raise RuntimeError(f"cannot commit step {owned.step} while execution is in progress")
            if rec.state is _LeaseState.INDETERMINATE or step_key in self._indeterminate_steps:
                raise RuntimeError(
                    f"cannot commit step {owned.step} in indeterminate state; reconcile completion or checkpoint first"
                )
            if rec.state is _LeaseState.COMMITTED or step_key in self._committed_steps:
                raise RuntimeError(f"committed step {owned.step} must NEVER be re-committed")
            self._committed_steps.add(step_key)
            rec.state = _LeaseState.COMMITTED

    def release_step(self, lease: StepExecutionLease, *, stream_id: int = 3) -> StreamCompletionEvent:
        """Retain lease ownership until stream completion event is atomically transferred to retirement set."""
        self._assert_same_process()
        with self._lock:
            rec = self._resolve_owned_lease_locked(lease)
            owned = rec.lease
            owned_handle = owned.handle
            step_key = (owned.selection.key, owned.step)
            if rec.state is _LeaseState.RELEASING:
                raise ValueError(f"step lease_id={owned.lease_id} is already releasing")
            if rec.state is _LeaseState.EXECUTING:
                raise RuntimeError(f"cannot release step lease_id={owned.lease_id} while execution is in progress")
            if owned_handle.in_flight_requests <= 0:
                raise ValueError("release_step called with zero in-flight requests")
            prev_state = rec.state
            rec.state = _LeaseState.RELEASING

        ev_recorded = False
        try:
            ev = self._backend.record_stream_event(stream_id)
            ev_recorded = True
        finally:
            if not ev_recorded:
                with self._lock:
                    rec_fail = self._leases.get(owned.lease_id)
                    if rec_fail is not None and rec_fail.lease is owned and rec_fail.state is _LeaseState.RELEASING:
                        rec_fail.state = prev_state

        # Atomic handoff: register completion event BEFORE decrementing in_flight_requests & removing lease!
        # R2-01: Preserve reservation when submission was INDETERMINATE so retry remains blocked until recovery.
        with self._lock:
            owned_handle.pending_stream_events.append(ev)
            owned_handle.in_flight_requests -= 1
            rec_done = self._leases.pop(owned.lease_id, None)
            if rec_done is not None:
                rec_done.state = _LeaseState.RELEASED
            keep_reservation = (
                prev_state is _LeaseState.INDETERMINATE or step_key in self._indeterminate_steps
            )
            if not keep_reservation and self._reserved_steps.get(step_key) == owned.lease_id:
                del self._reserved_steps[step_key]
        return ev

    def retire(
        self,
        handle: GenerationHandle,
        *,
        deadline_ns: int | None = None,
    ) -> DeviceLoad:
        """Drain all requests, cross-stream events, and graph pins before physically unloading once."""
        self._assert_same_process()
        _check_deadline_ns(deadline_ns, "retire_start")
        with self._lock:
            if handle.state is JitGenerationState.RETIRED and handle.closed_load is not None:
                return handle.closed_load
            if handle.retiring:
                raise RuntimeError(f"generation mod_gen={handle.native_handle.module_generation} is already retiring")
            if handle.state is JitGenerationState.ACTIVE:
                raise ValueError("refusing to retire an ACTIVE generation; activate replacement or rollback first")
            if any(pending_handle is handle for _, pending_handle, _ in self._pending_activations.values()):
                raise ValueError(
                    "refusing to retire a generation scheduled for pending activation; "
                    "wait for effective_step or roll back first"
                )
            if handle.state is JitGenerationState.READY:
                handle.transition(JitGenerationState.DRAINING)
            if handle.state not in (JitGenerationState.DRAINING, JitGenerationState.FAILED):
                raise ValueError(f"cannot retire generation in state {handle.state.value!r}")
            live_handle_leases = [
                rec for rec in self._leases.values()
                if rec.lease.handle is handle and rec.state is not _LeaseState.RELEASED
            ]
            if handle.in_flight_requests > 0 or live_handle_leases:
                states = sorted({rec.state.value for rec in live_handle_leases})
                raise RuntimeError(
                    f"cannot retire mod_gen={handle.native_handle.module_generation}: "
                    f"{max(handle.in_flight_requests, len(live_handle_leases))} in-flight request(s) still active "
                    f"(lease_states={states})"
                )
            handle.retiring = True
            # Snapshot pending events WITHOUT clearing so a failed wait preserves completion obligations!
            events = tuple(handle.pending_stream_events)

        try:
            # Wait for all cross-stream completion events BEFORE clearing obligations or releasing graph.
            self._backend.wait_stream_events(events)
            _check_deadline_ns(deadline_ns, "retire_after_wait")
            if events:
                awaited_ids = {ev.event_id for ev in events}
                with self._lock:
                    handle.pending_stream_events = [
                        ev for ev in handle.pending_stream_events if ev.event_id not in awaited_ids
                    ]

            # Detach and release captured graph handle so destroy callback enqueues onto deferred reclaim queue.
            graph_to_release = handle.graph_handle
            if graph_to_release is not None:
                handle.graph_handle = None
                with self._lock:
                    self._tier3_graphs.pop(graph_to_release.binding.cache_key(), None)
                    self._graph_slot_locks.pop(graph_to_release.graph_generation, None)
                self._backend.release_graph(graph_to_release)

            # Request unload once (drops owner ref) and drain deferred reclaim queue (drops graph pin ref).
            mod_gen = handle.native_handle.module_generation
            if not handle.unload_requested:
                handle.unload_requested = True
                self._backend.request_unload(mod_gen)
            self._backend.drain_reclaim_queue()

            remaining_rc = self._backend.module_refcount(mod_gen)
            if remaining_rc != 0:
                raise RuntimeError(
                    f"generation mod_gen={mod_gen} still has non-zero refcount={remaining_rc} after drain"
                )
            unloaded_ns = self._backend.physical_unload_ns(mod_gen)
            if unloaded_ns is None:
                raise RuntimeError(
                    f"confirmed physical unload timestamp unavailable for mod_gen={mod_gen}; "
                    "refusing to fabricate unload timestamp — LoadLog remains unclosed"
                )

            closed = self._load_buffer.record_unload(self._worker, mod_gen, unloaded_ns)
            handle.closed_load = closed
            handle.transition(JitGenerationState.RETIRED)
            with self._lock:
                handle.pending_shadow_state_bytes = 0
                handle.pending_capture_temp_bytes = 0
                self._tier2_loaded.pop(handle.loaded_instance.key, None)
                self._tier1_cache.release(handle.build_identity.build_key)
            return closed
        finally:
            with self._lock:
                handle.retiring = False

    def rollback(
        self,
        reason: str,
        *,
        selection_key: ActiveSelectionKey | None = None,
        failed_step: int | None = None,
        uncommitted_shadow: bool = False,
    ) -> ActiveSelection:
        """Roll back from a failing active generation to the still-resident compatible baseline.

        Committed status is ALWAYS derived from runtime-owned `_committed_steps`; caller flags
        cannot bypass irreversible-state protection.
        """
        del uncommitted_shadow
        self._assert_same_process()
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        with self._lock:
            if failed_step is not None and (sel_key, failed_step) in self._committed_steps:
                self._group_frozen = True
                raise RuntimeError(
                    f"step {failed_step} already committed irreversible state ({reason}); "
                    "refusing to re-commit step — group frozen for checkpoint recovery"
                )
            if failed_step is not None and (sel_key, failed_step) in self._indeterminate_steps:
                self._group_frozen = True
                raise RuntimeError(
                    f"step {failed_step} has indeterminate submission outcome ({reason}); "
                    "refusing to retry or roll back — group frozen for checkpoint recovery"
                )
            if failed_step is not None and (sel_key, failed_step) in self._reserved_steps:
                res_id = self._reserved_steps[(sel_key, failed_step)]
                res_rec = self._leases.get(res_id)
                if res_rec is not None and res_rec.state is _LeaseState.EXECUTING:
                    raise RuntimeError(
                        f"cannot roll back step {failed_step} while lease_id={res_id} is executing"
                    )
            baseline = self._rollback_baselines.get(sel_key)
            if baseline is None or baseline.state is JitGenerationState.RETIRED:
                raise RuntimeError(f"no resident rollback baseline available for {reason!r}")
            if baseline.retiring:
                raise RuntimeError(f"rollback baseline is currently retiring for {reason!r}")
            self._pending_activations.pop(sel_key, None)
            current = self._active_handles.get(sel_key)
            if current is not None and current is not baseline and current.state is JitGenerationState.ACTIVE:
                current.transition(JitGenerationState.DRAINING)
            # Re-activate resident draining baseline without unloading it.
            baseline.transition(JitGenerationState.ACTIVE)
            new_epoch = _lookup_int(self._tier4_epochs, sel_key, 0) + 1
            last_step = self._last_acquired_step.get(sel_key)
            if failed_step is not None:
                next_eff_step = failed_step + 1
            elif last_step is not None:
                next_eff_step = last_step + 1
            else:
                next_eff_step = 0
            selection = ActiveSelection(
                key=sel_key,
                epoch=new_epoch,
                effective_step=next_eff_step,
                candidate_id=baseline.candidate.candidate_id,
                logical_entry=baseline.candidate.logical_entry,
                physical_entry=baseline.symbol_mapping.physical_entry,
                build_key=baseline.build_identity.build_key,
                artifact_sha256=baseline.build_identity.artifact_sha256,
                module_generation=baseline.native_handle.module_generation,
                function_generation=baseline.native_handle.function_generation,
                graph_generation=(
                    baseline.graph_handle.graph_generation if baseline.graph_handle is not None else None
                ),
                graph_binding=baseline.graph_handle.binding if baseline.graph_handle is not None else None,
            )
            self._active_handles[sel_key] = baseline
            self._tier4_selections[sel_key] = selection
            self._tier4_epochs[sel_key] = new_epoch
            return selection

    def snapshot_open_loads(self, observation_cutoff_ns: int) -> WindowedLoadSnapshot:
        """Emit an explicit observation-cutoff snapshot without fabricating future unload times."""
        self._assert_same_process()
        return self._load_buffer.snapshot_window(observation_cutoff_ns)

    def live_refcounts(self) -> tuple[tuple[int, int], ...]:
        """Return `(module_generation, refcount)` for every generation created during this session."""
        self._assert_same_process()
        return tuple(
            (h.native_handle.module_generation, self._backend.module_refcount(h.native_handle.module_generation))
            for h in self._all_handles
        )

    def close_all(self) -> LoadLog:
        """Retire every acquired generation, preserving all unresolved drain failures before finalizing LoadLog."""
        self._assert_same_process()
        with self._lock:
            for handle in list(self._all_handles):
                if handle.state in (JitGenerationState.ACTIVE, JitGenerationState.READY):
                    handle.transition(JitGenerationState.DRAINING)
                elif handle.state not in (
                    JitGenerationState.DRAINING,
                    JitGenerationState.FAILED,
                    JitGenerationState.RETIRED,
                ):
                    if handle.error_code is None:
                        handle.error_code = "SESSION_CLOSED_BEFORE_READY"
                    if handle.error_message is None:
                        handle.error_message = "retired during runtime teardown"
                    handle.transition(JitGenerationState.FAILED)
            self._active_handles.clear()
            self._tier4_selections.clear()
            self._pending_activations.clear()
            self._rollback_baselines.clear()
        drain_errors: list[tuple[int, Exception]] = []
        for handle in list(self._all_handles):
            if handle.state is not JitGenerationState.RETIRED:
                try:
                    self.retire(handle)
                except TimeoutError:
                    raise
                except (RuntimeError, ValueError, OSError) as exc:
                    drain_errors.append((handle.native_handle.module_generation, exc))
        if drain_errors:
            detail = "; ".join(f"mod_gen={gen}: {exc}" for gen, exc in drain_errors)
            raise RuntimeError(f"close_all encountered unresolved drain failure(s): {detail}") from drain_errors[0][1]
        return self._load_buffer.finalize_load_log()

    def export_attribution_bundle(
        self,
        source_sha256: str,
        *,
        specialized_source_set: SpecializedSourceSet | None = None,
        external_trace_csv: bytes | None = None,
    ) -> dict[str, object]:
        """Export finalized host evidence + external/backend device trace CSV (never host-fabricated)."""
        self._assert_same_process()
        require_sha256(source_sha256)
        if specialized_source_set is not None and specialized_source_set.effective_source_digest != source_sha256:
            raise ValueError(
                f"source_sha256 ({source_sha256}) disagrees with "
                f"specialized_source_set.effective_source_digest ({specialized_source_set.effective_source_digest})"
            )
        load_log = self._load_buffer.finalize_load_log()
        used_build_keys = {e.build_key for e in self._expected_log}
        used_artifacts = tuple(self._artifacts_by_key[k] for k in sorted(used_build_keys))
        used_load_keys = {
            (w.key.worker, w.module_generation, w.function_generation) for w in self._dispatches_log
        }
        used_loads = tuple(
            ld for ld in load_log.loads
            if (ld.worker, ld.module_generation, ld.function_generation) in used_load_keys
        )
        combined_expected: list[ExpectedInvocation] = []
        combined_dispatches: list[Dispatch] = []
        for h in self._all_handles:
            h_key = (self._worker, h.native_handle.module_generation, h.native_handle.function_generation)
            if h_key in used_load_keys:
                for exp_inv, disp in h.prepare_invocations:
                    combined_expected.append(exp_inv)
                    combined_dispatches.append(disp)
        combined_expected.extend(self._expected_log)
        combined_dispatches.extend(self._dispatches_log)
        csv_bytes = (
            external_trace_csv
            if external_trace_csv is not None
            else self._backend.collect_device_trace_csv()
        )
        return {
            "source_sha256": source_sha256,
            "specialized_source_set": specialized_source_set,
            "expected": tuple(combined_expected),
            "artifacts": used_artifacts,
            "loads": LoadLog(used_loads),
            "all_loads": load_log,
            "captures": tuple(self._captures_log),
            "windows": tuple(combined_dispatches),
            "csv_bytes": csv_bytes,
            "elf_bytes_by_sha": {a.artifact_sha256: self._elf_bytes_by_sha[a.artifact_sha256] for a in used_artifacts},
            "symbol_mappings": dict(self._symbol_mappings),
        }


def register_worker_jit_runtime(worker_id: str, runtime: JitRuntime) -> WorkerRuntimeRegistration:
    """Register the active in-worker JitRuntime with generation-qualified ownership (rejects duplicates)."""
    global _WORKER_REG_SEQ
    if not worker_id.strip():
        raise ValueError("worker_id must be non-empty")
    with _WORKER_RUNTIME_LOCK:
        if worker_id in _WORKER_RUNTIMES:
            existing_reg, _existing_rt = _WORKER_RUNTIMES[worker_id]
            raise RuntimeError(
                f"duplicate active JitRuntime registration rejected for worker_id={worker_id!r} "
                f"(active generation={existing_reg.registration_generation}, "
                f"process_generation={existing_reg.process_generation})"
            )
        _WORKER_REG_SEQ += 1
        token = WorkerRuntimeRegistration(
            worker_id=worker_id,
            process_generation=runtime.process_generation,
            registration_generation=_WORKER_REG_SEQ,
        )
        _WORKER_RUNTIMES[worker_id] = (token, runtime)
        return token


def get_worker_jit_runtime(
    worker_id: str,
    *,
    process_generation: str | None = None,
    registration_generation: int | None = None,
) -> JitRuntime | None:
    """Retrieve the active in-worker JitRuntime matching optional generation qualifiers."""
    with _WORKER_RUNTIME_LOCK:
        entry = _WORKER_RUNTIMES.get(worker_id)
        if entry is None:
            return None
        reg, rt = entry
        if process_generation is not None and reg.process_generation != process_generation:
            return None
        if registration_generation is not None and reg.registration_generation != registration_generation:
            return None
        return rt


def unregister_worker_jit_runtime(
    worker_id: str,
    *,
    token: WorkerRuntimeRegistration | None = None,
    runtime: JitRuntime | None = None,
) -> bool:
    """Conditionally unregister a worker's JitRuntime ONLY if the caller holds the owning token/runtime."""
    if token is None and runtime is None:
        raise ValueError("unregister_worker_jit_runtime requires owning token or runtime instance")
    with _WORKER_RUNTIME_LOCK:
        entry = _WORKER_RUNTIMES.get(worker_id)
        if entry is None:
            return False
        reg, current_rt = entry
        if token is not None and reg != token:
            return False
        if runtime is not None and current_rt is not runtime:
            return False
        del _WORKER_RUNTIMES[worker_id]
        return True


def resolve_serving_worker_runtime(
    worker_id: str,
    *,
    expected_process_generation: str | None = None,
    expected_selection_key: ActiveSelectionKey | None = None,
) -> tuple[WorkerRuntimeRegistration, JitRuntime]:
    """Fail-closed serving-worker lookup returning `(registration_token, live_runtime)` for overlay dispatch."""
    if not worker_id.strip():
        raise ValueError("worker_id must be non-empty")
    with _WORKER_RUNTIME_LOCK:
        entry = _WORKER_RUNTIMES.get(worker_id)
        if entry is None:
            raise LookupError(f"no active serving JitRuntime registered for worker_id={worker_id!r}")
        reg, rt = entry
    if expected_process_generation is not None and reg.process_generation != expected_process_generation:
        raise RuntimeError(
            f"serving JitRuntime generation mismatch for worker_id={worker_id!r}: "
            f"expected {expected_process_generation!r}, observed {reg.process_generation!r}"
        )
    if expected_selection_key is not None and rt.current_selection(expected_selection_key) is None:
        raise LookupError(
            f"serving JitRuntime for worker_id={worker_id!r} has no active selection for {expected_selection_key}"
        )
    return reg, rt


@contextmanager
def serving_worker_jit_runtime(
    worker_id: str,
    runtime: JitRuntime,
) -> Iterator[tuple[WorkerRuntimeRegistration, JitRuntime]]:
    """Scope a generation-qualified serving-worker JitRuntime registration cleanly."""
    token = register_worker_jit_runtime(worker_id, runtime)
    try:
        yield token, runtime
    finally:
        unregister_worker_jit_runtime(worker_id, token=token)


class ServingWorkerJitAdapter:
    """Generation-qualified opt-in serving-worker JIT lifecycle adapter for overlay consumers.

    Binds startup registration (rejecting duplicates), validated release activation,
    step-boundary lease acquisition & dispatch, and clean owning-token shutdown.
    """

    def __init__(
        self,
        worker_id: str,
        runtime: JitRuntime,
        *,
        default_selection_key: ActiveSelectionKey | None = None,
    ) -> None:
        if not worker_id.strip():
            raise ValueError("worker_id must be non-empty")
        self._worker_id = worker_id
        self._runtime = runtime
        self._default_selection_key = default_selection_key
        self._lock = threading.RLock()
        self._registration: WorkerRuntimeRegistration | None = None

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def runtime(self) -> JitRuntime:
        return self._runtime

    @property
    def registration(self) -> WorkerRuntimeRegistration | None:
        with self._lock:
            return self._registration

    @property
    def is_started(self) -> bool:
        with self._lock:
            return self._registration is not None

    def _require_started_owned(
        self,
        *,
        expected_selection_key: ActiveSelectionKey | None = None,
    ) -> tuple[WorkerRuntimeRegistration, JitRuntime]:
        with self._lock:
            token = self._registration
        if token is None:
            raise RuntimeError(f"ServingWorkerJitAdapter for worker_id={self._worker_id!r} is not started")
        reg, rt = resolve_serving_worker_runtime(
            self._worker_id,
            expected_process_generation=self._runtime.process_generation,
            expected_selection_key=expected_selection_key,
        )
        if reg != token or rt is not self._runtime:
            raise RuntimeError(
                f"ServingWorkerJitAdapter for worker_id={self._worker_id!r} lost active registration ownership"
            )
        return reg, rt

    def startup(self) -> WorkerRuntimeRegistration:
        """Register the worker runtime with generation-qualified ownership (rejects duplicates)."""
        with self._lock:
            if self._registration is not None:
                raise RuntimeError(
                    f"ServingWorkerJitAdapter for worker_id={self._worker_id!r} is already started "
                    f"(registration_generation={self._registration.registration_generation})"
                )
            token = register_worker_jit_runtime(self._worker_id, self._runtime)
            self._registration = token
            return token

    def activate_validated(
        self,
        handle: GenerationHandle,
        *,
        expected_epoch: int | None = None,
        selection_key: ActiveSelectionKey | None = None,
        effective_step: int = 0,
    ) -> ActiveSelection:
        """Publish a validated release generation through the owned registered worker runtime."""
        _reg, rt = self._require_started_owned()
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        epoch = expected_epoch if expected_epoch is not None else rt.current_epoch(sel_key)
        return rt.activate(
            handle,
            epoch,
            selection_key=sel_key,
            effective_step=effective_step,
        )

    def acquire_step(
        self,
        step: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
    ) -> StepExecutionLease:
        """Acquire a runtime-owned step execution lease after verifying active serving registration."""
        sel_key = selection_key if selection_key is not None else self._default_selection_key
        _reg, rt = self._require_started_owned(expected_selection_key=sel_key)
        return rt.acquire(step, selection_key=sel_key)

    @contextmanager
    def step_lease(
        self,
        step: int,
        *,
        selection_key: ActiveSelectionKey | None = None,
        stream_id: int = 3,
    ) -> Iterator[StepExecutionLease]:
        """Exception-safe context manager acquiring and releasing one serving step lease."""
        lease = self.acquire_step(step, selection_key=selection_key)
        try:
            yield lease
        finally:
            if self._runtime.is_lease_open(lease):
                self._runtime.release_step(lease, stream_id=stream_id)

    def dispatch_step(
        self,
        step: int,
        *,
        inputs: Sequence[float],
        selection_key: ActiveSelectionKey | None = None,
        stream_id: int = 3,
        layer: int = 0,
        entry_ordinal: int = 0,
        commit: bool = True,
    ) -> tuple[list[float], ShadowExecutionOutcome]:
        """Acquire, execute, and release one serving step on the active validated generation."""
        lease = self.acquire_step(step, selection_key=selection_key)
        try:
            return self._runtime.execute_leased_step(
                lease,
                inputs=inputs,
                stream_id=stream_id,
                layer=layer,
                entry_ordinal=entry_ordinal,
                commit=commit,
            )
        finally:
            if self._runtime.is_lease_open(lease):
                self._runtime.release_step(lease, stream_id=stream_id)

    def shutdown(self, *, close_runtime: bool = True) -> tuple[bool, LoadLog | None]:
        """Conditionally unregister the owning token and optionally drain/retire all runtime generations."""
        with self._lock:
            token = self._registration
            if token is None:
                return False, None
            self._registration = None
        load_log: LoadLog | None = None
        unregistered = False
        try:
            if close_runtime:
                load_log = self._runtime.close_all()
        finally:
            unregistered = unregister_worker_jit_runtime(self._worker_id, token=token)
        return unregistered, load_log

    def __enter__(self) -> ServingWorkerJitAdapter:
        self.startup()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.shutdown(close_runtime=True)


__all__ = (
    "CapturedGraphHandle",
    "ControlledElfBackend",
    "DirectElfNativeBackend",
    "GenerationHandle",
    "JitBuildCache",
    "JitExecutionBackend",
    "JitRuntime",
    "KernelEvalFn",
    "LoadedNativeHandle",
    "MultiRankSwapCoordinator",
    "NativeShadowAbiLayout",
    "ServingWorkerJitAdapter",
    "ShadowExecutionOutcome",
    "ShadowValidationCase",
    "StepExecutionLease",
    "StreamCompletionEvent",
    "TargetHbmCostMeasurement",
    "WorkerRuntimeRegistration",
    "build_native_shadow_abi_values",
    "compute_jit_build_key",
    "evaluate_dual_residency_hbm",
    "get_worker_jit_runtime",
    "load_shared_launcher",
    "parse_native_shadow_abi",
    "parse_stride_pattern",
    "probe_native_launcher_capabilities",
    "register_worker_jit_runtime",
    "resolve_physical_device_id",
    "resolve_serving_worker_runtime",
    "run_shadow_validation",
    "select_profiler_op_summary_csv",
    "serving_worker_jit_runtime",
    "unregister_worker_jit_runtime",
)
