# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen contracts for a region, its implementation, a binding and the observed run.

Storage and device observations are separate from the predeclared plan. A generation
is process-local. An eager dispatch has no graph or model identity.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Literal, get_args

from .codec import IRCodec
from .elf64 import ElfKind as ElfKind
from .factor_contrast import (
    HostGapProvenance as HostGapProvenance,
)
from .factor_contrast import (
    SpecializedSourceEntry as SpecializedSourceEntry,
)
from .factor_contrast import (
    SpecializedSourceSet as SpecializedSourceSet,
)
from .moe import MOE_FUSION_TYPES, moe_fusion_contract
from .reconciliation import (
    ExpectedRegionSpec,
    ObservedKernelRecord,
    RaggedRowGeometryWitness,
    ReconciliationStepPhase,
)
from .vocabulary import DTYPES, NativeTensorContract

UINT64_MAX = (1 << 64) - 1
DEVICE_EVIDENCE_KINDS = frozenset({
    "device_plan", "device_build_manifest", "device_loads", "device_dispatch",
    "device_elf", "device_trace", "device_physics",
})


def require_sha256(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")


def _optional_field(raw: Mapping[str, object], key: str, default: object) -> object:
    if key in raw:
        return raw[key]
    return default


def _require_finite_float(
    label: str,
    val: float,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> None:
    if type(val) not in (int, float) or not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number")
    if positive and val <= 0.0:
        raise ValueError(f"{label} must be a positive finite number")
    if nonnegative and val < 0.0:
        raise ValueError(f"{label} must be a nonnegative finite number")


def _uint(*values: int, positive: bool = False) -> None:
    if any(type(v) is not int or not int(positive) <= v <= UINT64_MAX for v in values):
        raise ValueError("invalid unsigned 64-bit integer")


def _names(*values: str) -> None:
    if any(type(v) is not str or not v.strip() or "\x00" in v for v in values):
        raise ValueError("nonempty names required")


def _distinct(names: tuple[str, ...]) -> None:
    _names(*names)
    if len(names) != len(set(names)):
        raise ValueError("duplicate names")


def _alignment(value: int) -> None:
    _uint(value, positive=True)
    if value & (value - 1):
        raise ValueError("alignment must be a power of two")


def _lifetime(first: int, release: int) -> None:
    _uint(first, release)
    if first >= release:
        raise ValueError("lifetime must be a nonempty half-open interval")


class Role(StrEnum):
    MAIN = "main"
    DRAFT = "draft"


class Access(StrEnum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    access: Access
    value: str
    dtype: str
    layout: str

    def __post_init__(self) -> None:
        _names(self.name, self.value, self.dtype, self.layout)
        if not isinstance(self.access, Access) or self.dtype not in DTYPES.values():
            raise ValueError("unsupported logical port access or dtype")


@dataclass(frozen=True, slots=True)
class StateCommit:
    port: str
    op_id: str


@dataclass(frozen=True, slots=True)
class RegionSpec:
    expected: ExpectedRegionSpec
    role: Role
    phase: ReconciliationStepPhase
    ports: tuple[Port, ...]
    precision: str
    rounding_points: tuple[str, ...]
    effects: tuple[StateCommit, ...]
    launch_budget: int
    native_ops: tuple[NativeTensorContract, ...] = ()

    def __post_init__(self) -> None:
        region = self.expected
        _uint(region.stage, region.layer)
        _names(region.region_id, region.kind, self.precision, *self.rounding_points)
        _distinct(region.op_ids)
        _distinct(tuple(p.name for p in self.ports))
        _uint(self.launch_budget, positive=True)
        if not isinstance(self.role, Role) or self.phase not in get_args(ReconciliationStepPhase):
            raise ValueError("unknown role or phase")
        if not region.op_ids or not self.rounding_points:
            raise ValueError("missing operations or rounding policy")
        if not any(p.access is Access.WRITE for p in self.ports):
            raise ValueError("missing output")
        if not any(p.access is not Access.WRITE for p in self.ports):
            raise ValueError("missing input")
        states = {p.name for p in self.ports if p.access is Access.READ_WRITE}
        _distinct(tuple(e.port for e in self.effects))
        if states != {e.port for e in self.effects} or any(e.op_id not in region.op_ids for e in self.effects):
            raise ValueError("missing state commit or commit outside region boundary")
        for native in self.native_ops:
            if native[1] in MOE_FUSION_TYPES:
                _, issue = moe_fusion_contract(native)
                if issue is not None:
                    raise ValueError(issue["reason"])


class FieldKind(IntEnum):
    POINTER = 1
    UNSIGNED = 2
    SIGNED = 3
    FLOAT = 4


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    kind: FieldKind
    offset: int
    size: int
    alignment: int

    def __post_init__(self) -> None:
        _uint(self.offset, self.size, self.alignment)
        if not re.fullmatch(r"[A-Za-z_]\w{0,46}", self.name, re.ASCII) or not isinstance(self.kind, FieldKind):
            raise ValueError("invalid parameter name or kind")
        if self.size not in (1, 2, 4, 8) or self.alignment != self.size or self.offset % self.alignment:
            raise ValueError("invalid scalar size or alignment")
        if (self.kind is FieldKind.POINTER and self.size != 8) or (self.kind is FieldKind.FLOAT and self.size < 2):
            raise ValueError("invalid pointer or float width")


@dataclass(frozen=True, slots=True)
class ParameterABI:
    fields: tuple[Parameter, ...]
    size: int
    alignment: int

    def __post_init__(self) -> None:
        _uint(self.size, positive=True)
        _alignment(self.alignment)
        _distinct(tuple(f.name for f in self.fields))
        if not 1 <= len(self.fields) <= 128 or self.size > 4096 or self.alignment > 64 or self.size % self.alignment:
            raise ValueError("invalid parameter block")
        end = 0
        for field in self.fields:
            if field.offset < end or field.alignment > self.alignment:
                raise ValueError("ABI field order, overlap or alignment")
            end = field.offset + field.size
        if end > self.size:
            raise ValueError("parameter outside ABI block")

    @property
    def digest(self) -> str:
        # Same unambiguous, ASCII-only encoding as the target-side LP64 launcher.
        descriptor = f"direct-elf/1:{self.size}:{self.alignment}" + "".join(
            f":{p.name}:{p.kind.value}:{p.offset}:{p.size}:{p.alignment}" for p in self.fields
        )
        return hashlib.sha256(descriptor.encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class WeightTransform:
    raw_digest: str
    src_layout: str
    dst_layout: str
    transform_ver: str
    bias_count: int

    def __post_init__(self) -> None:
        require_sha256(self.raw_digest)
        _names(self.src_layout, self.dst_layout, self.transform_ver)
        _uint(self.bias_count)
        if self.bias_count > 1 or self.src_layout == self.dst_layout:
            raise ValueError("double transform or repeated scale compensation")

    def check_source(self, digest: str, layout: str, previous_bias_count: int) -> None:
        _uint(previous_bias_count)
        if (digest, layout, previous_bias_count) != (self.raw_digest, self.src_layout, 0):
            raise ValueError("expected untransformed raw weight bytes and source layout")


class Memory(StrEnum):
    UB = "UB"
    L1 = "L1"
    L0A = "L0A"
    L0B = "L0B"
    L0C = "L0C"


@dataclass(frozen=True, slots=True)
class Buffer:
    name: str
    memory: Memory
    size: int
    alignment: int
    copies: int
    first: int
    release: int
    tail_bytes: int = 0
    bank_padding: int = 0

    def __post_init__(self) -> None:
        _names(self.name)
        _alignment(self.alignment)
        _lifetime(self.first, self.release)
        _uint(self.size, self.copies, positive=True)
        _uint(self.tail_bytes, self.bank_padding)
        if not isinstance(self.memory, Memory):
            raise ValueError("unknown memory space")


@dataclass(frozen=True, slots=True)
class Capacity:
    memory: Memory
    size: int
    compiler_reserve: int
    simd_stack: int
    simt_stack: int
    scratch: int
    bank_granularity: int

    def __post_init__(self) -> None:
        _uint(self.size, positive=True)
        _uint(self.compiler_reserve, self.simd_stack, self.simt_stack, self.scratch)
        _alignment(self.bank_granularity)
        if not isinstance(self.memory, Memory):
            raise ValueError("unknown memory space")


class SyncKind(StrEnum):
    PIPE_EVENT = "pipe_event"
    BUFFER_MUTEX = "buffer_mutex"
    CROSS_CORE_FLAG = "cross_core_flag"
    BARRIER = "barrier"


@dataclass(frozen=True, slots=True)
class SyncUse:
    kind: SyncKind
    index: int
    producer: str
    consumers: tuple[str, ...]
    first: int
    release: int

    def __post_init__(self) -> None:
        _lifetime(self.first, self.release)
        _uint(self.index)
        _names(self.producer)
        _distinct(self.consumers)
        if not self.consumers or not isinstance(self.kind, SyncKind):
            raise ValueError("missing synchronization participants")
        if (
            (self.kind is SyncKind.PIPE_EVENT and self.index >= 8)
            or (self.kind is SyncKind.BUFFER_MUTEX and self.index >= 32)
            or (self.kind is SyncKind.CROSS_CORE_FLAG and self.index >= 16)
        ):
            raise ValueError("synchronization index outside its own pool")


class Capability(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class BuildMode(StrEnum):
    RELEASE = "release"
    SANITIZER = "sanitizer"


class BuildPurpose(StrEnum):
    """Explicit build artifact purpose governing release timing & serving promotion eligibility."""

    RELEASE = "release"
    DEBUG_TRACE = "debug_trace"
    PIPE_DROP = "pipe_drop"
    SANITIZER = "sanitizer"
    CYCLE_TRACE = "cycle_trace"
    UNKNOWN = "unknown"


DIAGNOSTIC_BUILD_PURPOSES: frozenset[BuildPurpose] = frozenset(
    {
        BuildPurpose.DEBUG_TRACE,
        BuildPurpose.PIPE_DROP,
        BuildPurpose.SANITIZER,
        BuildPurpose.CYCLE_TRACE,
    }
)


class KernelBackend(StrEnum):
    """Execution artifact / compiler backend for format-agnostic kernel verification."""

    DIRECT_ELF = "direct_elf"
    SHARED_LIB = "shared_lib"
    TRITON = "triton"
    TILELANG = "tilelang"
    ACLNN = "aclnn"


@dataclass(frozen=True, slots=True)
class VariantSpec:
    name: str
    split: tuple[tuple[str, ...], ...]
    entries: tuple[str, ...]
    capability: Capability
    abi: ParameterABI
    transforms: tuple[WeightTransform, ...]
    buffers: tuple[Buffer, ...]
    sync: tuple[SyncUse, ...]

    def __post_init__(self) -> None:
        _names(self.name, *self.entries)
        if not isinstance(self.capability, Capability) or not self.entries or len(self.entries) != len(self.split):
            raise ValueError("invalid capability or split")
        if any(not part for part in self.split):
            raise ValueError("empty entry")
        _distinct(tuple(op for part in self.split for op in part))
        _distinct(tuple(b.name for b in self.buffers))
        _distinct(tuple(t.raw_digest for t in self.transforms))


@dataclass(frozen=True, slots=True)
class BuildArtifact:
    build_key: str
    artifact_sha256: str
    entries: tuple[str, ...]
    abi: ParameterABI
    mode: BuildMode
    purpose: BuildPurpose = BuildPurpose.UNKNOWN
    sku: str = ""
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    template_version: str = ""
    lowering: str = ""
    purpose_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)
        _distinct(self.entries)
        if not self.entries or not isinstance(self.mode, BuildMode) or self.build_key == self.artifact_sha256:
            raise ValueError("distinct build and device byte identities required")
        if not isinstance(self.purpose, BuildPurpose):
            raise ValueError("build artifact requires explicit BuildPurpose")
        if not isinstance(self.backend, KernelBackend):
            raise ValueError("build artifact requires explicit KernelBackend")
        if self.mode is BuildMode.SANITIZER and self.purpose is not BuildPurpose.SANITIZER:
            raise ValueError("sanitizer mode build artifact must declare purpose='sanitizer'")
        if self.purpose is BuildPurpose.SANITIZER and self.mode is not BuildMode.SANITIZER:
            raise ValueError("purpose='sanitizer' build artifact requires mode='sanitizer'")
        if self.sku and self.sku not in CANONICAL_SKUS:
            raise ValueError(f"build artifact sku must be canonical in {CANONICAL_SKUS}, got {self.sku!r}")
        if type(self.template_version) is not str or "\x00" in self.template_version:
            raise ValueError("invalid template_version")
        if type(self.lowering) is not str or "\x00" in self.lowering:
            raise ValueError("invalid lowering")
        if any(type(flag) is not str or not flag.strip() or "\x00" in flag for flag in self.purpose_flags):
            raise ValueError("purpose_flags must be nonempty strings")

    @property
    def is_release_eligible(self) -> bool:
        """True only when both build mode and artifact purpose are strictly release."""
        return self.mode is BuildMode.RELEASE and self.purpose is BuildPurpose.RELEASE


class Acceptance(StrEnum):
    DRAFT_COUNT = "accepted_drafts"
    VALID_LENGTH = "length_including_main"
    NONE = "no_speculation"


class Storage(StrEnum):
    SLOT = "slot"
    PAGE = "page"


@dataclass(frozen=True, slots=True)
class StateAccess:
    """Reads and commits use zero-based operation ordinals inside the bound region."""

    storage: Storage
    pool: str
    index: int
    request: str
    version: int
    access: Access
    read_at: int | None
    commit_at: int | None
    next_version: int | None

    def __post_init__(self) -> None:
        _names(self.pool, self.request)
        _uint(self.index, self.version)
        if not isinstance(self.storage, Storage) or not isinstance(self.access, Access):
            raise ValueError("invalid state access")
        if (self.read_at is not None) != (self.access is not Access.WRITE):
            raise ValueError("read permission mismatch")
        if self.read_at is not None:
            _uint(self.read_at)
        if self.access is Access.READ:
            if self.commit_at is not None or self.next_version is not None:
                raise ValueError("read-only state mutation")
        elif self.commit_at is None or self.next_version is None or self.next_version <= self.version:
            raise ValueError("missing state publication or stale version")
        else:
            _uint(self.commit_at, self.next_version)
            if self.read_at is not None and self.commit_at <= self.read_at:
                raise ValueError("state overwritten before last read")


@dataclass(frozen=True, slots=True)
class IOView:
    """Physical storage view. For packed sub-byte data, shape counts storage bytes."""

    port: str
    address_generation: int
    allocation_bytes: int
    offset: int
    shape: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    element_bytes: int
    access: Access
    dtype: str
    layout: str

    def __post_init__(self) -> None:
        _names(self.port, self.dtype, self.layout)
        if self.dtype not in DTYPES.values():
            raise ValueError("unsupported storage dtype")
        if self.dtype in {"bool", "uint1", "int4", "uint4", "fp4_e2m1", "int8", "uint8",
                          "hif8", "fp8_e4m3", "fp8_e5m2", "fp8_e8m0"}:
            width = 1
        elif self.dtype in {"bf16", "fp16", "int16", "uint16"}:
            width = 2
        elif self.dtype in {"fp32", "int32", "uint32"}:
            width = 4
        elif self.dtype in {"fp64", "int64", "uint64"}:
            width = 8
        else:
            raise ValueError("storage width is unspecified for this dtype")
        if self.element_bytes != width:
            raise ValueError("inconsistent storage width")
        _uint(self.address_generation, self.allocation_bytes, self.element_bytes, positive=True)
        _uint(self.offset, *self.shape, *self.strides_bytes)
        if not self.shape or len(self.shape) != len(self.strides_bytes) or not isinstance(self.access, Access):
            raise ValueError("invalid I/O view")
        last = self.offset
        if all(self.shape):
            last += self.element_bytes + sum((n - 1) * s for n, s in zip(self.shape, self.strides_bytes, strict=True))
            if self.access is not Access.READ:
                footprint = self.element_bytes
                for stride, n in sorted(zip(self.strides_bytes, self.shape, strict=True)):
                    if n > 1 and stride < footprint:
                        raise ValueError("overlapping writable I/O view")
                    footprint += (n - 1) * stride
        if last > self.allocation_bytes:
            raise ValueError("last reachable byte outside allocation or uint64 range")


@dataclass(frozen=True, slots=True)
class StepBinding:
    geometry: RaggedRowGeometryWitness
    views: tuple[IOView, ...]
    state: tuple[StateAccess, ...]
    acceptance: Acceptance
    accepted: tuple[int, ...]
    producer: str
    ready_event: str

    @property
    def B(self) -> int:
        return self.geometry.live_batch

    @property
    def N(self) -> int:
        return sum(self.geometry.live_widths)

    @property
    def P(self) -> int:
        return len(self.geometry.valid_mask)

    @property
    def valid_rows(self) -> tuple[int, ...]:
        return tuple(i for i, valid in enumerate(self.geometry.valid_mask) if valid)

    def __post_init__(self) -> None:
        _names(self.producer, self.ready_event)
        _uint(*self.geometry.contexts)
        _distinct(tuple(v.port for v in self.views))
        _uint(*self.accepted)
        if not self.views or not isinstance(self.acceptance, Acceptance):
            raise ValueError("missing views or acceptance semantics")
        if self.acceptance is Acceptance.NONE:
            if self.accepted:
                raise ValueError("unexpected accepted counts")
        else:
            if len(self.accepted) != self.B:
                raise ValueError("acceptance must cover every request")
            for count, width in zip(self.accepted, self.geometry.live_widths, strict=True):
                length = count + int(self.acceptance is Acceptance.DRAFT_COUNT)
                if not 1 <= length <= width:
                    raise ValueError("acceptance outside request")
        seen: dict[tuple[Storage, str, int], StateAccess] = {}
        for s in self.state:
            if s.request not in self.geometry.live_request_ids:
                raise ValueError("unknown state owner")
            key = s.storage, s.pool, s.index
            prior = seen.get(key)
            if prior and (prior.version != s.version or prior.access is not Access.READ or s.access is not Access.READ):
                raise ValueError("non-exclusive state write or inconsistent shared version")
            seen[key] = s


@dataclass(frozen=True, slots=True)
class Bucket:
    first: int
    last: int
    variant: str

    def __post_init__(self) -> None:
        _uint(self.first, self.last)
        _names(self.variant)
        if self.last < self.first:
            raise ValueError("empty selector bucket")


@dataclass(frozen=True, slots=True)
class Selector:
    buckets: tuple[Bucket, ...]
    baseline: str
    baseline_layout: str

    def __post_init__(self) -> None:
        _names(self.baseline, self.baseline_layout)
        end = -1
        for b in self.buckets:
            if b.first <= end or b.variant == self.baseline:
                raise ValueError("overlapping, unsorted or ambiguous selector")
            end = b.last

    def select(self, rows: int) -> str:
        _uint(rows)
        return next((b.variant for b in self.buckets if b.first <= rows <= b.last), self.baseline)


@dataclass(frozen=True, slots=True)
class GraphBinding:
    artifact_sha256: str
    role: Role
    phase: ReconciliationStepPhase
    bucket: int
    weight_layout: str
    concurrent_slot: int
    address_generations: tuple[tuple[str, int], ...]
    graph_generation: int
    selector: Selector

    def __post_init__(self) -> None:
        require_sha256(self.artifact_sha256)
        _names(self.weight_layout)
        _uint(self.bucket, self.concurrent_slot)
        _uint(self.graph_generation, positive=True)
        _distinct(tuple(name for name, _ in self.address_generations))
        _uint(*(g for _, g in self.address_generations), positive=True)
        if not self.address_generations or self.phase not in get_args(ReconciliationStepPhase) or not isinstance(self.role, Role):
            raise ValueError("invalid graph binding")


class MatchStatus(StrEnum):
    MATCHED = "matched"
    MISSING = "missing"
    DUPLICATE = "duplicate"
    EXCESS = "excess"
    AMBIGUOUS = "ambiguous"
    STALE_GRAPH_GEN = "stale_graph_gen"
    FALLBACK = "fallback"
    TOOL_UNAVAILABLE = "tool_unavailable"
    UNCOLLECTED = "uncollected"
    WRONG_ARTIFACT = "wrong_artifact"


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNCOLLECTED = "uncollected"
    TOOL_UNAVAILABLE = "tool_unavailable"
    ATTRIBUTION_UNKNOWN = "attribution_unknown"


class SiliconTier(StrEnum):
    DEEPSEEK_STRICT = "deepseek_strict"
    STANDARD = "standard"


CANONICAL_SKUS: tuple[str, ...] = ("Ascend950DT_9582", "Ascend910_9362", "Ascend910_9382")
SCAFFOLD_SKUS = CANONICAL_SKUS
ABLATION_PIPES: tuple[str, ...] = ("mte2", "cube", "fixpipe", "vec", "mte3")
SKU_TABLE_VERSION: str = "sku-ssot/1"


@dataclass(frozen=True, slots=True)
class HardwareCapabilities:
    """Static hardware capability descriptor projected purely from the canonical SKU table."""

    sku: str
    npu_arch: str
    arch_id: int
    aic_count: int
    aiv_count: int
    has_l0c2ub: bool
    has_ub2l1: bool
    has_mx_mma: bool
    has_simt: bool
    has_buf_mutex: bool
    supports_direct_elf: bool
    supports_shared_lib: bool
    supports_tilelang: bool
    supports_triton: bool
    supports_aclnn: bool
    supports_npu_check: bool
    supports_cross_die_ub: bool
    supports_cross_die_sio_hccs: bool


class ToolProbeStatus(StrEnum):
    """Distinguishes missing software/tools from hardware-unsupported capabilities."""

    AVAILABLE = "available"
    MISSING = "missing"
    VERSION_UNSUPPORTED = "version_unsupported"
    PROBE_FAILED = "probe_failed"
    HARDWARE_UNSUPPORTED = "hardware_unsupported"


@dataclass(frozen=True, slots=True)
class ToolAvailability:
    """One probed target software tool or runtime package."""

    name: str
    status: ToolProbeStatus
    version: str | None = None
    path: str | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        _names(self.name)
        if not isinstance(self.status, ToolProbeStatus):
            raise ValueError("status must be a ToolProbeStatus")
        if self.version is not None and (type(self.version) is not str or "\x00" in self.version):
            raise ValueError("invalid tool version")
        if self.path is not None and (type(self.path) is not str or "\x00" in self.path):
            raise ValueError("invalid tool path")
        if type(self.detail) is not str or "\x00" in self.detail:
            raise ValueError("invalid tool detail")


@dataclass(frozen=True, slots=True)
class SoftwareAvailabilityReport:
    """Target software stack & runtime probe result strictly separated from static hardware specs."""

    detected_sku: str | None
    cann_version: str | None
    driver_version: str | None
    compiler: ToolAvailability
    linker: ToolAvailability
    torch_npu: ToolAvailability
    tilelang: ToolAvailability
    triton: ToolAvailability
    mssanitizer: ToolAvailability
    npu_check: ToolAvailability
    npu_compute: ToolAvailability
    msprof: ToolAvailability
    can_compile: bool
    can_load: bool
    can_capture: bool
    can_read_counters: bool
    can_cross_die_transfer: bool
    schema: str = "mindie-software-probe/1"


@dataclass(frozen=True, slots=True)
class TargetEnvironmentCapability:
    """Combined view separating static hardware capability from target software availability."""

    hardware: HardwareCapabilities
    software: SoftwareAvailabilityReport

    @property
    def sku_matches_hardware(self) -> bool:
        return self.software.detected_sku == self.hardware.sku

    def check_backend_ready(self, backend: KernelBackend) -> tuple[bool, str]:
        """Distinguish static hardware unsupport vs target software unavailability."""
        hw = self.hardware
        sw = self.software
        if sw.detected_sku is not None and sw.detected_sku != hw.sku:
            return False, f"sku_mismatch:target={sw.detected_sku},requested={hw.sku}"
        if backend is KernelBackend.DIRECT_ELF:
            if not hw.supports_direct_elf:
                return False, f"hardware_unsupported:direct_elf:{hw.sku}"
            if sw.compiler.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:bisheng:{sw.compiler.status.value}"
            if sw.linker.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:ld.lld:{sw.linker.status.value}"
            return True, "ready"
        if backend is KernelBackend.SHARED_LIB:
            if not hw.supports_shared_lib:
                return False, f"hardware_unsupported:shared_lib:{hw.sku}"
            if sw.compiler.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:bisheng:{sw.compiler.status.value}"
            return True, "ready"
        if backend is KernelBackend.TILELANG:
            if not hw.supports_tilelang:
                return False, f"hardware_unsupported:tilelang:{hw.sku}"
            if sw.tilelang.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:tilelang:{sw.tilelang.status.value}"
            if sw.torch_npu.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:torch_npu:{sw.torch_npu.status.value}"
            return True, "ready"
        if backend is KernelBackend.TRITON:
            if not hw.supports_triton:
                return False, f"hardware_unsupported:triton:{hw.sku}"
            if sw.triton.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:triton:{sw.triton.status.value}"
            if sw.torch_npu.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:torch_npu:{sw.torch_npu.status.value}"
            return True, "ready"
        if backend is KernelBackend.ACLNN:
            if not hw.supports_aclnn:
                return False, f"hardware_unsupported:aclnn:{hw.sku}"
            if sw.torch_npu.status is not ToolProbeStatus.AVAILABLE:
                return False, f"software_missing:torch_npu:{sw.torch_npu.status.value}"
            return True, "ready"
        return False, f"unsupported_backend:{backend}"


@dataclass(frozen=True, slots=True)
class NativeAssetEntry:
    """Single canonical entry in the packaged clean-room native C++ asset manifest."""

    filename: str
    rel_path: str
    tier: Literal["base", "a5_primitives", "comm_fusion"]
    required_for_launcher: bool = False

    def __post_init__(self) -> None:
        _names(self.filename, self.rel_path)
        if self.tier not in ("base", "a5_primitives", "comm_fusion"):
            raise ValueError(f"unsupported native asset tier: {self.tier!r}")
        if type(self.required_for_launcher) is not bool:
            raise ValueError("required_for_launcher must be a boolean")
        expected = f"kernel/native/{self.filename}"
        if self.rel_path != expected:
            raise ValueError(f"rel_path {self.rel_path!r} must equal {expected!r}")


NATIVE_ASSET_MANIFEST: tuple[NativeAssetEntry, ...] = (
    NativeAssetEntry("acl_graph_elf_launcher.cpp", "kernel/native/acl_graph_elf_launcher.cpp", "base", True),
    NativeAssetEntry("acl_graph_elf_launcher.hpp", "kernel/native/acl_graph_elf_launcher.hpp", "base", True),
    NativeAssetEntry("cycle_timer.hpp", "kernel/native/cycle_timer.hpp", "base", False),
    NativeAssetEntry("sku_constants.hpp", "kernel/native/sku_constants.hpp", "base", False),
    NativeAssetEntry("a5_tile_primitives.hpp", "kernel/native/a5_tile_primitives.hpp", "a5_primitives", False),
    NativeAssetEntry("schedule_skeletons.hpp", "kernel/native/schedule_skeletons.hpp", "a5_primitives", False),
    NativeAssetEntry("a5_tiling_meta.hpp", "kernel/native/a5_tiling_meta.hpp", "a5_primitives", False),
    NativeAssetEntry("a5_cube_coroutine.hpp", "kernel/native/a5_cube_coroutine.hpp", "a5_primitives", False),
    NativeAssetEntry("a5_resident_scheduler.hpp", "kernel/native/a5_resident_scheduler.hpp", "a5_primitives", False),
    NativeAssetEntry("a5_epilogue_handoff.hpp", "kernel/native/a5_epilogue_handoff.hpp", "a5_primitives", False),
    NativeAssetEntry("a5_comm_fusion.hpp", "kernel/native/a5_comm_fusion.hpp", "comm_fusion", False),
)

NATIVE_ASSET_FILENAMES: tuple[str, ...] = tuple(entry.filename for entry in NATIVE_ASSET_MANIFEST)
NATIVE_BASE_ASSET_PATHS: tuple[str, ...] = tuple(
    entry.rel_path for entry in NATIVE_ASSET_MANIFEST if entry.tier == "base"
)
NATIVE_A5_ASSET_PATHS: tuple[str, ...] = tuple(
    entry.rel_path for entry in NATIVE_ASSET_MANIFEST if entry.tier in ("base", "a5_primitives")
)
NATIVE_ALL_ASSET_PATHS: tuple[str, ...] = tuple(entry.rel_path for entry in NATIVE_ASSET_MANIFEST)


# ---------------------------------------------------------------------------
# Device Tiling Metadata ABI v2 — Single Wire-Layout Source of Truth (R15)
# Shared across C++20 native headers (a5_tiling_meta.hpp), generated device
# kernels (motif_generator.py), and Python host codecs (tiling_meta.py).
# ---------------------------------------------------------------------------
TILING_ABI_V2_VERSION: int = 2


@dataclass(frozen=True, slots=True)
class WireFieldSpec:
    """Exact byte-level descriptor for one field in a binary ABI wire struct."""

    name: str
    c_type: str
    struct_fmt: str
    offset: int
    size: int

    def __post_init__(self) -> None:
        _names(self.name, self.c_type, self.struct_fmt)
        _uint(self.offset)
        _uint(self.size, positive=True)
        if struct.calcsize("<" + self.struct_fmt) != self.size:
            raise ValueError(
                f"field {self.name!r} struct_fmt {self.struct_fmt!r} size mismatch with declared size {self.size}"
            )


@dataclass(frozen=True, slots=True)
class WireStructLayout:
    """Authoritative little-endian binary wire layout shared by C++ and Python."""

    name: str
    total_size: int
    alignment: int
    fields: tuple[WireFieldSpec, ...]

    def __post_init__(self) -> None:
        _names(self.name)
        _uint(self.total_size, positive=True)
        _alignment(self.alignment)
        if self.total_size % self.alignment != 0:
            raise ValueError(f"{self.name} total_size {self.total_size} is not aligned to {self.alignment}")
        if not self.fields:
            raise ValueError(f"{self.name} requires at least one field")
        _distinct(tuple(f.name for f in self.fields))
        cursor = 0
        for field in self.fields:
            if field.offset != cursor:
                raise ValueError(
                    f"{self.name}.{field.name} offset {field.offset} != expected contiguous offset {cursor}"
                )
            cursor += field.size
        if cursor != self.total_size:
            raise ValueError(f"{self.name} fields sum to {cursor} B != total_size {self.total_size} B")

    @property
    def struct_format(self) -> str:
        return "<" + "".join(f.struct_fmt for f in self.fields)

    @property
    def words_u32(self) -> int:
        if self.total_size % 4 != 0:
            raise ValueError(f"{self.name} size {self.total_size} is not a multiple of 4")
        return self.total_size // 4

    @property
    def words_u64(self) -> int:
        if self.total_size % 8 != 0:
            raise ValueError(f"{self.name} size {self.total_size} is not a multiple of 8")
        return self.total_size // 8

    def field_offset(self, name: str) -> int:
        for field in self.fields:
            if field.name == name:
                return field.offset
        raise KeyError(f"{self.name} has no field {name!r}")

    def field_index_u64(self, name: str) -> int:
        off = self.field_offset(name)
        if off % 8 != 0:
            raise ValueError(f"{self.name}.{name} offset {off} is not 8-byte aligned")
        return off // 8

    def field_index_u32(self, name: str) -> int:
        off = self.field_offset(name)
        if off % 4 != 0:
            raise ValueError(f"{self.name}.{name} offset {off} is not 4-byte aligned")
        return off // 4

    def pack(self, values: Mapping[str, int]) -> bytes:
        missing = [f.name for f in self.fields if f.name not in values]
        extra = [k for k in values if k not in {f.name for f in self.fields}]
        if missing or extra:
            raise ValueError(f"{self.name} pack key mismatch: missing={missing}, extra={extra}")
        ordered = [int(values[f.name]) for f in self.fields]
        return struct.pack(self.struct_format, *ordered)

    def unpack(self, raw: bytes | bytearray | memoryview) -> dict[str, int]:
        if len(raw) != self.total_size:
            raise ValueError(f"{self.name} unpack expected {self.total_size} bytes, got {len(raw)}")
        unpacked = struct.unpack(self.struct_format, raw)
        return {field.name: int(val) for field, val in zip(self.fields, unpacked, strict=True)}


PAGED_ATTN_DYNAMIC_INPUT_HEADER_LAYOUT = WireStructLayout(
    name="PagedAttnDynamicInputHeader",
    total_size=48,
    alignment=8,
    fields=(
        WireFieldSpec("epoch", "uint64_t", "Q", 0, 8),
        WireFieldSpec("active_rows", "uint64_t", "Q", 8, 8),
        WireFieldSpec("kv_content_gen", "uint64_t", "Q", 16, 8),
        WireFieldSpec("scale_content_gen", "uint64_t", "Q", 24, 8),
        WireFieldSpec("ready_event_seq", "uint64_t", "Q", 32, 8),
        WireFieldSpec("slot_id", "uint64_t", "Q", 40, 8),
    ),
)

PAGED_ATTN_DYNAMIC_ROW_INPUT_LAYOUT = WireStructLayout(
    name="PagedAttnDynamicRowInput",
    total_size=20,
    alignment=4,
    fields=(
        WireFieldSpec("q_len", "int32_t", "i", 0, 4),
        WireFieldSpec("kv_len", "int32_t", "i", 4, 4),
        WireFieldSpec("page_offset", "int32_t", "i", 8, 4),
        WireFieldSpec("causal_tail_len", "int32_t", "i", 12, 4),
        WireFieldSpec("requested_splits", "int32_t", "i", 16, 4),
    ),
)

PAGED_ATTN_SPLIT_SLOT_LAYOUT = WireStructLayout(
    name="PagedAttnSplitSlot",
    total_size=64,
    alignment=32,
    fields=(
        WireFieldSpec("valid", "uint32_t", "I", 0, 4),
        WireFieldSpec("row_idx", "uint32_t", "I", 4, 4),
        WireFieldSpec("split_idx", "uint32_t", "I", 8, 4),
        WireFieldSpec("split_count", "uint32_t", "I", 12, 4),
        WireFieldSpec("page_begin", "uint32_t", "I", 16, 4),
        WireFieldSpec("page_end", "uint32_t", "I", 20, 4),
        WireFieldSpec("tok_begin", "uint32_t", "I", 24, 4),
        WireFieldSpec("tok_end", "uint32_t", "I", 28, 4),
        WireFieldSpec("published_epoch", "uint64_t", "Q", 32, 8),
        WireFieldSpec("kv_content_gen", "uint64_t", "Q", 40, 8),
        WireFieldSpec("scale_content_gen", "uint64_t", "Q", 48, 8),
        WireFieldSpec("ready_event_seq", "uint64_t", "Q", 56, 8),
    ),
)

PER_LANE_STATUS_SLOT_LAYOUT = WireStructLayout(
    name="PerLaneStatusSlot",
    total_size=32,
    alignment=32,
    fields=(
        WireFieldSpec("err_mask", "uint32_t", "I", 0, 4),
        WireFieldSpec("first_error_pos", "uint32_t", "I", 4, 4),
        WireFieldSpec("completed_epoch", "uint64_t", "Q", 8, 8),
        WireFieldSpec("lane_id", "uint32_t", "I", 16, 4),
        WireFieldSpec("valid_flag", "uint32_t", "I", 20, 4),
        WireFieldSpec("reserved0", "uint32_t", "I", 24, 4),
        WireFieldSpec("reserved1", "uint32_t", "I", 28, 4),
    ),
)

TILING_ABI_V2_LAYOUTS: dict[str, WireStructLayout] = {
    layout.name: layout
    for layout in (
        PAGED_ATTN_DYNAMIC_INPUT_HEADER_LAYOUT,
        PAGED_ATTN_DYNAMIC_ROW_INPUT_LAYOUT,
        PAGED_ATTN_SPLIT_SLOT_LAYOUT,
        PER_LANE_STATUS_SLOT_LAYOUT,
    )
}


def compute_feasible_core_groups(
    available_aic: int,
    available_aiv: int,
    *,
    cube_vec_ratio: int,
    needs_aiv: bool,
) -> int:
    """Derive feasible AIC/AIV compute ownership groups from BOTH allocated core counts.

    For pure-Cube schedules (`needs_aiv=False`), each group consumes 1 AIC and 0 AIVs.
    For fused MIX epilogue schedules (`needs_aiv=True`), each 1C{ratio}V group requires
    1 AIC and `cube_vec_ratio` AIV consumers; returns 0 when `available_aiv < cube_vec_ratio`.
    """
    _uint(available_aic, available_aiv, cube_vec_ratio, positive=True)
    if type(needs_aiv) is not bool:
        raise ValueError("needs_aiv must be a boolean")
    if not needs_aiv:
        return available_aic
    return min(available_aic, available_aiv // cube_vec_ratio)


@dataclass(frozen=True, slots=True)
class MotifBackendCapability:
    """Single cell of the authoritative orthogonal (motif, backend, sku) capability table."""

    motif: str
    backend: KernelBackend
    sku: str
    supported: bool
    reason: str
    template_version: str = ""
    lowering: str = ""
    artifact_format: str = ""
    ablation_supported: bool = False
    required_software: tuple[str, ...] = ()
    native_assets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _names(self.motif, self.sku, self.reason)
        if not isinstance(self.backend, KernelBackend):
            raise ValueError("backend must be a KernelBackend")
        if self.sku not in CANONICAL_SKUS:
            raise ValueError(f"capability table requires canonical SKU in {CANONICAL_SKUS}, got {self.sku!r}")
        if type(self.supported) is not bool or type(self.ablation_supported) is not bool:
            raise ValueError("supported and ablation_supported must be booleans")


@dataclass(frozen=True, slots=True)
class SkuHardwareProfile:
    """Sole canonical Ascend SKU hardware SSOT aligned with calibrated Sim primitives and C++ constexpr headers.

    Explicitly separates physical UB (`ub_physical_bytes`), system-deducted UB
    (`ub_system_reserve_bytes`), and usable UB (`ub_bytes = ub_physical_bytes - ub_system_reserve_bytes`)
    so compiler/stack reservations never double-deduct system space.
    """

    sku: str
    npu_arch: str
    aic_count: int
    aiv_count: int
    ub_bytes: int
    l1_bytes: int
    l0c_bytes: int
    l2_bytes: int
    hbm_peak_bytes_per_s: float
    has_l0c2ub: bool
    ub_physical_bytes: int
    ub_system_reserve_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    cube_bf16_peak_tflops: float
    cube_fp8_peak_tflops: float
    has_ub2l1: bool
    has_mx_mma: bool
    has_simt: bool
    has_buf_mutex: bool
    max_buf_mutex: int
    max_pipe_events: int
    max_ffts_cross_core_flags: int
    max_ffts_reverse_depth: int
    cube_vec_ratio: int
    arch_id: int
    sku_macro: str
    dma_alignment_bytes: int
    fractal_alignment_bytes: int
    bank_granularity_bytes: int
    hbm_gib: int
    calibration_clock_mhz: int

    def __post_init__(self) -> None:
        _names(self.sku, self.npu_arch, self.sku_macro)
        _uint(
            self.aic_count,
            self.aiv_count,
            self.ub_bytes,
            self.ub_physical_bytes,
            self.l1_bytes,
            self.l0a_bytes,
            self.l0b_bytes,
            self.l0c_bytes,
            self.l2_bytes,
            self.max_pipe_events,
            self.max_ffts_cross_core_flags,
            self.max_ffts_reverse_depth,
            self.cube_vec_ratio,
            self.arch_id,
            self.hbm_gib,
            self.calibration_clock_mhz,
            positive=True,
        )
        _uint(self.ub_system_reserve_bytes, self.max_buf_mutex)
        _alignment(self.dma_alignment_bytes)
        _alignment(self.fractal_alignment_bytes)
        _alignment(self.bank_granularity_bytes)
        _require_finite_float("hbm_peak_bytes_per_s", self.hbm_peak_bytes_per_s, positive=True)
        _require_finite_float("cube_bf16_peak_tflops", self.cube_bf16_peak_tflops, positive=True)
        _require_finite_float("cube_fp8_peak_tflops", self.cube_fp8_peak_tflops, positive=True)
        if self.ub_bytes + self.ub_system_reserve_bytes != self.ub_physical_bytes:
            raise ValueError("ub_bytes + ub_system_reserve_bytes must equal ub_physical_bytes")
        if self.has_buf_mutex != (self.max_buf_mutex > 0):
            raise ValueError("has_buf_mutex must match max_buf_mutex > 0")
        if self.aiv_count != self.aic_count * self.cube_vec_ratio:
            raise ValueError("aiv_count must equal aic_count * cube_vec_ratio")

    @property
    def hbm_peak_gbps(self) -> float:
        return self.hbm_peak_bytes_per_s / 1.0e9

    def default_capacities(
        self,
        *,
        compiler_reserve_ub: int = 0,
        simd_stack_ub: int = 0,
        simt_stack_ub: int = 0,
        scratch_ub: int = 0,
    ) -> tuple[Capacity, ...]:
        """Build all five SRAM arena Capacity records using usable UB (zero double-deduction)."""
        bank = self.bank_granularity_bytes
        return (
            Capacity(
                Memory.UB,
                self.ub_bytes,
                compiler_reserve_ub,
                simd_stack_ub,
                simt_stack_ub,
                scratch_ub,
                bank,
            ),
            Capacity(Memory.L1, self.l1_bytes, 0, 0, 0, 0, bank),
            Capacity(Memory.L0A, self.l0a_bytes, 0, 0, 0, 0, bank),
            Capacity(Memory.L0B, self.l0b_bytes, 0, 0, 0, 0, bank),
            Capacity(Memory.L0C, self.l0c_bytes, 0, 0, 0, 0, bank),
        )

    def hardware_capabilities(self) -> HardwareCapabilities:
        """Project static hardware capability bits from this canonical SKU record."""
        is_a5 = self.npu_arch == "dav-3510"
        return HardwareCapabilities(
            sku=self.sku,
            npu_arch=self.npu_arch,
            arch_id=self.arch_id,
            aic_count=self.aic_count,
            aiv_count=self.aiv_count,
            has_l0c2ub=self.has_l0c2ub,
            has_ub2l1=self.has_ub2l1,
            has_mx_mma=self.has_mx_mma,
            has_simt=self.has_simt,
            has_buf_mutex=self.has_buf_mutex,
            supports_direct_elf=True,
            supports_shared_lib=True,
            supports_tilelang=is_a5,
            supports_triton=True,
            supports_aclnn=True,
            supports_npu_check=is_a5,
            supports_cross_die_ub=is_a5,
            supports_cross_die_sio_hccs=not is_a5,
        )


CANONICAL_SKU_PROFILES: dict[str, SkuHardwareProfile] = {
    "Ascend950DT_9582": SkuHardwareProfile(
        sku="Ascend950DT_9582",
        npu_arch="dav-3510",
        aic_count=32,
        aiv_count=64,
        ub_bytes=248 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=256 * 1024,
        l2_bytes=128 * 1024 * 1024,
        hbm_peak_bytes_per_s=4.0e12,
        has_l0c2ub=True,
        ub_physical_bytes=256 * 1024,
        ub_system_reserve_bytes=8 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        cube_bf16_peak_tflops=432.54,
        cube_fp8_peak_tflops=865.08,
        has_ub2l1=True,
        has_mx_mma=True,
        has_simt=True,
        has_buf_mutex=True,
        max_buf_mutex=32,
        max_pipe_events=8,
        max_ffts_cross_core_flags=16,
        max_ffts_reverse_depth=15,
        cube_vec_ratio=2,
        arch_id=3510,
        sku_macro="MINDIE_TARGET_ARCH_A5_9582",
        dma_alignment_bytes=32,
        fractal_alignment_bytes=512,
        bank_granularity_bytes=32,
        hbm_gib=96,
        calibration_clock_mhz=1650,
    ),
    "Ascend910_9362": SkuHardwareProfile(
        sku="Ascend910_9362",
        npu_arch="dav-c220",
        aic_count=20,
        aiv_count=40,
        ub_bytes=192 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=128 * 1024,
        l2_bytes=168 * 1024 * 1024,
        hbm_peak_bytes_per_s=1.6e12,
        has_l0c2ub=False,
        ub_physical_bytes=192 * 1024,
        ub_system_reserve_bytes=0,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        cube_bf16_peak_tflops=270.34,
        cube_fp8_peak_tflops=540.67,
        has_ub2l1=False,
        has_mx_mma=False,
        has_simt=False,
        has_buf_mutex=False,
        max_buf_mutex=0,
        max_pipe_events=8,
        max_ffts_cross_core_flags=16,
        max_ffts_reverse_depth=15,
        cube_vec_ratio=2,
        arch_id=2201,
        sku_macro="MINDIE_TARGET_ARCH_A3_9362",
        dma_alignment_bytes=32,
        fractal_alignment_bytes=512,
        bank_granularity_bytes=32,
        hbm_gib=64,
        calibration_clock_mhz=1650,
    ),
    "Ascend910_9382": SkuHardwareProfile(
        sku="Ascend910_9382",
        npu_arch="dav-c220",
        aic_count=24,
        aiv_count=48,
        ub_bytes=192 * 1024,
        l1_bytes=512 * 1024,
        l0c_bytes=128 * 1024,
        l2_bytes=192 * 1024 * 1024,
        hbm_peak_bytes_per_s=1.6e12,
        has_l0c2ub=False,
        ub_physical_bytes=192 * 1024,
        ub_system_reserve_bytes=0,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        cube_bf16_peak_tflops=353.89,
        cube_fp8_peak_tflops=707.79,
        has_ub2l1=False,
        has_mx_mma=False,
        has_simt=False,
        has_buf_mutex=False,
        max_buf_mutex=0,
        max_pipe_events=8,
        max_ffts_cross_core_flags=16,
        max_ffts_reverse_depth=15,
        cube_vec_ratio=2,
        arch_id=2201,
        sku_macro="MINDIE_TARGET_ARCH_A3_9382",
        dma_alignment_bytes=32,
        fractal_alignment_bytes=512,
        bank_granularity_bytes=32,
        hbm_gib=64,
        calibration_clock_mhz=1800,
    ),
}

SCAFFOLD_SKU_ALIASES: dict[str, str] = {
    "a5": "Ascend950DT_9582",
    "950": "Ascend950DT_9582",
    "950dt": "Ascend950DT_9582",
    "ascend950": "Ascend950DT_9582",
    "ascend950dt": "Ascend950DT_9582",
    "ascend950dt_9582": "Ascend950DT_9582",
    "ascend950dt_9581": "Ascend950DT_9582",
    "ascend950pr_9579": "Ascend950DT_9582",
    "9582": "Ascend950DT_9582",
    "dav_3510": "Ascend950DT_9582",
    "arch35": "Ascend950DT_9582",
    "a3": "Ascend910_9382",
    "a3_9382": "Ascend910_9382",
    "a3_9392": "Ascend910_9382",
    "910c": "Ascend910_9382",
    "ascend910c": "Ascend910_9382",
    "ascend910_9382": "Ascend910_9382",
    "ascend910_9381": "Ascend910_9382",
    "ascend910_9391": "Ascend910_9382",
    "ascend910_9392": "Ascend910_9382",
    "9382": "Ascend910_9382",
    "9392": "Ascend910_9382",
    "dav_c220": "Ascend910_9382",
    "a3_9362": "Ascend910_9362",
    "ascend910_9362": "Ascend910_9362",
    "ascend910_9372": "Ascend910_9362",
    "9362": "Ascend910_9362",
}
CANONICAL_SKU_ALIASES = SCAFFOLD_SKU_ALIASES


def require_canonical_sku(raw: str) -> str:
    """Require an exact canonical Ascend SKU (rejecting family aliases like A3/A5 for executable builds/solving)."""
    if not isinstance(raw, str) or raw not in CANONICAL_SKUS:
        raise ValueError(
            f"exact canonical SKU required in {CANONICAL_SKUS} (family aliases like A3/A5 are not allowed here); "
            f"got {raw!r}"
        )
    return raw


def resolve_scaffold_sku(raw: str) -> str:
    """Resolve canonical Ascend SKU or case-insensitive family alias (e.g. A5, A3, Ascend950DT)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"unsupported scaffold SKU {raw!r}; use one of {CANONICAL_SKUS} or aliases A5/A3")
    if raw in CANONICAL_SKUS:
        return raw
    key = re.sub(r"[\s-]+", "_", raw.strip().lower())
    resolved = SCAFFOLD_SKU_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"unsupported scaffold SKU {raw!r}; use one of {CANONICAL_SKUS} or aliases A5, Ascend950DT, A3, Ascend910C"
        )
    return resolved


def resolve_sku_profile(raw: str) -> SkuHardwareProfile:
    """Resolve any canonical SKU or alias to its calibrated hardware profile."""
    return CANONICAL_SKU_PROFILES[resolve_scaffold_sku(raw)]


def resolve_exact_sku_profile(raw: str) -> SkuHardwareProfile:
    """Resolve strictly an exact canonical SKU to its calibrated hardware profile."""
    return CANONICAL_SKU_PROFILES[require_canonical_sku(raw)]


class KernelScope(StrEnum):
    SMALL_KERNEL = "small_kernel"
    MEGAKERNEL = "megakernel"


@dataclass(frozen=True, slots=True)
class CubeRate:
    precision: str
    peak_flops_per_s: float
    measured_flops_per_s: float


@dataclass(frozen=True, slots=True)
class SiliconPeaks:
    sku: str
    calibration_sha256: str
    cube: tuple[CubeRate, ...]
    hbm_bytes_per_s: float
    measured_read_bytes_per_s: float
    measured_write_bytes_per_s: float
    mix_launch_us: float
    aic_count: int
    ub_bytes: int
    l1_bytes: int


class Regime(StrEnum):
    COMPUTE = "compute_bound"
    HBM = "hbm_bound"
    FIXPIPE = "fixpipe_bound"
    VECTOR = "vector_bound"
    LINK = "link_bound"
    LAUNCH = "launch_bound"


class GateCode(StrEnum):
    PASS = "pass"
    SILICON = "fail_below_silicon_bar"
    SERIAL = "reject_serial_megakernel"
    MICROKERNEL = "fail_weak_base_microkernel"
    SCHEDULES = "fail_single_schedule_tunnel_vision"
    FUSION_CAPTURE = "fail_weak_fusion_capture"
    LINEARITY = "fail_linearity_cliff"
    STRIDE_LAYOUT = "require_framework_layout_codesign"
    DISPATCH_BUDGET = "fail_sublayer_dispatch_budget"


SublayerKind = Literal["token_parallel", "sequence_mixing"]
CutJustification = Literal["axis_flip", "global_barrier", "inter_device_collective", "split_k_reduction"]
CollectiveCutCategory = Literal["non_matmul_sequence_collective", "hardware_no_device_launch"]

SUBLAYER_KINDS: tuple[SublayerKind, ...] = ("token_parallel", "sequence_mixing")
CUT_JUSTIFICATIONS: tuple[CutJustification, ...] = (
    "axis_flip", "global_barrier", "inter_device_collective", "split_k_reduction",
)
COLLECTIVE_CUT_CATEGORIES: tuple[CollectiveCutCategory, ...] = (
    "non_matmul_sequence_collective",
    "hardware_no_device_launch",
)
MAX_GLOBAL_BARRIER_HANDOFF_RATIO: float = 0.05


class DispatchRole(StrEnum):
    """Functional slot role of one kernel launch inside a Residual_in -> Residual_out sublayer."""

    PROLOG = "prolog"
    CORE = "core"
    POSTLOG = "postlog"
    RESIDUAL = "residual"
    GLUE = "glue"


@dataclass(frozen=True, slots=True)
class SublayerBudgetSpec:
    """Physics-derived Residual_in -> Residual_out dispatch budget (zero model/op hardcoding)."""

    sublayer_kind: SublayerKind
    boundary: str
    max_prolog: int
    modeled_cores: int
    max_postlog: int
    max_residual: int
    max_standalone_glue: int
    allowed_cuts: tuple[CutJustification, ...]
    max_global_barrier_handoff_ratio: float

    def __post_init__(self) -> None:
        _names(self.boundary)
        _uint(self.max_prolog, self.max_postlog, self.max_standalone_glue)
        _uint(self.modeled_cores, self.max_residual, positive=True)
        if self.sublayer_kind not in SUBLAYER_KINDS:
            raise ValueError(f"unsupported sublayer_kind: {self.sublayer_kind!r}")
        if self.max_standalone_glue != 0:
            raise ValueError("standalone glue kernel budget must be 0")
        if self.max_residual != 1:
            raise ValueError("residual kernel budget must be 1")
        if self.sublayer_kind == "token_parallel" and (
            self.max_prolog != 0 or self.max_postlog != 0 or self.modeled_cores != 1
        ):
            raise ValueError("token_parallel sublayer allows strictly <= 1 core + <= 1 residual")
        if self.sublayer_kind == "sequence_mixing" and (self.max_prolog != 1 or self.max_postlog != 1):
            raise ValueError("sequence_mixing sublayer uses Prolog(<=1) + Core(s) + Postlog(<=1) + Residual(<=1)")
        if not self.allowed_cuts or any(c not in CUT_JUSTIFICATIONS for c in self.allowed_cuts):
            raise ValueError("invalid physical cut whitelist")
        if not 0.0 < self.max_global_barrier_handoff_ratio <= 1.0:
            raise ValueError("invalid global_barrier handoff ratio ceiling")

    @property
    def max_total(self) -> int:
        return self.max_prolog + self.modeled_cores + self.max_postlog + self.max_residual


def sublayer_budget_spec(
    sublayer_kind: SublayerKind,
    *,
    modeled_cores: int = 1,
) -> SublayerBudgetSpec:
    """Derive the canonical Residual_in -> Residual_out budget from pure sublayer physics."""
    if sublayer_kind == "token_parallel":
        if modeled_cores != 1:
            raise ValueError("token_parallel sublayer has strictly modeled_cores=1")
        return SublayerBudgetSpec(
            sublayer_kind="token_parallel",
            boundary="residual_to_residual",
            max_prolog=0,
            modeled_cores=1,
            max_postlog=0,
            max_residual=1,
            max_standalone_glue=0,
            allowed_cuts=CUT_JUSTIFICATIONS,
            max_global_barrier_handoff_ratio=MAX_GLOBAL_BARRIER_HANDOFF_RATIO,
        )
    if sublayer_kind == "sequence_mixing":
        _uint(modeled_cores, positive=True)
        return SublayerBudgetSpec(
            sublayer_kind="sequence_mixing",
            boundary="residual_to_residual",
            max_prolog=1,
            modeled_cores=modeled_cores,
            max_postlog=1,
            max_residual=1,
            max_standalone_glue=0,
            allowed_cuts=CUT_JUSTIFICATIONS,
            max_global_barrier_handoff_ratio=MAX_GLOBAL_BARRIER_HANDOFF_RATIO,
        )
    raise ValueError(f"unsupported sublayer_kind: {sublayer_kind!r}")


@dataclass(frozen=True, slots=True)
class BlockKernelDispatch:
    """One observed device kernel launch inside a Residual_in -> Residual_out sublayer."""

    name: str
    role: DispatchRole
    comm_fused: bool = False

    def __post_init__(self) -> None:
        _names(self.name)
        if not isinstance(self.role, DispatchRole):
            raise ValueError("invalid kernel dispatch role")
        if type(self.comm_fused) is not bool:
            raise ValueError("comm_fused must be a boolean")


@dataclass(frozen=True, slots=True)
class SplitKReductionSpec:
    """Validated Split-K partial -> reduce barrier contract shared across verification paths."""

    partial_stage: str
    reduce_stage: str
    handoff_bytes: int
    stage_hbm_bytes: int
    reason: str = ""

    def __post_init__(self) -> None:
        _names(self.partial_stage, self.reduce_stage)
        if self.partial_stage.strip() == self.reduce_stage.strip():
            raise ValueError("split_k_reduction requires distinct partial_stage and reduce_stage")
        _uint(self.handoff_bytes, self.stage_hbm_bytes, positive=True)
        if type(self.reason) is not str:
            raise ValueError("split_k_reduction reason must be a string")

    @property
    def handoff_ratio(self) -> float:
        return self.handoff_bytes / self.stage_hbm_bytes

    @property
    def within_budget(self) -> bool:
        return self.handoff_ratio <= MAX_GLOBAL_BARRIER_HANDOFF_RATIO


@dataclass(frozen=True, slots=True)
class KernelCutSpec:
    """Declared physical cut between two adjacent kernels inside a sublayer."""

    upstream: str
    downstream: str
    justification: CutJustification
    handoff_bytes: int = 0
    stage_hbm_bytes: int = 0
    reason: str = ""
    collective_category: CollectiveCutCategory | None = None
    hardware_probe_evidence: str = ""

    def __post_init__(self) -> None:
        _names(self.upstream, self.downstream)
        if self.justification not in CUT_JUSTIFICATIONS:
            raise ValueError(f"unsupported cut justification: {self.justification!r}")
        if self.justification == "split_k_reduction" and self.upstream.strip() == self.downstream.strip():
            raise ValueError("split_k_reduction cut requires distinct upstream partial and downstream reduce stages")
        _uint(self.handoff_bytes, self.stage_hbm_bytes)
        if type(self.reason) is not str or type(self.hardware_probe_evidence) is not str:
            raise ValueError("cut reason and hardware_probe_evidence must be strings")
        if self.collective_category is not None and self.collective_category not in COLLECTIVE_CUT_CATEGORIES:
            raise ValueError(f"unsupported collective_category: {self.collective_category!r}")
        if self.justification != "inter_device_collective" and (
            self.collective_category is not None or self.hardware_probe_evidence.strip()
        ):
            raise ValueError("collective_category and hardware_probe_evidence apply only to inter_device_collective cuts")

    def to_split_k_spec(self) -> SplitKReductionSpec:
        if self.justification != "split_k_reduction":
            raise ValueError("cut justification is not split_k_reduction")
        return SplitKReductionSpec(
            partial_stage=self.upstream,
            reduce_stage=self.downstream,
            handoff_bytes=self.handoff_bytes,
            stage_hbm_bytes=self.stage_hbm_bytes,
            reason=self.reason,
        )


@dataclass(frozen=True, slots=True)
class SublayerDispatchGate:
    """Zero-enumeration sublayer dispatch gate governed by 2 sublayer kinds, 3 physical cuts, and 0 glue."""

    code: GateCode
    sublayer_kind: SublayerKind
    boundary: str
    total_dispatches: int
    prolog_dispatches: int
    core_dispatches: int
    postlog_dispatches: int
    residual_dispatches: int
    standalone_glue_count: int
    allowed_core_dispatches: int
    max_total_dispatches: int
    has_comm_fused: bool
    dispatches: tuple[BlockKernelDispatch, ...]
    cuts: tuple[KernelCutSpec, ...]
    reason: str


MANDATORY_PHYSICS_GATES = (GateCode.SILICON, GateCode.SERIAL, GateCode.MICROKERNEL, GateCode.SCHEDULES)


@dataclass(frozen=True, slots=True)
class SiliconEfficiencyGate:
    code: GateCode
    tier: SiliconTier
    regime: Regime
    dominant_pipe: str
    metric: str
    achieved_pct: float
    required_pct: float
    headroom_x: float
    theoretical_max_mfu: float
    mfu: float
    mbu: float
    dominant_pipe_util: float
    measured_us: float
    physics_consistent: bool


@dataclass(frozen=True, slots=True)
class StageTiming:
    """One logical stage. Optional half-open ranges share a rank-local clock."""
    name: str
    stage_us: float
    intervals_us: tuple[tuple[float, float], ...] = ()
    resource_group: str = ""

    def __post_init__(self) -> None:
        _names(self.name)
        if type(self.resource_group) is not str or "\x00" in self.resource_group:
            raise ValueError("resource_group must be a string without NUL bytes")


@dataclass(frozen=True, slots=True)
class AntiSerialOverlapGate:
    code: GateCode
    overlap_ratio: float
    required_overlap: float
    exposed_non_dominant_share: float
    dominant_stage: str
    global_barrier_count: int
    total_measured_us: float
    sum_stage_us: float
    ideal_overlap_ratio: float = 0.0
    overlap_waived: bool = False
    split_k_exception_used: bool = False


class PromotionVerdict(StrEnum):
    """Tier-A serving promotion readiness decoupled from strict silicon ceiling bars."""

    PASS = "pass"
    FAIL = "fail"
    UNCOLLECTED = "uncollected"


class SiliconCeilingVerdict(StrEnum):
    """Tier-B silicon ceiling convergence status guiding Wave k+1 evolution."""

    CONVERGED = "converged"
    EVOLVE_HEADROOM = "evolve_headroom"
    FAIL = "fail"
    UNCOLLECTED = "uncollected"


@dataclass(frozen=True, slots=True)
class DecoupledSiliconVerdict:
    """Decouples serving promotion eligibility from strict silicon ceiling headroom."""

    promotion_verdict: PromotionVerdict
    silicon_verdict: SiliconCeilingVerdict
    silicon: SiliconEfficiencyGate
    speedup_x: float | None
    remaining_gap_us: float
    remaining_recoverable_pct: float
    promotion_reasons: tuple[str, ...]
    silicon_reasons: tuple[str, ...]


RUNTIME_SPEC_SCHEMA = "mindie-runtime-spec/1"
RuntimeRole = Literal["main", "draft"]
EvaluationScope = Literal["unit_op_only", "service_trace_verified", "service_trace_failed"]
ServiceTraceComparisonBasis = Literal[
    "per_step_matched",
    "per_step_unmatched",
    "explicit_step_unverified",
    "explicit_step_unmatched",
    "unverified_raw_window",
]
_SERVICE_TRACE_COMPARISON_BASES = frozenset(get_args(ServiceTraceComparisonBasis))
_MATCHED_TRACE_BASES = frozenset({"per_step_matched"})


@dataclass(frozen=True, slots=True)
class ResolvedRuntimeSpec:
    """Unified runtime workload, precision-override, and parallelism spec decoupled from static checkpoint defaults."""

    phase: Literal["decode", "prefill"]
    tokens: int
    context: int
    num_sequences: int
    state_dtype_override: str | None = None
    state_writes_per_step: int = 1
    kv_cache_dtype_override: str | None = None
    quant_desc_loaded: bool = False
    tp: int = 1
    dp: int = 1
    ep: int = 1
    mismatch_warnings: tuple[str, ...] = ()
    role: RuntimeRole = "main"
    schema: str = RUNTIME_SPEC_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RUNTIME_SPEC_SCHEMA:
            raise ValueError(f"unsupported runtime spec schema; expected {RUNTIME_SPEC_SCHEMA!r}")
        if self.phase not in ("decode", "prefill"):
            raise ValueError(f"unsupported runtime spec phase: {self.phase!r}")
        if self.role not in ("main", "draft"):
            raise ValueError(f"unsupported runtime spec role: {self.role!r}")
        _uint(self.tokens, self.num_sequences, self.state_writes_per_step, self.tp, self.dp, self.ep, positive=True)
        _uint(self.context)
        if self.num_sequences > self.tokens:
            raise ValueError("num_sequences cannot exceed tokens")
        if self.state_dtype_override is not None:
            _names(self.state_dtype_override)
        if self.kv_cache_dtype_override is not None:
            _names(self.kv_cache_dtype_override)
        if type(self.quant_desc_loaded) is not bool:
            raise ValueError("quant_desc_loaded must be a boolean")
        if not isinstance(self.mismatch_warnings, tuple) or any(
            type(w) is not str or not w.strip() or "\x00" in w for w in self.mismatch_warnings
        ):
            raise ValueError("mismatch_warnings must be a tuple of nonempty strings")

    def to_dict(self) -> dict[str, object]:
        """Serialize this runtime spec into a JSON-ready ``mindie-runtime-spec/1`` mapping."""
        return {
            "schema": self.schema,
            "role": self.role,
            "phase": self.phase,
            "tokens": self.tokens,
            "context": self.context,
            "num_sequences": self.num_sequences,
            "state_dtype_override": self.state_dtype_override,
            "state_writes_per_step": self.state_writes_per_step,
            "kv_cache_dtype_override": self.kv_cache_dtype_override,
            "quant_desc_loaded": self.quant_desc_loaded,
            "tp": self.tp,
            "dp": self.dp,
            "ep": self.ep,
            "mismatch_warnings": list(self.mismatch_warnings),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> ResolvedRuntimeSpec:
        """Validate and construct a ``ResolvedRuntimeSpec`` from a JSON mapping."""
        if not isinstance(raw, Mapping):
            raise ValueError("runtime spec must be a JSON object")
        allowed = {
            "schema", "role", "phase", "tokens", "context", "num_sequences",
            "state_dtype_override", "state_writes_per_step", "kv_cache_dtype_override",
            "quant_desc_loaded", "tp", "dp", "ep", "mismatch_warnings",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unexpected runtime spec field(s): {unknown}")
        schema = raw.get("schema")
        if schema != RUNTIME_SPEC_SCHEMA:
            raise ValueError(f"unsupported runtime spec schema; expected {RUNTIME_SPEC_SCHEMA!r}")
        raw_role = _optional_field(raw, "role", "main")
        if raw_role == "main":
            role: RuntimeRole = "main"
        elif raw_role == "draft":
            role = "draft"
        else:
            raise ValueError(f"unsupported runtime spec role: {raw_role!r}")
        raw_phase = raw.get("phase")
        if raw_phase == "decode":
            phase: Literal["decode", "prefill"] = "decode"
        elif raw_phase == "prefill":
            phase = "prefill"
        else:
            raise ValueError(f"unsupported runtime spec phase: {raw_phase!r}")
        tokens = raw.get("tokens")
        context = raw.get("context")
        if type(tokens) is not int or type(context) is not int:
            raise ValueError("runtime spec requires integer tokens and context")
        num_seq_raw = raw.get("num_sequences")
        if num_seq_raw is None:
            num_sequences = tokens if phase == "decode" else 1
        elif type(num_seq_raw) is int:
            num_sequences = num_seq_raw
        else:
            raise ValueError("runtime spec num_sequences must be an integer")
        state_dtype_raw = raw.get("state_dtype_override")
        if state_dtype_raw is not None and not isinstance(state_dtype_raw, str):
            raise ValueError("runtime spec state_dtype_override must be a string or null")
        state_writes_raw = _optional_field(raw, "state_writes_per_step", 1)
        if type(state_writes_raw) is not int:
            raise ValueError("runtime spec state_writes_per_step must be an integer")
        kv_dtype_raw = _optional_field(raw, "kv_cache_dtype_override", None)
        if kv_dtype_raw is not None and not isinstance(kv_dtype_raw, str):
            raise ValueError("runtime spec kv_cache_dtype_override must be a string or null")
        quant_loaded_raw = _optional_field(raw, "quant_desc_loaded", False)
        if type(quant_loaded_raw) is not bool:
            raise ValueError("runtime spec quant_desc_loaded must be a boolean")
        tp_raw = _optional_field(raw, "tp", 1)
        dp_raw = _optional_field(raw, "dp", 1)
        ep_raw = _optional_field(raw, "ep", 1)
        if type(tp_raw) is not int or type(dp_raw) is not int or type(ep_raw) is not int:
            raise ValueError("runtime spec tp, dp, and ep must be integers")
        warnings_raw = _optional_field(raw, "mismatch_warnings", ())
        if isinstance(warnings_raw, (str, bytes)) or not isinstance(warnings_raw, Sequence):
            raise ValueError("runtime spec mismatch_warnings must be a list of strings")
        warnings_list: list[str] = []
        for item in warnings_raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("runtime spec mismatch_warnings entries must be nonempty strings")
            warnings_list.append(item)
        return cls(
            phase=phase,
            tokens=tokens,
            context=context,
            num_sequences=num_sequences,
            state_dtype_override=state_dtype_raw,
            state_writes_per_step=state_writes_raw,
            kv_cache_dtype_override=kv_dtype_raw,
            quant_desc_loaded=quant_loaded_raw,
            tp=tp_raw,
            dp=dp_raw,
            ep=ep_raw,
            mismatch_warnings=tuple(warnings_list),
            role=role,
            schema=RUNTIME_SPEC_SCHEMA,
        )


@dataclass(frozen=True, slots=True)
class ServiceTraceDelta:
    """Per-step service trace delta extracted from baseline and candidate Ascend CSV traces.

    ``baseline_host_gap_us`` and ``candidate_host_gap_us`` measure the uncovered inter-kernel
    device gap (``span - kernel_union`` inside ``[first_kernel, last_kernel]``). They do not
    prove host-dispatch attribution or capture synchronization outside the first/last observed
    kernels. ``net_wall_delta_us = candidate_span_us - baseline_span_us`` (negative = wall saved).
    """

    baseline_trace_path: str
    candidate_trace_path: str
    baseline_trace_sha256: str
    candidate_trace_sha256: str
    baseline_span_us: float
    candidate_span_us: float
    baseline_kernel_union_us: float
    candidate_kernel_union_us: float
    baseline_host_gap_us: float
    candidate_host_gap_us: float
    host_gap_delta_us: float
    device_savings_us: float
    net_wall_delta_us: float
    launch_count_before: int
    launch_count_after: int
    target_op_pattern: str | None = None
    target_branch_hits: int | None = None
    baseline_steps: int | None = None
    candidate_steps: int | None = None
    window_matched: bool = False
    comparison_basis: ServiceTraceComparisonBasis = "unverified_raw_window"
    window_mismatch_reason: str | None = None
    gap_attribution_scope: str = "inter_kernel_uncovered_gap_within_first_to_last_kernel"
    baseline_target_branch_hits: int | None = None
    candidate_artifact_sha256: str | None = None
    verified_execution_receipt_path: str | None = None
    verified_execution_run_id: str | None = None
    service_execution_attributed: bool = False
    execution_attribution_note: str | None = None
    attribution_mode: Literal[
        "verified_loaded_sha_receipt", "regex_discovery_only", "unattributed"
    ] = "unattributed"
    host_gap_provenance_source: str = "measured_trace_timestamps"
    baseline_first_start_us: float | None = None
    baseline_last_end_us: float | None = None
    candidate_first_start_us: float | None = None
    candidate_last_end_us: float | None = None
    workload_dimensions_verified: tuple[str, ...] = ()
    expected_ranks: tuple[int, ...] = ()
    observed_ranks: tuple[int, ...] = ()
    missing_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _names(self.baseline_trace_path, self.candidate_trace_path, self.gap_attribution_scope)
        require_sha256(self.baseline_trace_sha256)
        require_sha256(self.candidate_trace_sha256)
        _uint(self.launch_count_before, self.launch_count_after, positive=True)
        for label, val in (
            ("baseline_span_us", self.baseline_span_us),
            ("candidate_span_us", self.candidate_span_us),
            ("baseline_kernel_union_us", self.baseline_kernel_union_us),
            ("candidate_kernel_union_us", self.candidate_kernel_union_us),
        ):
            _require_finite_float(f"ServiceTraceDelta.{label}", val, positive=True)
        for label, val in (
            ("baseline_host_gap_us", self.baseline_host_gap_us),
            ("candidate_host_gap_us", self.candidate_host_gap_us),
        ):
            _require_finite_float(f"ServiceTraceDelta.{label}", val, nonnegative=True)
        for label, val in (
            ("host_gap_delta_us", self.host_gap_delta_us),
            ("device_savings_us", self.device_savings_us),
            ("net_wall_delta_us", self.net_wall_delta_us),
        ):
            _require_finite_float(f"ServiceTraceDelta.{label}", val)
        tol = 1e-6
        if self.baseline_kernel_union_us > self.baseline_span_us + tol:
            raise ValueError("ServiceTraceDelta.baseline_kernel_union_us cannot exceed baseline_span_us")
        if self.candidate_kernel_union_us > self.candidate_span_us + tol:
            raise ValueError("ServiceTraceDelta.candidate_kernel_union_us cannot exceed candidate_span_us")
        expected_base_gap = max(0.0, self.baseline_span_us - self.baseline_kernel_union_us)
        if abs(self.baseline_host_gap_us - expected_base_gap) > tol:
            raise ValueError(
                f"ServiceTraceDelta.baseline_host_gap_us ({self.baseline_host_gap_us}) must equal "
                f"baseline_span_us - baseline_kernel_union_us ({expected_base_gap})"
            )
        expected_cand_gap = max(0.0, self.candidate_span_us - self.candidate_kernel_union_us)
        if abs(self.candidate_host_gap_us - expected_cand_gap) > tol:
            raise ValueError(
                f"ServiceTraceDelta.candidate_host_gap_us ({self.candidate_host_gap_us}) must equal "
                f"candidate_span_us - candidate_kernel_union_us ({expected_cand_gap})"
            )
        expected_gap_delta = self.candidate_host_gap_us - self.baseline_host_gap_us
        if (
            abs(self.host_gap_delta_us - expected_gap_delta) > tol
            or (self.host_gap_delta_us > 0.0) != (expected_gap_delta > 0.0)
            or (self.host_gap_delta_us < 0.0) != (expected_gap_delta < 0.0)
        ):
            raise ValueError(
                f"ServiceTraceDelta.host_gap_delta_us ({self.host_gap_delta_us}) must equal "
                f"candidate_host_gap_us - baseline_host_gap_us ({expected_gap_delta})"
            )
        expected_dev_savings = self.baseline_kernel_union_us - self.candidate_kernel_union_us
        if (
            abs(self.device_savings_us - expected_dev_savings) > tol
            or (self.device_savings_us > 0.0) != (expected_dev_savings > 0.0)
            or (self.device_savings_us < 0.0) != (expected_dev_savings < 0.0)
        ):
            raise ValueError(
                f"ServiceTraceDelta.device_savings_us ({self.device_savings_us}) must equal "
                f"baseline_kernel_union_us - candidate_kernel_union_us ({expected_dev_savings})"
            )
        expected_wall_delta = self.candidate_span_us - self.baseline_span_us
        if (
            abs(self.net_wall_delta_us - expected_wall_delta) > tol
            or (self.net_wall_delta_us > 0.0) != (expected_wall_delta > 0.0)
            or (self.net_wall_delta_us < 0.0) != (expected_wall_delta < 0.0)
        ):
            raise ValueError(
                f"ServiceTraceDelta.net_wall_delta_us ({self.net_wall_delta_us}) must equal "
                f"candidate_span_us - baseline_span_us ({expected_wall_delta})"
            )
        if self.target_op_pattern is not None:
            _names(self.target_op_pattern)
        if self.target_branch_hits is not None:
            _uint(self.target_branch_hits)
        if (self.target_op_pattern is None) != (self.target_branch_hits is None):
            raise ValueError("target_op_pattern and target_branch_hits must be provided together")
        if self.baseline_target_branch_hits is not None:
            _uint(self.baseline_target_branch_hits)
            if self.target_op_pattern is None:
                raise ValueError("baseline_target_branch_hits requires target_op_pattern")
        if self.candidate_artifact_sha256 is not None:
            require_sha256(self.candidate_artifact_sha256)
        if self.verified_execution_receipt_path is not None:
            _names(self.verified_execution_receipt_path)
        if self.verified_execution_run_id is not None:
            _names(self.verified_execution_run_id)
        if (self.verified_execution_receipt_path is None) != (self.verified_execution_run_id is None):
            raise ValueError(
                "verified_execution_receipt_path and verified_execution_run_id must be provided together"
            )
        if type(self.service_execution_attributed) is not bool:
            raise ValueError("service_execution_attributed must be a boolean")
        if self.execution_attribution_note is not None:
            _names(self.execution_attribution_note)
        if self.attribution_mode not in ("verified_loaded_sha_receipt", "regex_discovery_only", "unattributed"):
            raise ValueError(f"unsupported attribution_mode: {self.attribution_mode!r}")
        if self.host_gap_provenance_source != "measured_trace_timestamps":
            raise ValueError(
                f"hand_filled_host_gap_rejected: ServiceTraceDelta.host_gap_provenance_source must be "
                f"'measured_trace_timestamps', got {self.host_gap_provenance_source!r}"
            )
        for label, lo, hi in (
            ("baseline", self.baseline_first_start_us, self.baseline_last_end_us),
            ("candidate", self.candidate_first_start_us, self.candidate_last_end_us),
        ):
            if (lo is None) != (hi is None):
                raise ValueError(f"{label}_first_start_us and {label}_last_end_us must be provided together")
            if lo is not None and hi is not None:
                _require_finite_float(f"ServiceTraceDelta.{label}_first_start_us", lo, nonnegative=True)
                _require_finite_float(f"ServiceTraceDelta.{label}_last_end_us", hi, positive=True)
                if hi <= lo:
                    raise ValueError(f"{label}_last_end_us must exceed {label}_first_start_us")
        if any(type(r) is not int or r < 0 for r in (*self.expected_ranks, *self.observed_ranks, *self.missing_ranks)):
            raise ValueError("rank tuples must contain non-negative integers")
        receipt_backed_with_loaded_sha = (
            self.verified_execution_receipt_path is not None
            and self.verified_execution_run_id is not None
            and self.candidate_artifact_sha256 is not None
        )
        if self.service_execution_attributed and not receipt_backed_with_loaded_sha:
            raise ValueError(
                "service_execution_attributed=True strictly requires a verified execution receipt "
                "carrying a measured runtime-loaded artifact_sha256 (regex target_op_pattern is discovery-only "
                "and CLI expected SHA cannot substitute for measured runtime-loaded SHA)"
            )
        if self.service_execution_attributed and self.missing_ranks:
            raise ValueError(
                f"service_execution_attributed=True cannot hold with missing rank(s): {list(self.missing_ranks)}"
            )
        if (self.baseline_steps is None) != (self.candidate_steps is None):
            raise ValueError("baseline_steps and candidate_steps must be provided together")
        if self.baseline_steps is not None and self.candidate_steps is not None:
            _uint(self.baseline_steps, self.candidate_steps, positive=True)
        if type(self.window_matched) is not bool:
            raise ValueError("window_matched must be a boolean")
        if self.comparison_basis not in _SERVICE_TRACE_COMPARISON_BASES:
            raise ValueError(f"unsupported comparison_basis: {self.comparison_basis!r}")
        if self.window_mismatch_reason is not None:
            _names(self.window_mismatch_reason)
            if self.window_matched:
                raise ValueError("window_mismatch_reason cannot be set when window_matched is True")
        if self.window_matched:
            if self.baseline_steps is None or self.candidate_steps is None:
                raise ValueError("window_matched=True requires explicit baseline_steps and candidate_steps")
            if self.baseline_steps != self.candidate_steps:
                raise ValueError("window_matched=True requires baseline_steps == candidate_steps")
            if self.comparison_basis not in _MATCHED_TRACE_BASES:
                raise ValueError(
                    f"window_matched=True requires matched comparison_basis, got {self.comparison_basis!r}"
                )
        elif self.comparison_basis in _MATCHED_TRACE_BASES:
            raise ValueError(
                f"comparison_basis={self.comparison_basis!r} requires window_matched=True"
            )

    def to_host_gap_provenance(self) -> HostGapProvenance:
        """Export measured trace-timestamp provenance for downstream graph_replay / serving checks."""
        return HostGapProvenance(
            source="measured_trace_timestamps",
            baseline_trace_sha256=self.baseline_trace_sha256,
            candidate_trace_sha256=self.candidate_trace_sha256,
            baseline_span_us=self.baseline_span_us,
            baseline_kernel_union_us=self.baseline_kernel_union_us,
            candidate_span_us=self.candidate_span_us,
            candidate_kernel_union_us=self.candidate_kernel_union_us,
            baseline_first_start_us=self.baseline_first_start_us,
            baseline_last_end_us=self.baseline_last_end_us,
            candidate_first_start_us=self.candidate_first_start_us,
            candidate_last_end_us=self.candidate_last_end_us,
        )


@dataclass(frozen=True, slots=True)
class UniversalKernelVerdict:
    """Format-agnostic mindie-universal-bench/1 verdict for ELF, .so, Triton, TileLang and aclnn."""

    schema: str
    kernel_name: str
    region: str
    backend: KernelBackend
    et_exec_required: bool
    promotion_verdict: PromotionVerdict
    silicon_verdict: SiliconCeilingVerdict
    speedup_x: float
    baseline_us: float
    candidate_us: float
    order_effect_pct: float | None
    launch_count_before: int | None
    launch_count_after: int | None
    parity_verdict: Verdict
    graph_replay_verdict: Verdict
    linearity: LinearityEnvelopeGate | None
    overlap: AntiSerialOverlapGate | None
    sublayer_dispatch: SublayerDispatchGate | None
    silicon: SiliconEfficiencyGate | None
    headroom_x: float | None
    remaining_gap_us: float | None
    remaining_recoverable_pct: float | None
    promotion_reasons: tuple[str, ...]
    silicon_reasons: tuple[str, ...]
    evaluation_scope: EvaluationScope = "unit_op_only"
    service_trace_verified: bool = False
    measured_boundary: str | None = None
    numerical_policy_note: str | None = None
    service_trace_delta: ServiceTraceDelta | None = None
    requested_scope: tuple[str, ...] = ("unit_op",)
    achieved_scope: tuple[str, ...] = ()
    sanitizer_verdict: Verdict = Verdict.UNCOLLECTED


class MicrokernelKind(StrEnum):
    CUBE = "cube"
    GATHER = "gather"


@dataclass(frozen=True, slots=True)
class MicrokernelBenchmark:
    """Standalone benchmark on the same shape, precision and SKU as the fused region."""
    benchmark_id: str
    kind: MicrokernelKind
    floor_us: float
    measured_us: float

    def __post_init__(self) -> None:
        _names(self.benchmark_id)


@dataclass(frozen=True, slots=True)
class MicrokernelFloorGate:
    code: GateCode
    kind: MicrokernelKind
    benchmark_id: str
    metric: str
    achieved_pct: float
    required_pct: float


class ScheduleStatus(StrEnum):
    SELECTED = "selected"
    CANDIDATE = "candidate"
    REJECTED = "rejected_at_design"
    LOSER = "benchmarked_loser"


class StrategyKind(StrEnum):
    TRIPLET = "triplet_ub_resident"
    PIPELINE = "tile_producer_consumer"
    PERSISTENT = "persistent_work_stealing"
    SPLIT_KV = "split_kv_online_merge"
    SPLIT_K = "split_k_local_reduce"
    SERIAL = "serial_barrier"


@dataclass(frozen=True, slots=True)
class ScheduleCandidate:
    schedule_id: str
    strategy_kind: StrategyKind
    predicted_l_star_us: float
    predicted_projected_us: float
    predicted_overlap_ratio: float
    status: ScheduleStatus
    reason: str


@dataclass(frozen=True, slots=True)
class MultiScheduleExplorationReceipt:
    code: GateCode
    candidates: tuple[ScheduleCandidate, ...]
    selected_schedule_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class PhysicsTarget:
    run: str
    role: Role
    phase: str
    region: str
    bucket: int

    def __post_init__(self) -> None:
        _names(self.run, self.region)
        _uint(self.bucket)
        if self.phase not in get_args(ReconciliationStepPhase) or not isinstance(self.role, Role):
            raise ValueError("invalid physics role or phase")


class CoDesignKind(StrEnum):
    FRAMEWORK_LAYOUT = "framework_layout_and_stride_kernel"
    MISSING_FEATURE_GUARD = "framework_feature_and_kernel_epilogue"
    COLLECTIVE_BOUNDARY = "framework_collective_and_kernel"


@dataclass(frozen=True, slots=True)
class CoDesignOrder:
    """Paired framework + kernel work order emitted when modeling reveals a framework gap."""

    kind: CoDesignKind
    region: str
    framework_gap: str
    framework_deliverable: str
    kernel_deliverable: str
    estimated_speedup_x: float
    evidence: str


@dataclass(frozen=True, slots=True)
class FusionCaptureGate:
    """Physics-bounded fusion dividend capture gate relative to strong unfused kernels."""

    code: GateCode
    unfused_best_us: float
    projected_mega_us: float
    measured_us: float
    recoverable_dividend_pct: float
    achieved_gain_pct: float
    capture_efficiency: float
    required_capture_efficiency: float
    admitted: bool


@dataclass(frozen=True, slots=True)
class LinearityPoint:
    """One measured (context, batch) coordinate on the 2D linearity envelope."""

    context: int
    batch: int
    measured_us: float
    baseline_us: float | None
    floor_us: float
    fell_back: bool = False
    variant: str = ""
    baseline_measured: bool = True

    def __post_init__(self) -> None:
        _uint(self.context)
        _uint(self.batch, positive=True)
        if type(self.fell_back) is not bool or type(self.baseline_measured) is not bool:
            raise ValueError("fell_back and baseline_measured must be booleans")
        if type(self.variant) is not str:
            raise ValueError("variant must be a string")


@dataclass(frozen=True, slots=True)
class LinearityEnvelopeGate:
    """2D (context x batch) sweep gate rejecting performance cliffs and uncertified fallbacks."""

    code: GateCode
    points_checked: int
    min_neighbor_ratio: float
    worst_neighbor_ratio: float
    fallback_count: int
    regression_count: int
    worst_point: tuple[int, int] | None
    reason: str


@dataclass(frozen=True, slots=True)
class StrideDiagnosticReport:
    """3-Way Sim diagnostic contrasting real framework stride, contiguous input, and L*."""

    code: GateCode
    region: str
    real_stride_us: float
    contiguous_us: float
    l_star_us: float
    layout_penalty_x: float
    kernel_headroom_x: float
    classification: str
    codesign_order: CoDesignOrder | None


@dataclass(frozen=True, slots=True)
class TilingOverheadBudgetGate:
    """Physics-layer gate projection of RegionSpec.launch_budget & full tiling overhead accounting."""

    code: GateCode
    region_id: str
    launch_budget: int
    observed_physical_launches: int
    core_us: float
    overhead_us: float
    total_layer_us: float
    failure_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PhysicsReport:
    target: PhysicsTarget
    silicon: SiliconEfficiencyGate
    overlap: AntiSerialOverlapGate
    microkernel: MicrokernelFloorGate
    exploration: MultiScheduleExplorationReceipt
    fusion_capture: FusionCaptureGate | None = None
    linearity: LinearityEnvelopeGate | None = None
    sublayer_dispatch: SublayerDispatchGate | None = None
    tiling_overhead: TilingOverheadBudgetGate | None = None

    @property
    def failures(self) -> tuple[GateCode, ...]:
        gates: list[GateCode] = [
            g.code for g in (self.silicon, self.overlap, self.microkernel, self.exploration)
            if g.code is not GateCode.PASS
        ]
        if self.fusion_capture is not None and self.fusion_capture.code is not GateCode.PASS:
            gates.append(self.fusion_capture.code)
        if self.linearity is not None and self.linearity.code is not GateCode.PASS:
            gates.append(self.linearity.code)
        if self.sublayer_dispatch is not None and self.sublayer_dispatch.code is not GateCode.PASS:
            gates.append(self.sublayer_dispatch.code)
        if self.tiling_overhead is not None and self.tiling_overhead.code is not GateCode.PASS:
            gates.append(self.tiling_overhead.code)
        return tuple(gates)


@dataclass(frozen=True, slots=True)
class Worker:
    run: str
    replica: str
    worker_incarnation: str
    device: int
    context: str
    rank: int

    def __post_init__(self) -> None:
        _names(self.run, self.replica, self.worker_incarnation, self.context)
        _uint(self.device, self.rank)


@dataclass(frozen=True, slots=True)
class InvocationKey:
    worker: Worker
    role: Role
    # IRCodec accepts primitive strings. Validate against the shared Literal below.
    phase: str
    bucket: int
    step: int
    layer: int
    region: str
    graph_generation: int | None
    entry_ordinal: int

    def __post_init__(self) -> None:
        _uint(self.bucket, self.step, self.layer, self.entry_ordinal)
        _names(self.region)
        if self.graph_generation is not None:
            _uint(self.graph_generation, positive=True)
        if self.phase not in get_args(ReconciliationStepPhase) or not isinstance(self.role, Role):
            raise ValueError("invalid invocation role or phase")

    @property
    def physics_target(self) -> PhysicsTarget:
        return PhysicsTarget(self.worker.run, self.role, self.phase, self.region, self.bucket)


@dataclass(frozen=True, slots=True)
class ExpectedInvocation:
    key: InvocationKey
    build_key: str
    entry: str

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        _names(self.entry)


@dataclass(frozen=True, slots=True)
class DevicePlan:
    source_sha256: str
    expected: tuple[ExpectedInvocation, ...]
    specialized_source_set: SpecializedSourceSet | None = None

    def __post_init__(self) -> None:
        require_sha256(self.source_sha256)
        if not self.expected or len({e.key for e in self.expected}) != len(self.expected):
            raise ValueError("empty or duplicate expected invocations")
        if len({e.key.worker.run for e in self.expected}) != 1:
            raise ValueError("a device plan must describe exactly one run")
        if self.specialized_source_set is not None:
            if not isinstance(self.specialized_source_set, SpecializedSourceSet):
                raise ValueError("DevicePlan.specialized_source_set must be a SpecializedSourceSet")
            if self.source_sha256 != self.specialized_source_set.effective_source_digest:
                raise ValueError(
                    f"DevicePlan.source_sha256 ({self.source_sha256}) disagrees with "
                    f"specialized_source_set.effective_source_digest "
                    f"({self.specialized_source_set.effective_source_digest})"
                )


@dataclass(frozen=True, slots=True)
class BuildManifest:
    source_sha256: str
    artifacts: tuple[BuildArtifact, ...]
    specialized_source_set: SpecializedSourceSet | None = None

    def __post_init__(self) -> None:
        require_sha256(self.source_sha256)
        _distinct(tuple(a.build_key for a in self.artifacts))
        if not self.artifacts:
            raise ValueError("empty build manifest")
        if self.specialized_source_set is not None:
            if not isinstance(self.specialized_source_set, SpecializedSourceSet):
                raise ValueError("BuildManifest.specialized_source_set must be a SpecializedSourceSet")
            if self.source_sha256 != self.specialized_source_set.effective_source_digest:
                raise ValueError(
                    f"BuildManifest.source_sha256 ({self.source_sha256}) disagrees with "
                    f"specialized_source_set.effective_source_digest "
                    f"({self.specialized_source_set.effective_source_digest})"
                )


@dataclass(frozen=True, slots=True)
class DeviceLoad:
    worker: Worker
    entry: str
    device_sha256: str
    abi_sha256: str
    module_generation: int
    function_generation: int
    load_rc: int
    lookup_rc: int
    loaded_ns: int
    unloaded_ns: int

    def __post_init__(self) -> None:
        require_sha256(self.device_sha256)
        require_sha256(self.abi_sha256)
        _names(self.entry)
        _uint(self.module_generation, self.function_generation, positive=True)
        _lifetime(self.loaded_ns, self.unloaded_ns)
        if type(self.load_rc) is not int or type(self.lookup_rc) is not int:
            raise ValueError("explicit ACL return codes required")


@dataclass(frozen=True, slots=True)
class LoadLog:
    loads: tuple[DeviceLoad, ...]


@dataclass(frozen=True, slots=True)
class CapturedTask:
    worker: Worker
    graph_generation: int
    model_id: int
    sequence: int
    module_generation: int
    function_generation: int
    stream_id: int
    task_id: int

    def __post_init__(self) -> None:
        _uint(self.graph_generation, self.module_generation, self.function_generation, positive=True)
        _uint(self.model_id, self.sequence, self.stream_id, self.task_id)


@dataclass(frozen=True, slots=True)
class Dispatch:
    key: InvocationKey
    module_generation: int
    function_generation: int
    stream_id: int
    task_id: int
    start_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        _uint(self.module_generation, self.function_generation, positive=True)
        _uint(self.stream_id, self.task_id)
        _lifetime(self.start_ns, self.end_ns)


@dataclass(frozen=True, slots=True)
class TraceSource:
    worker: Worker
    sha256: str

    def __post_init__(self) -> None:
        require_sha256(self.sha256)


@dataclass(frozen=True, slots=True)
class DispatchLog:
    captures: tuple[CapturedTask, ...]
    windows: tuple[Dispatch, ...]
    traces: tuple[TraceSource, ...]


@dataclass(frozen=True, slots=True)
class ExecutionMatch:
    key: InvocationKey
    status: MatchStatus
    entry: str
    observations: tuple[ObservedKernelRecord, ...]
    build_key: str
    dispatches: tuple[Dispatch, ...]
    device_sha256: str | None = None

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        if self.device_sha256 is not None:
            require_sha256(self.device_sha256)
        if any(d.key != self.key for d in self.dispatches) or not isinstance(self.status, MatchStatus):
            raise ValueError("invalid dispatch association or execution status")
        if self.status is MatchStatus.MATCHED and (
            not self.device_sha256 or len(self.dispatches) != 1 or not self.observations
        ):
            raise ValueError("matched execution requires loaded bytes, dispatch and device evidence")


@dataclass(frozen=True, slots=True)
class CoverageDenominators:
    declared_supported: int
    executed_as_planned: int
    full_service: int

    def __post_init__(self) -> None:
        _uint(self.declared_supported, self.executed_as_planned, self.full_service)
        if not self.executed_as_planned <= self.declared_supported <= self.full_service:
            raise ValueError("inconsistent coverage denominators")


@dataclass(frozen=True, slots=True)
class Verdicts:
    structure: Verdict
    performance: Verdict
    quality: Verdict
    coverage_denominators: CoverageDenominators


@dataclass(frozen=True, slots=True)
class DeviceVerification:
    loads_verified: bool
    matches: tuple[ExecutionMatch, ...]
    problems: tuple[str, ...]
    physics: tuple[PhysicsReport, ...] = ()

    @property
    def physics_failures(self) -> tuple[GateCode, ...]:
        planned = {m.key.physics_target for m in self.matches}
        if not planned or len(self.physics) != len(planned) or {p.target for p in self.physics} != planned:
            return MANDATORY_PHYSICS_GATES
        return tuple(dict.fromkeys(code for report in self.physics for code in report.failures))

    @property
    def verified(self) -> bool:
        return self.loads_verified and bool(self.matches) and not self.problems and all(
            m.status is MatchStatus.MATCHED for m in self.matches
        )


@dataclass(frozen=True, slots=True)
class LogitRows:
    """Sampler input restricted to the same predeclared teacher-forced positions."""
    source_sha256: str
    prefix_sha256: str
    cache_sha256: str
    teacher_tokens: tuple[int, ...]
    positions: tuple[int, ...]
    logits: tuple[tuple[float, ...], ...]
    target_hit: bool

    def __post_init__(self) -> None:
        for sha in (self.source_sha256, self.prefix_sha256, self.cache_sha256):
            require_sha256(sha)
        if (type(self.target_hit) is not bool or not self.positions
                or len(self.positions) != len(self.logits) or not self.teacher_tokens
                or len(set(self.positions)) != len(self.positions)
                or any(type(x) is not int or x < 0 for x in (*self.positions, *self.teacher_tokens))
                or not all(self.logits) or len({len(row) for row in self.logits}) != 1):
            raise ValueError("missing or mismatched registered quality rows")


@dataclass(frozen=True, slots=True)
class QualityPair:
    comparison: str
    verdict: Verdict
    max_kl: float | None
    max_logprob_delta: float | None
    top1_flips: int | None
    worst_position: int | None


@dataclass(frozen=True, slots=True)
class QualityRun:
    a_prefill: LogitRows
    a_decode: LogitRows
    b_prefill: LogitRows
    b_decode: LogitRows
    b_batch: LogitRows
    b_single: LogitRows
    max_kl: float
    max_logprob_delta: float
    a_batch: LogitRows | None = None
    a_single: LogitRows | None = None


class BenchMode(StrEnum):
    STEADY = "steady"
    FLUSH = "flush"
    PROFILE = "profile"


@dataclass(frozen=True, slots=True)
class TimingPair:
    order: str
    baseline_us: float
    candidate_us: float
    initial_state_sha256: str
    candidate_state_sha256: str
    flush_rc: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TimingRun:
    mode: BenchMode
    pairs: tuple[TimingPair, ...]
    baseline_source: str
    candidate_source: str
    min_ratio: float
    instrumented: bool
    blocking: bool


@dataclass(frozen=True, slots=True)
class RegionTiming:
    """One uninstrumented region duration per candidate window, in AB/BA order."""
    target: PhysicsTarget
    candidate_us: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MultiRegionTimingRun:
    """Keep the whole-step comparison separate from the individual silicon gates."""
    overall: TimingRun
    regions: tuple[RegionTiming, ...]


@dataclass(frozen=True, slots=True)
class Allocation:
    buffer: Buffer
    alignment_padding: int
    bank_rounding: int
    total: int


@dataclass(frozen=True, slots=True)
class Peak:
    capacity: Capacity
    at: int
    live: tuple[Allocation, ...]
    required: int

    @property
    def fits(self) -> bool:
        return self.required <= self.capacity.size


@dataclass(frozen=True, slots=True)
class Envelope:
    mode: BenchMode
    verdict: Verdict
    ratios: tuple[float, ...]
    median_ratio: float
    baseline_median_us: float
    candidate_median_us: float
    slowest_pair: int


@dataclass(frozen=True, slots=True)
class SanitizerReport:
    verdict: Verdict
    target: str
    tool: str
    calls: int | None
    starts: int
    ends: int
    errors: int | None
    rc: int | None


@dataclass(frozen=True, slots=True)
class ResourcePlan:
    variant: VariantSpec
    capacities: tuple[Capacity, ...]


@dataclass(frozen=True, slots=True, order=True)
class Lane:
    group: int
    core: str


@dataclass(frozen=True, slots=True)
class BiuStart:
    lane: Lane
    block: int
    pipe: str
    start_ns: int
    checkpoint: int | None = None


@dataclass(frozen=True, slots=True)
class PipeSample:
    lane: Lane
    pipe: str
    busy_ns: float
    sampled_fraction: float


@dataclass(frozen=True, slots=True)
class BiuReport:
    verdict: Verdict
    reason: str
    window_ns: tuple[int, int]
    expected_lanes: tuple[Lane, ...]
    sampled_lanes: tuple[Lane, ...] = ()
    blocks: tuple[int, ...] = ()
    samples: tuple[PipeSample, ...] = ()
    clipped: int | None = None


TILE_PROBLEM_SCHEMA: str = "mindie-tile-problem/1"
TILE_SOLVE_SCHEMA: str = "mindie-tile-solve/1"
TileOpKind = Literal["dense_gemm"]
TilePackAxis = Literal["k", "n", "none"]
TileScaleAxis = Literal["k", "n", "m", "none"]
TileScaleLayout = Literal["contiguous", "interleaved_k", "fractal_nz", "none"]
TileTailPolicy = Literal["mask_pad", "exact_only", "zero_pad"]
TileEpilogueKind = Literal["none", "silu", "gated_silu", "bias_add"]
TileDataflowKind = Literal["a_stationary", "b_stationary", "output_stationary", "split_k_reduce"]
TileCoreMappingKind = Literal["m_major", "n_major", "swizzle_8x", "split_k_group"]
TilePanelOrderKind = Literal["row_major_m", "col_major_n", "swizzle_m_n"]
TileEpiloguePathKind = Literal["l0c_to_ub_direct", "l0c_to_gm_to_ub", "l0c_to_gm_direct"]
TileEstimationMode = Literal["static_analytical", "post_compile_verified"]

_VALID_TILE_BITS = frozenset({1, 4, 8, 16, 32})
_VALID_SCALE_DTYPES = frozenset({"none", "fp8_e8m0", "bf16", "fp16", "fp32"})


@dataclass(frozen=True, slots=True)
class QuantSpec:
    """Explicit quantization packing, group size, and scale layout for tile-solve."""

    a_bits: int = 16
    b_bits: int = 16
    pack_axis: TilePackAxis = "none"
    group_size: int = 0
    scale_axis: TileScaleAxis = "none"
    scale_dtype: str = "none"
    scale_layout: TileScaleLayout = "none"

    def __post_init__(self) -> None:
        if type(self.a_bits) is not int or self.a_bits not in _VALID_TILE_BITS:
            raise ValueError(f"unsupported quant a_bits={self.a_bits!r}")
        if type(self.b_bits) is not int or self.b_bits not in _VALID_TILE_BITS:
            raise ValueError(f"unsupported quant b_bits={self.b_bits!r}")
        if self.pack_axis not in ("k", "n", "none"):
            raise ValueError(f"unsupported quant pack_axis={self.pack_axis!r}")
        _uint(self.group_size)
        if self.scale_axis not in ("k", "n", "m", "none"):
            raise ValueError(f"unsupported quant scale_axis={self.scale_axis!r}")
        if self.scale_dtype not in _VALID_SCALE_DTYPES:
            raise ValueError(f"unsupported quant scale_dtype={self.scale_dtype!r}")
        if self.scale_layout not in ("contiguous", "interleaved_k", "fractal_nz", "none"):
            raise ValueError(f"unsupported quant scale_layout={self.scale_layout!r}")
        if self.group_size > 0 and (self.scale_axis == "none" or self.scale_dtype == "none"):
            raise ValueError("grouped quantization requires explicit scale_axis and scale_dtype")
        if (self.a_bits < 8 or self.b_bits < 8) and self.pack_axis == "none":
            raise ValueError("sub-byte quantized operand requires explicit pack_axis ('k' or 'n')")


@dataclass(frozen=True, slots=True)
class TileSearchConstraints:
    """Optional bounded search space overrides for deterministic tile-solve exploration."""

    bm_choices: tuple[int, ...] = ()
    bn_choices: tuple[int, ...] = ()
    bk_choices: tuple[int, ...] = ()
    l0_bk_choices: tuple[int, ...] = ()
    l1_stage_choices: tuple[int, ...] = ()
    l0_stage_choices: tuple[int, ...] = ()
    allow_split_k: bool = True
    max_split_k: int = 8
    allow_l0_subtile: bool = True
    search_budget: int = 4096

    def __post_init__(self) -> None:
        for seq_name, seq in (
            ("bm_choices", self.bm_choices),
            ("bn_choices", self.bn_choices),
            ("bk_choices", self.bk_choices),
            ("l0_bk_choices", self.l0_bk_choices),
            ("l1_stage_choices", self.l1_stage_choices),
            ("l0_stage_choices", self.l0_stage_choices),
        ):
            if any(type(v) is not int or v <= 0 for v in seq):
                raise ValueError(f"{seq_name} must contain positive integers")
        if type(self.allow_split_k) is not bool or type(self.allow_l0_subtile) is not bool:
            raise ValueError("allow_split_k and allow_l0_subtile must be booleans")
        _uint(self.max_split_k, self.search_budget, positive=True)


@dataclass(frozen=True, slots=True)
class TileProblem:
    """Standalone hardware- and layout-bounded problem specification for `mindie kernel tile-solve`."""

    sku: str
    available_aic: int
    available_aiv: int
    role: Role
    phase: ReconciliationStepPhase
    region: str
    shape_bucket: int
    m: int
    n: int
    k: int
    max_m: int
    max_n: int
    max_k: int
    dtype_a: str
    dtype_b: str
    dtype_out: str
    dtype_acc: str = "fp32"
    trans_a: bool = False
    trans_b: bool = False
    layout_a: str = "ND"
    layout_b: str = "ND"
    layout_out: str = "ND"
    stride_a_bytes: int | None = None
    stride_b_bytes: int | None = None
    stride_out_bytes: int | None = None
    alloc_a_bytes: int | None = None
    alloc_b_bytes: int | None = None
    alloc_out_bytes: int | None = None
    quant: QuantSpec | None = None
    tail_policy: TileTailPolicy = "mask_pad"
    max_workspace_bytes: int = 64 * 1024 * 1024
    max_launches: int = 2
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    epilogue: TileEpilogueKind = "none"
    compiler_reserve_ub: int = 0
    simd_stack_ub: int = 0
    simt_stack_ub: int = 0
    scratch_ub: int = 0
    op_kind: str = "dense_gemm"
    constraints: TileSearchConstraints | None = None
    schema: str = TILE_PROBLEM_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TILE_PROBLEM_SCHEMA:
            raise ValueError(f"unsupported tile problem schema; expected {TILE_PROBLEM_SCHEMA!r}")
        canonical_sku = require_canonical_sku(self.sku)
        profile = CANONICAL_SKU_PROFILES[canonical_sku]
        _names(self.region, self.layout_a, self.layout_b, self.layout_out, self.op_kind)
        if not isinstance(self.role, Role) or self.phase not in get_args(ReconciliationStepPhase):
            raise ValueError("invalid tile problem role or phase")
        if not isinstance(self.backend, KernelBackend):
            raise ValueError("invalid tile problem backend")
        _uint(self.available_aic, self.available_aiv, self.shape_bucket, self.max_launches, positive=True)
        if self.available_aic > profile.aic_count or self.available_aiv > profile.aiv_count:
            raise ValueError(
                f"available cores ({self.available_aic} AIC / {self.available_aiv} AIV) exceed "
                f"{canonical_sku} physical count ({profile.aic_count} AIC / {profile.aiv_count} AIV)"
            )
        _uint(
            self.m,
            self.n,
            self.k,
            self.max_m,
            self.max_n,
            self.max_k,
            self.max_workspace_bytes,
            self.compiler_reserve_ub,
            self.simd_stack_ub,
            self.simt_stack_ub,
            self.scratch_ub,
        )
        if self.m > self.max_m or self.n > self.max_n or self.k > self.max_k:
            raise ValueError("actual M/N/K cannot exceed max_m/max_n/max_k upper bounds")
        for label, dt in (
            ("dtype_a", self.dtype_a),
            ("dtype_b", self.dtype_b),
            ("dtype_out", self.dtype_out),
            ("dtype_acc", self.dtype_acc),
        ):
            if dt not in DTYPES.values():
                raise ValueError(f"unsupported {label}={dt!r}")
        if type(self.trans_a) is not bool or type(self.trans_b) is not bool:
            raise ValueError("trans_a and trans_b must be booleans")
        if self.tail_policy not in ("mask_pad", "exact_only", "zero_pad"):
            raise ValueError(f"unsupported tail_policy={self.tail_policy!r}")
        if self.epilogue not in ("none", "silu", "gated_silu", "bias_add"):
            raise ValueError(f"unsupported epilogue={self.epilogue!r}")
        for opt_val in (
            self.stride_a_bytes,
            self.stride_b_bytes,
            self.stride_out_bytes,
            self.alloc_a_bytes,
            self.alloc_b_bytes,
            self.alloc_out_bytes,
        ):
            if opt_val is not None:
                _uint(opt_val, positive=True)

    def required_aiv_per_group(self, *, needs_aiv: bool) -> int:
        """Return AIV consumers required per AIC compute group for this SKU."""
        if not needs_aiv:
            return 0
        return CANONICAL_SKU_PROFILES[require_canonical_sku(self.sku)].cube_vec_ratio

    def feasible_core_groups(self, *, needs_aiv: bool) -> int:
        """Return feasible AIC/AIV compute ownership groups bounded by BOTH available_aic and available_aiv."""
        profile = CANONICAL_SKU_PROFILES[require_canonical_sku(self.sku)]
        return compute_feasible_core_groups(
            self.available_aic,
            self.available_aiv,
            cube_vec_ratio=profile.cube_vec_ratio,
            needs_aiv=needs_aiv,
        )


class SolveStatus(StrEnum):
    """Explicit termination classification for `mindie kernel tile-solve`."""

    SOLVED = "solved"
    EXHAUSTED_INFEASIBLE = "exhausted_infeasible"
    BUDGET_EXHAUSTED = "budget_exhausted"
    MISSING_CONSTRAINTS = "missing_constraints"
    UNSUPPORTED = "unsupported"
    EMPTY_WORKLOAD = "empty_workload"


@dataclass(frozen=True, slots=True)
class SyncLifecycleCheck:
    """Detailed verification receipt for intra-core and cross-core synchronization lifecycles."""

    valid: bool
    reason: str
    pools_checked: tuple[str, ...]
    cross_core_flags_used: tuple[int, ...]
    intra_core_events_used: tuple[int, ...]
    buffer_mutexes_used: tuple[int, ...]
    closed_loops: bool
    cross_iter_reuse_safe: bool
    head_tail_drain_safe: bool


@dataclass(frozen=True, slots=True)
class MemoryPeakSummary:
    """Per-arena peak occupancy summary with triggering half-open liveness window."""

    memory: Memory
    capacity_bytes: int
    required_bytes: int
    fits: bool
    peak_at: int
    live_buffers: tuple[str, ...]
    live_interval: tuple[int, int]


@dataclass(frozen=True, slots=True)
class TileCandidate:
    """One fully checked, deterministic candidate schedule emitted by `tile-solve`."""

    candidate_id: str
    dataflow: TileDataflowKind
    bm: int
    bn: int
    bk: int
    l0_bk: int
    l1_stages: int
    l0_stages: int
    split_k: int
    core_mapping: TileCoreMappingKind
    panel_order: TilePanelOrderKind
    epilogue_path: TileEpiloguePathKind
    constexpr_params: tuple[tuple[str, int | str], ...]
    variant: VariantSpec
    resource_plan: ResourcePlan
    peaks: tuple[MemoryPeakSummary, ...]
    sync_check: SyncLifecycleCheck
    split_k_spec: SplitKReductionSpec | None
    extra_gm_bytes: int
    launch_count: int
    total_tiles: int
    wave_efficiency: float
    estimated_critical_path_us: float
    sync_cost_score: float
    estimation_mode: TileEstimationMode = "static_analytical"


@dataclass(frozen=True, slots=True)
class RejectionSummary:
    """Count and first concrete counterexample per rejection category."""

    category: str
    count: int
    first_counterexample: str


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Deterministic `mindie-tile-solve/1` output payload."""

    status: SolveStatus
    problem_digest: str
    sku: str
    solver_rules_version: str
    sku_table_version: str
    search_space_size: int
    visited_count: int
    feasible_count: int
    rejections: tuple[RejectionSummary, ...]
    candidates: tuple[TileCandidate, ...]
    reason: str = ""
    schema: str = TILE_SOLVE_SCHEMA


@dataclass(frozen=True, slots=True)
class PostCompileResourceCheck:
    """Post-compile cross-check contrasting static solver estimates against actual compiled usage."""

    candidate_id: str
    verified: bool
    mode: Literal["post_compile_verified", "static_estimate_only"]
    deltas_bytes: tuple[tuple[str, int], ...]
    violations: tuple[str, ...]


BUILD_MACRO_RE = re.compile(r"[A-Za-z_]\w*(?:=[^\r\n\x00]*)?", re.ASCII)
PIPE_ABLATION_MACRO_PREFIX: str = "MINDIE_DROP_PIPE_"
CYCLE_TIMER_MACRO: str = "MINDIE_CYCLE_TIMER_ENABLE"
DEBUG_TRACE_MACROS: frozenset[str] = frozenset({"MINDIE_DEBUG_TRACE", "MINDIE_DEBUG_DUMP"})
FAMILY_A3_MACRO: str = "MINDIE_TARGET_ARCH_A3"
FAMILY_A5_MACRO: str = "MINDIE_TARGET_ARCH_A5"
SKU_ARCH_MACROS: dict[str, str] = {prof.sku_macro: sku for sku, prof in CANONICAL_SKU_PROFILES.items()}


def build_macro_is_enabled(value: str) -> bool:
    """Return True when a C/C++ preprocessor macro value represents an enabled toggle."""
    return value.strip().lower() not in {"", "0", "false", "off"}


def parse_unique_build_defines(
    macros: Sequence[str],
    constexpr_defines: Sequence[str] = (),
) -> dict[str, str]:
    """Validate macro syntax and reject duplicate or conflicting keys across defines."""
    all_macros = (*macros, *constexpr_defines)
    for raw in all_macros:
        if not isinstance(raw, str) or BUILD_MACRO_RE.fullmatch(raw) is None:
            raise ValueError("invalid compiler definition")
    seen: dict[str, str] = {}
    for raw in all_macros:
        name, sep, val = raw.partition("=")
        value = val if sep else "1"
        if name in seen:
            raise ValueError(
                f"duplicate or conflicting compiler macro definition for {name!r}: "
                f"{seen[name]!r} vs {value!r}"
            )
        seen[name] = value
    return seen


def validate_sku_arch_and_defines(
    sku: str | None,
    flags: Sequence[str],
    macros: Sequence[str] = (),
    constexpr_defines: Sequence[str] = (),
) -> SkuHardwareProfile | None:
    """Pure zero-I/O validator checking SKU, --npu-arch/--cce-aicore-arch flags, and target SKU macros."""
    defined = parse_unique_build_defines(macros, constexpr_defines)
    arch_values = [
        flag.split("=", 1)[1]
        for flag in flags
        if flag.startswith(("--npu-arch=", "--cce-aicore-arch="))
    ]
    unique_arches = sorted(set(arch_values))
    if len(unique_arches) > 1:
        raise ValueError(f"conflicting target architecture flags: {unique_arches}")

    enabled_sku_macros = [
        (macro_name, macro_sku)
        for macro_name, macro_sku in SKU_ARCH_MACROS.items()
        if macro_name in defined and build_macro_is_enabled(defined[macro_name])
    ]
    if len(enabled_sku_macros) > 1:
        names = ", ".join(m for m, _ in enabled_sku_macros)
        raise ValueError(f"conflicting target SKU macros enabled simultaneously: {names}")

    a3_arch = CANONICAL_SKU_PROFILES["Ascend910_9382"].npu_arch
    a5_arch = CANONICAL_SKU_PROFILES["Ascend950DT_9582"].npu_arch
    family_a3_enabled = FAMILY_A3_MACRO in defined and build_macro_is_enabled(defined[FAMILY_A3_MACRO])
    family_a5_enabled = FAMILY_A5_MACRO in defined and build_macro_is_enabled(defined[FAMILY_A5_MACRO])
    if family_a3_enabled and family_a5_enabled:
        raise ValueError(f"conflicting family arch macros enabled simultaneously: {FAMILY_A3_MACRO}, {FAMILY_A5_MACRO}")

    if sku is not None:
        profile = resolve_exact_sku_profile(sku)
        if unique_arches and unique_arches[0] != profile.npu_arch:
            raise ValueError(
                f"architecture flag {unique_arches[0]!r} conflicts with canonical SKU {profile.sku!r} "
                f"(expected {profile.npu_arch!r})"
            )
        for macro_name, macro_sku in SKU_ARCH_MACROS.items():
            if macro_name in defined:
                enabled = build_macro_is_enabled(defined[macro_name])
                if enabled and macro_sku != profile.sku:
                    raise ValueError(
                        f"target macro {macro_name}={defined[macro_name]} conflicts with canonical SKU "
                        f"{profile.sku!r} (expected {profile.sku_macro}=1)"
                    )
                if not enabled and macro_sku == profile.sku:
                    raise ValueError(
                        f"target macro {macro_name}=0 disables active canonical SKU {profile.sku!r}"
                    )
        if family_a3_enabled and profile.npu_arch != a3_arch:
            raise ValueError(
                f"target macro {FAMILY_A3_MACRO}=1 conflicts with canonical SKU {profile.sku!r} ({profile.npu_arch})"
            )
        if family_a5_enabled and profile.npu_arch != a5_arch:
            raise ValueError(
                f"target macro {FAMILY_A5_MACRO}=1 conflicts with canonical SKU {profile.sku!r} ({profile.npu_arch})"
            )
        return profile

    if unique_arches:
        if enabled_sku_macros:
            macro_name, macro_sku = enabled_sku_macros[0]
            macro_arch = CANONICAL_SKU_PROFILES[macro_sku].npu_arch
            if macro_arch != unique_arches[0]:
                raise ValueError(
                    f"target macro {macro_name}=1 conflicts with architecture flag {unique_arches[0]!r}"
                )
        if family_a3_enabled and unique_arches[0] != a3_arch:
            raise ValueError(
                f"target macro {FAMILY_A3_MACRO}=1 conflicts with architecture flag {unique_arches[0]!r}"
            )
        if family_a5_enabled and unique_arches[0] != a5_arch:
            raise ValueError(
                f"target macro {FAMILY_A5_MACRO}=1 conflicts with architecture flag {unique_arches[0]!r}"
            )
    if family_a3_enabled and enabled_sku_macros:
        macro_name, macro_sku = enabled_sku_macros[0]
        if CANONICAL_SKU_PROFILES[macro_sku].npu_arch != a3_arch:
            raise ValueError(
                f"target macro {FAMILY_A3_MACRO}=1 conflicts with {macro_name}=1 ({macro_sku})"
            )
    if family_a5_enabled and enabled_sku_macros:
        macro_name, macro_sku = enabled_sku_macros[0]
        if CANONICAL_SKU_PROFILES[macro_sku].npu_arch != a5_arch:
            raise ValueError(
                f"target macro {FAMILY_A5_MACRO}=1 conflicts with {macro_name}=1 ({macro_sku})"
            )
    return None


def validate_build_purpose_and_defines(
    mode: BuildMode,
    purpose: BuildPurpose | None,
    macros: Sequence[str] = (),
    flags: Sequence[str] = (),
    constexpr_defines: Sequence[str] = (),
    *,
    has_cli_ablation: bool = False,
) -> tuple[BuildPurpose, tuple[str, ...]]:
    """Pure zero-I/O validator checking BuildMode, BuildPurpose, diagnostic defines, and CLI ablations."""
    if not isinstance(mode, BuildMode):
        raise ValueError(f"invalid BuildMode: {mode!r}")
    if purpose is not None and not isinstance(purpose, BuildPurpose):
        raise ValueError(f"invalid BuildPurpose: {purpose!r}")
    defined = parse_unique_build_defines(macros, constexpr_defines)

    if has_cli_ablation and any(name.startswith(PIPE_ABLATION_MACRO_PREFIX) for name in defined):
        raise ValueError("base request must not predefine MINDIE_DROP_PIPE_* macros when using --ablate/--ablate-all")
    if has_cli_ablation and purpose is not None and purpose is not BuildPurpose.PIPE_DROP:
        raise ValueError(
            f"--ablate/--ablate-all cannot be combined with purpose={purpose.value!r} "
            "(only 'pipe_drop' or omitted is allowed)"
        )

    pipe_drop_flags = sorted(
        f"-D{name}={val}"
        for name, val in defined.items()
        if name.startswith(PIPE_ABLATION_MACRO_PREFIX) and build_macro_is_enabled(val)
    )
    pipe_drop_active = bool(pipe_drop_flags) or has_cli_ablation
    cycle_enabled = CYCLE_TIMER_MACRO in defined and build_macro_is_enabled(defined[CYCLE_TIMER_MACRO])
    cycle_disabled = CYCLE_TIMER_MACRO in defined and not build_macro_is_enabled(defined[CYCLE_TIMER_MACRO])
    debug_flags = sorted(
        f"-D{name}={val}"
        for name, val in defined.items()
        if name in DEBUG_TRACE_MACROS and build_macro_is_enabled(val)
    )
    debug_disabled = any(
        name in defined and not build_macro_is_enabled(defined[name]) for name in DEBUG_TRACE_MACROS
    )
    sanitizer_active = mode is BuildMode.SANITIZER or "--cce-enable-sanitizer" in flags

    active_categories: list[BuildPurpose] = []
    if sanitizer_active:
        active_categories.append(BuildPurpose.SANITIZER)
    if pipe_drop_active:
        active_categories.append(BuildPurpose.PIPE_DROP)
    if cycle_enabled:
        active_categories.append(BuildPurpose.CYCLE_TRACE)
    if debug_flags:
        active_categories.append(BuildPurpose.DEBUG_TRACE)

    if len(active_categories) > 1:
        cats = ", ".join(c.value for c in active_categories)
        raise ValueError(
            f"conflicting diagnostic build switches active simultaneously ({cats}); "
            "build one diagnostic purpose per artifact"
        )

    resolved = (active_categories[0] if active_categories else BuildPurpose.RELEASE) if purpose is None else purpose

    if resolved is BuildPurpose.RELEASE:
        if active_categories:
            cats = ", ".join(c.value for c in active_categories)
            raise ValueError(
                f"purpose='release' conflicts with diagnostic/instrumented build switches ({cats})"
            )
        return BuildPurpose.RELEASE, ()

    if resolved is BuildPurpose.SANITIZER:
        if mode is not BuildMode.SANITIZER:
            raise ValueError("purpose='sanitizer' requires mode='sanitizer'")
        return BuildPurpose.SANITIZER, ("--cce-enable-sanitizer", "-g")

    if mode is BuildMode.SANITIZER:
        raise ValueError(f"mode='sanitizer' cannot be combined with purpose={resolved.value!r}")

    if resolved is BuildPurpose.PIPE_DROP:
        if not pipe_drop_active:
            raise ValueError("purpose='pipe_drop' requires at least one enabled MINDIE_DROP_PIPE_*=1 macro")
        return BuildPurpose.PIPE_DROP, (tuple(pipe_drop_flags) if pipe_drop_flags else ("--ablate",))

    if resolved is BuildPurpose.CYCLE_TRACE:
        if cycle_disabled:
            raise ValueError("purpose='cycle_trace' conflicts with MINDIE_CYCLE_TIMER_ENABLE=0")
        return BuildPurpose.CYCLE_TRACE, (f"-D{CYCLE_TIMER_MACRO}=1",)

    if resolved is BuildPurpose.DEBUG_TRACE:
        if debug_disabled and not debug_flags:
            raise ValueError("purpose='debug_trace' conflicts with MINDIE_DEBUG_TRACE=0")
        effective_debug = tuple(debug_flags) if debug_flags else ("-DMINDIE_DEBUG_TRACE=1",)
        return BuildPurpose.DEBUG_TRACE, effective_debug

    raise ValueError(f"unsupported BuildPurpose: {resolved!r}")


# Use the repository's exact-key, enum-aware wire codec for untrusted evidence.
KERNEL_CODEC = IRCodec((
    Parameter, ParameterABI, BuildArtifact, BuildManifest, Worker, InvocationKey, LogitRows, QualityRun,
    ExpectedInvocation, DevicePlan, DeviceLoad, LoadLog, CapturedTask, Dispatch,
    DispatchLog, TraceSource, ResourcePlan, TimingPair, TimingRun, Capacity, Buffer, SyncUse, VariantSpec, WeightTransform,
    PhysicsTarget, RegionTiming, MultiRegionTimingRun, LinearityPoint, CoDesignOrder, BlockKernelDispatch, KernelCutSpec,
    SplitKReductionSpec, SpecializedSourceEntry, SpecializedSourceSet,
), {})
