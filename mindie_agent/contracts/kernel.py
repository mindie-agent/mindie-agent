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
import re
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Literal, get_args

from .codec import IRCodec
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
        if (self.kind is SyncKind.PIPE_EVENT and self.index >= 8) or (
            self.kind is SyncKind.BUFFER_MUTEX and self.index >= 32
        ):
            raise ValueError("synchronization index outside its own pool")


class Capability(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class ElfKind(StrEnum):
    RELOCATABLE = "ET_REL"
    DEVICE = "ET_EXEC"
    HOST = "ET_DYN"


class BuildMode(StrEnum):
    RELEASE = "release"
    SANITIZER = "sanitizer"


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

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)
        _distinct(self.entries)
        if not self.entries or not isinstance(self.mode, BuildMode) or self.build_key == self.artifact_sha256:
            raise ValueError("distinct build and device byte identities required")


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


@dataclass(frozen=True, slots=True)
class SkuHardwareProfile:
    """Canonical Ascend SKU architecture profile aligned with calibrated Sim primitives."""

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


CANONICAL_SKU_PROFILES: dict[str, SkuHardwareProfile] = {
    "Ascend950DT_9582": SkuHardwareProfile(
        sku="Ascend950DT_9582",
        npu_arch="dav-3510",
        aic_count=32,
        aiv_count=64,
        ub_bytes=253_952,
        l1_bytes=524_288,
        l0c_bytes=262_144,
        l2_bytes=134_217_728,
        hbm_peak_bytes_per_s=4.0e12,
        has_l0c2ub=True,
    ),
    "Ascend910_9362": SkuHardwareProfile(
        sku="Ascend910_9362",
        npu_arch="dav-c220",
        aic_count=20,
        aiv_count=40,
        ub_bytes=196_608,
        l1_bytes=524_288,
        l0c_bytes=131_072,
        l2_bytes=176_160_768,
        hbm_peak_bytes_per_s=1.6e12,
        has_l0c2ub=False,
    ),
    "Ascend910_9382": SkuHardwareProfile(
        sku="Ascend910_9382",
        npu_arch="dav-c220",
        aic_count=24,
        aiv_count=48,
        ub_bytes=196_608,
        l1_bytes=524_288,
        l0c_bytes=131_072,
        l2_bytes=201_326_592,
        hbm_peak_bytes_per_s=1.6e12,
        has_l0c2ub=False,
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


class KernelBackend(StrEnum):
    """Execution artifact / compiler backend for format-agnostic kernel verification."""

    DIRECT_ELF = "direct_elf"
    SHARED_LIB = "shared_lib"
    TRITON = "triton"
    TILELANG = "tilelang"
    ACLNN = "aclnn"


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
class PhysicsReport:
    target: PhysicsTarget
    silicon: SiliconEfficiencyGate
    overlap: AntiSerialOverlapGate
    microkernel: MicrokernelFloorGate
    exploration: MultiScheduleExplorationReceipt
    fusion_capture: FusionCaptureGate | None = None
    linearity: LinearityEnvelopeGate | None = None
    sublayer_dispatch: SublayerDispatchGate | None = None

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

    def __post_init__(self) -> None:
        require_sha256(self.source_sha256)
        if not self.expected or len({e.key for e in self.expected}) != len(self.expected):
            raise ValueError("empty or duplicate expected invocations")
        if len({e.key.worker.run for e in self.expected}) != 1:
            raise ValueError("a device plan must describe exactly one run")


@dataclass(frozen=True, slots=True)
class BuildManifest:
    source_sha256: str
    artifacts: tuple[BuildArtifact, ...]

    def __post_init__(self) -> None:
        require_sha256(self.source_sha256)
        _distinct(tuple(a.build_key for a in self.artifacts))
        if not self.artifacts:
            raise ValueError("empty build manifest")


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


# Use the repository's exact-key, enum-aware wire codec for untrusted evidence.
KERNEL_CODEC = IRCodec((
    Parameter, ParameterABI, BuildArtifact, BuildManifest, Worker, InvocationKey, LogitRows, QualityRun,
    ExpectedInvocation, DevicePlan, DeviceLoad, LoadLog, CapturedTask, Dispatch,
    DispatchLog, TraceSource, ResourcePlan, TimingPair, TimingRun, Capacity, Buffer, SyncUse, VariantSpec, WeightTransform,
    PhysicsTarget, RegionTiming, MultiRegionTimingRun, LinearityPoint, CoDesignOrder, BlockKernelDispatch, KernelCutSpec,
    SplitKReductionSpec,
), {})
