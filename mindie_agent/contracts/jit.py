# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen contracts for in-process generational JIT hot-swap runtime and benchmark accounting.

[Role] Dedicated stdlib-only contracts for Slice 05 (`mindie kernel jit` and
`mindie_agent.kernel.target_kit.jit_runtime`), isolated from `contracts/kernel.py`.
[Invariants]
- Pure Python stdlib + relative sibling `mindie_agent.contracts.*` imports only.
- Every record is `@dataclass(frozen=True, slots=True)` with strict ingress validation.
- Cold start, warm cache hit, and uncompiled new-tile iteration timings are strictly separated;
  cache hits can never satisfy uncompiled new-tile compile metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, get_args

from .codec import IRCodec
from .factor_contrast import SpecializedSourceEntry, SpecializedSourceSet
from .kernel import (
    UINT64_MAX,
    DeviceLoad,
    KernelBackend,
    PostCompileResourceCheck,
    Role,
    Worker,
    require_sha256,
    resolve_scaffold_sku,
)
from .reconciliation import ReconciliationStepPhase

JIT_SESSION_PLAN_SCHEMA = "mindie.jit-session-plan/1"
JIT_SESSION_REPORT_SCHEMA = "mindie.jit-session-report/1"
JIT_WINDOW_LOAD_SNAPSHOT_SCHEMA = "mindie.jit-window-loads/1"

JIT_OPTIMIZATION_TARGET_MS: float = 10_000.0
JIT_WARM_NEW_TILE_P95_THRESHOLD_MS: float = 15_000.0

VARIANT_SYMBOL_SEPARATOR = "_v_"
VARIANT_DIGEST_HEX_LEN = 16

JitBuildPurpose = Literal["release", "debug_trace", "pipe_drop", "sanitizer", "cycle_trace"]
VALID_JIT_BUILD_PURPOSES: frozenset[str] = frozenset(get_args(JitBuildPurpose))
HbmSwapStrategy = Literal["dual_resident", "drain_then_swap", "reject_hot_swap"]
VALID_HBM_SWAP_STRATEGIES: frozenset[str] = frozenset(get_args(HbmSwapStrategy))

_IDENT_RE = re.compile(r"^[A-Za-z_]\w*$", re.ASCII)
_PHYSICAL_SYMBOL_RE = re.compile(r"^([A-Za-z_]\w*)_v_([0-9a-f]{16})$", re.ASCII)
_MIX_SUFFIXES = ("_mix_aic", "_mix_aiv")
_VALID_PHASES = frozenset(get_args(ReconciliationStepPhase))


def _uint(*values: int, positive: bool = False) -> None:
    lo = 1 if positive else 0
    if any(type(v) is not int or not lo <= v <= UINT64_MAX for v in values):
        raise ValueError("invalid unsigned 64-bit integer")


def _names(*values: str) -> None:
    if any(type(v) is not str or not v.strip() or "\x00" in v for v in values):
        raise ValueError("nonempty strings without NUL bytes required")


def _finite_float(label: str, value: float, *, positive: bool = False, nonnegative: bool = False) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if positive and value <= 0.0:
        raise ValueError(f"{label} must be > 0")
    if nonnegative and value < 0.0:
        raise ValueError(f"{label} must be >= 0")


def _bool_field(label: str, value: object) -> None:
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")


def _optional_field(raw: Mapping[str, object], key: str, default: object) -> object:
    if key in raw:
        return raw[key]
    return default


def _parse_build_purpose(raw_val: object) -> JitBuildPurpose:
    if raw_val == "release":
        return "release"
    if raw_val == "debug_trace":
        return "debug_trace"
    if raw_val == "pipe_drop":
        return "pipe_drop"
    if raw_val == "sanitizer":
        return "sanitizer"
    if raw_val == "cycle_trace":
        return "cycle_trace"
    raise ValueError(f"unsupported build purpose: {raw_val!r}")


def _canonical_kv_pairs(
    params: Mapping[str, object] | Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    items: dict[str, str] = {}
    if isinstance(params, Mapping):
        for k, v in params.items():
            if type(k) is not str or not k.strip() or "\x00" in k:
                raise ValueError(f"invalid specialization parameter key: {k!r}")
            match v:
                case bool():
                    encoded = "true" if v else "false"
                case int():
                    encoded = str(v)
                case float():
                    if not math.isfinite(v):
                        raise ValueError(f"non-finite specialization parameter value for {k!r}")
                    encoded = str(v)
                case str():
                    encoded = v
                case _:
                    raise ValueError(f"unsupported specialization parameter value for {k!r}: {type(v).__name__}")
            if "\x00" in encoded:
                raise ValueError(f"NUL byte in specialization parameter value for {k!r}")
            items[k] = encoded
    else:
        for pair in params:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("specialization_params must be a sequence of (key, value) tuples")
            k, v = pair
            if type(k) is not str or type(v) is not str or not k.strip() or "\x00" in k or "\x00" in v:
                raise ValueError(f"invalid specialization parameter pair: {pair!r}")
            if k in items:
                raise ValueError(f"duplicate specialization parameter key: {k!r}")
            items[k] = v
    return tuple(sorted(items.items()))


def _framed_sha256(parts: Sequence[bytes]) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(len(part).to_bytes(8, "big"))
        hasher.update(part)
    return hasher.hexdigest()


class JitGenerationState(StrEnum):
    """Lifecycle states for one loaded/captured JIT kernel generation."""

    PREPARE = "prepare"
    LOAD = "load"
    WARM = "warm"
    CAPTURE = "capture"
    VALIDATE = "validate"
    READY = "ready"
    ACTIVE = "active"
    DRAINING = "draining"
    RETIRED = "retired"
    FAILED = "failed"


ALLOWED_GENERATION_TRANSITIONS: Mapping[JitGenerationState, frozenset[JitGenerationState]] = {
    JitGenerationState.PREPARE: frozenset({JitGenerationState.LOAD, JitGenerationState.FAILED}),
    JitGenerationState.LOAD: frozenset({JitGenerationState.WARM, JitGenerationState.FAILED}),
    JitGenerationState.WARM: frozenset({JitGenerationState.CAPTURE, JitGenerationState.FAILED}),
    JitGenerationState.CAPTURE: frozenset({JitGenerationState.VALIDATE, JitGenerationState.FAILED}),
    JitGenerationState.VALIDATE: frozenset({JitGenerationState.READY, JitGenerationState.FAILED}),
    JitGenerationState.READY: frozenset({
        JitGenerationState.ACTIVE,
        JitGenerationState.DRAINING,
        JitGenerationState.FAILED,
    }),
    JitGenerationState.ACTIVE: frozenset({JitGenerationState.DRAINING, JitGenerationState.FAILED}),
    JitGenerationState.DRAINING: frozenset({
        JitGenerationState.ACTIVE,
        JitGenerationState.RETIRED,
        JitGenerationState.FAILED,
    }),
    JitGenerationState.RETIRED: frozenset(),
    JitGenerationState.FAILED: frozenset({JitGenerationState.RETIRED}),
}


def validate_generation_transition(src: JitGenerationState, dst: JitGenerationState) -> None:
    """Reject illegal state-machine jumps (e.g. publishing an unvalidated generation)."""
    if not isinstance(src, JitGenerationState) or not isinstance(dst, JitGenerationState):
        raise ValueError("expected JitGenerationState values")
    if dst not in ALLOWED_GENERATION_TRANSITIONS[src]:
        raise ValueError(f"illegal JIT generation transition: {src.value} -> {dst.value}")


class GraphPinStatus(StrEnum):
    """Explicit ACLGraph capture-pin status returned by acl_graph_elf_launcher."""

    NOT_CAPTURING = "not_capturing"
    PINNED = "pinned"
    PIN_FAILED = "pin_failed"


class JitSampleKind(StrEnum):
    """Strict separation between cold start, warm cache hit, uncompiled new-tile, and content refresh."""

    COLD_START = "cold_start"
    WARM_CACHE_HIT = "warm_cache_hit"
    NEW_TILE_COMPILE = "new_tile_compile"
    PARAM_CONTENT_REFRESH = "param_content_refresh"


@dataclass(frozen=True, slots=True)
class PhysicalSymbolMapping:
    """Deterministic mapping from logical entry + pre-compile specialization to unique physical symbol."""

    logical_entry: str
    physical_entry: str
    variant_digest: str
    template_id: str
    specialization_params: tuple[tuple[str, str], ...]
    is_mix: bool = False

    def __post_init__(self) -> None:
        _names(self.logical_entry, self.physical_entry, self.template_id)
        _bool_field("is_mix", self.is_mix)
        if not _IDENT_RE.fullmatch(self.logical_entry) or self.logical_entry.endswith(_MIX_SUFFIXES):
            raise ValueError(f"invalid logical_entry (MIX suffixes are reserved): {self.logical_entry!r}")
        if not re.fullmatch(r"[0-9a-f]{16}", self.variant_digest):
            raise ValueError(f"variant_digest must be 16 lowercase hex chars, got {self.variant_digest!r}")
        expected_physical = f"{self.logical_entry}{VARIANT_SYMBOL_SEPARATOR}{self.variant_digest}"
        if self.physical_entry != expected_physical:
            raise ValueError(
                f"physical_entry {self.physical_entry!r} does not match expected {expected_physical!r}"
            )
        if self.physical_entry.endswith(_MIX_SUFFIXES):
            raise ValueError("physical_entry must not end with MIX subentry suffixes")
        normalized = _canonical_kv_pairs(self.specialization_params)
        if normalized != self.specialization_params:
            raise ValueError("specialization_params must be sorted unique (str, str) pairs")
        expected_digest = derive_variant_digest(self.template_id, normalized)
        if self.variant_digest != expected_digest:
            raise ValueError(
                f"variant_digest {self.variant_digest!r} disagrees with pre-compile inputs ({expected_digest!r})"
            )

    @property
    def mix_aic_entry(self) -> str:
        if not self.is_mix:
            raise ValueError("mix_aic_entry is only defined for MIX kernels")
        return f"{self.physical_entry}_mix_aic"

    @property
    def mix_aiv_entry(self) -> str:
        if not self.is_mix:
            raise ValueError("mix_aiv_entry is only defined for MIX kernels")
        return f"{self.physical_entry}_mix_aiv"

    @property
    def metadata_section_names(self) -> tuple[str, ...]:
        if self.is_mix:
            return (
                f".ascend.meta.{self.physical_entry}_mix_aic",
                f".ascend.meta.{self.physical_entry}_mix_aiv",
            )
        return (f".ascend.meta.{self.physical_entry}",)


def derive_variant_digest(
    template_id: str,
    specialization_params: Mapping[str, object] | Sequence[tuple[str, str]],
) -> str:
    """Derive deterministic 16-hex digest strictly from pre-compile template identity and specialization params."""
    _names(template_id)
    pairs = _canonical_kv_pairs(specialization_params)
    parts: list[bytes] = [b"mindie.jit-variant/1", template_id.encode("utf-8")]
    for k, v in pairs:
        parts.append(k.encode("utf-8"))
        parts.append(v.encode("utf-8"))
    return _framed_sha256(parts)[:VARIANT_DIGEST_HEX_LEN]


def derive_physical_symbol(
    logical_entry: str,
    template_id: str,
    specialization_params: Mapping[str, object] | Sequence[tuple[str, str]],
    *,
    is_mix: bool = False,
) -> PhysicalSymbolMapping:
    """Map one logical kernel entry + pre-compile specialization into `<entry>_v_<variant_digest>`."""
    _names(logical_entry, template_id)
    if not _IDENT_RE.fullmatch(logical_entry) or logical_entry.endswith(_MIX_SUFFIXES):
        raise ValueError(f"invalid logical_entry (MIX suffixes are reserved): {logical_entry!r}")
    pairs = _canonical_kv_pairs(specialization_params)
    digest = derive_variant_digest(template_id, pairs)
    physical = f"{logical_entry}{VARIANT_SYMBOL_SEPARATOR}{digest}"
    return PhysicalSymbolMapping(
        logical_entry=logical_entry,
        physical_entry=physical,
        variant_digest=digest,
        template_id=template_id,
        specialization_params=pairs,
        is_mix=is_mix,
    )


def parse_physical_symbol(physical_entry: str) -> tuple[str, str] | None:
    """Parse `<logical_entry>_v_<16hex>` into `(logical_entry, variant_digest)`, or None if unversioned."""
    _names(physical_entry)
    matched = _PHYSICAL_SYMBOL_RE.fullmatch(physical_entry)
    if matched is None:
        return None
    logical, digest = matched.group(1), matched.group(2)
    if logical.endswith(_MIX_SUFFIXES):
        return None
    return logical, digest


@dataclass(frozen=True, slots=True)
class LauncherCapabilityProbe:
    """Measured target-SDK capability probe from acl_graph_elf_launcher (fails closed when absent)."""

    runtime_available: bool
    load_from_data_available: bool
    capture_get_info_available: bool
    destroy_register_callback_available: bool
    torch_npu_queue_available: bool
    launcher_abi_version: int
    graph_hot_swap_supported: bool
    reason: str

    def __post_init__(self) -> None:
        for label, flag in (
            ("runtime_available", self.runtime_available),
            ("load_from_data_available", self.load_from_data_available),
            ("capture_get_info_available", self.capture_get_info_available),
            ("destroy_register_callback_available", self.destroy_register_callback_available),
            ("torch_npu_queue_available", self.torch_npu_queue_available),
            ("graph_hot_swap_supported", self.graph_hot_swap_supported),
        ):
            _bool_field(label, flag)
        _uint(self.launcher_abi_version)
        _names(self.reason)
        required_for_graph = (
            self.runtime_available
            and self.capture_get_info_available
            and self.destroy_register_callback_available
        )
        if self.graph_hot_swap_supported and not required_for_graph:
            raise ValueError(
                "graph_hot_swap_supported cannot be True without runtime, capture_get_info, "
                "and destroy_register_callback availability"
            )


@dataclass(frozen=True, slots=True)
class JitBuildIdentity:
    """Tier-1 build cache identity wrapping `kernel/build.py:build_key` with full JIT metadata."""

    build_key: str
    sku: str
    template_version: str
    constexpr_digest: str
    purpose: JitBuildPurpose
    backend: KernelBackend
    lowering_version: str
    logical_entry: str
    physical_entry: str
    artifact_sha256: str
    abi_sha256: str

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.constexpr_digest)
        require_sha256(self.artifact_sha256)
        require_sha256(self.abi_sha256)
        if self.build_key == self.artifact_sha256:
            raise ValueError("build_key and artifact_sha256 must be distinct identities")
        canonical_sku = resolve_scaffold_sku(self.sku)
        if canonical_sku != self.sku:
            raise ValueError(f"JitBuildIdentity requires exact canonical SKU, got {self.sku!r} ({canonical_sku})")
        _names(self.template_version, self.lowering_version, self.logical_entry, self.physical_entry)
        if self.purpose not in VALID_JIT_BUILD_PURPOSES:
            raise ValueError(f"unsupported build purpose: {self.purpose!r}")
        if not isinstance(self.backend, KernelBackend):
            raise ValueError(f"unsupported backend: {self.backend!r}")

    @property
    def is_release_eligible(self) -> bool:
        return self.purpose == "release"


@dataclass(frozen=True, slots=True)
class LoadedInstanceKey:
    """Tier-2 loaded module cache key scoped strictly to process incarnation, device, context, and launcher ABI."""

    process_generation: str
    device_id: int
    context_id: str
    device_sha256: str
    physical_entry: str
    abi_sha256: str
    launcher_abi_sha256: str

    def __post_init__(self) -> None:
        _names(self.process_generation, self.context_id, self.physical_entry)
        _uint(self.device_id)
        require_sha256(self.device_sha256)
        require_sha256(self.abi_sha256)
        require_sha256(self.launcher_abi_sha256)


@dataclass(frozen=True, slots=True)
class LoadedInstanceRecord:
    """Tier-2 loaded generation record with true physical load/unload timestamps."""

    key: LoadedInstanceKey
    logical_entry: str
    build_key: str
    module_generation: int
    function_generation: int
    loaded_ns: int
    unloaded_ns: int | None = None

    def __post_init__(self) -> None:
        _names(self.logical_entry)
        require_sha256(self.build_key)
        _uint(self.module_generation, self.function_generation, positive=True)
        _uint(self.loaded_ns)
        if self.unloaded_ns is not None:
            _uint(self.unloaded_ns)
            if self.unloaded_ns <= self.loaded_ns:
                raise ValueError("unloaded_ns must be strictly greater than loaded_ns")


@dataclass(frozen=True, slots=True)
class GraphBinding:
    """Tier-3 captured ACLGraph binding covering per-port address generations, block_dim, fixed scalars & status."""

    artifact_sha256: str
    module_generation: int
    function_generation: int
    graph_generation: int
    role: Role
    phase: str
    bucket: int
    weight_layout: str
    concurrent_slot: int
    block_dim: int
    port_address_generations: tuple[tuple[str, int], ...]
    fixed_scalars: tuple[tuple[str, str], ...]
    status_buffer_port: str
    status_address_generation: int
    workspace_bytes: int
    model_id: int | None = None
    pin_status: GraphPinStatus = GraphPinStatus.NOT_CAPTURING

    def __post_init__(self) -> None:
        require_sha256(self.artifact_sha256)
        _uint(
            self.module_generation,
            self.function_generation,
            self.graph_generation,
            self.block_dim,
            self.status_address_generation,
            positive=True,
        )
        _uint(self.bucket, self.concurrent_slot, self.workspace_bytes)
        if not isinstance(self.role, Role) or self.phase not in _VALID_PHASES:
            raise ValueError("invalid role or phase in GraphBinding")
        _names(self.weight_layout, self.status_buffer_port)
        if not self.port_address_generations:
            raise ValueError("GraphBinding requires at least one port address generation")
        seen_ports: set[str] = set()
        for port_name, gen in self.port_address_generations:
            _names(port_name)
            _uint(gen, positive=True)
            if port_name in seen_ports:
                raise ValueError(f"duplicate port in GraphBinding: {port_name!r}")
            seen_ports.add(port_name)
        seen_scalars: set[str] = set()
        for scalar_name, scalar_val in self.fixed_scalars:
            _names(scalar_name)
            if type(scalar_val) is not str or "\x00" in scalar_val:
                raise ValueError(f"invalid fixed scalar value for {scalar_name!r}")
            if scalar_name in seen_scalars:
                raise ValueError(f"duplicate fixed scalar in GraphBinding: {scalar_name!r}")
            seen_scalars.add(scalar_name)
        if self.model_id is not None:
            _uint(self.model_id)
        if not isinstance(self.pin_status, GraphPinStatus):
            raise ValueError("pin_status must be a GraphPinStatus enum")

    def cache_key(self) -> tuple[object, ...]:
        """Return deterministic immutable cache key for Tier-3 captured graph lookup."""
        return (
            self.artifact_sha256,
            self.module_generation,
            self.function_generation,
            self.role.value,
            self.phase,
            self.bucket,
            self.weight_layout,
            self.concurrent_slot,
            self.block_dim,
            tuple(sorted(self.port_address_generations)),
            tuple(sorted(self.fixed_scalars)),
            self.status_buffer_port,
            self.status_address_generation,
            self.workspace_bytes,
        )

    def matches_live_inputs(
        self,
        *,
        port_address_generations: Mapping[str, int],
        fixed_scalars: Mapping[str, str],
        block_dim: int,
        status_address_generation: int,
    ) -> bool:
        """Check whether live replay arguments satisfy every frozen contract of this captured graph."""
        return (
            self.block_dim == block_dim
            and self.status_address_generation == status_address_generation
            and dict(self.port_address_generations) == dict(port_address_generations)
            and dict(self.fixed_scalars) == dict(fixed_scalars)
        )


@dataclass(frozen=True, slots=True)
class ActiveSelectionKey:
    """Tier-4 active selection slot address."""

    worker_id: str
    region: str
    role: Role
    phase: str
    bucket: int
    concurrent_slot: int

    def __post_init__(self) -> None:
        _names(self.worker_id, self.region)
        if not isinstance(self.role, Role) or self.phase not in _VALID_PHASES:
            raise ValueError("invalid role or phase in ActiveSelectionKey")
        _uint(self.bucket, self.concurrent_slot)


@dataclass(frozen=True, slots=True)
class ActiveSelection:
    """Tier-4 immutable step-snapshot binding published via CAS at step boundaries."""

    key: ActiveSelectionKey
    epoch: int
    effective_step: int
    candidate_id: str
    logical_entry: str
    physical_entry: str
    build_key: str
    artifact_sha256: str
    module_generation: int
    function_generation: int
    graph_generation: int | None
    graph_binding: GraphBinding | None

    def __post_init__(self) -> None:
        _uint(self.epoch, self.effective_step)
        _names(self.candidate_id, self.logical_entry, self.physical_entry)
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)
        _uint(self.module_generation, self.function_generation, positive=True)
        if self.graph_generation is not None:
            _uint(self.graph_generation, positive=True)
        if self.graph_binding is not None:
            if self.graph_generation != self.graph_binding.graph_generation:
                raise ValueError("graph_generation must match graph_binding.graph_generation")
            if self.graph_binding.module_generation != self.module_generation:
                raise ValueError("graph_binding.module_generation must match ActiveSelection.module_generation")
            if self.graph_binding.pin_status is GraphPinStatus.PIN_FAILED:
                raise ValueError("cannot construct ActiveSelection with PIN_FAILED GraphBinding")


@dataclass(frozen=True, slots=True)
class MultiRankCommitProposal:
    """Per-rank readiness proposal collected before coordinated multi-rank effective-step swap."""

    rank: int
    ready: bool
    plan_sha256: str
    logical_variant: str
    expected_shard_id: str
    local_module_generation: int
    group_epoch: int
    effective_step: int
    timed_out: bool = False
    uncertain: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        _uint(self.rank, self.group_epoch, self.effective_step)
        _bool_field("ready", self.ready)
        _bool_field("timed_out", self.timed_out)
        _bool_field("uncertain", self.uncertain)
        require_sha256(self.plan_sha256)
        _names(self.logical_variant, self.expected_shard_id)
        _uint(self.local_module_generation)
        if self.error is not None:
            _names(self.error)


@dataclass(frozen=True, slots=True)
class MultiRankCommitDecision:
    """Group-wide coordinated publish decision; never allows partial-rank silent fallback."""

    committed: bool
    group_frozen: bool
    effective_step: int | None
    epoch: int
    plan_sha256: str
    participating_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    mismatched_ranks: tuple[int, ...]
    timed_out_ranks: tuple[int, ...]
    uncertain_ranks: tuple[int, ...]
    reason: str

    def __post_init__(self) -> None:
        _bool_field("committed", self.committed)
        _bool_field("group_frozen", self.group_frozen)
        _uint(self.epoch)
        require_sha256(self.plan_sha256)
        _names(self.reason)
        if self.effective_step is not None:
            _uint(self.effective_step)
        if self.committed and (
            self.missing_ranks or self.mismatched_ranks or self.timed_out_ranks or self.uncertain_ranks
            or self.effective_step is None or self.group_frozen
        ):
            raise ValueError("committed MultiRankCommitDecision cannot have missing/mismatched/uncertain ranks")


@dataclass(frozen=True, slots=True)
class PendingDeviceLoad:
    """Unclosed active load event buffered while a JIT generation is resident or draining."""

    worker: Worker
    logical_entry: str
    physical_entry: str
    device_sha256: str
    abi_sha256: str
    module_generation: int
    function_generation: int
    load_rc: int
    lookup_rc: int
    loaded_ns: int

    def __post_init__(self) -> None:
        _names(self.logical_entry, self.physical_entry)
        require_sha256(self.device_sha256)
        require_sha256(self.abi_sha256)
        _uint(self.module_generation, self.function_generation, positive=True)
        _uint(self.loaded_ns)
        if type(self.load_rc) is not int or type(self.lookup_rc) is not int:
            raise ValueError("explicit integer ACL load/lookup return codes required")

    def close(self, unloaded_ns: int) -> DeviceLoad:
        """Close this buffered event at its true physical unload timestamp into a canonical DeviceLoad."""
        _uint(unloaded_ns)
        if unloaded_ns <= self.loaded_ns:
            raise ValueError(
                f"true unload timestamp ({unloaded_ns}) must be strictly after loaded_ns ({self.loaded_ns})"
            )
        return DeviceLoad(
            worker=self.worker,
            entry=self.physical_entry,
            device_sha256=self.device_sha256,
            abi_sha256=self.abi_sha256,
            module_generation=self.module_generation,
            function_generation=self.function_generation,
            load_rc=self.load_rc,
            lookup_rc=self.lookup_rc,
            loaded_ns=self.loaded_ns,
            unloaded_ns=unloaded_ns,
        )


@dataclass(frozen=True, slots=True)
class WindowedLoadSnapshot:
    """Distinct observation-cutoff snapshot for long-lived serving (never fabricates future unloaded_ns)."""

    observation_cutoff_ns: int
    closed_loads: tuple[DeviceLoad, ...]
    open_loads: tuple[PendingDeviceLoad, ...]
    schema: str = JIT_WINDOW_LOAD_SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != JIT_WINDOW_LOAD_SNAPSHOT_SCHEMA:
            raise ValueError(f"unsupported schema: {self.schema!r}")
        _uint(self.observation_cutoff_ns, positive=True)
        for closed in self.closed_loads:
            if closed.unloaded_ns > self.observation_cutoff_ns:
                raise ValueError("closed_loads entry cannot have unloaded_ns beyond observation_cutoff_ns")
        for pending in self.open_loads:
            if pending.loaded_ns > self.observation_cutoff_ns:
                raise ValueError("open_loads entry cannot have loaded_ns beyond observation_cutoff_ns")


@dataclass(frozen=True, slots=True)
class TaskImageAttribution:
    """Reverse attribution mapping one observed device task back to the exact physical image and logical variant."""

    source_row_index: int
    device_id: int
    stream_id: int
    task_id: int
    start_ns: int
    duration_ns: int
    logical_entry: str
    physical_entry: str
    variant_digest: str | None
    build_key: str
    device_sha256: str
    module_generation: int
    function_generation: int
    graph_generation: int | None
    step: int

    def __post_init__(self) -> None:
        _uint(self.source_row_index, self.duration_ns, self.module_generation, self.function_generation, positive=True)
        _uint(self.device_id, self.stream_id, self.task_id, self.start_ns, self.step)
        _names(self.logical_entry, self.physical_entry)
        require_sha256(self.build_key)
        require_sha256(self.device_sha256)
        if self.variant_digest is not None and not re.fullmatch(r"[0-9a-f]{16}", self.variant_digest):
            raise ValueError("variant_digest must be 16 lowercase hex chars when present")
        if self.graph_generation is not None:
            _uint(self.graph_generation, positive=True)


@dataclass(frozen=True, slots=True)
class DualResidencyHbmEstimate:
    """Dual-residency HBM peak check before loading candidate B while active A and retained gens stay resident."""

    hbm_budget_bytes: int
    current_used_bytes: int
    active_a_bytes: int
    candidate_b_bytes: int
    baseline_weights_bytes: int
    graph_pool_bytes: int
    workspace_bytes: int
    shadow_state_bytes: int
    capture_temp_bytes: int
    strategy: HbmSwapStrategy
    retained_resident_bytes: int = 0

    def __post_init__(self) -> None:
        _uint(self.hbm_budget_bytes, positive=True)
        _uint(
            self.current_used_bytes,
            self.active_a_bytes,
            self.candidate_b_bytes,
            self.baseline_weights_bytes,
            self.graph_pool_bytes,
            self.workspace_bytes,
            self.shadow_state_bytes,
            self.capture_temp_bytes,
            self.retained_resident_bytes,
        )
        if self.strategy not in VALID_HBM_SWAP_STRATEGIES:
            raise ValueError(f"unsupported HBM swap strategy: {self.strategy!r}")
        if self.strategy == "dual_resident" and not self.fits:
            raise ValueError("dual_resident strategy cannot be selected when peak_bytes exceeds hbm_budget_bytes")

    @property
    def peak_bytes(self) -> int:
        return (
            self.current_used_bytes
            + self.active_a_bytes
            + self.retained_resident_bytes
            + self.candidate_b_bytes
            + self.baseline_weights_bytes
            + self.graph_pool_bytes
            + self.workspace_bytes
            + self.shadow_state_bytes
            + self.capture_temp_bytes
        )

    @property
    def fits(self) -> bool:
        return self.peak_bytes <= self.hbm_budget_bytes


@dataclass(frozen=True, slots=True)
class ShadowValidationCaseResult:
    """Outcome of one isolated shadow-copy validation case (alternating inputs/strides/poison/stale checks)."""

    case_id: str
    passed: bool
    stride_pattern: str
    poison_cleared: bool
    stale_output_detected: bool
    eager_vs_ref_max_abs_err: float
    graph_vs_ref_max_abs_err: float | None
    status_error_bits: int
    reason: str

    def __post_init__(self) -> None:
        _names(self.case_id, self.stride_pattern, self.reason)
        _bool_field("passed", self.passed)
        _bool_field("poison_cleared", self.poison_cleared)
        _bool_field("stale_output_detected", self.stale_output_detected)
        _finite_float("eager_vs_ref_max_abs_err", self.eager_vs_ref_max_abs_err, nonnegative=True)
        if self.graph_vs_ref_max_abs_err is not None:
            _finite_float("graph_vs_ref_max_abs_err", self.graph_vs_ref_max_abs_err, nonnegative=True)
        _uint(self.status_error_bits)
        if self.passed and (not self.poison_cleared or self.stale_output_detected or self.status_error_bits != 0):
            raise ValueError("shadow validation case cannot pass with uncleared poison, stale output, or status errors")


@dataclass(frozen=True, slots=True)
class ShadowValidationReport:
    """Aggregate shadow-copy validation verdict required before any generation can reach READY."""

    passed: bool
    eager_fallback_detected: bool
    poison_cleared: bool
    stale_output_detected: bool
    aliasing_violation: bool
    status_buffer_generation_matched: bool
    status_error_bits: int
    max_abs_error: float
    cases: tuple[ShadowValidationCaseResult, ...]
    failure_reason: str | None = None
    launch_geometry_matched: bool = True

    def __post_init__(self) -> None:
        for label, flag in (
            ("passed", self.passed),
            ("eager_fallback_detected", self.eager_fallback_detected),
            ("poison_cleared", self.poison_cleared),
            ("stale_output_detected", self.stale_output_detected),
            ("aliasing_violation", self.aliasing_violation),
            ("status_buffer_generation_matched", self.status_buffer_generation_matched),
            ("launch_geometry_matched", self.launch_geometry_matched),
        ):
            _bool_field(label, flag)
        _uint(self.status_error_bits)
        _finite_float("max_abs_error", self.max_abs_error, nonnegative=True)
        if not self.cases:
            raise ValueError("ShadowValidationReport requires at least one validation case")
        if self.failure_reason is not None:
            _names(self.failure_reason)
        if self.passed and (
            self.eager_fallback_detected
            or not self.poison_cleared
            or self.stale_output_detected
            or self.aliasing_violation
            or not self.status_buffer_generation_matched
            or not self.launch_geometry_matched
            or self.status_error_bits != 0
            or not all(c.passed for c in self.cases)
            or self.failure_reason is not None
        ):
            raise ValueError("ShadowValidationReport.passed=True contradicts recorded validation failure flags")


@dataclass(frozen=True, slots=True)
class PairedAbBaMeasurement:
    """Balanced paired AB/BA arm observations on matched frozen inputs with independent device/host timing."""

    case_id: str
    order_ab_baseline_ms: float
    order_ab_candidate_ms: float
    order_ba_candidate_ms: float
    order_ba_baseline_ms: float
    baseline_handle_generation: int
    candidate_handle_generation: int
    pair_valid: bool
    order_ab_baseline_device_ms: float | None = None
    order_ab_candidate_device_ms: float | None = None
    order_ba_candidate_device_ms: float | None = None
    order_ba_baseline_device_ms: float | None = None
    order_ab_baseline_host_ms: float | None = None
    order_ab_candidate_host_ms: float | None = None
    order_ba_candidate_host_ms: float | None = None
    order_ba_baseline_host_ms: float | None = None
    profiler_instrumented: bool = False

    def __post_init__(self) -> None:
        _names(self.case_id)
        for label, value in (
            ("order_ab_baseline_ms", self.order_ab_baseline_ms),
            ("order_ab_candidate_ms", self.order_ab_candidate_ms),
            ("order_ba_candidate_ms", self.order_ba_candidate_ms),
            ("order_ba_baseline_ms", self.order_ba_baseline_ms),
        ):
            _finite_float(label, value, nonnegative=True)
        for label, opt_val in (
            ("order_ab_baseline_device_ms", self.order_ab_baseline_device_ms),
            ("order_ab_candidate_device_ms", self.order_ab_candidate_device_ms),
            ("order_ba_candidate_device_ms", self.order_ba_candidate_device_ms),
            ("order_ba_baseline_device_ms", self.order_ba_baseline_device_ms),
            ("order_ab_baseline_host_ms", self.order_ab_baseline_host_ms),
            ("order_ab_candidate_host_ms", self.order_ab_candidate_host_ms),
            ("order_ba_candidate_host_ms", self.order_ba_candidate_host_ms),
            ("order_ba_baseline_host_ms", self.order_ba_baseline_host_ms),
        ):
            if opt_val is not None:
                _finite_float(label, opt_val, nonnegative=True)
        _uint(self.baseline_handle_generation, self.candidate_handle_generation, positive=True)
        _bool_field("pair_valid", self.pair_valid)
        _bool_field("profiler_instrumented", self.profiler_instrumented)


@dataclass(frozen=True, slots=True)
class JitLatencyBreakdown:
    """Iteration latency breakdown strictly separating cold start, warm cache hit, and uncompiled new-tile compile."""

    sample_kind: JitSampleKind
    dep_check_ms: float
    compile_link_ms: float
    load_ms: float
    warm_ms: float
    recapture_ms: float
    validate_ms: float
    first_abba_ms: float
    total_wall_ms: float
    cold_start_ms: float | None = None
    warm_cache_hit_ms: float | None = None
    new_tile_compile_ms: float | None = None
    param_content_refresh_ms: float | None = None
    optimization_target_ms: float = JIT_OPTIMIZATION_TARGET_MS
    warm_new_tile_p95_threshold_ms: float = JIT_WARM_NEW_TILE_P95_THRESHOLD_MS

    def __post_init__(self) -> None:
        if not isinstance(self.sample_kind, JitSampleKind):
            raise ValueError("sample_kind must be a JitSampleKind enum")
        for label, value in (
            ("dep_check_ms", self.dep_check_ms),
            ("compile_link_ms", self.compile_link_ms),
            ("load_ms", self.load_ms),
            ("warm_ms", self.warm_ms),
            ("recapture_ms", self.recapture_ms),
            ("validate_ms", self.validate_ms),
            ("first_abba_ms", self.first_abba_ms),
            ("total_wall_ms", self.total_wall_ms),
        ):
            _finite_float(label, value, nonnegative=True)
        _finite_float("optimization_target_ms", self.optimization_target_ms, positive=True)
        _finite_float("warm_new_tile_p95_threshold_ms", self.warm_new_tile_p95_threshold_ms, positive=True)

        buckets = {
            JitSampleKind.COLD_START: self.cold_start_ms,
            JitSampleKind.WARM_CACHE_HIT: self.warm_cache_hit_ms,
            JitSampleKind.NEW_TILE_COMPILE: self.new_tile_compile_ms,
            JitSampleKind.PARAM_CONTENT_REFRESH: self.param_content_refresh_ms,
        }
        for kind, val in buckets.items():
            if kind is self.sample_kind:
                if val is None:
                    raise ValueError(f"{kind.value} sample must populate its dedicated timing bucket")
                _finite_float(f"{kind.value}_ms", val, nonnegative=True)
            elif val is not None:
                raise ValueError(
                    f"strict separation violation: {self.sample_kind.value} sample must not populate {kind.value}_ms"
                )
        if self.sample_kind is JitSampleKind.NEW_TILE_COMPILE and self.compile_link_ms <= 0.0:
            raise ValueError(
                "new_tile_compile sample requires compile_link_ms > 0.0 (cache hits cannot satisfy new-tile compile)"
            )
        if self.sample_kind is JitSampleKind.WARM_CACHE_HIT and self.compile_link_ms > 0.0:
            raise ValueError("warm_cache_hit sample must have compile_link_ms == 0.0")


@dataclass(frozen=True, slots=True)
class JitBenchmarkSummary:
    """Aggregated p50/p95/max latency statistics for one strictly isolated sample kind."""

    sample_kind: JitSampleKind
    sample_count: int
    valid_count: int
    failed_count: int
    timeout_count: int
    cache_hit_rate: float
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None
    meets_10s_target: bool | None
    meets_15s_p95_threshold: bool | None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_kind, JitSampleKind):
            raise ValueError("sample_kind must be a JitSampleKind enum")
        _uint(self.sample_count, self.valid_count, self.failed_count, self.timeout_count)
        if self.valid_count + self.failed_count + self.timeout_count != self.sample_count:
            raise ValueError("sample_count must equal valid_count + failed_count + timeout_count")
        _finite_float("cache_hit_rate", self.cache_hit_rate, nonnegative=True)
        if self.cache_hit_rate > 1.0:
            raise ValueError("cache_hit_rate cannot exceed 1.0")
        for label, val in (("p50_ms", self.p50_ms), ("p95_ms", self.p95_ms), ("max_ms", self.max_ms)):
            if val is not None:
                _finite_float(label, val, nonnegative=True)
        if self.sample_kind is not JitSampleKind.NEW_TILE_COMPILE and self.meets_15s_p95_threshold is not None:
            raise ValueError("15s warm new-tile p95 threshold applies strictly to NEW_TILE_COMPILE samples")


@dataclass(frozen=True, slots=True)
class JitCandidateSpec:
    """Declarative candidate specification inside a `mindie.jit-session-plan/1` plan."""

    candidate_id: str
    logical_entry: str
    template_id: str
    specialization_params: tuple[tuple[str, str], ...]
    source_path: str
    abi_path: str
    sku: str
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    purpose: JitBuildPurpose = "release"
    is_mix: bool = False
    block_dim: int = 1
    estimated_hbm_bytes: int | None = None
    workspace_bytes: int = 0
    defines: tuple[str, ...] = ()
    includes: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    expect_validation_failure: bool = False
    expected_failure_reason: str | None = None
    tile_candidate_id: str | None = None
    resource_plan_path: str | None = None

    def __post_init__(self) -> None:
        _names(self.candidate_id, self.logical_entry, self.template_id, self.source_path, self.abi_path)
        canonical_sku = resolve_scaffold_sku(self.sku)
        if canonical_sku != self.sku:
            raise ValueError(f"JitCandidateSpec requires exact canonical SKU, got {self.sku!r} ({canonical_sku})")
        if not isinstance(self.backend, KernelBackend):
            raise ValueError(f"unsupported backend: {self.backend!r}")
        if self.purpose not in VALID_JIT_BUILD_PURPOSES:
            raise ValueError(f"unsupported build purpose: {self.purpose!r}")
        _bool_field("is_mix", self.is_mix)
        _bool_field("expect_validation_failure", self.expect_validation_failure)
        if self.expected_failure_reason is not None:
            _names(self.expected_failure_reason)
            if not self.expect_validation_failure:
                raise ValueError("expected_failure_reason requires expect_validation_failure=True")
        if self.tile_candidate_id is not None:
            _names(self.tile_candidate_id)
        if self.resource_plan_path is not None:
            _names(self.resource_plan_path)
        _uint(self.block_dim, positive=True)
        if self.estimated_hbm_bytes is not None:
            _uint(self.estimated_hbm_bytes)
        _uint(self.workspace_bytes)
        normalized = _canonical_kv_pairs(self.specialization_params)
        if normalized != self.specialization_params:
            raise ValueError("specialization_params must be sorted unique (str, str) pairs")
        # Validate logical_entry and physical symbol derivation early.
        derive_physical_symbol(self.logical_entry, self.template_id, normalized, is_mix=self.is_mix)
        for group in (self.defines, self.includes, self.flags):
            if any(type(item) is not str or not item.strip() or "\x00" in item for item in group):
                raise ValueError("defines, includes, and flags must contain nonempty strings without NUL")

    @property
    def symbol_mapping(self) -> PhysicalSymbolMapping:
        return derive_physical_symbol(
            self.logical_entry,
            self.template_id,
            self.specialization_params,
            is_mix=self.is_mix,
        )

    @property
    def constexpr_digest(self) -> str:
        parts: list[bytes] = [b"mindie.jit-constexpr/1", self.template_id.encode("utf-8")]
        for k, v in self.specialization_params:
            parts.append(k.encode("utf-8"))
            parts.append(v.encode("utf-8"))
        return _framed_sha256(parts)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "candidate_id": self.candidate_id,
            "logical_entry": self.logical_entry,
            "template_id": self.template_id,
            "specialization_params": [[k, v] for k, v in self.specialization_params],
            "source_path": self.source_path,
            "abi_path": self.abi_path,
            "sku": self.sku,
            "backend": self.backend.value,
            "purpose": self.purpose,
            "is_mix": self.is_mix,
            "block_dim": self.block_dim,
            "estimated_hbm_bytes": self.estimated_hbm_bytes,
            "workspace_bytes": self.workspace_bytes,
            "defines": list(self.defines),
            "includes": list(self.includes),
            "flags": list(self.flags),
            "expect_validation_failure": self.expect_validation_failure,
        }
        if self.expected_failure_reason is not None:
            out["expected_failure_reason"] = self.expected_failure_reason
        if self.tile_candidate_id is not None:
            out["tile_candidate_id"] = self.tile_candidate_id
        if self.resource_plan_path is not None:
            out["resource_plan_path"] = self.resource_plan_path
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> JitCandidateSpec:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate entry must be a JSON object")
        allowed = {
            "candidate_id", "logical_entry", "template_id", "specialization_params",
            "source_path", "abi_path", "sku", "backend", "purpose", "is_mix",
            "block_dim", "estimated_hbm_bytes", "workspace_bytes", "defines",
            "includes", "flags", "expect_validation_failure", "expected_failure_reason",
            "tile_candidate_id", "resource_plan_path",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unexpected candidate field(s): {unknown}")
        required = ("candidate_id", "logical_entry", "template_id", "specialization_params",
                    "source_path", "abi_path", "sku")
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"missing required candidate field(s): {missing}")

        raw_params = raw["specialization_params"]
        match raw_params:
            case Mapping():
                spec_params = _canonical_kv_pairs(raw_params)
            case list() | tuple():
                pairs: list[tuple[str, str]] = []
                for item in raw_params:
                    if not isinstance(item, (list, tuple)) or len(item) != 2:
                        raise ValueError("specialization_params entries must be [key, value] pairs")
                    pairs.append((str(item[0]), str(item[1])))
                spec_params = _canonical_kv_pairs(pairs)
            case _:
                raise ValueError("specialization_params must be a mapping or list of [key, value] pairs")

        backend_raw = _optional_field(raw, "backend", KernelBackend.DIRECT_ELF.value)
        purpose = _parse_build_purpose(_optional_field(raw, "purpose", "release"))

        def _opt_str_tuple(key: str) -> tuple[str, ...]:
            if key not in raw:
                return ()
            val = raw[key]
            if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
                raise ValueError(f"candidate.{key} must be a list of strings")
            out: list[str] = []
            for entry in val:
                if type(entry) is not str:
                    raise ValueError(f"candidate.{key} entries must be strings")
                out.append(entry)
            return tuple(out)

        is_mix_raw = _optional_field(raw, "is_mix", False)
        block_dim_raw = _optional_field(raw, "block_dim", 1)
        est_hbm_raw = _optional_field(raw, "estimated_hbm_bytes", None)
        ws_bytes_raw = _optional_field(raw, "workspace_bytes", 0)
        expect_fail_raw = _optional_field(raw, "expect_validation_failure", False)
        expect_reason_raw = _optional_field(raw, "expected_failure_reason", None)
        tile_cand_raw = _optional_field(raw, "tile_candidate_id", None)
        rplan_path_raw = _optional_field(raw, "resource_plan_path", None)
        if type(is_mix_raw) is not bool or type(expect_fail_raw) is not bool:
            raise ValueError("is_mix and expect_validation_failure must be booleans")
        if expect_reason_raw is not None and type(expect_reason_raw) is not str:
            raise ValueError("expected_failure_reason must be a string when provided")
        if tile_cand_raw is not None and type(tile_cand_raw) is not str:
            raise ValueError("tile_candidate_id must be a string when provided")
        if rplan_path_raw is not None and type(rplan_path_raw) is not str:
            raise ValueError("resource_plan_path must be a string when provided")
        if type(block_dim_raw) is not int or type(ws_bytes_raw) is not int:
            raise ValueError("block_dim and workspace_bytes must be integers")
        if est_hbm_raw is not None and type(est_hbm_raw) is not int:
            raise ValueError("estimated_hbm_bytes must be an integer or null")
        return cls(
            candidate_id=str(raw["candidate_id"]),
            logical_entry=str(raw["logical_entry"]),
            template_id=str(raw["template_id"]),
            specialization_params=spec_params,
            source_path=str(raw["source_path"]),
            abi_path=str(raw["abi_path"]),
            sku=str(raw["sku"]),
            backend=KernelBackend(str(backend_raw)),
            purpose=purpose,
            is_mix=is_mix_raw,
            block_dim=block_dim_raw,
            estimated_hbm_bytes=est_hbm_raw,
            workspace_bytes=ws_bytes_raw,
            defines=_opt_str_tuple("defines"),
            includes=_opt_str_tuple("includes"),
            flags=_opt_str_tuple("flags"),
            expect_validation_failure=expect_fail_raw,
            expected_failure_reason=expect_reason_raw,
            tile_candidate_id=tile_cand_raw,
            resource_plan_path=rplan_path_raw,
        )


@dataclass(frozen=True, slots=True)
class JitSessionPlan:
    """Bounded single-worker in-process JIT hot-swap experiment plan (`mindie kernel jit --plan P`)."""

    session_id: str
    sku: str
    worker_id: str
    device_id: int
    role: Role
    phase: str
    region: str
    bucket: int
    hbm_budget_bytes: int
    cache_root: str
    sdk: str
    candidates: tuple[JitCandidateSpec, ...]
    sequence: tuple[str, ...]
    reuse_resident_baseline: bool = False
    require_graph_pin_support: bool = True
    max_session_seconds: float = 85.0
    baseline_hbm_used_bytes: int | None = None
    graph_pool_bytes_per_gen: int | None = None
    shadow_state_bytes: int | None = None
    capture_temp_bytes: int | None = None
    verify_rollback: bool = False
    schema: str = JIT_SESSION_PLAN_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != JIT_SESSION_PLAN_SCHEMA:
            raise ValueError(f"unsupported JIT session plan schema; expected {JIT_SESSION_PLAN_SCHEMA!r}")
        _names(self.session_id, self.worker_id, self.region, self.cache_root, self.sdk)
        canonical_sku = resolve_scaffold_sku(self.sku)
        if canonical_sku != self.sku:
            raise ValueError(f"JitSessionPlan requires exact canonical SKU, got {self.sku!r} ({canonical_sku})")
        _uint(self.device_id, self.bucket)
        for opt_bytes in (
            self.baseline_hbm_used_bytes,
            self.graph_pool_bytes_per_gen,
            self.shadow_state_bytes,
            self.capture_temp_bytes,
        ):
            if opt_bytes is not None:
                _uint(opt_bytes)
        _uint(self.hbm_budget_bytes, positive=True)
        if not isinstance(self.role, Role) or self.phase not in _VALID_PHASES:
            raise ValueError("invalid role or phase in JitSessionPlan")
        _bool_field("reuse_resident_baseline", self.reuse_resident_baseline)
        _bool_field("require_graph_pin_support", self.require_graph_pin_support)
        _bool_field("verify_rollback", self.verify_rollback)
        _finite_float("max_session_seconds", self.max_session_seconds, positive=True)
        if not self.candidates:
            raise ValueError("JitSessionPlan requires at least one candidate")
        cand_ids = [c.candidate_id for c in self.candidates]
        if len(cand_ids) != len(set(cand_ids)):
            raise ValueError("duplicate candidate_id in JitSessionPlan")
        for cand in self.candidates:
            if cand.sku != self.sku:
                raise ValueError(
                    f"candidate {cand.candidate_id!r} SKU {cand.sku!r} mismatches session SKU {self.sku!r}"
                )
        if not self.sequence:
            raise ValueError("JitSessionPlan requires a non-empty swap sequence")
        known_ids = set(cand_ids)
        unknown_seq = [cid for cid in self.sequence if cid not in known_ids]
        if unknown_seq:
            raise ValueError(f"sequence references unknown candidate_id(s): {unknown_seq}")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema": self.schema,
            "session_id": self.session_id,
            "sku": self.sku,
            "worker_id": self.worker_id,
            "device_id": self.device_id,
            "role": self.role.value,
            "phase": self.phase,
            "region": self.region,
            "bucket": self.bucket,
            "hbm_budget_bytes": self.hbm_budget_bytes,
            "cache_root": self.cache_root,
            "sdk": self.sdk,
            "candidates": [c.to_dict() for c in self.candidates],
            "sequence": list(self.sequence),
            "reuse_resident_baseline": self.reuse_resident_baseline,
            "require_graph_pin_support": self.require_graph_pin_support,
            "max_session_seconds": self.max_session_seconds,
            "baseline_hbm_used_bytes": self.baseline_hbm_used_bytes,
            "graph_pool_bytes_per_gen": self.graph_pool_bytes_per_gen,
            "shadow_state_bytes": self.shadow_state_bytes,
            "capture_temp_bytes": self.capture_temp_bytes,
        }
        if self.verify_rollback:
            out["verify_rollback"] = True
        return out

    @property
    def plan_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> JitSessionPlan:
        if not isinstance(raw, Mapping):
            raise ValueError("JIT session plan must be a JSON object")
        allowed = {
            "schema", "session_id", "sku", "worker_id", "device_id", "role", "phase",
            "region", "bucket", "hbm_budget_bytes", "cache_root", "sdk", "candidates",
            "sequence", "reuse_resident_baseline", "require_graph_pin_support", "max_session_seconds",
            "baseline_hbm_used_bytes", "graph_pool_bytes_per_gen", "shadow_state_bytes", "capture_temp_bytes",
            "verify_rollback",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unexpected JIT session plan field(s): {unknown}")
        required = (
            "schema", "session_id", "sku", "worker_id", "device_id", "role", "phase",
            "region", "bucket", "hbm_budget_bytes", "cache_root", "sdk", "candidates", "sequence",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"missing required JIT session plan field(s): {missing}")

        cands_raw = raw["candidates"]
        if isinstance(cands_raw, (str, bytes)) or not isinstance(cands_raw, Sequence):
            raise ValueError("candidates must be a list of candidate objects")
        candidates = tuple(JitCandidateSpec.from_mapping(item) for item in cands_raw)

        seq_raw = raw["sequence"]
        if isinstance(seq_raw, (str, bytes)) or not isinstance(seq_raw, Sequence):
            raise ValueError("sequence must be a list of candidate IDs")
        sequence = tuple(str(item) for item in seq_raw)

        device_id_raw = raw["device_id"]
        bucket_raw = raw["bucket"]
        hbm_budget_raw = raw["hbm_budget_bytes"]
        reuse = _optional_field(raw, "reuse_resident_baseline", False)
        req_pin = _optional_field(raw, "require_graph_pin_support", True)
        verify_rb = _optional_field(raw, "verify_rollback", False)
        max_s = _optional_field(raw, "max_session_seconds", 85.0)
        def _opt_int(key: str) -> int | None:
            val = _optional_field(raw, key, None)
            if val is None:
                return None
            if type(val) is not int:
                raise ValueError("HBM cost estimate fields must be integers or null")
            return val

        base_hbm_raw = _opt_int("baseline_hbm_used_bytes")
        gpool_raw = _opt_int("graph_pool_bytes_per_gen")
        shadow_raw = _opt_int("shadow_state_bytes")
        cap_tmp_raw = _opt_int("capture_temp_bytes")
        if type(device_id_raw) is not int or type(bucket_raw) is not int or type(hbm_budget_raw) is not int:
            raise ValueError("device_id, bucket, and hbm_budget_bytes must be integers")
        if type(reuse) is not bool or type(req_pin) is not bool or type(verify_rb) is not bool:
            raise ValueError("reuse_resident_baseline, require_graph_pin_support, and verify_rollback must be booleans")
        if not isinstance(max_s, (int, float)) or isinstance(max_s, bool):
            raise ValueError("max_session_seconds must be a finite number")

        return cls(
            schema=str(raw["schema"]),
            session_id=str(raw["session_id"]),
            sku=str(raw["sku"]),
            worker_id=str(raw["worker_id"]),
            device_id=device_id_raw,
            role=Role(str(raw["role"])),
            phase=str(raw["phase"]),
            region=str(raw["region"]),
            bucket=bucket_raw,
            hbm_budget_bytes=hbm_budget_raw,
            cache_root=str(raw["cache_root"]),
            sdk=str(raw["sdk"]),
            candidates=candidates,
            sequence=sequence,
            reuse_resident_baseline=reuse,
            require_graph_pin_support=req_pin,
            max_session_seconds=float(max_s),
            baseline_hbm_used_bytes=base_hbm_raw,
            graph_pool_bytes_per_gen=gpool_raw,
            shadow_state_bytes=shadow_raw,
            capture_temp_bytes=cap_tmp_raw,
            verify_rollback=verify_rb,
        )


@dataclass(frozen=True, slots=True)
class JitSwapResult:
    """Complete result of attempting to prepare, validate, and publish one JIT generation."""

    candidate_id: str
    logical_entry: str
    physical_entry: str
    variant_digest: str
    build_key: str
    artifact_sha256: str
    purpose: JitBuildPurpose
    module_generation: int | None
    function_generation: int | None
    graph_generation: int | None
    pin_status: GraphPinStatus
    final_state: JitGenerationState
    state_history: tuple[JitGenerationState, ...]
    published: bool
    rolled_back: bool
    baseline_intact: bool
    admitted_to_benefit_ledger: bool
    validation: ShadowValidationReport | None = None
    hbm_check: DualResidencyHbmEstimate | None = None
    latency: JitLatencyBreakdown | None = None
    paired_abba: PairedAbBaMeasurement | None = None
    error_code: str | None = None
    error_message: str | None = None
    resource_check: PostCompileResourceCheck | None = None

    def __post_init__(self) -> None:
        _names(self.candidate_id, self.logical_entry, self.physical_entry)
        if not re.fullmatch(r"[0-9a-f]{16}", self.variant_digest):
            raise ValueError("variant_digest must be 16 lowercase hex chars")
        if self.build_key:
            require_sha256(self.build_key)
        if self.artifact_sha256:
            require_sha256(self.artifact_sha256)
        if self.purpose not in VALID_JIT_BUILD_PURPOSES:
            raise ValueError(f"unsupported build purpose: {self.purpose!r}")
        for val in (self.module_generation, self.function_generation, self.graph_generation):
            if val is not None:
                _uint(val, positive=True)
        if not isinstance(self.pin_status, GraphPinStatus):
            raise ValueError("pin_status must be GraphPinStatus")
        if not isinstance(self.final_state, JitGenerationState):
            raise ValueError("final_state must be JitGenerationState")
        if not self.state_history or self.state_history[-1] is not self.final_state:
            raise ValueError("state_history must be nonempty and end with final_state")
        for label, flag in (
            ("published", self.published),
            ("rolled_back", self.rolled_back),
            ("baseline_intact", self.baseline_intact),
            ("admitted_to_benefit_ledger", self.admitted_to_benefit_ledger),
        ):
            _bool_field(label, flag)
        if self.published and self.pin_status is GraphPinStatus.PIN_FAILED:
            raise ValueError("a generation with PIN_FAILED must NEVER be published")
        if self.published and (self.validation is None or not self.validation.passed):
            raise ValueError("a generation without passed ShadowValidationReport must NEVER be published")
        if self.published and self.resource_check is not None and (
            not self.resource_check.verified or self.resource_check.mode != "post_compile_verified"
        ):
            raise ValueError("a generation with unverified post-compile resource check must NEVER be published")
        if self.admitted_to_benefit_ledger and (
            not self.published
            or self.purpose != "release"
            or self.validation is None
            or not self.validation.passed
        ):
            raise ValueError(
                "only published release-purpose generations with passed validation may enter the benefit ledger"
            )
        if self.error_code is not None:
            _names(self.error_code)
        if self.error_message is not None:
            _names(self.error_message)


@dataclass(frozen=True, slots=True)
class JitSessionReport:
    """Bounded JIT session summary combining swap results, refcount hygiene, attribution & timing summaries."""

    session_id: str
    plan_sha256: str
    sku: str
    worker_id: str
    launcher_capability: LauncherCapabilityProbe
    swaps: tuple[JitSwapResult, ...]
    unique_artifact_count: int
    total_load_count: int
    live_refcounts_at_exit: tuple[tuple[int, int], ...]
    attribution_verified: bool
    attribution_problems: tuple[str, ...]
    attributions: tuple[TaskImageAttribution, ...]
    latency_summaries: tuple[JitBenchmarkSummary, ...]
    passed: bool
    specialized_source_set: SpecializedSourceSet | None = None
    measured_work_ms: float | None = None
    cleanup_duration_ms: float | None = None
    rollback_verified: bool | None = None
    schema: str = JIT_SESSION_REPORT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != JIT_SESSION_REPORT_SCHEMA:
            raise ValueError(f"unsupported JIT session report schema: {self.schema!r}")
        _names(self.session_id, self.worker_id)
        require_sha256(self.plan_sha256)
        canonical_sku = resolve_scaffold_sku(self.sku)
        if canonical_sku != self.sku:
            raise ValueError(f"JitSessionReport requires exact canonical SKU, got {self.sku!r}")
        _uint(self.unique_artifact_count, self.total_load_count)
        _bool_field("attribution_verified", self.attribution_verified)
        _bool_field("passed", self.passed)
        if self.measured_work_ms is not None:
            _finite_float("measured_work_ms", self.measured_work_ms, nonnegative=True)
        if self.cleanup_duration_ms is not None:
            _finite_float("cleanup_duration_ms", self.cleanup_duration_ms, nonnegative=True)
        if self.rollback_verified is not None:
            _bool_field("rollback_verified", self.rollback_verified)
        for mod_gen, rc in self.live_refcounts_at_exit:
            _uint(mod_gen, positive=True)
            _uint(rc)
        if self.specialized_source_set is not None and not isinstance(
            self.specialized_source_set, SpecializedSourceSet
        ):
            raise ValueError("specialized_source_set must be a SpecializedSourceSet when provided")
        if self.passed and any(rc != 0 for _, rc in self.live_refcounts_at_exit):
            raise ValueError("JIT session cannot pass with non-zero live module refcounts at exit")
        if self.passed and self.specialized_source_set is None:
            raise ValueError("passing JIT session report requires a real SpecializedSourceSet")
        if not self.attribution_verified and any(s.admitted_to_benefit_ledger for s in self.swaps):
            raise ValueError("swaps cannot be admitted_to_benefit_ledger when attribution_verified is False")
        if not self.passed and any(s.admitted_to_benefit_ledger for s in self.swaps):
            raise ValueError("swaps cannot be admitted_to_benefit_ledger when JIT session did not pass")


JIT_CODEC = IRCodec(
    (
        Worker,
        DeviceLoad,
        PostCompileResourceCheck,
        SpecializedSourceEntry,
        SpecializedSourceSet,
        PhysicalSymbolMapping,
        LauncherCapabilityProbe,
        JitBuildIdentity,
        LoadedInstanceKey,
        LoadedInstanceRecord,
        GraphBinding,
        ActiveSelectionKey,
        ActiveSelection,
        MultiRankCommitProposal,
        MultiRankCommitDecision,
        PendingDeviceLoad,
        WindowedLoadSnapshot,
        TaskImageAttribution,
        DualResidencyHbmEstimate,
        ShadowValidationCaseResult,
        ShadowValidationReport,
        PairedAbBaMeasurement,
        JitLatencyBreakdown,
        JitBenchmarkSummary,
        JitCandidateSpec,
        JitSessionPlan,
        JitSwapResult,
        JitSessionReport,
    ),
    {},
)

__all__ = (
    "ALLOWED_GENERATION_TRANSITIONS",
    "JIT_CODEC",
    "JIT_OPTIMIZATION_TARGET_MS",
    "JIT_SESSION_PLAN_SCHEMA",
    "JIT_SESSION_REPORT_SCHEMA",
    "JIT_WARM_NEW_TILE_P95_THRESHOLD_MS",
    "JIT_WINDOW_LOAD_SNAPSHOT_SCHEMA",
    "VALID_HBM_SWAP_STRATEGIES",
    "VALID_JIT_BUILD_PURPOSES",
    "VARIANT_DIGEST_HEX_LEN",
    "VARIANT_SYMBOL_SEPARATOR",
    "ActiveSelection",
    "ActiveSelectionKey",
    "DualResidencyHbmEstimate",
    "GraphBinding",
    "GraphPinStatus",
    "HbmSwapStrategy",
    "JitBenchmarkSummary",
    "JitBuildIdentity",
    "JitBuildPurpose",
    "JitCandidateSpec",
    "JitGenerationState",
    "JitLatencyBreakdown",
    "JitSampleKind",
    "JitSessionPlan",
    "JitSessionReport",
    "JitSwapResult",
    "LauncherCapabilityProbe",
    "LoadedInstanceKey",
    "LoadedInstanceRecord",
    "MultiRankCommitDecision",
    "MultiRankCommitProposal",
    "PairedAbBaMeasurement",
    "PendingDeviceLoad",
    "PhysicalSymbolMapping",
    "ShadowValidationCaseResult",
    "ShadowValidationReport",
    "TaskImageAttribution",
    "WindowedLoadSnapshot",
    "derive_physical_symbol",
    "derive_variant_digest",
    "parse_physical_symbol",
    "validate_generation_transition",
)
