# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public data contracts for mindie_agent.debugger (strictly 0-torch import).

[Invariants] Zero runtime I/O, zero torch/torch_npu imports on control plane; all boundary DTOs
are @dataclass(frozen=True, slots=True) + Literal.
[Timeouts & Locks] Pure type declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CapsuleCompression = Literal["zstd", "zlib", "none"]
CapsuleBlobKind = Literal["pre", "post_delta"]
NumericIssueKind = Literal[
    "none",
    "target_nan",
    "target_inf",
    "target_zero_norm",
    "shape_or_dtype_mismatch",
    "nonfinite_mismatch",
    "value_diverged",
]
UnusedSlotStatus = Literal["not_applicable", "clean_zero", "finite_dirty", "nonfinite_pollution"]


@dataclass(frozen=True, slots=True)
class ErrorCodeDecodeResult:
    """Result of `mindie-agent debug decode-code` (single canonical `next_actions`)."""

    code: str
    normalized_code: str
    subsystem: str
    recognized: bool
    documented: bool
    summary: str
    next_actions: tuple[str, ...]
    symbol: str | None = None
    source_version: str | None = None
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class TriageFinding:
    """One ranked fault event extracted in O(1)-heap streaming `plog` triage."""

    rank_id: int | None
    timestamp: str | None
    category: str  # One of 14 MODEL_FAULT_CATEGORIES
    severity: Literal["critical", "error", "warning"]
    error_code: str | None
    aicore_subunit: str | None  # MTE1-3/VEC/CUBE/BIU/CCU/IFU/FIXP
    source_file: str
    line_number: int
    summary: str
    context_excerpt: tuple[str, ...] = ()  # Bounded <=64 rolling window slice


@dataclass(frozen=True, slots=True)
class ProcAuditSummary:
    """Read-only `/proc/<pid>/{environ,maps}` audit summary."""

    pid: int
    ascend_env: tuple[tuple[str, str], ...]
    env_drift_warnings: tuple[str, ...]
    loaded_ascend_libs: tuple[str, ...]
    environ_truncated: bool = False
    maps_truncated: bool = False


@dataclass(frozen=True, slots=True)
class TriageReport:
    """Compact (<4-8 KiB JSON) output of `mindie-agent debug triage`."""

    schema: Literal["mindie-triage/2"]
    status: Literal["diagnosed", "no_fault_found", "error"]
    executed_remotely: bool
    root_cause_category: str | None
    root_cause_code: str | None
    root_cause_rank: int | None
    root_cause_timestamp: str | None
    domain: str | None  # Aligned e.g. numerical_nan_inf_or_determinism_drift
    files_scanned: int
    bytes_scanned: int
    peak_rss_kib: int | None
    top_events: tuple[TriageFinding, ...]  # Hard cap <=32
    cascading_timeout_lines: tuple[str, ...]  # Hard cap <=8
    next_actions: tuple[str, ...]  # Single canonical field
    proc_audit: ProcAuditSummary | None = None
    remote_execution_guide: str | None = None  # Populated ONLY if --guide or local-missing fallback


@dataclass(frozen=True, slots=True)
class CapsuleBlobRef:
    """SHA-256 verified safetensors blob entry inside Safe Capsule v2."""

    file: str  # e.g. "pre.safetensors.zst" / "post_delta.safetensors.zst"
    sha256: str  # 64-hex lowercase
    compressed_bytes: int
    raw_safetensors_bytes: int
    dedup_against_pre: bool = False


@dataclass(frozen=True, slots=True)
class CapsuleTensorEntry:
    """Bit-exact storage block metadata inside Safe Capsule v2 `storage_index`."""

    storage_key: str  # Deterministic key e.g. "st_0001"
    blob: CapsuleBlobKind  # "pre" or "post_delta"
    tensor_name: str  # Name inside safetensors blob ("s0" / "p0")
    nbytes: int  # Captured active-span byte length
    orig_storage_nbytes: int  # Full UntypedStorage nbytes before cropping
    active_runs: tuple[tuple[int, int], ...]  # Physical byte spans captured [(start, end), ...]
    sha256: str  # 64-hex SHA-256 of raw captured bytes
    device_type: str  # "cpu" | "npu" | "cuda"
    dedup_ref_storage_key: str | None = None  # Non-None when post reuses unchanged pre block


@dataclass(frozen=True, slots=True)
class SafeCapsuleManifest:
    """Strict zero-pickle Safe Capsule v2 manifest (`mindie-capsule/2`)."""

    schema: Literal["mindie-capsule/2"]
    created_at_utc: str
    compression: CapsuleCompression
    pre_blob: CapsuleBlobRef
    post_delta_blob: CapsuleBlobRef | None
    pre_storage_index: tuple[CapsuleTensorEntry, ...]
    post_storage_index: tuple[CapsuleTensorEntry, ...]
    pre_tree_json: str  # Strict 12-type allowlisted canonical JSON
    post_tree_json: str | None
    cpu_rng_b64: str  # Base64 uint8 CPU RNG state
    device_rng_refs: tuple[tuple[str, str], ...]  # (device_str, storage_key), no get_rng_state_all
    runtime_flags: tuple[tuple[str, str | int | float | bool | None], ...]
    distributed_initialized: bool = False
    distributed_rank: int = 0
    distributed_world_size: int = 1
    distributed_collectives: tuple[str, ...] = ()
    det_lock_effective: bool = False
    det_lock_warning: str | None = None


@dataclass(frozen=True, slots=True)
class CapsuleOperationReport:
    output: str
    schema: Literal["mindie-capsule/2"]
    pre_storage_blocks: int
    post_storage_blocks: int


@dataclass(frozen=True, slots=True)
class WatchpointDiff:
    """MemoryWatchpoint mutation attribution entry."""

    step: int
    watched_name: str
    module_name: str | None
    op_name: Literal["pre", "post", "manual"]
    mutation_kind: Literal["in_place_corrupted", "rebound_storage", "clean"]
    previous_sha256: str
    observed_sha256: str
    storage_key: str
    bytes_transferred_d2h: int  # Strictly 0 when clean on NPU!
    overlapping_mutators: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LockstepModuleDiff:
    """Per-module numerical diff produced by `LockstepDiffer`."""

    canonical_path: str
    invocation_ordinal: int
    rank: int
    healed: bool
    status: Literal["ok", "diverged", "control_flow_diverged", "skipped_immutable_param"]
    numeric_issue: NumericIssueKind
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float | None
    ulp_max: int
    nonfinite_mismatch_count: int
    unused_slot_status: UnusedSlotStatus = "not_applicable"


@dataclass(frozen=True, slots=True)
class LockstepReport:
    """Compact (<32 KiB JSON) output of `LockstepDiffer`."""

    schema: Literal["mindie-lockstep/2"]
    status: Literal["clean", "diverged", "control_flow_diverged"]
    bisection_stage: Literal["block", "leaf", "full"]
    first_divergent_path: str | None
    parameters_snapshotted: bool  # False by default in inference mode
    executed_remotely: bool
    total_modules_compared: int
    frontier_paths: tuple[str, ...]
    module_diffs: tuple[LockstepModuleDiff, ...]
    sjr_baseline_runs: int = 0


@dataclass(frozen=True, slots=True)
class Fp32ReferenceReport:
    """Output of `fp32_reference` true-FP32 sandboxed execution."""

    schema: Literal["mindie-fp32-ref/2"]
    status: Literal["ok", "diverged", "budget_exceeded", "mixed_dtype_alias_error"]
    numeric_issue: NumericIssueKind
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float | None
    ulp_max: int
    estimated_extra_fp32_bytes: int
    memory_budget_bytes: int
    partial_fp32_coverage: bool = False  # True whenever custom C++ / torch_npu ops observed
    uncovered_custom_ops: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ACLGraphViolation:
    """Violation item emitted by `ACLGraphCaptureGuard` or `ACLGraphAddressTracker`."""

    kind: str  # e.g. "item", "rebound_pointer", "active_slot_out_of_bounds", ...
    detail: str
    call_site: str | None = None
    tree_path: str | None = None
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class ACLGraphLayerDiff:
    """Per-layer graph-vs-eager diff entry from `ACLGraphDumper.compare_with_eager`."""

    module_path: str
    status: Literal["ok", "diverged"]
    mismatch_count: int
    max_abs_err: float
    rel_l2_err: float
    ulp_max: int
    nonfinite_mismatch_count: int


@dataclass(frozen=True, slots=True)
class ACLGraphReport:
    """Unified frozen report for ACLGraph 3 primitives (`guard` / `address_tracker` / `dumper`)."""

    schema: Literal["mindie-aclgraph/2"]
    primitive: Literal["capture_guard", "address_tracker", "dumper"]
    status: Literal["clean", "ok", "capture_hazard", "violation", "diverged", "error"]
    violation_count: int = 0
    violations: tuple[ACLGraphViolation, ...] = ()
    first_divergent_layer: str | None = None
    layer_diffs: tuple[ACLGraphLayerDiff, ...] = ()
    allocated_hbm_bytes: int = 0
    max_hbm_bytes: int | None = None
    error_code: str | None = None
    error_message: str | None = None
