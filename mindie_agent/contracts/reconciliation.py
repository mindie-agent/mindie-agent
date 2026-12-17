# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared value contracts for reconciling predicted plans with profiler evidence."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import comb, isclose, isfinite, sqrt
from re import compile as re_compile
from types import MappingProxyType
from typing import Final, Literal, cast, get_args

from .abi_signatures import lookup_abi_signature
from .cann_op_taxonomy import (
    classify_cann_broadcast,
    classify_cann_op,
    extract_cann_compound_api_stem,
    strip_cann_host_api_prefix,
)
from .capture_evidence import CaptureEvidence
from .ir.hardware import MAX_HBM_RW_ALPHA
from .ir.types import AccuracyTier

RECONCILIATION_REPORT_SCHEMA_V2: Final = "mindie-sim.reconciliation-report/2"
RECONCILIATION_REPORT_SCHEMA_V3: Final = "mindie-profiler.reconciliation-report/3"
SCORECARD_3D_SCHEMA_V1: Final = "mindie-profiler.scorecard-3d/1"
P90: Final = 0.90

CLOCK_SENSITIVE_PIPES = frozenset({
    "aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aic_scalar",
    "aiv_vec", "aiv_mte2", "aiv_mte3", "aiv_scalar", "l2", "aic", "aiv",
    "cube", "vector", "simt", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe",
})


def is_clock_sensitive_pipe(name: str) -> bool:
    """Recognize clock-scaled AICore resources, including die-qualified names."""
    pipe = name.rsplit(":", 1)[-1] if name.startswith("die:") else name
    return pipe in CLOCK_SENSITIVE_PIPES or pipe.startswith(("ub_", "reg_", "pipe_"))


OccurrenceKey = tuple[int, int, int, str]
ReconciliationScope = Literal["model", "body", "subgraph"]
ReconciliationCoreType = Literal["AIC", "AIV", "MIX", "HCCL", "AICPU", "LAUNCH"]
ReconciliationBoundType = Literal[
    "aic", "aiv", "aicpu", "hbm", "l2", "link", "host_dma", "launch", "overlap_wait", "zero_work",
]
ReconciliationCaptureMode = Literal["eager", "aclgraph_full", "aclgraph_full_decode", "aclgraph_piecewise"]
ReconciliationExecutionSlice = Literal["aclgraph_full_decode", "aclgraph_piecewise", "eager"]
ReconciliationTimingBasis = Literal["steady_device_window", "unprofiled_http_tpot", "msprof_http_tpot"]
ReconciliationStepPhase = Literal[
    "prefill", "decode", "mixed", "draft", "verify", "denoise", "text_encode", "vae_decode", "vision_encode",
]
ReconciliationFabricTier = Literal[
    "d2d_intra_package", "d2d_intra_4p", "d2d_intra_8p", "d2d_intra_node", "d2d_superpod",
    "d2d_inter_node", "d2d_inter_pod", "host_h2d", "host_d2h", "none",
]
ReconciliationCollectiveKind = Literal[
    "allgather", "allreduce", "reducescatter", "alltoall", "alltoallv",
    "mc2_dispatch", "mc2_combine", "matmul_allreduce", "matmul_reducescatter", "allgather_matmul",
    "pp_p2p", "pcp_dcp", "broadcast", "direct_peer",
]
ObservedKernelFamily = Literal[
    "matrix", "grouped_gemm", "attention", "mla", "mla_prolog", "paged_mla", "mqsmla",
    "sparse_indexer", "kda", "gdn", "linear_attention", "causal_conv", "cache_store", "cache_transfer",
    "moe_routing", "moe_transport", "collective", "norm", "rotary", "quant", "elementwise",
    "embedding", "sampling", "sdma", "hccl_aicpu_schedule", "super_kernel", "unknown",
]
OBSERVED_KERNEL_FAMILIES: frozenset[str] = frozenset(cast(tuple[str, ...], get_args(ObservedKernelFamily)))
DvfsMode = Literal["timestamped", "pmu_saturated_envelope", "nominal_fallback"]
_DVFS_MODES = frozenset(cast(tuple[str, ...], get_args(DvfsMode)))
StepEvidence = Literal["complete", "partial", "unavailable", "query_token_mismatch"]
NonKernelRecordKind = Literal["sdma", "hccl_wrapper", "hccl_aicpu_schedule", "event_wait", "unknown_cann_op"]
AlignmentCertification = Literal[
    "anchor_certified", "diagnostic_best_fit", "ambiguous_alternative", "inconsistent_capture_evidence", "unmatched",
]
NonKernelJoinStatus = Literal["matched", "ambiguous", "unmatched"]
Law5VolatilityBand = Literal["A", "B", "C"]
Law5VerdictStatus = Literal["pass", "fail", "insufficient_evidence"]
Law5Bucket = Literal["cube", "vector", "hbm", "comm", "host"]
LAW5_BUCKETS: tuple[Law5Bucket, ...] = get_args(Law5Bucket)

# Iteration order resolves ties independently of CSV column order.
PMU_PIPES: tuple[tuple[str, str, str], ...] = (
    ("aic_mac", "mac_ratio", "aic"),
    ("aic_mte1", "mte1_ratio", "aic"),
    ("aic_mte2", "mte2_ratio", "hbm"),
    ("aic_fixpipe", "fixpipe_ratio", "fixpipe"),
    ("aiv_vec", "vec_ratio", "aiv"),
    ("aiv_mte2", "mte2_ratio", "hbm"),
    ("aiv_mte3", "mte3_ratio", "hbm"),
    ("aiv_scalar", "scalar_ratio", "aiv"),
)

EXECUTION_SLICE_LABELS: dict[ReconciliationExecutionSlice, str] = {
    "aclgraph_full_decode": "ACLGraph Full-Decode", "aclgraph_piecewise": "ACLGraph Piecewise", "eager": "Eager",
}

def execution_slice_for_capture_mode(
    mode: ReconciliationCaptureMode | ReconciliationExecutionSlice | None,
) -> ReconciliationExecutionSlice | None:
    return "aclgraph_full_decode" if mode == "aclgraph_full" else mode

def _positive_finite(value: float) -> bool:
    return not isinstance(value, bool) and isfinite(value) and value > 0

def _nonnegative_int(v: object) -> bool:
    return type(v) is int and v >= 0

def _nonnegative_finite(v: object) -> bool:
    return (type(v) is int or type(v) is float) and isfinite(v) and v >= 0

def _finite_number(v: object) -> bool:
    return (type(v) is int or type(v) is float) and isfinite(v)

@dataclass(frozen=True, slots=True)
class ObservedKernelPMU:
    blocks: int | None = None
    mix_blocks: int | None = None
    aic_total_cycles: int | None = None
    aicore_time_us: float | None = None
    aiv_total_cycles: int | None = None
    aiv_time_us: float | None = None
    counters: tuple[tuple[str, str], ...] = ()
    raw_core_type: str | None = None

@dataclass(frozen=True, slots=True)
class ClockIntervalSample:
    start_ns: int
    mhz: float

    def __post_init__(self) -> None:
        if type(self.start_ns) is not int or self.start_ns < 0:
            raise ValueError("start_ns must be a non-negative integer")
        if not _positive_finite(self.mhz):
            raise ValueError("mhz must be finite and positive")

@dataclass(frozen=True, slots=True)
class ObservedTraceStep:
    step_id: str
    phase: ReconciliationStepPhase | None = None
    query_tokens: int | None = None
    bounds_ns: tuple[int, int] | None = None
    complete: bool = True
    inferred: bool = False

@dataclass(frozen=True, slots=True)
class ObservedNonKernelRecord:
    record_kind: NonKernelRecordKind
    op_or_event_name: str
    capture_window_id: str
    rank: int
    device_id: int
    stream_id: int
    task_id: int
    event_gen: int
    parent_edge_id: str
    start_ns: int
    duration_ns: int
    join_status: NonKernelJoinStatus = "matched"

@dataclass(frozen=True, slots=True)
class SuperKernelAdmissionEvidence:
    """Identity and compiler receipt for a verified physical SuperKernel region."""

    region_id: str
    abi_symbol: str
    compiler_revision: str
    compiler_receipt_sha256: str
    dcci_after_kernel_end: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ObservedKernelRecord:
    name: str
    kernel_type: str
    core_type: ReconciliationCoreType | None
    start_ns: int
    duration_us: float
    wait_us: float | None = None
    input_shapes: tuple[tuple[int, ...], ...] | None = None
    family: ObservedKernelFamily | str | None = None
    wire_bytes: int | None = None
    payload_bytes: int | None = None
    collective_kind: ReconciliationCollectiveKind | None = None
    fabric_tier: ReconciliationFabricTier | None = None
    group_size: int | None = None
    rank_durations_us: tuple[float, ...] = ()
    region_id: str | None = None
    pmu: ObservedKernelPMU | None = None
    input_dtypes: tuple[str, ...] = ()
    input_formats: tuple[str, ...] = ()
    output_shapes: str = ""
    output_dtypes: tuple[str, ...] = ()
    output_formats: tuple[str, ...] = ()
    device_id: int = -1
    stream_id: int = -1
    task_id: int = -1
    event_gen: int = -1
    parent_edge_id: str = ""
    capture_window_id: str = ""
    source_filename: str = ""
    source_row_index: int | None = None
    step: ObservedTraceStep | None = None
    duration_ns: int | None = None
    payload_is_shard: bool = False
    rank_csv_evidence: bool = False
    supporting_capture_sha256s: tuple[str, ...] = ()
    graph_model_id: str | None = None
    hccl_group_name: str = ""
    hccl_op_seq: int | None = None
    correlation_id: str = ""
    hccl_wrapper_capture_binding: tuple[str, int, int] | None = None
    superkernel_admission: SuperKernelAdmissionEvidence | None = None

    @property
    def interval_ns(self) -> tuple[int, int]:
        duration = self.duration_ns if self.duration_ns is not None else round(self.duration_us * 1000)
        return self.start_ns, self.start_ns + duration

@dataclass(frozen=True, slots=True)
class ObservedStepAccounting:
    wall_span_us: float
    busy_union_us: float
    activity_sum_us: float
    exposed_comm_us: float
    uncovered_us: float
    host_dispatch_gap_us: float | None = None
    largest_internal_bubble_us: float | None = None
    underfeed_bubble_ratio: float | None = None
    exposed_aicpu_us: float | None = None
    aicpu_exposed_ratio: float | None = None
    block_union_us: tuple[tuple[str, float], ...] = ()

class AmbiguousObservedBatchGeometry(ValueError):
    """Conflicting rank-local row counts at the backbone entry."""

    def __init__(self, body_rows: Sequence[int]) -> None:
        self.body_rows = tuple(sorted(set(body_rows)))
        super().__init__("ambiguous_observed_batch_geometry", self.body_rows)

@dataclass(frozen=True, slots=True)
class RawSignedInterval:
    """An imported interval before conversion to validated timeline coordinates."""

    lo: int
    hi: int
    owner: int

    def validate(self) -> None:
        if any(type(value) is not int for value in (self.lo, self.hi, self.owner)):
            raise ValueError("raw_interval_requires_signed_integers")
        if not 0 <= self.lo <= self.hi:
            raise ValueError("raw_interval_invalid_bounds")
        if not 0 <= self.owner < _RAW_INTERVAL_OWNER_COUNT:
            raise ValueError("raw_interval_invalid_owner")

    def decode(self) -> tuple[int, int, int]:
        self.validate()
        return self.lo, self.hi, self.owner


_RAW_INTERVAL_OWNER_COUNT = 6


@dataclass(frozen=True, slots=True)
class RaggedRowGeometryWitness:
    """Request ownership and query-token geometry for one physical launch.

    Owners and contexts index padded batch rows. Offsets delimit each row's
    physical query slots in the valid mask. Slots after the final offset are
    independent launch padding. Live widths follow live request ID order.
    """

    live_request_ids: tuple[str, ...]
    live_batch: int
    padded_batch: int
    capture_key: str
    row_owners: tuple[str | None, ...]
    offsets: tuple[int, ...]
    contexts: tuple[int, ...]
    valid_mask: tuple[bool, ...]
    live_widths: tuple[int, ...]
    padding: int

    def __post_init__(self) -> None:
        if not self.capture_key.strip():
            raise ValueError("ragged_row_capture_key_required")
        if any(type(n) is not int or n < 0 for n in (
            self.live_batch, self.padded_batch, self.padding, *self.offsets, *self.contexts, *self.live_widths,
        )):
            raise ValueError("ragged_row_nonnegative_integer_required")
        if not (
            len(self.live_request_ids) == len(self.live_widths) == self.live_batch <= self.padded_batch
            and len(self.row_owners) == len(self.contexts) == self.padded_batch
            and len(self.offsets) == self.padded_batch + 1
        ):
            raise ValueError("ragged_row_batch_geometry_mismatch")
        if (
            self.offsets[0] != 0 or self.offsets[-1] > len(self.valid_mask)
            or any(lo > hi for lo, hi in zip(self.offsets[:-1], self.offsets[1:], strict=True))
        ):
            raise ValueError("ragged_row_invalid_offsets")
        if any(type(bit) is not bool for bit in self.valid_mask):
            raise ValueError("ragged_row_mask_requires_booleans")

        widths = dict(zip(self.live_request_ids, self.live_widths, strict=True))
        owners = tuple(owner for owner in self.row_owners if owner is not None)
        if (
            len(widths) != self.live_batch or any(not key.strip() for key in widths)
            or len(owners) != self.live_batch or set(owners) != widths.keys()
        ):
            raise ValueError("ragged_row_invalid_owners")
        for owner, lo, hi in zip(self.row_owners, self.offsets[:-1], self.offsets[1:], strict=True):
            if sum(self.valid_mask[lo:hi]) != (0 if owner is None else widths[owner]):
                raise ValueError("ragged_row_width_mask_mismatch")
        if any(self.valid_mask[self.offsets[-1]:]) or len(self.valid_mask) - sum(self.live_widths) != self.padding:
            raise ValueError("ragged_row_padding_mismatch")

    @property
    def launch_padding(self) -> int:
        return len(self.valid_mask) - self.offsets[-1]


@dataclass(frozen=True, slots=True)
class ObservedStepSelection:
    status: Literal["selected", "unavailable"]
    reason: str | None = None
    selected_step_index: int | None = None
    candidate_count: int = 0
    row_indices: tuple[int, ...] = ()
    start_ns: int = 0
    end_ns: int = 0
    layer_count: int | None = None
    draft_layer_counts: tuple[int, ...] = ()
    device_op_count: int = 0
    forward_device_span_ms: float = 0.0
    forward_device_busy_ms: float = 0.0
    inter_kernel_gap_ms: float = 0.0
    collective_entry_skew_ms: float = 0.0
    draft_proposal_span_ms: float = 0.0
    step_post_forward_ms: float = 0.0
    observed_batch_size: int | None = None
    observed_query_tokens: int | None = None
    ragged_row_geometry: RaggedRowGeometryWitness | None = None

@dataclass(frozen=True, slots=True)
class Qwen4ExpSyncEvidence:
    effective_selector: bool | None = None
    init_sync_observed: bool = False
    steady_copy_bytes: int = 0
    steady_copy_stream_id: str = ""
    steady_event_id: str = ""
    steady_consumer_wait_observed: bool = False
    rank: int | None = None
    step_index: int | None = None
    steady_window_complete: bool = False
    steady_exact_snapshot_updated: bool | None = None
    init_sync_stream_id: str = ""
    steady_consumer_event_id: str = ""
    optimistic_cpu_lengths: tuple[int, ...] = ()
    rejection_adjusted_device_positions: tuple[int, ...] = ()
    rejection_adjusted_device_lengths: tuple[int, ...] = ()

@dataclass(frozen=True, slots=True)
class ObservedStepBundle:
    capture_uri: str
    capture_sha256: str
    scope: ReconciliationScope
    rank: int
    capture_mode: ReconciliationCaptureMode | None
    kernels: tuple[ObservedKernelRecord, ...]
    accounting: ObservedStepAccounting
    driver_version: str | None = None
    subgraph_ids: tuple[str, ...] = ()
    clock_samples: tuple[ClockIntervalSample, ...] = ()
    non_kernel_records: tuple[ObservedNonKernelRecord, ...] = ()
    trace_origin_ns: int | None = None
    exposed_buckets_us: tuple[tuple[str, float], ...] = ()
    step_selection: ObservedStepSelection | None = None
    capture_evidence: CaptureEvidence | None = None
    qwen4_exp_sync: Qwen4ExpSyncEvidence | None = None

@dataclass(frozen=True, slots=True)
class ObservedCapturePair:
    eager: ObservedStepBundle
    aclgraph: ObservedStepBundle
    pred_eager_step_us: float
    pred_aclgraph_step_us: float

@dataclass(frozen=True, slots=True)
class ExpectedTensorLayout:
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    storage_format: str
    dtype: str

@dataclass(frozen=True, slots=True)
class ExpectedMatrixGeometry:
    variant: str
    m: int
    n: int
    k: int
    padded_m: int
    dtype_a: str
    dtype_b: str
    transpose_a: bool = False
    is_grouped: bool = False

@dataclass(frozen=True, slots=True)
class ExpectedAttentionGeometry:
    variant: str
    phase: ReconciliationStepPhase
    query_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    paged_kv: bool = True

@dataclass(frozen=True, slots=True)
class ExpectedCollectiveGeometry:
    collective: str
    comm_axis: str
    fabric_tier: ReconciliationFabricTier
    group_size: int

@dataclass(frozen=True, slots=True)
class ExpectedHardwareProfile:
    sku_id: str
    hardware_env_sha256: str
    aic_count: int = 0
    aiv_count: int = 0
    # Zero denotes an unavailable reference clock.
    nominal_clock_mhz: float = 0.0
    calibration_clock_mhz: float = 0.0
    observed_clock_mhz: float | None = None
    hbm_read_gbps: float | None = None
    hbm_write_gbps: float | None = None
    hbm_rw_alpha: float | None = None
    link_bw_gbps_by_tier: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if any(type(count) is not int or count < 0 for count in (self.aic_count, self.aiv_count)):
            raise ValueError("core counts must be non-negative integers")
        for clock in (self.nominal_clock_mhz, self.calibration_clock_mhz):
            if isinstance(clock, bool) or (clock != 0.0 and not _positive_finite(clock)):
                raise ValueError("reference clocks must be zero or finite and positive")
        for value in (self.observed_clock_mhz, self.hbm_read_gbps, self.hbm_write_gbps):
            if value is not None and not _positive_finite(value):
                raise ValueError("observed clock and HBM bandwidths must be finite and positive")
        if any(not _positive_finite(bandwidth) for _, bandwidth in self.link_bw_gbps_by_tier):
            raise ValueError("link bandwidths must be finite and positive")
        if self.hbm_rw_alpha is not None and (
            isinstance(self.hbm_rw_alpha, bool) or not isfinite(self.hbm_rw_alpha)
            or not 0.0 <= self.hbm_rw_alpha <= MAX_HBM_RW_ALPHA
        ):
            raise ValueError(f"hbm_rw_alpha must be finite in [0, {MAX_HBM_RW_ALPHA}]")

@dataclass(frozen=True, slots=True)
class ExpectedKernelSpec:
    occurrence_key: OccurrenceKey
    aclnn_symbol: str
    family: str
    core_type: ReconciliationCoreType
    start_us: float
    duration_us: float
    l_star_us: float
    start_ns: int
    end_ns: int
    duration_ns: int
    mfu: float
    mbu: float
    bound_type: ReconciliationBoundType
    hbm_read_bytes: int = 0
    hbm_write_bytes: int = 0
    link_bytes: int = 0
    fabric_tier: ReconciliationFabricTier = "none"
    traffic_basis: Literal["executed_leaf", "legacy_declared"] = "legacy_declared"
    spec_kind: str = ""
    source_logical_ids: tuple[str, ...] = ()
    device_kernel_expansion: tuple[str, ...] = ()
    inputs: tuple[ExpectedTensorLayout, ...] = ()
    matrix: ExpectedMatrixGeometry | None = None
    attention: ExpectedAttentionGeometry | None = None
    collective: ExpectedCollectiveGeometry | None = None
    clock_sensitive_ratio: float = 0.0
    dominant_pipe: str | None = None
    pred_block_num: int | None = None
    pred_mix_block_num: int | None = None
    causal_predecessors: tuple[OccurrenceKey, ...] = ()
    clock_segments: tuple[tuple[bool, float], ...] = ()
    capture_window_id: str = ""
    device_id: int = -1
    stream_id: int = -1
    task_id: int = -1
    parent_edge_id: str = ""
    correlation_id: str = ""
    hccl_group_name: str = ""
    hccl_op_seq: int | None = None

    fifo_predecessors: tuple[OccurrenceKey, ...] = ()
    arbitration_predecessors: tuple[OccurrenceKey, ...] = ()
    release_ns: int | None = None
    superkernel_admission: SuperKernelAdmissionEvidence | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.clock_sensitive_ratio, bool)
            or not isfinite(self.clock_sensitive_ratio)
            or not 0.0 <= self.clock_sensitive_ratio <= 1.0
        ):
            raise ValueError("clock_sensitive_ratio must be finite and between 0 and 1")
        if any(type(is_sensitive) is not bool or not _nonnegative_finite(dur_ns)
               for is_sensitive, dur_ns in self.clock_segments):
            raise ValueError("clock_segments must use boolean flags and finite nonnegative durations")

    @property
    def interval_ns(self) -> tuple[int, int]:
        if self.end_ns > self.start_ns:
            return self.start_ns, self.end_ns
        # Legacy receipts did not publish a scheduled integer interval.
        start = round(self.start_us * 1000)
        return start, start + (self.duration_ns or round(self.duration_us * 1000))

@dataclass(frozen=True, slots=True)
class ExpectedRegionSpec:
    region_id: str
    kind: str
    stage: int
    layer: int
    op_ids: tuple[str, ...]

@dataclass(frozen=True, slots=True)
class ExpectedStepSummary:
    step_span_us: float
    step_span_ns: int = 0
    idle_or_wait_ns: int = 0
    step_conservation_err_ns: int = 0
    host_dispatch_work_us: float = 0.0
    exposed_host_bubble_us: float = 0.0
    exposed_cube_us: float = 0.0
    exposed_vector_us: float = 0.0
    exposed_hbm_us: float = 0.0
    exposed_comm_us: float = 0.0
    exposed_aicpu_us: float = 0.0

@dataclass(frozen=True, slots=True)
class ExpectedStepPlan:
    receipt_sha256: str
    physical_plan_sha256: str
    scope: ReconciliationScope
    rank: int
    hardware: ExpectedHardwareProfile
    summary: ExpectedStepSummary
    kernels: tuple[ExpectedKernelSpec, ...]
    regions: tuple[ExpectedRegionSpec, ...]
    capture_mode: ReconciliationCaptureMode | None = None
    phase: ReconciliationStepPhase | None = None
    subgraph_ids: tuple[str, ...] = ()
    fit_capture_uris: tuple[str, ...] = ()
    ragged_row_geometry: RaggedRowGeometryWitness | None = None

_LAW5_TOLERANCES: dict[Law5VolatilityBand, tuple[float, float, float, float | None]] = {
    "A": (2.0, 4.0, 0.0, None),
    "B": (6.0, 9.0, 0.0, None),
    "C": (12.0, 18.0, 1.5, 20.0),
}

@dataclass(frozen=True, slots=True)
class Law5TolerancePolicy:
    """Fixed Law 5 thresholds by band, with percentages on a 0–100 scale."""

    band: Law5VolatilityBand

    def __post_init__(self) -> None:
        if self.band not in _LAW5_TOLERANCES:
            raise ValueError(f"unknown_law5_volatility_band:{self.band}")

    @property
    def median_ape_pct(self) -> float:
        return _LAW5_TOLERANCES[self.band][0]

    @property
    def p90_ape_pct(self) -> float:
        return _LAW5_TOLERANCES[self.band][1]

    @property
    def atol_us(self) -> float:
        return _LAW5_TOLERANCES[self.band][2]

    @property
    def atol_below_us(self) -> float | None:
        return _LAW5_TOLERANCES[self.band][3]

    def absolute_tolerance_us(self, observed_us: float) -> float:
        if not _positive_finite(observed_us):
            raise ValueError("law5_observed_duration_must_be_finite_and_positive")
        cutoff = self.atol_below_us
        return self.atol_us if cutoff is not None and observed_us < cutoff else 0.0


def error_percent(predicted: float, observed: float) -> tuple[float | None, float | None]:
    """Return absolute percentage error and signed bias against the observation."""
    if not observed:
        return (None, None) if predicted else (0.0, 0.0)
    bias = (predicted - observed) / observed * 100
    return abs(bias), bias


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear interpolation over the zero-based rank of the sorted sample."""
    if not 0 <= fraction <= 1:
        raise ValueError("percentile_fraction_out_of_range")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    if lower == len(ordered) - 1:
        return ordered[lower]
    return ordered[lower] + (position - lower) * (ordered[lower + 1] - ordered[lower])


def effective_ape_pct(predicted_us: float, observed_us: float, policy: Law5TolerancePolicy) -> tuple[float, float]:
    """Return raw and tolerance-adjusted APE (INV-POINTWISE-GATE)."""
    if not _nonnegative_finite(predicted_us) or not _nonnegative_finite(observed_us):
        raise ValueError("law5_duration_invalid")
    if observed_us == 0:
        if predicted_us == 0:
            return 0.0, 0.0
        raise ValueError("law5_duration_invalid")
    allowance = policy.absolute_tolerance_us(observed_us)
    error = abs(predicted_us - observed_us)
    return error / observed_us * 100, max(0.0, error - allowance) / observed_us * 100


_LAW5_STATUSES: tuple[Law5VerdictStatus, ...] = get_args(Law5VerdictStatus)

@dataclass(frozen=True, slots=True)
class FiveBucketShareParity:
    predicted_share_pct: tuple[tuple[Law5Bucket, float], ...]
    observed_share_pct: tuple[tuple[Law5Bucket, float], ...]
    status: Law5VerdictStatus

    def __post_init__(self) -> None:
        if self.status not in _LAW5_STATUSES:
            raise ValueError(f"unknown_law5_verdict_status:{self.status}")
        for shares in (self.predicted_share_pct, self.observed_share_pct):
            if len(shares) != len(LAW5_BUCKETS) or {bucket for bucket, _ in shares} != set(LAW5_BUCKETS):
                raise ValueError("law5_expected_five_distinct_buckets")
            if any(isinstance(share, bool) or not isfinite(share) or not 0 <= share <= 100 for _, share in shares):
                raise ValueError("law5_invalid_bucket_share")

@dataclass(frozen=True, slots=True)
class CounterfactualDeltaVerdict:
    comparison_id: str
    predicted_delta_us: float
    observed_delta_us: float
    status: Law5VerdictStatus

    def __post_init__(self) -> None:
        if self.status not in _LAW5_STATUSES:
            raise ValueError(f"unknown_law5_verdict_status:{self.status}")
        if any(isinstance(delta, bool) or not isfinite(delta) for delta in (self.predicted_delta_us, self.observed_delta_us)):
            raise ValueError("law5_counterfactual_deltas_must_be_finite")

@dataclass(frozen=True, slots=True)
class TopologyRankVerdict:
    """Predicted and observed topology ordering, fastest first with explicit tie groups."""

    predicted_order: tuple[tuple[str, ...], ...]
    observed_order: tuple[tuple[str, ...], ...]
    status: Law5VerdictStatus
    kendall_tau: float | None = None

    def __post_init__(self) -> None:
        if self.status not in _LAW5_STATUSES:
            raise ValueError(f"unknown_law5_verdict_status:{self.status}")
        if self.kendall_tau is not None and (not _finite_number(self.kendall_tau) or not -1.0 <= self.kendall_tau <= 1.0):
            raise ValueError("law5_kendall_tau_out_of_range")

@dataclass(frozen=True, slots=True)
class Law5BenchmarkVerdict:
    benchmark_id: str
    scope: ReconciliationScope
    policy: Law5TolerancePolicy
    sample_count: int
    median_ape_pct: float | None
    p90_ape_pct: float | None
    status: Law5VerdictStatus
    share_parity: FiveBucketShareParity | None = None
    counterfactual_deltas: tuple[CounterfactualDeltaVerdict, ...] = ()
    topology_rank: TopologyRankVerdict | None = None
    mape_pct: float | None = None

    def __post_init__(self) -> None:
        if type(self.sample_count) is not int or self.sample_count < 0:
            raise ValueError("law5_sample_count_must_be_non_negative_int")
        for ape in (self.mape_pct, self.median_ape_pct, self.p90_ape_pct):
            if ape is not None and (isinstance(ape, bool) or not isfinite(ape) or ape < 0):
                raise ValueError("law5_ape_must_be_finite_and_non_negative")
        if self.status not in _LAW5_STATUSES:
            raise ValueError(f"unknown_law5_verdict_status:{self.status}")

ACCURACY_TIER_THRESHOLDS: Final[Mapping[AccuracyTier, Literal[2, 6, 12]]] = MappingProxyType({
    "tier1_single_op_2pct": 2, "tier2_in_domain_step_6pct": 6, "tier3_blind_ood_12pct": 12,
})
MIN_KENDALL_TAU_B: Final[float] = 0.80
_LAW5_LIMIT_REL_TOL = 1e-12

@dataclass(frozen=True, slots=True)
class AccuracyGateSummary:
    tier: AccuracyTier
    threshold_pct: Literal[2, 6, 12]
    measured_mape_pct: float | None
    kendall_tau: float | None = None
    passed: bool = False
    status: Literal["measured", "unmeasurable"] = "measured"

    def __post_init__(self) -> None:
        if self.tier not in ACCURACY_TIER_THRESHOLDS:
            raise ValueError(f"unknown_accuracy_tier:{self.tier}")
        if self.threshold_pct != ACCURACY_TIER_THRESHOLDS[self.tier]:
            raise ValueError("accuracy_gate_threshold_does_not_match_tier")
        if type(self.passed) is not bool:
            raise ValueError("accuracy_gate_passed_must_be_bool")
        if self.status not in ("measured", "unmeasurable"):
            raise ValueError(f"unknown_accuracy_gate_status:{self.status}")
        if self.status == "unmeasurable":
            if self.measured_mape_pct is not None or self.passed:
                raise ValueError("unmeasurable_accuracy_gate_requires_no_mape_and_failed_status")
        elif not _nonnegative_finite(self.measured_mape_pct):
            raise ValueError("measured_accuracy_gate_requires_finite_non_negative_mape")
        if self.kendall_tau is not None and (not _finite_number(self.kendall_tau) or not -1.0 <= self.kendall_tau <= 1.0):
            raise ValueError("accuracy_gate_kendall_tau_out_of_range")


def within_law5_limit(value: float, limit: float) -> bool:
    """Apply an inclusive limit with room for rounding at the cutoff."""
    return value <= limit or isclose(value, limit, rel_tol=_LAW5_LIMIT_REL_TOL)


def kendall_tau_b(predicted: Sequence[float], observed: Sequence[float]) -> float | None:
    """Return Kendall's tau-b in O(n log n), or None for undefined rankings."""
    if len(predicted) != len(observed) or any(
        type(value) is not int and (type(value) is not float or not isfinite(value))
        for values in (predicted, observed) for value in values
    ):
        raise ValueError("law5_invalid_ranking_cohort")

    pairs = sorted(zip(predicted, observed, strict=True))
    all_pairs = comb(len(pairs), 2)
    predicted_ties = sum(comb(count, 2) for count in Counter(predicted).values())
    observed_counts = Counter(observed)
    observed_ties = sum(comb(count, 2) for count in observed_counts.values())
    denominator = (all_pairs - predicted_ties) * (all_pairs - observed_ties)
    if not denominator:
        return None
    joint_ties = sum(comb(count, 2) for count in Counter(pairs).values())
    comparable = all_pairs - predicted_ties - observed_ties + joint_ties

    # The Fenwick tree counts earlier observations strictly greater than this one.
    # Equal predictions are sorted by increasing observation and add no inversions.
    ranks = {value: rank for rank, value in enumerate(sorted(observed_counts), start=1)}
    tree = [0] * (len(ranks) + 1)
    discordant = 0
    for seen, (_, value) in enumerate(pairs):
        rank = ranks[value]
        prefix_count = 0
        index = rank
        while index:
            prefix_count += tree[index]
            index -= index & -index
        discordant += seen - prefix_count
        while rank < len(tree):
            tree[rank] += 1
            rank += rank & -rank
    return (comparable - 2 * discordant) / sqrt(denominator)


def grade_law5_summary(
    tier: AccuracyTier,
    measured_mape_pct: float | None,
    *,
    ranking: Sequence[tuple[float, float]] = (),
    require_ranking: bool = False,
) -> AccuracyGateSummary:
    """Grade a measured MAPE and matched ranks. Blind OOD always requires ranks."""
    limit = ACCURACY_TIER_THRESHOLDS[tier]
    tau = None
    if ranking:
        predicted, observed = cast(Iterable[tuple[float, ...]], zip(*ranking, strict=True))
        tau = kendall_tau_b(predicted, observed)
    if measured_mape_pct is None:
        return AccuracyGateSummary(tier, limit, None, tau, status="unmeasurable")

    rank_required = require_ranking or tier == "tier3_blind_ood_12pct"
    rank_passed = tau is not None and within_law5_limit(MIN_KENDALL_TAU_B, tau)
    passed = within_law5_limit(measured_mape_pct, limit) and (rank_passed or not rank_required)
    return AccuracyGateSummary(tier, limit, measured_mape_pct, tau, passed)


@dataclass(frozen=True, slots=True)
class DvfsEstimate:
    dvfs_estimation_mode: DvfsMode
    nominal_mhz: float
    calibration_mhz: float
    intervals: tuple[ClockIntervalSample, ...]
    provenance: str

    def __post_init__(self) -> None:
        if self.dvfs_estimation_mode not in _DVFS_MODES:
            raise ValueError(f"unknown_dvfs_mode:{self.dvfs_estimation_mode}")
        if (
            not self.intervals
            or self.intervals[0].start_ns != 0
            or any(a.start_ns >= b.start_ns for a, b in zip(self.intervals, self.intervals[1:], strict=False))
            or not _positive_finite(self.nominal_mhz)
            or not _positive_finite(self.calibration_mhz)
            or any(not _positive_finite(sample.mhz) for sample in self.intervals)
        ):
            raise ValueError("invalid_dvfs_intervals")

@dataclass(frozen=True, slots=True)
class ReconciliationWaterfall:
    delta1_dvfs_ns: int
    delta2_host_bubble_ns: int
    delta3_lowering_ns: int
    delta4_extra_ns: int
    delta5_missing_ns: int
    delta6_communication_ns: int
    delta7_matched_physics_ns: int
    delta8_overlap_ns: int
    waterfall_residual_ns: int
    integer_conservation_ns: int
    flags: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.flags

@dataclass(frozen=True, slots=True)
class LedgerSidecar:
    filename: str
    sha256: str
    record_counts: tuple[tuple[str, int], ...]

@dataclass(frozen=True, slots=True)
class Layer1OpDiff:
    occurrence_key: OccurrenceKey | None
    semantic_region: str
    family: str
    pred_aclnn_symbol: str | None
    obs_kernel_name: str | None
    obs_kernel_type: str | None
    match_status: Literal["matched", "missing_in_silicon", "extra_in_silicon"]
    pred_core_type: ReconciliationCoreType | None = None
    obs_core_type: ReconciliationCoreType | None = None
    pred_duration_us: float | None = None
    obs_duration_us: float | None = None
    obs_wait_time_us: float | None = None
    pred_l_star_us: float | None = None
    ratio_obs_over_pred: float | None = None
    ape_pct: float | None = None
    signed_bias_pct: float | None = None
    pred_mfu: float | None = None
    obs_mfu: float | None = None
    pred_mbu: float | None = None
    obs_mbu: float | None = None
    pred_bound_type: str | None = None
    obs_bound_type: str | None = None
    l_star_floor_breach: bool = False
    fuzzy_match: bool = False
    communication: bool = False
    abi_diff: tuple[str, ...] = ()
    one_click_repro_cmd: str | None = None
    pred_duration_ns: int | None = None
    obs_duration_ns: int | None = None
    obs_dominant_pipe: str | None = None
    obs_block_num: int | None = None
    obs_mix_block_num: int | None = None
    pipe_bottleneck_match: bool | None = None
    pred_block_num: int | None = None
    pred_mix_block_num: int | None = None
    alignment_certification: AlignmentCertification = "unmatched"

@dataclass(frozen=True, slots=True)
class Layer2RegionDiff:
    layer_index: int | None
    region_kind: str
    pred_kernel_count: int
    obs_kernel_count: int
    matched_count: int
    missing_pred_symbols: tuple[str, ...]
    extra_obs_kernels: tuple[str, ...]
    pred_subtotal_us: float
    obs_subtotal_us: float
    subtotal_ape_pct: float | None
    subtotal_signed_bias_pct: float | None
    pred_share_pct: float
    obs_share_pct: float
    region_id: str
    obs_busy_union_us: float | None = None
    obs_wall_span_us: float | None = None
    obs_overlap_saved_us: float | None = None
    obs_compute_busy_us: float | None = None
    obs_comm_busy_us: float | None = None

@dataclass(frozen=True, slots=True)
class Layer3CommDiff:
    collective_kind: ReconciliationCollectiveKind
    fabric_tier: str
    group_size: int
    pred_wire_bytes: int
    obs_payload_bytes: int | None
    wire_bytes_ratio: float | None
    pred_total_comm_us: float
    obs_total_comm_us: float
    pred_exposed_comm_us: float
    obs_exposed_comm_us: float
    pred_overlap_ratio: float
    obs_overlap_ratio: float
    pred_eff_busbw_gbps: float | None
    obs_eff_busbw_gbps: float | None
    rank_straggler_ratio: float | None
    link_service_gbps: float | None = None
    rank_straggler_rank_count: int | None = None
    wire_est_us: float | None = None
    entry_skew_us: float | None = None

@dataclass(frozen=True, slots=True)
class Layer4HostBubbleDiff:
    capture_mode: ReconciliationCaptureMode | None
    pred_step_span_us: float
    obs_wall_span_us: float
    pred_device_busy_union_us: float
    obs_device_busy_union_us: float
    pred_exposed_host_bubble_us: float
    obs_exposed_host_bubble_us: float
    obs_largest_internal_bubble_us: float | None
    obs_underfeed_bubble_ratio: float | None
    obs_exposed_aicpu_us: float | None
    obs_median_wait_time_us: float | None
    pred_eager_over_aclgraph_speedup: float | None
    obs_eager_over_aclgraph_speedup: float | None
    suspected_driver_wait_bias: bool
    pred_host_dispatch_work_us: float
    obs_host_dispatch_gap_us: float | None
    obs_exposed_device_wait_us: float = 0.0

    @property
    def pred_host_service_us(self) -> float:
        return self.pred_exposed_host_bubble_us

    @property
    def obs_host_service_us(self) -> float:
        return self.obs_exposed_host_bubble_us

@dataclass(frozen=True, slots=True)
class OpResidualSummary:
    symbol: str
    family: str
    count: int
    p50_ape_pct: float
    p95_ape_pct: float
    max_ape_pct: float

@dataclass(frozen=True, slots=True)
class ScorecardFamilyRow:
    label: str
    sample_count: int
    total_obs_ms: float = 0.0
    p50_ape_pct: float | None = None
    p90_ape_pct: float | None = None
    weighted_abs_err_pct: float | None = None
    weighted_signed_err_pct: float | None = None
    plus_minus_cancel_pct: float | None = None
    l_star_gt_obs_breaches: int = 0
    block_num_exact_pct: float | None = None
    block_num_within10_pct: float | None = None
    pipe_bottleneck_match_pct: float | None = None

    def __post_init__(self) -> None:
        for field, value in (
            ("sample_count", self.sample_count), ("l_star_gt_obs_breaches", self.l_star_gt_obs_breaches),
        ):
            if not _nonnegative_int(value):
                raise ValueError(f"{field}_must_be_non_negative_int")
        if not _nonnegative_finite(self.total_obs_ms):
            raise ValueError("total_obs_ms_must_be_finite_and_non_negative")
        for field, error in (
            ("p50_ape_pct", self.p50_ape_pct), ("p90_ape_pct", self.p90_ape_pct),
            ("weighted_abs_err_pct", self.weighted_abs_err_pct),
            ("plus_minus_cancel_pct", self.plus_minus_cancel_pct),
        ):
            if error is not None and not _nonnegative_finite(error):
                raise ValueError(f"{field}_must_be_finite_and_non_negative")
        if self.weighted_signed_err_pct is not None and not _finite_number(self.weighted_signed_err_pct):
            raise ValueError("weighted_signed_err_pct_must_be_finite")
        for field, pct in (
            ("block_num_exact_pct", self.block_num_exact_pct),
            ("block_num_within10_pct", self.block_num_within10_pct),
            ("pipe_bottleneck_match_pct", self.pipe_bottleneck_match_pct),
        ):
            if pct is not None and (not _finite_number(pct) or not 0.0 <= pct <= 100.0):
                raise ValueError(f"{field}_must_be_finite_and_between_0_and_100")

@dataclass(frozen=True, slots=True)
class Scorecard3DReport:
    schema_version: Literal["mindie-profiler.scorecard-3d/1"] = SCORECARD_3D_SCHEMA_V1
    families: tuple[ScorecardFamilyRow, ...] = ()
    real_pmu_ops: int = 0
    prior_fallback_ops: int = 0
    source_label: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != SCORECARD_3D_SCHEMA_V1:
            raise ValueError(f"unknown_scorecard_3d_schema_version:{self.schema_version}")
        if not _nonnegative_int(self.real_pmu_ops):
            raise ValueError("real_pmu_ops_must_be_non_negative_int")
        if not _nonnegative_int(self.prior_fallback_ops):
            raise ValueError("prior_fallback_ops_must_be_non_negative_int")

@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    schema_version: Literal["mindie-sim.reconciliation-report/2", "mindie-profiler.reconciliation-report/3"]
    receipt_sha256: str
    physical_plan_sha256: str
    hardware_env_sha256: str
    scope: ReconciliationScope
    sku_id: str
    driver_version: str | None
    capture_uri: str
    capture_sha256: str
    disjoint_from_fit_lineage: bool
    layer1_ops: tuple[Layer1OpDiff, ...]
    layer2_regions: tuple[Layer2RegionDiff, ...]
    layer3_comms: tuple[Layer3CommDiff, ...]
    layer4_host_bubble: Layer4HostBubbleDiff
    overall_step_ape_pct: float | None
    overall_step_signed_bias_pct: float | None
    overall_op_mape_pct: float | None
    overall_op_p90_ape_pct: float | None
    regression_flags: tuple[str, ...]
    dvfs: DvfsEstimate | None = None
    waterfall: ReconciliationWaterfall | None = None
    accuracy_gate: AccuracyGateSummary | None = None
    non_kernel_records: tuple[ObservedNonKernelRecord, ...] = ()
    non_kernel_sidecar: LedgerSidecar | None = None
    exposed_bucket_gates: tuple[tuple[str, AccuracyGateSummary], ...] = ()
    op_residuals: tuple[OpResidualSummary, ...] = ()
    supporting_capture_sha256s: tuple[str, ...] = ()
    decode_step_selection: ObservedStepSelection | None = None
    scorecard_3d: Scorecard3DReport | None = None
    alignment_inconsistent: bool = False
    qwen4_exp_sync: Qwen4ExpSyncEvidence | None = None

class ReconciliationIntegrityError(ValueError):
    """Invalid reconciliation evidence, provenance, or conservation."""


_CANN_PACKAGE_ABI_BACKENDS = frozenset({"cann_aclnn", "hccl_mc2"})
_CLASSIFIER_CACHE_SIZE = 8192

_OBSERVED_FAMILIES: tuple[ObservedKernelFamily, ...] = get_args(ObservedKernelFamily)

_SIGNATURE_SEPARATOR = re_compile(r"[^a-z0-9]+")
_NATIVE_API_OPERATOR = re_compile(r"[a-z][a-z0-9]*(?P<operator>[A-Z][A-Za-z0-9]*)(?:_.*)?")
_SHORT_OPERATOR_SIGNATURE = re_compile(r"(mm|adds?|muls?|subs?|cat|index)(?:v?\d+)?$")
# The captured Ascend DeepGEMM symbols encode dense (0) and grouped (1) in GemmType.
_DEEP_GEMM_SIGNATURE = re_compile(r"zn9deepgemm(?:14bf16|13fp8)gemmimpl.*gemmtypee([01])e")
_HCCL_AICPU_KERNEL = re_compile(r"hcom_(?P<op>[a-z_]+)_aicpukernel(?:(?:_\d+)*|_[a-z0-9-]+_\d+_\d+)")
_HCCL_AICPU_SCHEDULERS = frozenset({
    "allreduceaicpukernel", "allgatheraicpukernel", "reducescatteraicpukernel",
    "alltoallaicpukernel", "alltoallvaicpukernel", "sendaicpukernel",
    "receiveaicpukernel", "broadcastaicpukernel", "hccllaunchaicpukernel",
})
_COLLECTIVE_SIGNATURES: tuple[tuple[str, ReconciliationCollectiveKind], ...] = (
    ("matmulallreduce", "matmul_allreduce"),
    ("matmulreducescatter", "matmul_reducescatter"), ("allgathermatmul", "allgather_matmul"),
    ("moedistributedispatch", "mc2_dispatch"), ("mc2dispatch", "mc2_dispatch"),
    ("moedistributecombine", "mc2_combine"), ("mc2combine", "mc2_combine"),
    ("alltoallv", "alltoallv"), ("alltoall", "alltoall"),
    ("allgather", "allgather"), ("allreduce", "allreduce"),
    ("reducescatter", "reducescatter"),
    ("ringsendrecv", "pp_p2p"), ("sendrecv", "pp_p2p"), ("send", "pp_p2p"), ("recv", "pp_p2p"),
    ("receive", "pp_p2p"),
    ("ppp2p", "pp_p2p"), ("pcpdcp", "pcp_dcp"), ("directpeer", "direct_peer"),
)
_MOE_ROUTING_SIGNATURES = (
    "moeinitrouting", "moegatingtopk", "moetokenpermute", "moetokenunpermute",
    "moefinalizerouting", "moetopksoftmax", "topksoftmax", "topkgate",
)
_CANN_FAMILY_PREFIXES: tuple[tuple[ObservedKernelFamily, tuple[str, ...]], ...] = (
    ("grouped_gemm", ("groupedmatmul", "groupedgemm", "catlassgroupedgemm",
                      "kgroupedbf16gemm", "kgroupedfp8gemm", "mgroupedbf16gemm", "mgroupedfp8fp4gemm")),
    ("sparse_indexer", ("lightningindexer", "quantlightningindexer", "innerlightningindexer",
                       "innerquantlightningindexer", "vllmascendquantlightningindexer",
                       "vllmascendquantsparselightningindexer", "quantsparselightningindexer",
                       "glm5nextlightningindexerscorekernel",
                       "indexerregionscore", "msaindexscore", "keypool", "poolkeyindexer", "swaindex",
                       "z15metadatakernel4argsinterface", "z30kernelquantlightningindexer",
                       "z36kernelquantsparselightningindexer")),
    ("mqsmla", ("mqsmla", "z23mqsmlametadatakernel", "z30kernelmqsmlakernel")),
    ("mla_prolog", ("mlaprolog", "mlapreprocess")),
    ("paged_mla", ("pagedmla", "mixedquantsparseflashmla")),
    ("mla", ("sparseflashmla", "flashmla", "kvquantsparseflashattention", "ringmlaprefill",
             "zn6ascend7prefill10sparsefwd22sparseattnfwdkernel")),
    ("attention", ("fusedinferattentionscore", "promptflashattention", "increflashattention", "flashattention",
                   "fusionattention", "blocksparseattention", "sparseflashattention", "pagedattention",
                   "quantflashattn", "adablocksparseattention", "eagleblocksparseattention",
                   "eaglequantblocksparseattention", "genericblocksparseattention", "rainfusionattention",
                   "ringattentionupdate", "attentionupdate", "sparseattnsharedkv", "sparseattentionscore",
                   "attnresfwd", "genericblocksparseattentionmetadata", "gbsametadata", "fuseddcplsecombine")),
    ("kda", ("chunkkda", "recurrentkda", "fusedkdagating", "fusedrecurrentkda", "kda",
             "flanpustablenpuchunkkda", "chunkgateddeltarulefwdkernelhblockdim64kda", "commitkdastate")),
    ("gdn", ("gateddeltanet", "gateddeltarule", "gdn", "recurrentgateddeltarule",
             "chunkgateddeltarule", "fusedrecurrentgateddeltarule", "fusedgdngating", "commitgdnstate")),
    ("linear_attention", ("linearattention", "chunkfwdh", "chunkfwdo", "mamba")),
    ("causal_conv", ("causalconv1d", "pleconvkernel", "pleconvwritebackkernel")),
    ("cache_store", ("reshapeandcache", "scattercache", "scatterpakvcache", "kvrmsnormropecache",
                     "minimaxqknormropecache", "indexerquantcache", "kvcompressepilog", "indexercompressepilog",
                     "storekv", "cacheupdatekernel", "zerokvblockskernel", "compressor", "scatterpacache",
                     "computeslotmapping", "writemxfp4indexercache")),
    ("cache_transfer", ("kvtransfer", "swapblocks", "pagedcacheload", "copypcpkvcache", "lbprefetchweights",
                        "gatherpakvcache", "batchmemcpykernel", "copyconvstate", "compactconvstate")),
    ("norm", ("rmsnorm", "addrmsnorm", "layernorm", "addlayernorm", "adalayernorm", "gemmarmsnorm",
              "normropeconcat", "l2norm", "splitqkvrmsnormmrope", "splitqkvrmsnormrope",
              "splitqkvnormrope", "qsarmsnormmrope",
              "normforwardkernel", "fusedehnorm")),
    ("rotary", ("rotarymul", "rotarypositionembedding", "applyrotarypos", "inplacepartialrotarymul", "tritonrope",
                "interleaverope", "prepareropepositions", "precomputeropecossin")),
    ("quant", ("dynamicquant", "quantize", "dequantize", "antiquant", "ascendquant", "dynamicblockquant",
               "dequantswigluquant", "dequantsituquant", "quantfouroversix", "dynamicmxquant", "swigluquant",
               "catlassduallevelquantmx", "catlassepilogueblockblockquantduallevelmx", "pertokencastpacked",
               "situmxquant", "antimxquant", "zn9deepgemm12transformsf")),
    ("matrix", ("batchmatmul", "matmul", "gemm", "quantmatmul", "weightquantbatchmatmul", "quantbatchmatmul",
                "transposebatchmatmul", "transposequantbatchmatmul", "catlassgemmblockmmad",
                "bf16gemm", "fp8fp4gemm", "eagleffn", "addmm", "triangularsolve")),
    ("embedding", ("embedding", "engramint8gatherdequant", "engramhostuvagatherdequant", "engramreqindex",
                   "indexselect", "gatherv2", "gatherv3", "gatherelements", "plengramids")),
    ("sampling", ("multinomial", "topksampling", "topp", "topk", "deepselecttopk", "combinesampledanddrafttokens",
                 "zn18topkselectascend18topkselectkernel", "zn23topkselectascendfp3218topkselectkernel",
                 "applytopktopp", "argmax", "categorical", "dsarandomuniform", "rejectiongreedysample",
                 "probabilisticrejection", "rejectionsampler", "resamplekernel", "getnumsampledandrejected",
                 "gatherdraftsampled", "scatternumaccepted", "applyallpenalties")),
    ("elementwise", ("inplacemaskedfill", "gather", "swiglu", "swiglustepkernel", "clippedswiglu", "geglu", "gelu", "silu", "relu", "cast", "softmax", "concat", "clamp",
                     "constantpad", "clipbyvalue", "inplacezero", "inplacefill", "zeroslike", "memset", "padv3",
                     "slice", "viewcopy", "inplacecopy", "tensormove", "tile", "fill", "maskedfill", "greater", "less",
                     "logicaland", "logicalnot", "logicalor", "range", "inplacescatter", "scatterelements", "scatterndupdate", "scatterupdate",
                     "abs", "asstrided", "cumsum", "equal", "floordiv", "floormod", "foreachaddlist",
                     "histogram", "indexadd", "indexput", "linearindex", "maximum", "minimum", "neg",
                     "notequal", "onehot", "pows", "realdiv", "reducemean", "reducesum", "repeatinterleave",
                     "rsqrt", "searchsorted", "selectv2", "sigmoid", "softplus", "sqrt", "tanh", "transpose",
                     "hcpost", "hcpre", "hccombine", "hcgatemix", "hcsilukernel", "engramgate", "engramgatea3kernel",
                     "hcinvrms", "hcinverserms", "hcsinkhorn", "hcaffine", "hcnormalizescalebiasgate",
                     "textgatedresidual", "laurellowrankresidual", "mhcpre", "inplaceindexcopy", "netensor")),
    ("super_kernel", ("superkernel", "skplaceholderkernel", "skscopekernel")),
)
# Keep the class name for buffer methods whose bare names are ambiguous.
_QUALIFIED_KERNEL_FAMILIES: dict[str, ObservedKernelFamily] = {
    "hyper_connections.hc_sinkhorn": "elementwise",
    "epbuffer.combine": "moe_transport",
    "epbuffer.dispatch": "moe_transport",
    "epbuffer.lb_reduce_grads": "moe_transport",
    "engrambuffer.fetch": "cache_transfer",
    "engrambuffer.write": "cache_store",
    "_c_ascend.dispatch_ffn_combine": "moe_transport",
    "cann_ops_transformer.ops.mega_moe": "moe_transport",
}
# These operators and device entrypoints have short or implementation-specific names.
_EXACT_KERNEL_FAMILIES: dict[str, ObservedKernelFamily] = {
    "mean": "elementwise", "div": "elementwise", "divs": "elementwise", "situ": "elementwise",
    "mul": "elementwise", "outputgate": "attention", "outputinverserotary": "rotary",
    "indexcheck": "embedding", "gatherlookbackkernel": "embedding", "hashidskernel": "embedding",
    "lookup": "embedding",
    "scalarincrementkernel": "elementwise", "simdvectoraddkernel": "elementwise", "pack": "elementwise",
    "biaskernel": "elementwise", "plegatekernel": "elementwise", "postupdatekernel": "elementwise",
    "hcsplitsinkhorntritonkernel": "elementwise", "outinvrmskernel": "elementwise",
    "gatherreplaybatchkernel": "elementwise", "prepareinputspaddedkernel": "elementwise",
    "tokenrequestmappingkernel": "elementwise", "tokenbincountsandmaskkernel": "elementwise",
    "sort": "sampling", "computelocallogitsstatskernel": "sampling",
    "ngramscankernel": "sampling", "ngramfinalizekernel": "sampling",
    "selectorwalkkernelascend": "sampling", "round": "elementwise",
    "buildkeypoolmetadatakernel": "sparse_indexer", "compressqsagroupskernel": "sparse_indexer",
    "gatherpoolcache": "sparse_indexer",
    "scatterkscalekernel": "cache_store",
    "packqsagroupindiceskernel": "sparse_indexer", "preparenonemptykeypoolinputskernel": "sparse_indexer",
    "storeqsarowskernel": "sparse_indexer", "writekeypoolcacheskernel": "sparse_indexer",
    "buildwindowindiceskernel": "sparse_indexer", "expandidxmappingkernel": "sparse_indexer",
    "foldindexerrows": "sparse_indexer", "indextopkpostprocesskernel": "sparse_indexer",
    "packindiceskernel": "sparse_indexer", "prefillindexscorepreparefortopkkernel": "sparse_indexer",
    "prepareindexerindiceskernel": "sparse_indexer", "decodeqkscorekernel": "sparse_indexer",
    "mergecandidates": "sparse_indexer", "mergeownerprefix": "sparse_indexer",
    "packsortedcandidates": "sparse_indexer",
    "updatedecode": "sparse_indexer", "updateprefill": "sparse_indexer", "updateverify": "sparse_indexer",
    "chunklocalcumsumvectorkernel": "linear_attention", "chunkglafwdkernelo": "linear_attention",
    "fusedqkvzbasplitreshapecatkernel": "elementwise", "fusedgdnpreparekernel": "linear_attention",
    "chunkfwdkernelo": "linear_attention", "chunkscaleddotkktfwdkernel": "linear_attention",
    "merge16x16to64x64inversekernel": "linear_attention",
    "gatherinitialstateskernel": "linear_attention", "recomputewufwdkernel": "linear_attention",
    "gatherssmstateskernel": "linear_attention", "scatterssmstateskernel": "linear_attention",
    "postprocessmambafusedkernel": "linear_attention", "precopymambaalignfusedkernel": "linear_attention",
    "preprocessmambaalignfusedkernel": "linear_attention", "writeoutput": "kda",
    "merge16x16to64x64inversekernelkda": "kda", "preparecommitplankernel": "linear_attention",
    "fuseddcplsecombinekernel": "attention", "fusedmergekernel": "attention",
    "packdcpoutputlsekernel": "attention",
    "packdcpoutputlsebatchedkernel": "attention", "qgatherprepheadmajorkernel": "attention",
    "copyqsafiaoutputkernel": "attention", "initializeqsamaskwordskernel": "attention",
    "prepareqsamaskwordskernel": "attention", "prepareqsagbsarowskernel": "attention",
    "normalizedcpcandidates": "sampling", "packcandidates": "sampling",
    "preparelocalsortinputs": "sampling", "remapsort": "sampling",
    "packt1peer": "cache_transfer", "packtokenpeer": "cache_transfer", "packtokenpeertiled": "cache_transfer",
    "poolkernel": "cache_store", "applywritekernel": "cache_store",
    "buildc2ringmetadatakernel": "cache_store", "buildpackedcacheslotmappingkernel": "cache_store",
    "gatherblocktableskernel": "cache_store", "prepareposseqlenskernel": "elementwise",
    "prepareprefillinputskernel": "elementwise",
    "offloadentrygatherops": "cache_transfer", "offloadkvexchangeops": "cache_transfer",
    "offloadsparsecopyops": "cache_transfer",
    "aclrtmemcpyasync": "sdma", "aclrtmemcpybatchasync": "sdma",
}

def _operator_label(label: str) -> str:
    """Recover the C API operator name from a native symbol."""
    stem = extract_cann_compound_api_stem(label) or label
    operator = strip_cann_host_api_prefix(stem)
    if operator != stem:
        return operator
    signature = lookup_abi_signature(name=label)
    if (signature is not None and signature.ecosystem in _CANN_PACKAGE_ABI_BACKENDS
            and (match := _NATIVE_API_OPERATOR.fullmatch(signature.abi_id))):
        return match["operator"]
    if classify_cann_op(label).family is not None and (match := _NATIVE_API_OPERATOR.fullmatch(label)):
        return match["operator"]
    return label


_KernelClassifier = Callable[[str, str], tuple[ObservedKernelFamily, ReconciliationCollectiveKind | None]]
_cache_kernel_classifier: Callable[[_KernelClassifier], _KernelClassifier] = lru_cache(maxsize=_CLASSIFIER_CACHE_SIZE)


@_cache_kernel_classifier
def classify_observed_kernel_signature(name: str, kernel_type: str) -> tuple[ObservedKernelFamily, ReconciliationCollectiveKind | None]:
    """Classify CANN operator signatures before falling back to a capture label."""
    if _SIGNATURE_SEPARATOR.sub("", name.casefold()) in _HCCL_AICPU_SCHEDULERS:
        return "hccl_aicpu_schedule", None
    if kernel_type.strip().casefold() in {"ai_cpu", "aicpu"}:
        kernel_type = ""
    canonical = classify_cann_op(name, kernel_type)
    broadcast = classify_cann_broadcast(name, kernel_type)
    if broadcast in {"HCCL_Comm", "HCCL_AICPU_Sched"}:
        return "collective", "broadcast"
    if canonical.family == broadcast == "Copy_Layout":
        return "elementwise", None
    if (canonical.family == "HCCL_AICPU_Sched"
            or _SIGNATURE_SEPARATOR.sub("", kernel_type.casefold()) in _HCCL_AICPU_SCHEDULERS):
        # The collective type and its numbered device occurrences are transport records.
        operations = {
            cast(str, match.group("op")).replace("_", "") for label in (kernel_type, name)
            if (match := _HCCL_AICPU_KERNEL.fullmatch(label.strip().casefold()))
        }
        for prefix, kind in _COLLECTIVE_SIGNATURES:
            if prefix in operations:
                return "collective", kind
        return "hccl_aicpu_schedule", None
    if canonical.family == "SDMA":
        return "sdma", None
    qualified_labels: tuple[str, ...] = (kernel_type.strip(), name.strip())
    if extract_cann_compound_api_stem(name):
        # msprof appends the reported op type after the host API and device kernel.
        qualified_labels += (name.strip().rsplit("_", 1)[-1],)
    labels = tuple(label.rsplit(".", 1)[-1] for label in qualified_labels)
    tokens = tuple(_SIGNATURE_SEPARATOR.sub("", label.casefold()) for label in labels)
    operator_labels = tuple(_operator_label(label).casefold() for label in labels)
    operators = tuple(
        _SIGNATURE_SEPARATOR.sub("", label).removeprefix("npu").removeprefix("hcom").removeprefix("hccl")
        for label in operator_labels
    )
    # A fused collective signature is stronger evidence than a generic MatMul label.
    for prefix, kind in _COLLECTIVE_SIGNATURES:
        for token, operator in zip(tokens, operators, strict=True):
            if operator == prefix or (operator.startswith(prefix) and (
                token != operator or prefix not in ("send", "recv", "receive")
            )):
                family: ObservedKernelFamily = "moe_transport" if kind in ("mc2_dispatch", "mc2_combine") else "collective"
                return family, kind
    if canonical.family == "MoE_MC2":
        return "moe_transport", None
    if any(operator.startswith(_MOE_ROUTING_SIGNATURES) for operator in operators):
        return "moe_routing", None
    for qualified_label, operator, token in zip(qualified_labels, operators, tokens, strict=True):
        if qualified_family := _QUALIFIED_KERNEL_FAMILIES.get(qualified_label.casefold()):
            return qualified_family, None
        # A reported type can identify a family even when its registry alias is ambiguous.
        for candidate in dict.fromkeys((operator, token), False):
            if gemm := _DEEP_GEMM_SIGNATURE.match(candidate):
                return ("grouped_gemm" if gemm.groups("")[0] == "1" else "matrix"), None
            if exact_family := _EXACT_KERNEL_FAMILIES.get(candidate):
                return exact_family, None
            for family, prefixes in _CANN_FAMILY_PREFIXES:
                if candidate.startswith(prefixes):
                    return family, None
    for operator, label in zip(operators, operator_labels, strict=True):
        stem = _SIGNATURE_SEPARATOR.split(label.lstrip("_"), maxsplit=1)[0]
        if match := _SHORT_OPERATOR_SIGNATURE.fullmatch(operator) or _SHORT_OPERATOR_SIGNATURE.fullmatch(stem):
            short_op, = match.groups("")
            if short_op == "mm":
                return "matrix", None
            if short_op == "index":
                return "embedding", None
            return "elementwise", None
    for raw, token in zip(qualified_labels, tokens, strict=True):
        for family in _OBSERVED_FAMILIES:
            if raw.strip().casefold() == family:
                return family, None
        if token.startswith(("hcom", "hccl")):
            return "collective", None
    return "unknown", None
