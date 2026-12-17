# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ordered launch comparison and first-divergence root-cause attribution.

[Role] Implement ``explain_against_trace`` (``--against-trace``) to locate the
  exact first structural, order, geometry, stream, or signature divergence
  between expected simulated kernels and observed device trace kernels, then
  trace the divergence back to triggering Spec fields and policy decisions via
  ``CausalExplainMap``.
[Invariants] Never conceals missing/extra kernels or signature mismatches behind
  aggregate counts or LCS scores. Missing evidence is never treated as a match.
[Timeouts & Locks] Pure bounded in-memory sequence alignment; no I/O or locks.
[Side-Effect Policy] Read-only; never mutates traces or explain maps.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Final, Literal

from mindie_agent.contracts.cann_op_taxonomy import (
    extract_cann_compound_api_stem,
    is_cann_host_api_symbol,
)
from mindie_agent.sim.ir.affine_legalize import (
    GlueInitClassification,
    classify_glue_or_init_symbol,
    is_affine_glue_parent_api,
    requires_device_kernel_expansion,
)
from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .trace_map import BackwardCauseResult, CausalExplainMap

_NS_PER_US_INT: Final[int] = 1_000
_TWO_KERNEL_EXPANSION: Final[int] = 2
_CSV_DTYPE_NORM: Final[dict[str, str]] = {
    "dt_bf16": "bf16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "dt_float16": "fp16",
    "float16": "fp16",
    "fp16": "fp16",
    "half": "fp16",
    "dt_float": "fp32",
    "float": "fp32",
    "float32": "fp32",
    "fp32": "fp32",
    "double": "fp64",
    "float64": "fp64",
    "int8": "int8",
    "dt_int8": "int8",
    "int32": "int32",
    "dt_int32": "int32",
    "int64": "int64",
    "dt_int64": "int64",
    "uint8": "uint8",
    "uint64": "uint64",
    "bool": "bool",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
}

DivergenceKind = Literal[
    "none",
    "symbol_mismatch",
    "signature_mismatch",
    "missing_kernel",
    "extra_kernel",
    "unattributed_glue",
]
SignatureMismatchField = Literal[
    "rank",
    "step_id",
    "phase",
    "stream_id",
    "parent_call",
    "input_shapes",
    "output_shapes",
    "dtypes",
    "input_layouts",
    "output_layouts",
    "wait_events",
    "signal_events",
    "source_ports",
    "signature",
]
TraceGranularity = Literal["device_kernel", "parent_call"]
SliceAttributionKind = Literal[
    "device_kernel_expansion_present",
    "affine_glue",
    "abi_expansion_missing",
    "unattributed",
]
CorrespondenceStatus = Literal[
    "matched",
    "signature_mismatch",
    "missing",
    "extra",
    "replaced",
]
_SLICE_ATTRIBUTION_ORDER: Final[tuple[SliceAttributionKind, ...]] = (
    "device_kernel_expansion_present",
    "affine_glue",
    "abi_expansion_missing",
    "unattributed",
)


@dataclass(frozen=True, slots=True)
class KernelTraceEntry:
    """One ordered kernel launch entry for expected-vs-observed parity checks."""

    kernel_id: str
    symbol: str
    stream_id: int = 0
    input_shapes: tuple[tuple[int, ...], ...] = ()
    output_shapes: tuple[tuple[int, ...], ...] = ()
    dtypes: tuple[str, ...] = ()
    signature: str = ""
    duration_ns: int | None = None
    logical_op_id: str = ""
    parent_call: str = ""
    sub_index: int = 0
    sub_count: int = 1
    occurrence_key: OccurrenceKey | None = None
    rank: int | None = None
    step_id: int | None = None
    phase: str = ""
    logical_graph_sha256: str = ""
    parent_duration_ns: int | None = None
    granularity: TraceGranularity = "device_kernel"
    device_kernel_expansions: tuple[str, ...] = ()
    kernel_type: str = ""
    source_ports: tuple[str, ...] = ()
    input_layouts: tuple[str, ...] = ()
    output_layouts: tuple[str, ...] = ()
    wait_events: tuple[str, ...] = ()
    signal_events: tuple[str, ...] = ()
    has_affine_evidence: bool = False
    source_code_explicit_init: bool = False

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("trace_entry_symbol_required")
        if type(self.stream_id) is not int or self.stream_id < 0:
            raise ValueError(f"trace_entry_invalid_stream_id:{self.stream_id}")
        if self.duration_ns is not None and (
            type(self.duration_ns) is not int or self.duration_ns < 0
        ):
            raise ValueError(f"trace_entry_invalid_duration_ns:{self.duration_ns}")
        if self.parent_duration_ns is not None and (
            type(self.parent_duration_ns) is not int or self.parent_duration_ns < 0
        ):
            raise ValueError(f"trace_entry_invalid_parent_duration_ns:{self.parent_duration_ns}")
        if type(self.sub_index) is not int or self.sub_index < 0:
            raise ValueError(f"trace_entry_invalid_sub_index:{self.sub_index}")
        if type(self.sub_count) is not int or self.sub_count < 1 or self.sub_index >= self.sub_count:
            raise ValueError(f"trace_entry_invalid_sub_bounds:{self.sub_index}/{self.sub_count}")
        if self.rank is not None and (type(self.rank) is not int or self.rank < 0):
            raise ValueError(f"trace_entry_invalid_rank:{self.rank}")
        if self.step_id is not None and (type(self.step_id) is not int or self.step_id < 0):
            raise ValueError(f"trace_entry_invalid_step_id:{self.step_id}")

    def geometry_summary(self) -> str:
        return (
            f"rank={self.rank if self.rank is not None else '-'} "
            f"step={self.step_id if self.step_id is not None else '-'} "
            f"stream={self.stream_id} in={self.input_shapes} out={self.output_shapes} "
            f"dtypes={self.dtypes} layouts={self.input_layouts}->{self.output_layouts} "
            f"parent={self.parent_call or '-'} sig={self.signature or '-'}"
        )


@dataclass(frozen=True, slots=True)
class ParentCallTraceEntry:
    """API-level parent call paired with its ordered ``device_kernel_expansion`` sub-kernels."""

    kernel_id: str
    parent_call: str
    occurrence_key: OccurrenceKey
    rank: int
    step_id: int
    stream_id: int
    logical_op_id: str
    device_kernel_expansion: tuple[str, ...]
    duration_ns: int | None = None
    logical_graph_sha256: str = ""
    device_kernels: tuple[KernelTraceEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class LayeredKernelTrace:
    """Two-level parent-call and device-kernel trace extracted from a ``PhysicalKernelPlan``."""

    logical_graph_sha256: str
    physical_plan_sha256: str
    rank: int
    step_id: int | None
    phase: str
    parent_calls: tuple[ParentCallTraceEntry, ...]
    device_kernels: tuple[KernelTraceEntry, ...]


@dataclass(frozen=True, slots=True)
class SliceAttributionRecord:
    """Typed 4-way attribution record for a glue or tensor-initialization kernel."""

    category: SliceAttributionKind
    canonical_kernel: str
    role: str
    side: Literal["matched", "observed", "expected"]
    expected_index: int | None
    observed_index: int | None
    expected_kernel_id: str
    observed_kernel_id: str
    occurrence_key: OccurrenceKey | None = None
    rank: int | None = None
    step_id: int | None = None
    stream_id: int | None = None
    parent_call: str = ""
    duration_ns: int | None = None
    evidence_reason: str = ""

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "category": self.category,
            "canonical_kernel": self.canonical_kernel,
            "role": self.role,
            "side": self.side,
            "expected_index": self.expected_index,
            "observed_index": self.observed_index,
            "expected_kernel_id": self.expected_kernel_id,
            "observed_kernel_id": self.observed_kernel_id,
            "occurrence_key": list(self.occurrence_key) if self.occurrence_key is not None else None,
            "rank": self.rank,
            "step_id": self.step_id,
            "stream_id": self.stream_id,
            "parent_call": self.parent_call,
            "duration_ns": self.duration_ns,
            "evidence_reason": self.evidence_reason,
        }


@dataclass(frozen=True, slots=True)
class KernelCorrespondenceRecord:
    """Raw correspondence record between expected plan kernels and observed trace entries."""

    status: CorrespondenceStatus
    expected_index: int | None
    observed_index: int | None
    expected_kernel_id: str
    observed_kernel_id: str
    expected_symbol: str
    observed_symbol: str
    occurrence_key: OccurrenceKey | None = None
    rank: int | None = None
    step_id: int | None = None
    phase: str = ""
    expected_stream_id: int | None = None
    observed_stream_id: int | None = None
    expected_stream_ordinal: int | None = None
    observed_stream_ordinal: int | None = None
    parent_call: str = ""
    sub_index: int = 0
    sub_count: int = 1
    mismatch_fields: tuple[SignatureMismatchField, ...] = ()
    slice_attribution: SliceAttributionKind | None = None
    observed_duration_ns: int | None = None

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "status": self.status,
            "expected_index": self.expected_index,
            "observed_index": self.observed_index,
            "expected_kernel_id": self.expected_kernel_id,
            "observed_kernel_id": self.observed_kernel_id,
            "expected_symbol": self.expected_symbol,
            "observed_symbol": self.observed_symbol,
            "occurrence_key": list(self.occurrence_key) if self.occurrence_key is not None else None,
            "rank": self.rank,
            "step_id": self.step_id,
            "phase": self.phase,
            "expected_stream_id": self.expected_stream_id,
            "observed_stream_id": self.observed_stream_id,
            "expected_stream_ordinal": self.expected_stream_ordinal,
            "observed_stream_ordinal": self.observed_stream_ordinal,
            "parent_call": self.parent_call,
            "sub_index": self.sub_index,
            "sub_count": self.sub_count,
            "mismatch_fields": list(self.mismatch_fields),
            "slice_attribution": self.slice_attribution,
            "observed_duration_ns": self.observed_duration_ns,
        }


@dataclass(frozen=True, slots=True)
class SignatureMismatchDetail:
    """Detailed geometry, dtype, stream, or ABI signature mismatch on aligned kernels."""

    index: int
    expected_kernel_id: str
    observed_kernel_id: str
    symbol: str
    mismatch_fields: tuple[SignatureMismatchField, ...]
    expected_summary: str
    observed_summary: str
    root_spec_fields: tuple[str, ...] = ()
    root_policy_decisions: tuple[str, ...] = ()
    observed_index: int = -1

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "index": self.index,
            "observed_index": self.observed_index if self.observed_index >= 0 else self.index,
            "expected_kernel_id": self.expected_kernel_id,
            "observed_kernel_id": self.observed_kernel_id,
            "symbol": self.symbol,
            "mismatch_fields": list(self.mismatch_fields),
            "expected_summary": self.expected_summary,
            "observed_summary": self.observed_summary,
            "root_spec_fields": list(self.root_spec_fields),
            "root_policy_decisions": list(self.root_policy_decisions),
        }


@dataclass(frozen=True, slots=True)
class TraceDiffReport:
    """First-divergence diagnosis between expected and observed ordered kernel launches."""

    exact_order_match: bool
    expected_count: int
    observed_count: int
    first_divergence_index: int | None
    first_divergence_kind: DivergenceKind
    first_divergence_expected: KernelTraceEntry | None
    first_divergence_observed: KernelTraceEntry | None
    first_divergence_reason: str
    missing_kernel_count: int
    extra_kernel_count: int
    missing_kernels: tuple[KernelTraceEntry, ...]
    extra_kernels: tuple[KernelTraceEntry, ...]
    signature_mismatches: tuple[SignatureMismatchDetail, ...]
    first_divergence_spec_fields: tuple[str, ...] = ()
    first_divergence_policy_decisions: tuple[str, ...] = ()
    first_divergence_logical_ops: tuple[str, ...] = ()
    logical_graph_sha256: str = ""
    physical_plan_sha256: str = ""
    rank: int | None = None
    step_id: int | None = None
    phase: str = ""
    sampling_window: str = ""
    granularity: TraceGranularity = "device_kernel"
    exact_launch_claim_blocked: bool = False
    unattributed_count: int = 0
    unattributed_duration_ns: int = 0
    slice_attribution_counts: tuple[tuple[SliceAttributionKind, int], ...] = ()
    slice_attributions: tuple[SliceAttributionRecord, ...] = ()
    correspondence_details: tuple[KernelCorrespondenceRecord, ...] = ()

    def slice_attribution_count_map(self) -> dict[SliceAttributionKind, int]:
        counts: dict[SliceAttributionKind, int] = {k: 0 for k in _SLICE_ATTRIBUTION_ORDER}
        for key, value in self.slice_attribution_counts:
            counts[key] = value
        return counts

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "exact_order_match": self.exact_order_match,
            "expected_count": self.expected_count,
            "observed_count": self.observed_count,
            "first_divergence_index": self.first_divergence_index,
            "first_divergence_kind": self.first_divergence_kind,
            "first_divergence_expected": (
                self.first_divergence_expected.symbol
                if self.first_divergence_expected is not None
                else None
            ),
            "first_divergence_observed": (
                self.first_divergence_observed.symbol
                if self.first_divergence_observed is not None
                else None
            ),
            "first_divergence_reason": self.first_divergence_reason,
            "missing_kernel_count": self.missing_kernel_count,
            "extra_kernel_count": self.extra_kernel_count,
            "missing_kernels": [item.symbol for item in self.missing_kernels],
            "extra_kernels": [item.symbol for item in self.extra_kernels],
            "signature_mismatches": [item.to_dict() for item in self.signature_mismatches],
            "first_divergence_spec_fields": list(self.first_divergence_spec_fields),
            "first_divergence_policy_decisions": list(self.first_divergence_policy_decisions),
            "first_divergence_logical_ops": list(self.first_divergence_logical_ops),
            "logical_graph_sha256": self.logical_graph_sha256,
            "physical_plan_sha256": self.physical_plan_sha256,
            "rank": self.rank,
            "step_id": self.step_id,
            "phase": self.phase,
            "sampling_window": self.sampling_window,
            "granularity": self.granularity,
            "exact_launch_claim_blocked": self.exact_launch_claim_blocked,
            "unattributed_count": self.unattributed_count,
            "unattributed_duration_ns": self.unattributed_duration_ns,
            "slice_attribution_counts": {k: v for k, v in self.slice_attribution_count_map().items()},
            "slice_attributions": [item.to_dict() for item in self.slice_attributions],
            "correspondence_details": [item.to_dict() for item in self.correspondence_details],
        }


@dataclass(slots=True)
class _DiffAccumState:
    """Mutable accumulator for ordered kernel diff and 4-way Slice attribution."""

    exp: tuple[KernelTraceEntry, ...]
    obs: tuple[KernelTraceEntry, ...]
    exp_stream_ord: tuple[int, ...]
    obs_stream_ord: tuple[int, ...]
    explain_map: CausalExplainMap | None
    missing: list[KernelTraceEntry] = field(default_factory=list)
    extra: list[KernelTraceEntry] = field(default_factory=list)
    sig_mismatches: list[SignatureMismatchDetail] = field(default_factory=list)
    correspondence: list[KernelCorrespondenceRecord] = field(default_factory=list)
    slice_attributions: list[SliceAttributionRecord] = field(default_factory=list)
    aligned_pairs: list[tuple[int, int]] = field(default_factory=list)
    sig_mismatch_by_exp_idx: dict[int, int] = field(default_factory=dict)
    first_sym_idx: int | None = None
    first_sym_kind: DivergenceKind = "none"
    first_sym_exp: KernelTraceEntry | None = None
    first_sym_obs: KernelTraceEntry | None = None
    first_sym_reason: str = ""

    def set_first_symbol_divergence(
        self,
        *,
        idx: int,
        kind: DivergenceKind,
        exp_entry: KernelTraceEntry | None,
        obs_entry: KernelTraceEntry | None,
        reason: str,
    ) -> None:
        if self.first_sym_idx is None:
            self.first_sym_idx = idx
            self.first_sym_kind = kind
            self.first_sym_exp = exp_entry
            self.first_sym_obs = obs_entry
            self.first_sym_reason = reason


def _diff_fields(
    expected: KernelTraceEntry, observed: KernelTraceEntry,
) -> tuple[SignatureMismatchField, ...]:
    diffs: list[SignatureMismatchField] = []
    if expected.rank is not None and observed.rank is not None and expected.rank != observed.rank:
        diffs.append("rank")
    if expected.step_id is not None and observed.step_id is not None and expected.step_id != observed.step_id:
        diffs.append("step_id")
    if expected.phase and observed.phase and expected.phase.casefold() != observed.phase.casefold():
        diffs.append("phase")
    if expected.stream_id != observed.stream_id:
        diffs.append("stream_id")
    if expected.parent_call and observed.parent_call and expected.parent_call != observed.parent_call:
        diffs.append("parent_call")
    if expected.input_shapes != observed.input_shapes:
        diffs.append("input_shapes")
    if expected.output_shapes != observed.output_shapes:
        diffs.append("output_shapes")
    if expected.dtypes != observed.dtypes:
        diffs.append("dtypes")
    if expected.input_layouts and observed.input_layouts and expected.input_layouts != observed.input_layouts:
        diffs.append("input_layouts")
    if expected.output_layouts and observed.output_layouts and expected.output_layouts != observed.output_layouts:
        diffs.append("output_layouts")
    if expected.wait_events != observed.wait_events:
        diffs.append("wait_events")
    if expected.signal_events != observed.signal_events:
        diffs.append("signal_events")
    if expected.source_ports and observed.source_ports and expected.source_ports != observed.source_ports:
        diffs.append("source_ports")
    if expected.signature != observed.signature:
        diffs.append("signature")
    return tuple(diffs)


def _trace_causes(
    entry: KernelTraceEntry | None, explain_map: CausalExplainMap | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if entry is None or explain_map is None:
        return (), (), ()
    cause: BackwardCauseResult = explain_map.backward_from_kernel(entry.kernel_id)
    if (
        not cause.spec_fields
        and not cause.policy_decisions
        and not cause.logical_ops
        and "#" in entry.kernel_id
    ):
        cause = explain_map.backward_from_kernel(entry.kernel_id.split("#", 1)[0])
    if (
        not cause.spec_fields
        and not cause.policy_decisions
        and not cause.logical_ops
        and entry.logical_op_id
    ):
        cause = explain_map.backward("logical_op", entry.logical_op_id)
    spec_fields = tuple(sorted({node.node_id for node in cause.spec_fields}))
    decisions = tuple(sorted({node.node_id for node in cause.policy_decisions}))
    logical_ops = tuple(sorted({node.node_id for node in cause.logical_ops}))
    if not logical_ops and entry.logical_op_id:
        logical_ops = (entry.logical_op_id,)
    return spec_fields, decisions, logical_ops


def _parse_csv_shapes(raw: str) -> tuple[tuple[int, ...], ...]:
    cleaned = raw.strip().strip('"').strip()
    if not cleaned or cleaned.upper() == "N/A":
        return ()
    shapes: list[tuple[int, ...]] = []
    for part in cleaned.split(";"):
        token = part.strip().strip('"').strip()
        if not token or token.upper() == "N/A":
            continue
        dims: list[int] = []
        valid = True
        for dim_str in token.split(","):
            d = dim_str.strip()
            if not d or not d.isdigit():
                valid = False
                break
            dims.append(int(d))
        if valid and dims:
            shapes.append(tuple(dims))
    return tuple(shapes)


def _parse_csv_dtypes(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().strip('"').strip()
    if not cleaned or cleaned.upper() == "N/A":
        return ()
    out: list[str] = []
    for part in cleaned.split(";"):
        token = part.strip().strip('"').strip()
        if not token or token.upper() in {"N/A", "NULL", "DT_UNDEFINED"}:
            continue
        low = token.lower()
        norm = _CSV_DTYPE_NORM.get(low)
        out.append(norm if norm is not None else low)
    return tuple(out)


def _parse_csv_layouts(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().strip('"').strip()
    if not cleaned or cleaned.upper() == "N/A":
        return ()
    out: list[str] = []
    for part in cleaned.split(";"):
        token = part.strip().strip('"').strip()
        if not token or token.upper() in {"N/A", "NULL"}:
            continue
        out.append(token.upper())
    return tuple(out)


def _parse_csv_tokens(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().strip('"').strip()
    if not cleaned or cleaned.upper() in {"N/A", "NULL"}:
        return ()
    return tuple(part.strip() for part in cleaned.split(";") if part.strip())


def _parse_optional_nonneg_int(raw: str, default: int = 0) -> int:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return default
    try:
        val = int(cleaned)
    except ValueError:
        return default
    return val if val >= 0 else default


def _parse_strict_optional_int(raw: str, *, field_name: str, row_index: int) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return None
    try:
        val = int(cleaned)
    except ValueError as exc:
        raise ModelingError(
            f"trace_invalid_csv_{field_name}:row={row_index}:value={cleaned!r}"
        ) from exc
    if val < 0:
        raise ModelingError(f"trace_negative_csv_{field_name}:row={row_index}:value={val}")
    return val


def load_kernel_details_csv(
    path: str | Path,
    *,
    iteration_id: int | None = None,
    phase: str | None = None,
    device_id: int | None = None,
    limit: int | None = None,
) -> tuple[KernelTraceEntry, ...]:
    """Read an Ascend msprof ``kernel_details.csv`` into ordered ``KernelTraceEntry`` records."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"kernel_details_csv_not_found:{csv_path}")
    entries: list[KernelTraceEntry] = []
    seen_steps: set[int] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = csv.reader(handle)
        header = next(raw_rows, None)
        if not header:
            return ()
        col_index = {col.strip(): i for i, col in enumerate(header)}

        def cell(values: list[str], *names: str) -> str:
            for col_name in names:
                pos = col_index.get(col_name)
                if pos is not None and pos < len(values):
                    text = values[pos].strip()
                    if text:
                        return text
            return ""

        for idx, values in enumerate(raw_rows):
            iter_val = _parse_strict_optional_int(
                cell(values, "Iteration ID"), field_name="iteration_id", row_index=idx,
            )
            step_val = _parse_strict_optional_int(
                cell(values, "Step ID"), field_name="step_id", row_index=idx,
            )
            if iter_val is not None and step_val is not None and iter_val != step_val:
                raise ModelingError(
                    f"trace_conflicting_csv_step_keys:row={idx}:iteration={iter_val}:step={step_val}"
                )
            row_step = iter_val if iter_val is not None else step_val
            if iteration_id is not None and row_step is not None and row_step != iteration_id:
                continue
            raw_phase = cell(values, "Phase")
            if phase is not None and raw_phase and raw_phase.lower() != phase.strip().lower():
                continue
            row_dev = _parse_strict_optional_int(
                cell(values, "Device_id", "Device ID"), field_name="device_id", row_index=idx,
            )
            if device_id is not None and row_dev is not None and row_dev != device_id:
                continue
            symbol = cell(values, "Name", "Type")
            if not symbol:
                continue
            if row_step is not None:
                seen_steps.add(row_step)

            kernel_type = cell(values, "Type")
            stem = extract_cann_compound_api_stem(symbol)
            parent_call = (
                cell(values, "Parent Call")
                or stem
                or (
                    symbol
                    if kernel_type and symbol != kernel_type and is_cann_host_api_symbol(symbol)
                    else ""
                )
            )
            task_id = cell(values, "Task ID")
            kernel_id = f"obs:{idx}:t{task_id}" if task_id else f"obs:{idx}"
            stream_id = _parse_optional_nonneg_int(
                cell(values, "Stream ID", "Stream Id") or "0", default=0,
            )
            dur_raw = cell(values, "Duration(us)")
            duration_ns: int | None = None
            if dur_raw and dur_raw.upper() != "N/A":
                try:
                    dur_us = float(dur_raw)
                except ValueError:
                    dur_us = -1.0
                if dur_us >= 0.0:
                    duration_ns = round(dur_us * _NS_PER_US_INT)
            entries.append(
                KernelTraceEntry(
                    kernel_id=kernel_id,
                    symbol=symbol,
                    stream_id=stream_id,
                    input_shapes=_parse_csv_shapes(cell(values, "Input Shapes")),
                    output_shapes=_parse_csv_shapes(cell(values, "Output Shapes")),
                    dtypes=_parse_csv_dtypes(cell(values, "Input Data Types", "Input Dtypes")),
                    signature=cell(values, "Signature"),
                    duration_ns=duration_ns,
                    parent_call=parent_call,
                    rank=row_dev,
                    step_id=row_step,
                    phase=raw_phase.lower() if raw_phase else "",
                    kernel_type=kernel_type,
                    source_ports=_parse_csv_tokens(cell(values, "Source Ports")),
                    input_layouts=_parse_csv_layouts(cell(values, "Input Formats")),
                    output_layouts=_parse_csv_layouts(cell(values, "Output Formats")),
                    wait_events=_parse_csv_tokens(cell(values, "Wait Events")),
                    signal_events=_parse_csv_tokens(cell(values, "Signal Events")),
                )
            )
            if limit is not None and len(entries) >= limit:
                break
    if iteration_id is None and len(seen_steps) > 1:
        raise ModelingError(f"trace_ambiguous_csv_steps:steps={sorted(seen_steps)}")
    return tuple(entries)


def _validate_occurrence_key(occ: OccurrenceKey, *, source: str) -> OccurrenceKey:
    if occ[0] < 0 or occ[1] < 0 or occ[2] < 0 or not occ[3].strip():
        raise ModelingError(f"trace_invalid_{source}_occurrence_key:{occ!r}")
    return occ


def _extract_op_phase(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt | None) -> str:
    if plan.replay_context.entries:
        return plan.replay_context.entries[0].logical_phase
    if receipt is not None and receipt.five_tuple_key.entries:
        return receipt.five_tuple_key.entries[0].scope.phase
    return ""


def _op_has_affine_evidence(op: PhysicalKernelOp, dev_symbol: str) -> bool:
    family_cls = classify_glue_or_init_symbol(op.family)
    if family_cls is not None and family_cls.is_glue:
        return True
    dev_cls = classify_glue_or_init_symbol(dev_symbol)
    if dev_cls is not None and dev_cls.is_glue and any(".affine." in lid for lid in op.source_logical_ids):
        return True
    if any(".affine." in lid for lid in op.source_logical_ids) or ".affine." in op.occurrence_key[-1]:
        return True
    if isinstance(op.spec, VectorNormKernelSpec):
        return op.spec.variant == "affine_transfer" or bool(op.spec.affine_transfer.entries)
    return False


def _op_has_explicit_init(op: PhysicalKernelOp, parent_sym: str, dev_sym: str) -> bool:
    cls = classify_glue_or_init_symbol(parent_sym, kernel_type=dev_sym)
    if cls is not None and cls.is_init:
        return True
    return isinstance(op.spec, VectorNormKernelSpec) and op.spec.pad_two_launch


def _validate_one_to_many_expansion(op: PhysicalKernelOp, occ: OccurrenceKey) -> tuple[str, ...]:
    exp = op.abi_binding.device_kernel_expansion
    if any(not k.strip() for k in exp):
        raise ModelingError(f"trace_blank_device_kernel_expansion:{occ!r}")
    pad_two = isinstance(op.spec, VectorNormKernelSpec) and op.spec.pad_two_launch
    if pad_two and len(exp) < _TWO_KERNEL_EXPANSION:
        raise ModelingError(
            f"trace_unexpanded_one_to_many:{occ!r}:pad_two_launch_requires_expansion:got={exp!r}"
        )
    if len(op.region_members) > 1 and len(exp) <= 1:
        raise ModelingError(
            f"trace_unexpanded_one_to_many:{occ!r}:region_members={len(op.region_members)}:got={exp!r}"
        )
    if not exp and (
        requires_device_kernel_expansion(op.abi_binding.launch_path)
        or op.abi_binding.abi_verification_basis == "composite_fallback"
        or op.abi_binding.implementation_id.casefold().endswith("_composite")
        or not op.abi_binding.abi_available
    ):
        raise ModelingError(
            f"trace_unexpanded_one_to_many:{occ!r}:launch_path={op.abi_binding.launch_path}"
        )
    return exp


def _select_rank_ops_and_step(
    plan: PhysicalKernelPlan,
    *,
    rank: int,
    step_id: int | None,
) -> tuple[tuple[PhysicalKernelOp, ...], int | None]:
    if type(rank) is not int or rank < 0:
        raise ModelingError(f"trace_invalid_rank:{rank!r}")
    seen_ranks: set[int] = set()
    rank_ops: tuple[PhysicalKernelOp, ...] | None = None
    for r, ops in plan.kernels_by_rank:
        if r in seen_ranks:
            raise ModelingError(f"trace_duplicate_plan_rank:{r}")
        seen_ranks.add(r)
        if r == rank:
            rank_ops = ops
    if rank_ops is None:
        raise ModelingError(f"trace_missing_rank:{rank}:available={sorted(seen_ranks)}")

    seen_plan_occs: set[OccurrenceKey] = set()
    plan_steps: set[int] = set()
    for op in rank_ops:
        occ = _validate_occurrence_key(op.occurrence_key, source="plan")
        if occ[2] != rank:
            raise ModelingError(f"trace_occurrence_rank_mismatch:rank={rank}:occ={occ!r}")
        if occ in seen_plan_occs:
            raise ModelingError(f"trace_duplicate_plan_occurrence_key:{occ!r}")
        seen_plan_occs.add(occ)
        plan_steps.add(occ[1])

    if step_id is None:
        if len(plan_steps) > 1:
            raise ModelingError(f"trace_ambiguous_plan_steps:rank={rank}:steps={sorted(plan_steps)}")
        return rank_ops, next(iter(plan_steps), None)
    if type(step_id) is not int or step_id < 0:
        raise ModelingError(f"trace_invalid_step_id:{step_id!r}")
    if plan_steps and step_id not in plan_steps:
        raise ModelingError(
            f"trace_missing_plan_step:rank={rank}:step_id={step_id}:available={sorted(plan_steps)}"
        )
    return tuple(op for op in rank_ops if op.occurrence_key[1] == step_id), step_id


def _index_receipt_by_occ(
    receipt: EvaluatedOriginReceipt | None,
    *,
    rank: int,
    resolved_step_id: int | None,
    step_id: int | None,
) -> tuple[
    dict[OccurrenceKey, EvaluatedKernelReceipt],
    dict[OccurrenceKey, list[str]],
    dict[OccurrenceKey, list[str]],
]:
    eval_by_occ: dict[OccurrenceKey, EvaluatedKernelReceipt] = {}
    wait_by_occ: dict[OccurrenceKey, list[str]] = {}
    signal_by_occ: dict[OccurrenceKey, list[str]] = {}
    if receipt is None:
        return eval_by_occ, wait_by_occ, signal_by_occ
    receipt_rank_steps: set[int] = set()
    for kr in receipt.kernels:
        kocc = _validate_occurrence_key(kr.occurrence_key, source="receipt")
        if kocc in eval_by_occ:
            raise ModelingError(f"trace_duplicate_receipt_occurrence_key:{kocc!r}")
        eval_by_occ[kocc] = kr
        if kocc[2] == rank:
            receipt_rank_steps.add(kocc[1])
    if step_id is None:
        if len(receipt_rank_steps) > 1:
            raise ModelingError(
                f"trace_ambiguous_receipt_steps:rank={rank}:steps={sorted(receipt_rank_steps)}"
            )
        if resolved_step_id is not None and receipt_rank_steps and receipt_rank_steps != {resolved_step_id}:
            raise ModelingError(
                f"trace_conflicting_receipt_step:rank={rank}:plan_step={resolved_step_id}:receipt_steps={sorted(receipt_rank_steps)}"
            )
    elif receipt_rank_steps and step_id not in receipt_rank_steps:
        raise ModelingError(
            f"trace_missing_receipt_step:rank={rank}:step_id={step_id}:receipt_steps={sorted(receipt_rank_steps)}"
        )
    for edge in receipt.stream_sync_edges:
        tag = f"{edge.sync_kind}:{edge.edge_id}"
        signal_by_occ.setdefault(edge.src_occurrence_key, []).append(tag)
        wait_by_occ.setdefault(edge.dst_occurrence_key, []).append(tag)
    return eval_by_occ, wait_by_occ, signal_by_occ


def _build_op_trace_entries(
    op: PhysicalKernelOp,
    *,
    kr: EvaluatedKernelReceipt | None,
    rank: int,
    phase_name: str,
    logical_graph_sha256: str,
    wait_events: tuple[str, ...],
    signal_events: tuple[str, ...],
) -> tuple[ParentCallTraceEntry, tuple[KernelTraceEntry, ...]]:
    occ = op.occurrence_key
    exp = _validate_one_to_many_expansion(op, occ)
    base_kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
    parent_sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
    logical_id = op.source_logical_ids[0] if op.source_logical_ids else ""
    parent_dur_ns: int | None = None
    if kr is not None:
        parent_dur_ns = kr.duration_ns if kr.duration_ns > 0 else round(kr.duration_us * _NS_PER_US_INT)
    in_shapes = tuple(p.logical_shape for p in op.input_ports if p.logical_shape)
    out_shapes = tuple(p.logical_shape for p in op.output_ports if p.logical_shape)
    dtypes = tuple(p.dtype.value for p in op.input_ports)
    in_layouts = tuple(str(p.storage_format) for p in op.input_ports)
    out_layouts = tuple(str(p.storage_format) for p in op.output_ports)
    src_ports = tuple(
        f"{p.producer_op_id}:{p.producer_port_name or p.port_name}"
        for p in op.input_ports
        if p.producer_op_id
    )
    dev_symbols = exp if exp else (parent_sym,)
    sub_count = len(dev_symbols)
    sub_entries: list[KernelTraceEntry] = []
    for sub_idx, dev_sym in enumerate(dev_symbols):
        sub_entries.append(
            KernelTraceEntry(
                kernel_id=base_kid if sub_count == 1 else f"{base_kid}#sub{sub_idx}",
                symbol=dev_sym,
                stream_id=op.stream_id,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                dtypes=dtypes,
                duration_ns=parent_dur_ns if sub_count == 1 else None,
                logical_op_id=logical_id,
                parent_call=parent_sym,
                sub_index=sub_idx,
                sub_count=sub_count,
                occurrence_key=occ,
                rank=rank,
                step_id=occ[1],
                phase=phase_name,
                logical_graph_sha256=logical_graph_sha256,
                parent_duration_ns=parent_dur_ns,
                granularity="device_kernel",
                device_kernel_expansions=exp,
                kernel_type=dev_sym if exp else "",
                source_ports=src_ports,
                input_layouts=in_layouts,
                output_layouts=out_layouts,
                wait_events=wait_events,
                signal_events=signal_events,
                has_affine_evidence=_op_has_affine_evidence(op, dev_sym),
                source_code_explicit_init=_op_has_explicit_init(op, parent_sym, dev_sym),
            )
        )
    sub_tuple = tuple(sub_entries)
    parent = ParentCallTraceEntry(
        kernel_id=base_kid,
        parent_call=parent_sym,
        occurrence_key=occ,
        rank=rank,
        step_id=occ[1],
        stream_id=op.stream_id,
        logical_op_id=logical_id,
        device_kernel_expansion=exp,
        duration_ns=parent_dur_ns,
        logical_graph_sha256=logical_graph_sha256,
        device_kernels=sub_tuple,
    )
    return parent, sub_tuple


def layered_kernel_trace_from_plan(
    plan: PhysicalKernelPlan,
    receipt: EvaluatedOriginReceipt | None = None,
    *,
    rank: int = 0,
    step_id: int | None = None,
) -> LayeredKernelTrace:
    """Extract strict rank-scoped parent-call and device-kernel traces from a ``PhysicalKernelPlan``."""
    selected_ops, resolved_step_id = _select_rank_ops_and_step(plan, rank=rank, step_id=step_id)
    eval_by_occ, wait_by_occ, signal_by_occ = _index_receipt_by_occ(
        receipt, rank=rank, resolved_step_id=resolved_step_id, step_id=step_id,
    )
    phase_name = _extract_op_phase(plan, receipt)
    parent_calls: list[ParentCallTraceEntry] = []
    device_kernels: list[KernelTraceEntry] = []
    for op in selected_ops:
        occ = op.occurrence_key
        parent, subs = _build_op_trace_entries(
            op,
            kr=eval_by_occ.get(occ),
            rank=rank,
            phase_name=phase_name,
            logical_graph_sha256=plan.logical_graph_sha256,
            wait_events=tuple(wait_by_occ[occ]) if occ in wait_by_occ else (),
            signal_events=tuple(signal_by_occ[occ]) if occ in signal_by_occ else (),
        )
        parent_calls.append(parent)
        device_kernels.extend(subs)
    return LayeredKernelTrace(
        logical_graph_sha256=plan.logical_graph_sha256,
        physical_plan_sha256=plan.physical_plan_sha256,
        rank=rank,
        step_id=resolved_step_id,
        phase=phase_name,
        parent_calls=tuple(parent_calls),
        device_kernels=tuple(device_kernels),
    )


def kernel_trace_from_plan(
    plan: PhysicalKernelPlan,
    receipt: EvaluatedOriginReceipt | None = None,
    *,
    rank: int = 0,
    granularity: TraceGranularity = "device_kernel",
    step_id: int | None = None,
) -> tuple[KernelTraceEntry, ...]:
    """Extract ordered expected ``KernelTraceEntry`` records from a sealed ``PhysicalKernelPlan``."""
    layered = layered_kernel_trace_from_plan(plan, receipt=receipt, rank=rank, step_id=step_id)
    if granularity == "device_kernel":
        return layered.device_kernels
    if granularity == "parent_call":
        out: list[KernelTraceEntry] = []
        for pc in layered.parent_calls:
            first_sub = pc.device_kernels[0] if pc.device_kernels else None
            out.append(
                KernelTraceEntry(
                    kernel_id=pc.kernel_id,
                    symbol=pc.parent_call,
                    stream_id=pc.stream_id,
                    input_shapes=first_sub.input_shapes if first_sub is not None else (),
                    output_shapes=first_sub.output_shapes if first_sub is not None else (),
                    dtypes=first_sub.dtypes if first_sub is not None else (),
                    duration_ns=pc.duration_ns,
                    logical_op_id=pc.logical_op_id,
                    parent_call=pc.parent_call,
                    sub_index=0,
                    sub_count=max(1, len(pc.device_kernel_expansion)),
                    occurrence_key=pc.occurrence_key,
                    rank=pc.rank,
                    step_id=pc.step_id,
                    phase=layered.phase,
                    logical_graph_sha256=pc.logical_graph_sha256,
                    parent_duration_ns=pc.duration_ns,
                    granularity="parent_call",
                    device_kernel_expansions=pc.device_kernel_expansion,
                    source_ports=first_sub.source_ports if first_sub is not None else (),
                    input_layouts=first_sub.input_layouts if first_sub is not None else (),
                    output_layouts=first_sub.output_layouts if first_sub is not None else (),
                    wait_events=first_sub.wait_events if first_sub is not None else (),
                    signal_events=first_sub.signal_events if first_sub is not None else (),
                    has_affine_evidence=first_sub.has_affine_evidence if first_sub is not None else False,
                    source_code_explicit_init=(
                        first_sub.source_code_explicit_init if first_sub is not None else False
                    ),
                )
            )
        return tuple(out)
    raise ModelingError(f"trace_invalid_granularity:{granularity!r}")


def _stream_ordinals(entries: Sequence[KernelTraceEntry]) -> tuple[int, ...]:
    counts: defaultdict[int, int] = defaultdict(int)
    ordinals: list[int] = []
    for entry in entries:
        idx = counts[entry.stream_id]
        ordinals.append(idx)
        counts[entry.stream_id] = idx + 1
    return tuple(ordinals)


def _validate_trace_sequence(entries: Sequence[KernelTraceEntry], *, side: str) -> None:
    steps = {e.step_id for e in entries if e.step_id is not None}
    if len(steps) > 1:
        raise ModelingError(f"trace_ambiguous_{side}_steps:steps={sorted(steps)}")
    ranks = {e.rank for e in entries if e.rank is not None}
    if len(ranks) > 1:
        raise ModelingError(f"trace_ambiguous_{side}_ranks:ranks={sorted(ranks)}")
    shas = {e.logical_graph_sha256 for e in entries if e.logical_graph_sha256}
    if len(shas) > 1:
        raise ModelingError(f"trace_conflicting_{side}_graph_hashes:count={len(shas)}")
    seen_keys: set[tuple[OccurrenceKey, int]] = set()
    for entry in entries:
        if entry.occurrence_key is not None:
            pair = (entry.occurrence_key, entry.sub_index)
            if pair in seen_keys:
                raise ModelingError(f"trace_duplicate_{side}_occurrence_key:{entry.occurrence_key!r}")
            seen_keys.add(pair)


def _has_glue_attribution_evidence(
    obs_item: KernelTraceEntry, exp_item: KernelTraceEntry | None,
) -> bool:
    has_parent = bool(
        obs_item.parent_call.strip()
        or obs_item.logical_op_id.strip()
        or obs_item.occurrence_key is not None
    )
    has_edge = bool(
        obs_item.source_ports
        or obs_item.has_affine_evidence
        or obs_item.source_code_explicit_init
    )
    has_sig = bool(
        obs_item.input_shapes
        or obs_item.output_shapes
        or obs_item.dtypes
        or obs_item.input_layouts
        or obs_item.output_layouts
        or obs_item.signature.strip()
    )
    has_event = bool(
        obs_item.wait_events
        or obs_item.signal_events
        or (exp_item is not None and exp_item.stream_id > 0 and obs_item.stream_id == exp_item.stream_id)
    )
    return has_parent or has_edge or has_sig or has_event


def _ports_or_io_consistent(exp_item: KernelTraceEntry, obs_item: KernelTraceEntry) -> bool:
    if exp_item.source_ports and obs_item.source_ports and set(exp_item.source_ports) == set(obs_item.source_ports):
        return True
    if exp_item.input_shapes and obs_item.input_shapes and exp_item.input_shapes == obs_item.input_shapes:
        return True
    if exp_item.output_shapes and obs_item.output_shapes and exp_item.output_shapes == obs_item.output_shapes:
        return True
    return bool(exp_item.dtypes and obs_item.dtypes and exp_item.dtypes == obs_item.dtypes)


def _expansion_contains_cls(exp_item: KernelTraceEntry, cls: GlueInitClassification) -> bool:
    for raw in exp_item.device_kernel_expansions:
        sub_cls = classify_glue_or_init_symbol(raw)
        if sub_cls is not None and sub_cls.role == cls.role:
            return True
    return False


def _parent_matches(exp_item: KernelTraceEntry, obs_item: KernelTraceEntry) -> bool:
    if not obs_item.parent_call:
        return False
    obs_p = obs_item.parent_call
    if exp_item.parent_call and exp_item.parent_call == obs_p:
        return True
    if exp_item.symbol == obs_p:
        return True
    exp_stem = extract_cann_compound_api_stem(exp_item.symbol)
    return exp_stem is not None and exp_stem == obs_p


def _io_self_incompatible(obs_item: KernelTraceEntry) -> bool:
    if obs_item.input_shapes and obs_item.output_shapes and obs_item.input_shapes != obs_item.output_shapes:
        return True
    return bool(
        obs_item.input_layouts and obs_item.output_layouts and obs_item.input_layouts != obs_item.output_layouts
    )


def _has_producer_consumer_abi_incompatibility(
    obs: Sequence[KernelTraceEntry],
    obs_idx: int,
    exp: Sequence[KernelTraceEntry],
    exp_anchor: int,
) -> bool:
    obs_item = obs[obs_idx]
    if _io_self_incompatible(obs_item):
        return True
    if obs_item.source_ports and (
        obs_item.input_shapes or obs_item.output_shapes or obs_item.input_layouts or obs_item.output_layouts or obs_item.dtypes
    ):
        return True
    prev_obs = obs[obs_idx - 1] if obs_idx > 0 else None
    next_obs = obs[obs_idx + 1] if obs_idx + 1 < len(obs) else None
    if prev_obs is not None and next_obs is not None and prev_obs.stream_id == obs_item.stream_id == next_obs.stream_id:
        if prev_obs.output_shapes and next_obs.input_shapes and prev_obs.output_shapes != next_obs.input_shapes:
            return True
        if prev_obs.output_layouts and next_obs.input_layouts and prev_obs.output_layouts != next_obs.input_layouts:
            return True
    if 0 < exp_anchor < len(exp):
        prev_exp, next_exp = exp[exp_anchor - 1], exp[exp_anchor]
        if prev_exp.output_shapes and next_exp.input_shapes and prev_exp.output_shapes != next_exp.input_shapes:
            return True
        if prev_exp.output_layouts and next_exp.input_layouts and prev_exp.output_layouts != next_exp.input_layouts:
            return True
    return False


def _make_slice_attr(
    *,
    category: SliceAttributionKind,
    evidence_reason: str,
    cls: GlueInitClassification,
    side: Literal["matched", "observed", "expected"],
    obs_item: KernelTraceEntry | None,
    exp_item: KernelTraceEntry | None,
    obs_idx: int | None,
    exp_idx: int | None,
) -> SliceAttributionRecord:
    primary = obs_item if obs_item is not None else exp_item
    occ = (
        obs_item.occurrence_key
        if obs_item is not None and obs_item.occurrence_key is not None
        else (exp_item.occurrence_key if exp_item is not None else None)
    )
    rank = (
        obs_item.rank
        if obs_item is not None and obs_item.rank is not None
        else (exp_item.rank if exp_item is not None else None)
    )
    step = (
        obs_item.step_id
        if obs_item is not None and obs_item.step_id is not None
        else (exp_item.step_id if exp_item is not None else None)
    )
    parent = (
        (obs_item.parent_call if obs_item is not None else "")
        or (exp_item.parent_call if exp_item is not None else "")
    )
    return SliceAttributionRecord(
        category=category,
        canonical_kernel=cls.canonical_name,
        role=str(cls.role),
        side=side,
        expected_index=exp_idx,
        observed_index=obs_idx,
        expected_kernel_id=exp_item.kernel_id if exp_item is not None else "",
        observed_kernel_id=obs_item.kernel_id if obs_item is not None else "",
        occurrence_key=occ,
        rank=rank,
        step_id=step,
        stream_id=primary.stream_id if primary is not None else None,
        parent_call=parent,
        duration_ns=primary.duration_ns if primary is not None else None,
        evidence_reason=evidence_reason,
    )


def _attribute_observed_glue_or_init(
    *,
    cls: GlueInitClassification,
    obs: Sequence[KernelTraceEntry],
    obs_idx: int,
    exp: Sequence[KernelTraceEntry],
    exp_candidates: Sequence[tuple[int, KernelTraceEntry]],
    exp_anchor: int,
    side: Literal["matched", "observed"],
    paired_exp_idx: int | None,
) -> SliceAttributionRecord:
    obs_item = obs[obs_idx]
    paired_exp = exp[paired_exp_idx] if paired_exp_idx is not None else None

    # (a) device_kernel_expansion_present: legacy/parent view hid sub-kernel already in device_kernel_expansion.
    for cand_idx, cand in exp_candidates:
        is_parent_view = cand.granularity == "parent_call" or (
            is_affine_glue_parent_api(cand.symbol) and is_cann_host_api_symbol(cand.symbol)
        )
        if (
            side != "matched"
            and cand.symbol != obs_item.symbol
            and is_parent_view
            and _expansion_contains_cls(cand, cls)
            and (not obs_item.parent_call or _parent_matches(cand, obs_item) or paired_exp_idx == cand_idx)
        ):
            return _make_slice_attr(
                category="device_kernel_expansion_present",
                evidence_reason=f"device_kernel_present_in_parent_expansion:{cand.symbol}",
                cls=cls,
                side=side,
                obs_item=obs_item,
                exp_item=paired_exp if paired_exp is not None else cand,
                obs_idx=obs_idx,
                exp_idx=cand_idx if paired_exp_idx is None else paired_exp_idx,
            )

    # (b1) affine_glue: explicit affine witness or wrong glue role selection.
    if cls.is_glue:
        if obs_item.has_affine_evidence or (paired_exp is not None and paired_exp.has_affine_evidence):
            return _make_slice_attr(
                category="affine_glue",
                evidence_reason="affine_transfer_edge_witness",
                cls=cls,
                side=side,
                obs_item=obs_item,
                exp_item=paired_exp,
                obs_idx=obs_idx,
                exp_idx=paired_exp_idx,
            )
        if paired_exp is not None:
            paired_cls = classify_glue_or_init_symbol(paired_exp.symbol, kernel_type=paired_exp.kernel_type)
            if paired_cls is not None and paired_cls.is_glue and paired_cls.role != cls.role:
                return _make_slice_attr(
                    category="affine_glue",
                    evidence_reason=f"affine_glue_selection_mismatch:{paired_cls.canonical_name}->{cls.canonical_name}",
                    cls=cls,
                    side=side,
                    obs_item=obs_item,
                    exp_item=paired_exp,
                    obs_idx=obs_idx,
                    exp_idx=paired_exp_idx,
                )

    # (c) abi_expansion_missing: matching parent call & consistent IO ports without ABI expansion, or explicit clone/init.
    has_sig_or_port = bool(
        obs_item.source_ports
        or obs_item.input_shapes
        or obs_item.output_shapes
        or obs_item.dtypes
        or obs_item.input_layouts
        or obs_item.output_layouts
        or obs_item.signature.strip()
    )
    if obs_item.source_code_explicit_init and (bool(obs_item.parent_call) or has_sig_or_port):
        return _make_slice_attr(
            category="abi_expansion_missing",
            evidence_reason="explicit_source_clone_or_init",
            cls=cls,
            side=side,
            obs_item=obs_item,
            exp_item=paired_exp,
            obs_idx=obs_idx,
            exp_idx=paired_exp_idx,
        )
    if not _io_self_incompatible(obs_item):
        for cand_idx, cand in exp_candidates:
            if (
                cand.stream_id == obs_item.stream_id
                and _parent_matches(cand, obs_item)
                and _ports_or_io_consistent(cand, obs_item)
                and not _expansion_contains_cls(cand, cls)
            ):
                return _make_slice_attr(
                    category="abi_expansion_missing",
                    evidence_reason=f"parent_and_ports_matched_expansion_omitted:{cand.symbol}",
                    cls=cls,
                    side=side,
                    obs_item=obs_item,
                    exp_item=paired_exp if paired_exp is not None else cand,
                    obs_idx=obs_idx,
                    exp_idx=cand_idx if paired_exp_idx is None else paired_exp_idx,
                )

    # (b2) affine_glue: independent producer->consumer edge with ABI/layout/shape incompatibility.
    if cls.is_glue and _has_producer_consumer_abi_incompatibility(obs, obs_idx, exp, exp_anchor):
        return _make_slice_attr(
            category="affine_glue",
            evidence_reason="producer_consumer_abi_incompatibility",
            cls=cls,
            side=side,
            obs_item=obs_item,
            exp_item=paired_exp,
            obs_idx=obs_idx,
            exp_idx=paired_exp_idx,
        )

    # (d) unattributed: lacks parent-child, edge, stream/event, and signature evidence.
    return _make_slice_attr(
        category="unattributed",
        evidence_reason="missing_parent_edge_stream_or_signature_evidence",
        cls=cls,
        side=side,
        obs_item=obs_item,
        exp_item=paired_exp,
        obs_idx=obs_idx,
        exp_idx=paired_exp_idx,
    )


def _attribute_expected_missing_glue(
    *, cls: GlueInitClassification, exp_item: KernelTraceEntry, exp_idx: int,
) -> SliceAttributionRecord:
    if cls.is_glue and exp_item.has_affine_evidence:
        return _make_slice_attr(
            category="affine_glue",
            evidence_reason="expected_affine_glue_not_observed",
            cls=cls,
            side="expected",
            obs_item=None,
            exp_item=exp_item,
            obs_idx=None,
            exp_idx=exp_idx,
        )
    if exp_item.source_code_explicit_init and (
        bool(exp_item.parent_call) or bool(exp_item.source_ports) or bool(exp_item.input_shapes) or bool(exp_item.output_shapes)
    ):
        return _make_slice_attr(
            category="abi_expansion_missing",
            evidence_reason="expected_explicit_init_not_observed",
            cls=cls,
            side="expected",
            obs_item=None,
            exp_item=exp_item,
            obs_idx=None,
            exp_idx=exp_idx,
        )
    return _make_slice_attr(
        category="unattributed",
        evidence_reason="missing_expected_glue_without_correspondence",
        cls=cls,
        side="expected",
        obs_item=None,
        exp_item=exp_item,
        obs_idx=None,
        exp_idx=exp_idx,
    )


def _record_missing_op(state: _DiffAccumState, exp_idx: int) -> None:
    exp_item = state.exp[exp_idx]
    state.missing.append(exp_item)
    exp_cls = classify_glue_or_init_symbol(exp_item.symbol, kernel_type=exp_item.kernel_type)
    attr_kind: SliceAttributionKind | None = None
    if exp_cls is not None:
        attr = _attribute_expected_missing_glue(cls=exp_cls, exp_item=exp_item, exp_idx=exp_idx)
        state.slice_attributions.append(attr)
        attr_kind = attr.category
    state.correspondence.append(
        KernelCorrespondenceRecord(
            status="missing",
            expected_index=exp_idx,
            observed_index=None,
            expected_kernel_id=exp_item.kernel_id,
            observed_kernel_id="",
            expected_symbol=exp_item.symbol,
            observed_symbol="",
            occurrence_key=exp_item.occurrence_key,
            rank=exp_item.rank,
            step_id=exp_item.step_id,
            phase=exp_item.phase,
            expected_stream_id=exp_item.stream_id,
            observed_stream_id=None,
            expected_stream_ordinal=state.exp_stream_ord[exp_idx],
            observed_stream_ordinal=None,
            parent_call=exp_item.parent_call,
            sub_index=exp_item.sub_index,
            sub_count=exp_item.sub_count,
            slice_attribution=attr_kind,
        )
    )


def _record_extra_op(
    state: _DiffAccumState,
    obs_idx: int,
    *,
    cands: Sequence[tuple[int, KernelTraceEntry]],
    exp_anchor: int,
) -> None:
    obs_item = state.obs[obs_idx]
    state.extra.append(obs_item)
    obs_cls = classify_glue_or_init_symbol(obs_item.symbol, kernel_type=obs_item.kernel_type)
    attr_kind: SliceAttributionKind | None = None
    if obs_cls is not None:
        attr = _attribute_observed_glue_or_init(
            cls=obs_cls,
            obs=state.obs,
            obs_idx=obs_idx,
            exp=state.exp,
            exp_candidates=cands,
            exp_anchor=exp_anchor,
            side="observed",
            paired_exp_idx=None,
        )
        state.slice_attributions.append(attr)
        attr_kind = attr.category
    state.correspondence.append(
        KernelCorrespondenceRecord(
            status="extra",
            expected_index=None,
            observed_index=obs_idx,
            expected_kernel_id="",
            observed_kernel_id=obs_item.kernel_id,
            expected_symbol="",
            observed_symbol=obs_item.symbol,
            occurrence_key=obs_item.occurrence_key,
            rank=obs_item.rank,
            step_id=obs_item.step_id,
            phase=obs_item.phase,
            expected_stream_id=None,
            observed_stream_id=obs_item.stream_id,
            expected_stream_ordinal=None,
            observed_stream_ordinal=state.obs_stream_ord[obs_idx],
            parent_call=obs_item.parent_call,
            sub_index=obs_item.sub_index,
            sub_count=obs_item.sub_count,
            slice_attribution=attr_kind,
            observed_duration_ns=obs_item.duration_ns,
        )
    )


def _process_equal_block(state: _DiffAccumState, i1: int, i2: int, j1: int) -> None:
    for offset in range(i2 - i1):
        exp_idx, obs_idx = i1 + offset, j1 + offset
        exp_item, obs_item = state.exp[exp_idx], state.obs[obs_idx]
        state.aligned_pairs.append((exp_idx, obs_idx))
        fields = _diff_fields(exp_item, obs_item)
        obs_cls = classify_glue_or_init_symbol(obs_item.symbol, kernel_type=obs_item.kernel_type)
        attr_kind: SliceAttributionKind | None = None
        if obs_cls is not None:
            if not _has_glue_attribution_evidence(obs_item, exp_item):
                attr = _make_slice_attr(
                    category="unattributed",
                    evidence_reason="matched_only_by_name_and_neighbor_position",
                    cls=obs_cls,
                    side="matched",
                    obs_item=obs_item,
                    exp_item=exp_item,
                    obs_idx=obs_idx,
                    exp_idx=exp_idx,
                )
                state.slice_attributions.append(attr)
                attr_kind = attr.category
            elif fields or obs_item.has_affine_evidence or exp_item.has_affine_evidence:
                lo, hi = max(0, exp_idx - 1), min(len(state.exp), exp_idx + 2)
                cands = tuple((idx, state.exp[idx]) for idx in range(lo, hi))
                attr = _attribute_observed_glue_or_init(
                    cls=obs_cls,
                    obs=state.obs,
                    obs_idx=obs_idx,
                    exp=state.exp,
                    exp_candidates=cands,
                    exp_anchor=exp_idx,
                    side="matched",
                    paired_exp_idx=exp_idx,
                )
                state.slice_attributions.append(attr)
                attr_kind = attr.category
        if fields:
            root_specs, root_decisions, _ = _trace_causes(exp_item, state.explain_map)
            state.sig_mismatch_by_exp_idx[exp_idx] = len(state.sig_mismatches)
            state.sig_mismatches.append(
                SignatureMismatchDetail(
                    index=exp_idx,
                    observed_index=obs_idx,
                    expected_kernel_id=exp_item.kernel_id,
                    observed_kernel_id=obs_item.kernel_id,
                    symbol=exp_item.symbol,
                    mismatch_fields=fields,
                    expected_summary=exp_item.geometry_summary(),
                    observed_summary=obs_item.geometry_summary(),
                    root_spec_fields=root_specs,
                    root_policy_decisions=root_decisions,
                )
            )
        state.correspondence.append(
            KernelCorrespondenceRecord(
                status="signature_mismatch" if fields else "matched",
                expected_index=exp_idx,
                observed_index=obs_idx,
                expected_kernel_id=exp_item.kernel_id,
                observed_kernel_id=obs_item.kernel_id,
                expected_symbol=exp_item.symbol,
                observed_symbol=obs_item.symbol,
                occurrence_key=obs_item.occurrence_key or exp_item.occurrence_key,
                rank=obs_item.rank if obs_item.rank is not None else exp_item.rank,
                step_id=obs_item.step_id if obs_item.step_id is not None else exp_item.step_id,
                phase=obs_item.phase or exp_item.phase,
                expected_stream_id=exp_item.stream_id,
                observed_stream_id=obs_item.stream_id,
                expected_stream_ordinal=state.exp_stream_ord[exp_idx],
                observed_stream_ordinal=state.obs_stream_ord[obs_idx],
                parent_call=obs_item.parent_call or exp_item.parent_call,
                sub_index=exp_item.sub_index,
                sub_count=exp_item.sub_count,
                mismatch_fields=fields,
                slice_attribution=attr_kind,
                observed_duration_ns=obs_item.duration_ns,
            )
        )


def _process_replace_block(state: _DiffAccumState, i1: int, i2: int, j1: int, j2: int) -> None:
    cands = tuple((idx, state.exp[idx]) for idx in range(i1, i2))
    paired_count = min(i2 - i1, j2 - j1)
    for idx in range(paired_count):
        exp_idx, obs_idx = i1 + idx, j1 + idx
        exp_item, obs_item = state.exp[exp_idx], state.obs[obs_idx]
        state.missing.append(exp_item)
        state.extra.append(obs_item)
        obs_cls = classify_glue_or_init_symbol(obs_item.symbol, kernel_type=obs_item.kernel_type)
        attr_kind: SliceAttributionKind | None = None
        if obs_cls is not None:
            attr = _attribute_observed_glue_or_init(
                cls=obs_cls,
                obs=state.obs,
                obs_idx=obs_idx,
                exp=state.exp,
                exp_candidates=cands,
                exp_anchor=exp_idx,
                side="observed",
                paired_exp_idx=exp_idx,
            )
            state.slice_attributions.append(attr)
            attr_kind = attr.category
        else:
            exp_cls = classify_glue_or_init_symbol(exp_item.symbol, kernel_type=exp_item.kernel_type)
            if exp_cls is not None:
                attr = _attribute_expected_missing_glue(cls=exp_cls, exp_item=exp_item, exp_idx=exp_idx)
                state.slice_attributions.append(attr)
                attr_kind = attr.category
        state.correspondence.append(
            KernelCorrespondenceRecord(
                status="replaced",
                expected_index=exp_idx,
                observed_index=obs_idx,
                expected_kernel_id=exp_item.kernel_id,
                observed_kernel_id=obs_item.kernel_id,
                expected_symbol=exp_item.symbol,
                observed_symbol=obs_item.symbol,
                occurrence_key=obs_item.occurrence_key or exp_item.occurrence_key,
                rank=obs_item.rank if obs_item.rank is not None else exp_item.rank,
                step_id=obs_item.step_id if obs_item.step_id is not None else exp_item.step_id,
                phase=obs_item.phase or exp_item.phase,
                expected_stream_id=exp_item.stream_id,
                observed_stream_id=obs_item.stream_id,
                expected_stream_ordinal=state.exp_stream_ord[exp_idx],
                observed_stream_ordinal=state.obs_stream_ord[obs_idx],
                parent_call=obs_item.parent_call or exp_item.parent_call,
                sub_index=exp_item.sub_index,
                sub_count=exp_item.sub_count,
                mismatch_fields=_diff_fields(exp_item, obs_item),
                slice_attribution=attr_kind,
                observed_duration_ns=obs_item.duration_ns,
            )
        )
    for exp_idx in range(i1 + paired_count, i2):
        _record_missing_op(state, exp_idx)
    for obs_idx in range(j1 + paired_count, j2):
        _record_extra_op(state, obs_idx, cands=cands, exp_anchor=i1)
    state.set_first_symbol_divergence(
        idx=i1,
        kind="symbol_mismatch",
        exp_entry=state.exp[i1],
        obs_entry=state.obs[j1],
        reason=(
            f"symbol mismatch at index {i1}: expected {state.exp[i1].symbol!r}, "
            f"observed {state.obs[j1].symbol!r}"
        ),
    )


def _check_cross_stream_event_inversions(state: _DiffAccumState) -> None:
    signal_pos_by_event: dict[str, list[tuple[int, int]]] = {}
    for exp_i, obs_j in state.aligned_pairs:
        for ev in state.exp[exp_i].signal_events:
            signal_pos_by_event.setdefault(ev, []).append((exp_i, obs_j))
    for exp_b, obs_b in state.aligned_pairs:
        for ev in state.exp[exp_b].wait_events:
            if ev not in signal_pos_by_event:
                continue
            for exp_a, obs_a in signal_pos_by_event[ev]:
                if exp_a < exp_b and obs_a >= obs_b and exp_b not in state.sig_mismatch_by_exp_idx:
                    exp_item, obs_item = state.exp[exp_b], state.obs[obs_b]
                    root_specs, root_decisions, _ = _trace_causes(exp_item, state.explain_map)
                    state.sig_mismatch_by_exp_idx[exp_b] = len(state.sig_mismatches)
                    state.sig_mismatches.append(
                        SignatureMismatchDetail(
                            index=exp_b,
                            observed_index=obs_b,
                            expected_kernel_id=exp_item.kernel_id,
                            observed_kernel_id=obs_item.kernel_id,
                            symbol=exp_item.symbol,
                            mismatch_fields=("wait_events",),
                            expected_summary=f"{exp_item.geometry_summary()} after_signal={obs_a}",
                            observed_summary=f"{obs_item.geometry_summary()} before_signal={obs_b}",
                            root_spec_fields=root_specs,
                            root_policy_decisions=root_decisions,
                        )
                    )
    state.sig_mismatches.sort(key=lambda item: item.index)


def _summarize_first_divergence(
    state: _DiffAccumState,
) -> tuple[int | None, DivergenceKind, KernelTraceEntry | None, KernelTraceEntry | None, str]:
    first_sig = state.sig_mismatches[0] if state.sig_mismatches else None
    if first_sig is not None and (state.first_sym_idx is None or first_sig.index < state.first_sym_idx):
        obs_pos = first_sig.observed_index if first_sig.observed_index >= 0 else first_sig.index
        joined = ",".join(first_sig.mismatch_fields)
        return (
            first_sig.index,
            "signature_mismatch",
            state.exp[first_sig.index],
            state.obs[obs_pos] if obs_pos < len(state.obs) else None,
            f"signature/geometry mismatch on {first_sig.symbol!r} at index {first_sig.index} ({joined})",
        )
    if state.first_sym_idx is not None:
        return (
            state.first_sym_idx,
            state.first_sym_kind,
            state.first_sym_exp,
            state.first_sym_obs,
            state.first_sym_reason,
        )
    first_unattr = next((a for a in state.slice_attributions if a.category == "unattributed"), None)
    if first_unattr is not None:
        idx = (
            first_unattr.expected_index
            if first_unattr.expected_index is not None
            else (first_unattr.observed_index if first_unattr.observed_index is not None else 0)
        )
        exp_entry = (
            state.exp[first_unattr.expected_index]
            if first_unattr.expected_index is not None and first_unattr.expected_index < len(state.exp)
            else None
        )
        obs_entry = (
            state.obs[first_unattr.observed_index]
            if first_unattr.observed_index is not None and first_unattr.observed_index < len(state.obs)
            else None
        )
        return (
            idx,
            "unattributed_glue",
            exp_entry,
            obs_entry,
            f"unattributed {first_unattr.canonical_kernel!r} kernel at index {idx} "
            f"(exact launch parity claim blocked)",
        )
    return None, "none", None, None, "exact_ordered_launch_match"


def explain_against_trace(
    expected_kernels: Sequence[KernelTraceEntry] | PhysicalKernelPlan,
    observed_kernels: Sequence[KernelTraceEntry] | str | Path,
    *,
    explain_map: CausalExplainMap | None = None,
    receipt: EvaluatedOriginReceipt | None = None,
    rank: int = 0,
    iteration_id: int | None = None,
    phase: str | None = None,
    granularity: TraceGranularity = "device_kernel",
) -> TraceDiffReport:
    """Locate the first ordered launch divergence and attribute its Spec/policy root cause."""
    plan_logical_sha = ""
    plan_sha = ""
    plan_step_id: int | None = None
    plan_phase = ""
    resolved_rank: int | None = rank if isinstance(expected_kernels, PhysicalKernelPlan) else None

    if isinstance(expected_kernels, PhysicalKernelPlan):
        layered = layered_kernel_trace_from_plan(expected_kernels, receipt=receipt, rank=rank)
        plan_logical_sha = layered.logical_graph_sha256
        plan_sha = layered.physical_plan_sha256
        plan_step_id = layered.step_id
        plan_phase = layered.phase
        exp = (
            layered.device_kernels
            if granularity == "device_kernel"
            else kernel_trace_from_plan(expected_kernels, receipt=receipt, rank=rank, granularity=granularity)
        )
    else:
        exp = tuple(expected_kernels)
        _validate_trace_sequence(exp, side="expected")
        plan_logical_sha = next((e.logical_graph_sha256 for e in exp if e.logical_graph_sha256), "")
        plan_step_id = next((e.step_id for e in exp if e.step_id is not None), None)
        plan_phase = next((e.phase for e in exp if e.phase), "")
        resolved_rank = next((e.rank for e in exp if e.rank is not None), None)

    obs = (
        load_kernel_details_csv(observed_kernels, iteration_id=iteration_id, phase=phase)
        if isinstance(observed_kernels, (str, Path))
        else tuple(observed_kernels)
    )
    _validate_trace_sequence(obs, side="observed")

    state = _DiffAccumState(
        exp=exp,
        obs=obs,
        exp_stream_ord=_stream_ordinals(exp),
        obs_stream_ord=_stream_ordinals(obs),
        explain_map=explain_map,
    )
    opcodes = SequenceMatcher(
        a=tuple(item.symbol for item in exp),
        b=tuple(item.symbol for item in obs),
        autojunk=False,
    ).get_opcodes()
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            _process_equal_block(state, i1, i2, j1)
        elif tag == "delete":
            for exp_idx in range(i1, i2):
                _record_missing_op(state, exp_idx)
            state.set_first_symbol_divergence(
                idx=i1,
                kind="missing_kernel",
                exp_entry=exp[i1],
                obs_entry=obs[j1] if j1 < len(obs) else None,
                reason=f"expected kernel {exp[i1].symbol!r} at index {i1} missing from observed trace",
            )
        elif tag == "insert":
            cands = tuple((idx, exp[idx]) for idx in range(max(0, i1 - 1), min(len(exp), i2 + 1)))
            for obs_idx in range(j1, j2):
                _record_extra_op(state, obs_idx, cands=cands, exp_anchor=i1)
            state.set_first_symbol_divergence(
                idx=i1,
                kind="extra_kernel",
                exp_entry=exp[i1] if i1 < len(exp) else None,
                obs_entry=obs[j1],
                reason=f"unexpected extra kernel {obs[j1].symbol!r} at observed index {j1}",
            )
        elif tag == "replace":
            _process_replace_block(state, i1, i2, j1, j2)

    _check_cross_stream_event_inversions(state)
    counts_map: dict[SliceAttributionKind, int] = {k: 0 for k in _SLICE_ATTRIBUTION_ORDER}
    unattributed_duration_ns = 0
    for attr in state.slice_attributions:
        counts_map[attr.category] += 1
        if attr.category == "unattributed" and attr.duration_ns is not None:
            unattributed_duration_ns += attr.duration_ns
    unattributed_count = counts_map["unattributed"]
    exact_launch_claim_blocked = unattributed_count > 0

    first_idx, first_kind, first_exp, first_obs, first_reason = _summarize_first_divergence(state)
    anchor = first_exp if first_exp is not None else first_obs
    root_specs, root_decisions, root_ops = _trace_causes(anchor, explain_map)
    exact_match = (
        first_idx is None
        and not state.missing
        and not state.extra
        and not state.sig_mismatches
        and not exact_launch_claim_blocked
    )

    step_candidates = [e.step_id for e in obs if e.step_id is not None]
    resolved_step_id = plan_step_id if plan_step_id is not None else (step_candidates[0] if step_candidates else None)
    phase_candidates = [e.phase for e in obs if e.phase]
    resolved_phase = plan_phase or phase or (phase_candidates[0] if phase_candidates else "")
    if resolved_rank is None:
        resolved_rank = next((e.rank for e in obs if e.rank is not None), None)
    sampling_window = (
        f"rank={resolved_rank if resolved_rank is not None else '-'} "
        f"step={resolved_step_id if resolved_step_id is not None else '-'} "
        f"iter={iteration_id if iteration_id is not None else '-'} "
        f"phase={resolved_phase or '-'}"
    )
    return TraceDiffReport(
        exact_order_match=exact_match,
        expected_count=len(exp),
        observed_count=len(obs),
        first_divergence_index=first_idx,
        first_divergence_kind=first_kind,
        first_divergence_expected=first_exp,
        first_divergence_observed=first_obs,
        first_divergence_reason=first_reason if not exact_match else "exact_ordered_launch_match",
        missing_kernel_count=len(state.missing),
        extra_kernel_count=len(state.extra),
        missing_kernels=tuple(state.missing),
        extra_kernels=tuple(state.extra),
        signature_mismatches=tuple(state.sig_mismatches),
        first_divergence_spec_fields=root_specs,
        first_divergence_policy_decisions=root_decisions,
        first_divergence_logical_ops=root_ops,
        logical_graph_sha256=plan_logical_sha,
        physical_plan_sha256=plan_sha,
        rank=resolved_rank,
        step_id=resolved_step_id,
        phase=resolved_phase,
        sampling_window=sampling_window,
        granularity=granularity,
        exact_launch_claim_blocked=exact_launch_claim_blocked,
        unattributed_count=unattributed_count,
        unattributed_duration_ns=unattributed_duration_ns,
        slice_attribution_counts=tuple((k, counts_map[k]) for k in _SLICE_ATTRIBUTION_ORDER),
        slice_attributions=tuple(state.slice_attributions),
        correspondence_details=tuple(state.correspondence),
    )
