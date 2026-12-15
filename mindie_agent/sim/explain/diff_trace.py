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
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .trace_map import BackwardCauseResult, CausalExplainMap

_NS_PER_US_INT: Final[int] = 1_000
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
]
SignatureMismatchField = Literal[
    "stream_id",
    "input_shapes",
    "output_shapes",
    "dtypes",
    "signature",
]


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

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("trace_entry_symbol_required")
        if type(self.stream_id) is not int or self.stream_id < 0:
            raise ValueError(f"trace_entry_invalid_stream_id:{self.stream_id}")
        if self.duration_ns is not None and (
            type(self.duration_ns) is not int or self.duration_ns < 0
        ):
            raise ValueError(f"trace_entry_invalid_duration_ns:{self.duration_ns}")

    def geometry_summary(self) -> str:
        return (
            f"stream={self.stream_id} in={self.input_shapes} out={self.output_shapes} "
            f"dtypes={self.dtypes} sig={self.signature or '-'}"
        )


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
        }


def _diff_fields(
    expected: KernelTraceEntry, observed: KernelTraceEntry,
) -> tuple[SignatureMismatchField, ...]:
    diffs: list[SignatureMismatchField] = []
    if expected.stream_id != observed.stream_id:
        diffs.append("stream_id")
    if expected.input_shapes != observed.input_shapes:
        diffs.append("input_shapes")
    if expected.output_shapes != observed.output_shapes:
        diffs.append("output_shapes")
    if expected.dtypes != observed.dtypes:
        diffs.append("dtypes")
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
        if not token or token.upper() == "N/A":
            continue
        low = token.lower()
        norm = _CSV_DTYPE_NORM.get(low)
        out.append(norm if norm is not None else low)
    return tuple(out)


def _parse_optional_nonneg_int(raw: str, default: int = 0) -> int:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return default
    try:
        val = int(cleaned)
    except ValueError:
        return default
    return val if val >= 0 else default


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
            if iteration_id is not None:
                raw_iter = cell(values, "Iteration ID", "Step ID")
                if raw_iter and raw_iter.isdigit() and int(raw_iter) != iteration_id:
                    continue
            if phase is not None:
                raw_phase = cell(values, "Phase").lower()
                if raw_phase and raw_phase != phase.strip().lower():
                    continue
            if device_id is not None:
                raw_dev = cell(values, "Device_id", "Device ID")
                if raw_dev and raw_dev.isdigit() and int(raw_dev) != device_id:
                    continue
            symbol = cell(values, "Name", "Type")
            if not symbol:
                continue
            task_id = cell(values, "Task ID")
            kernel_id = f"obs:{idx}:t{task_id}" if task_id else f"obs:{idx}"
            stream_id = _parse_optional_nonneg_int(cell(values, "Stream ID") or "0", default=0)
            dur_raw = cell(values, "Duration(us)")
            duration_ns: int | None = None
            if dur_raw and dur_raw.upper() != "N/A":
                try:
                    dur_us = float(dur_raw)
                except ValueError:
                    dur_us = -1.0
                if dur_us >= 0.0:
                    duration_ns = round(dur_us * _NS_PER_US_INT)
            in_shapes = _parse_csv_shapes(cell(values, "Input Shapes"))
            out_shapes = _parse_csv_shapes(cell(values, "Output Shapes"))
            dtypes = _parse_csv_dtypes(cell(values, "Input Data Types", "Input Dtypes"))
            sig = cell(values, "Signature")
            entries.append(
                KernelTraceEntry(
                    kernel_id=kernel_id,
                    symbol=symbol,
                    stream_id=stream_id,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    dtypes=dtypes,
                    signature=sig,
                    duration_ns=duration_ns,
                )
            )
            if limit is not None and len(entries) >= limit:
                break
    return tuple(entries)


def kernel_trace_from_plan(
    plan: PhysicalKernelPlan,
    receipt: EvaluatedOriginReceipt | None = None,
    *,
    rank: int = 0,
) -> tuple[KernelTraceEntry, ...]:
    """Extract ordered expected ``KernelTraceEntry`` records from a sealed ``PhysicalKernelPlan``."""
    rank_ops = next((ops for r, ops in plan.kernels_by_rank if r == rank), None)
    if rank_ops is None and plan.kernels_by_rank:
        rank_ops = plan.kernels_by_rank[0][1]
    if not rank_ops:
        return ()
    eval_by_occ: dict[OccurrenceKey, EvaluatedKernelReceipt] = (
        {kr.occurrence_key: kr for kr in receipt.kernels} if receipt is not None else {}
    )
    entries: list[KernelTraceEntry] = []
    for op in rank_ops:
        occ = op.occurrence_key
        kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
        sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
        kr = eval_by_occ.get(occ)
        dur_ns = (
            (kr.duration_ns if kr.duration_ns > 0 else round(kr.duration_us * _NS_PER_US_INT))
            if kr is not None
            else None
        )
        entries.append(
            KernelTraceEntry(
                kernel_id=kid,
                symbol=sym,
                stream_id=op.stream_id,
                input_shapes=tuple(p.logical_shape for p in op.input_ports if p.logical_shape),
                output_shapes=tuple(p.logical_shape for p in op.output_ports if p.logical_shape),
                dtypes=tuple(p.dtype.value for p in op.input_ports),
                duration_ns=dur_ns,
                logical_op_id=op.source_logical_ids[0] if op.source_logical_ids else "",
            )
        )
    return tuple(entries)


def explain_against_trace(
    expected_kernels: Sequence[KernelTraceEntry] | PhysicalKernelPlan,
    observed_kernels: Sequence[KernelTraceEntry] | str | Path,
    *,
    explain_map: CausalExplainMap | None = None,
    receipt: EvaluatedOriginReceipt | None = None,
    rank: int = 0,
    iteration_id: int | None = None,
    phase: str | None = None,
) -> TraceDiffReport:
    """Locate the first ordered launch divergence and attribute its Spec/policy root cause."""
    exp = (
        kernel_trace_from_plan(expected_kernels, receipt=receipt, rank=rank)
        if isinstance(expected_kernels, PhysicalKernelPlan)
        else tuple(expected_kernels)
    )
    obs = (
        load_kernel_details_csv(observed_kernels, iteration_id=iteration_id, phase=phase)
        if isinstance(observed_kernels, (str, Path))
        else tuple(observed_kernels)
    )
    exp_syms = tuple(item.symbol for item in exp)
    obs_syms = tuple(item.symbol for item in obs)
    opcodes = SequenceMatcher(a=exp_syms, b=obs_syms, autojunk=False).get_opcodes()

    missing: list[KernelTraceEntry] = []
    extra: list[KernelTraceEntry] = []
    sig_mismatches: list[SignatureMismatchDetail] = []

    first_sym_idx: int | None = None
    first_sym_kind: DivergenceKind = "none"
    first_sym_exp: KernelTraceEntry | None = None
    first_sym_obs: KernelTraceEntry | None = None
    first_sym_reason = ""

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                exp_idx = i1 + offset
                obs_idx = j1 + offset
                exp_item = exp[exp_idx]
                obs_item = obs[obs_idx]
                fields = _diff_fields(exp_item, obs_item)
                if fields:
                    root_specs, root_decisions, _ = _trace_causes(exp_item, explain_map)
                    sig_mismatches.append(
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
        elif tag == "delete":
            missing.extend(exp[i1:i2])
            if first_sym_idx is None:
                first_sym_idx = i1
                first_sym_kind = "missing_kernel"
                first_sym_exp = exp[i1]
                first_sym_obs = obs[j1] if j1 < len(obs) else None
                first_sym_reason = (
                    f"expected kernel {exp[i1].symbol!r} at index {i1} missing from observed trace"
                )
        elif tag == "insert":
            extra.extend(obs[j1:j2])
            if first_sym_idx is None:
                first_sym_idx = i1
                first_sym_kind = "extra_kernel"
                first_sym_exp = exp[i1] if i1 < len(exp) else None
                first_sym_obs = obs[j1]
                first_sym_reason = (
                    f"unexpected extra kernel {obs[j1].symbol!r} at observed index {j1}"
                )
        elif tag == "replace":
            missing.extend(exp[i1:i2])
            extra.extend(obs[j1:j2])
            if first_sym_idx is None:
                first_sym_idx = i1
                first_sym_kind = "symbol_mismatch"
                first_sym_exp = exp[i1]
                first_sym_obs = obs[j1]
                first_sym_reason = (
                    f"symbol mismatch at index {i1}: expected {exp[i1].symbol!r}, "
                    f"observed {obs[j1].symbol!r}"
                )

    first_sig = sig_mismatches[0] if sig_mismatches else None
    first_idx: int | None
    first_kind: DivergenceKind
    first_exp: KernelTraceEntry | None
    first_obs: KernelTraceEntry | None
    if first_sig is not None and (first_sym_idx is None or first_sig.index < first_sym_idx):
        first_idx = first_sig.index
        first_kind = "signature_mismatch"
        first_exp = exp[first_sig.index]
        obs_pos = first_sig.observed_index if first_sig.observed_index >= 0 else first_sig.index
        first_obs = obs[obs_pos] if obs_pos < len(obs) else None
        joined = ",".join(first_sig.mismatch_fields)
        first_reason = (
            f"signature/geometry mismatch on {first_sig.symbol!r} at index {first_sig.index} "
            f"({joined})"
        )
    else:
        first_idx = first_sym_idx
        first_kind = first_sym_kind
        first_exp = first_sym_exp
        first_obs = first_sym_obs
        first_reason = first_sym_reason

    anchor = first_exp if first_exp is not None else first_obs
    root_specs, root_decisions, root_ops = _trace_causes(anchor, explain_map)
    exact_match = first_idx is None and not missing and not extra and not sig_mismatches
    return TraceDiffReport(
        exact_order_match=exact_match,
        expected_count=len(exp),
        observed_count=len(obs),
        first_divergence_index=first_idx,
        first_divergence_kind=first_kind,
        first_divergence_expected=first_exp,
        first_divergence_observed=first_obs,
        first_divergence_reason=first_reason if not exact_match else "exact_ordered_launch_match",
        missing_kernel_count=len(missing),
        extra_kernel_count=len(extra),
        missing_kernels=tuple(missing),
        extra_kernels=tuple(extra),
        signature_mismatches=tuple(sig_mismatches),
        first_divergence_spec_fields=root_specs,
        first_divergence_policy_decisions=root_decisions,
        first_divergence_logical_ops=root_ops,
    )
