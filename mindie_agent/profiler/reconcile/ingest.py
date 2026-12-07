# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ingest rank-local profiler observations and select steady decode steps.

[Role] Decode CSV and trace evidence for profiler reconciliation.
[Invariants] Scope timing to real device rows and retain non-kernel evidence in the ledger.
[Timeouts & Locks] CSV scans check a deadline. Ingestion takes no locks.
[Side-Effect Policy] Readers are read-only. Ledger sealing writes only a requested sidecar.
"""

import csv
import gzip
import hashlib
import json
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from decimal import Decimal, InvalidOperation
from functools import partial
from itertools import groupby
from math import isfinite, prod
from pathlib import Path
from statistics import median
from typing import NamedTuple, TypeGuard

from mindie_agent.contracts import reconciliation
from mindie_agent.contracts.cann_op_taxonomy import strip_cann_host_api_prefix
from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.contracts.reconciliation import (
    AmbiguousObservedBatchGeometry,
    ExpectedKernelSpec,
    LedgerSidecar,
    ObservedKernelRecord,
    ObservedNonKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    ObservedTraceStep,
    ReconciliationCollectiveKind,
    ReconciliationExecutionSlice,
    ReconciliationStepPhase,
    SuperKernelAdmissionEvidence,
)
from mindie_agent.contracts.trace_structure import DetectedForward
from mindie_agent.contracts.vocabulary import DTYPES
from mindie_agent.core import trace_structure
from mindie_agent.core.io import atomic_write_bytes, sha256_file
from mindie_agent.core.trace_structure import StepMarker
from mindie_agent.profiler.sources._dfx_trace import record_degraded
from mindie_agent.profiler.sources.comm_normalize import (
    merge_hccl_aiv_wrapper_pair,
    parse_hccl_wrapper_identity,
    strip_hccl_aicpu_schedule_rows,
)
from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events

from . import classify
from .dvfs import _trace_clock_mhz

US_TO_NS = 1_000
MS_TO_US = 1_000
MS_TO_NS = US_TO_NS * MS_TO_US
_MAX_COMM_JSON_BYTES = 50 * 1024 * 1024
_MAX_CSV_ROWS = 5_000_000
_CSV_TIMEOUT_S = 30.0
_CSV_DEADLINE_CHECK_ROWS = 1_024
_SHORT_OUTPUT_TOKENS = 2
_MIN_SKEW_ALLREDUCES = 4
_ROW_COUNT_TOLERANCE_INVERSE = 10
_UNAVAILABLE_MODEL_IDS = frozenset({None, "", "N/A", "NULL", "4294967295", "-1"})
_CSV_TIME_SCALE = {"ns": 1, "us": US_TO_NS, "ms": MS_TO_NS}
_NULL_CSV_VALUES = frozenset({"", "N/A", "NULL"})
_LEGACY_PMU_RATIOS = frozenset(alias for _, alias, _ in reconciliation.PMU_PIPES)
_LEGACY_LEDGER_SCHEMA = "sim.non_kernel_ledger/2"
_trace_events: Callable[[Path], Iterator[Mapping[str, object]]] = iter_trace_events
_CORES: dict[str, reconciliation.ReconciliationCoreType] = {
    "AI_CORE": "AIC", "AIC": "AIC", "AI_VECTOR_CORE": "AIV", "AIV": "AIV",
    "MIX_AIC": "MIX", "MIX_AIV": "MIX", "MIX": "MIX", "HCCL": "HCCL", "COMMUNICATION": "HCCL",
    "AI_CPU": "AICPU", "AICPU": "AICPU", "LAUNCH": "LAUNCH",
}

# Observation primitives
def _event_wait(name: str, kind: str) -> bool:
    return any(value.casefold().replace("_", "") in {"eventwait", "notifywait"} for value in (name, kind))

def _id(value: object) -> int:
    text = str(value).strip()
    return int(text) if text.isdecimal() else -1

_HCCL_DTYPE_BYTES = {
    "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4, "int64": 8, "uint64": 8,
    "fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8, "hif8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "fp8_e8m0": 1,
}
_SHAPED_HCCL = frozenset({"allreduce", "allgather", "reducescatter", "alltoall", "alltoallv",
                         "broadcast", "pp_p2p", "direct_peer"})
_PROFILE_MB_BYTES = 1_000_000
# Float64 profiler timestamps at epoch scale can be off by hundreds of nanoseconds.
_COMM_TIMESTAMP_TOLERANCE_NS = 1_000
_LEGACY_RANK_COHORT_SIZE = 8
_RANK_CSV_NAME = re.compile(r"(.*?rank)(\d+)(\.csv(?:\.gz)?)$", re.IGNORECASE)

# Communication evidence
def _json_object(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)

def _element_bytes(label: str) -> int | None:
    dtype = label.strip().upper()
    normalized = DTYPES.get(dtype, DTYPES.get(dtype.removeprefix("DT_"), dtype.lower()))
    return _HCCL_DTYPE_BYTES.get(normalized) if normalized is not None else None

def _shape_bytes(shapes: tuple[tuple[int, ...], ...] | None, dtypes: tuple[str, ...]) -> int | None:
    if not shapes or len(shapes) != len(dtypes):
        return None
    total = 0
    for shape, dtype in zip(shapes, dtypes, strict=True):
        width = _element_bytes(dtype)
        if not shape or min(shape) < 0 or width is None:
            return None
        total += prod(shape) * width
    return total

def _tensor_payload(row: ObservedKernelRecord) -> tuple[int | None, bool]:
    if row.collective_kind not in _SHAPED_HCCL:
        return None, False
    inputs = _shape_bytes(row.input_shapes, row.input_dtypes)
    outputs = None
    if row.output_shapes not in _NULL_CSV_VALUES:
        try:
            shapes = tuple(tuple(map(int, shape.split(","))) for shape in row.output_shapes.split(";"))
        except ValueError:
            record_degraded("reconciliation_output_shapes_invalid")
        else:
            outputs = _shape_bytes(shapes, row.output_dtypes)
    # All-gather inputs and reduce-scatter outputs are shards of the full buffer.
    if row.collective_kind == "allgather":
        return (outputs, False) if outputs is not None else (inputs, inputs is not None)
    if inputs is not None:
        return inputs, False
    return outputs, outputs is not None and row.collective_kind == "reducescatter"

class _CommTelemetry(NamedTuple):
    name: str
    kind: ReconciliationCollectiveKind
    start_ns: int
    wire_bytes: int | None
    payload_bytes: int | None
    payload_is_shard: bool = False

def _telemetry_int(value: object, scale: int = 1, *, rounded: bool = False) -> int | None:
    if value is None or value == "":
        return None
    try:
        amount = Decimal(str(value)) * scale
    except InvalidOperation:
        record_degraded("reconciliation_transfer_telemetry_invalid")
        return None
    if not amount.is_finite() or amount < 0 or (not rounded and amount != amount.to_integral_value()):
        return None
    return round(amount)

def _communication_telemetry(path: Path) -> Iterator[_CommTelemetry]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_COMM_JSON_BYTES + 1)
    if len(data) > _MAX_COMM_JSON_BYTES:
        raise reconciliation.ReconciliationIntegrityError(f"json_exceeds_50_mib:{path.name}")
    decoded: object = json.loads(data, parse_float=str)
    if not _json_object(decoded):
        raise reconciliation.ReconciliationIntegrityError(f"json_object_required:{path.name}")
    # Accept both step-partitioned torch_npu exports and raw CANN operation maps.
    def operations(data: dict[str, object], *, wrapped: bool = False) -> Iterator[tuple[str, dict[str, object]]]:
        for name, fields in data.items():
            if not _json_object(fields):
                continue
            if not wrapped and name.startswith("step"):
                for category in ("p2p", "collective"):
                    group = fields.get(category)
                    if _json_object(group):
                        yield from operations(group, wrapped=True)
            elif not name.lower().startswith("total"):
                yield name, fields

    for name, fields in operations(decoded):
        time = fields.get("Communication Time Info")
        if not _json_object(time):
            continue
        bandwidth = fields.get("Communication Bandwidth Info")
        wire = _telemetry_int(fields.get("wire_bytes"))
        if wire is None and _json_object(bandwidth):
            # Sum fabric transit sizes, excluding local copies.
            sizes = [_telemetry_int(link.get("Transit Size(MB)"), _PROFILE_MB_BYTES, rounded=True)
                     for transport, link in bandwidth.items()
                     if transport.casefold() != "local" and _json_object(link)]
            if sizes and None not in sizes:
                wire = sum(size for size in sizes if size is not None)
        name = name.split("@", 1)[0]
        payload = _telemetry_int(fields.get("payload_bytes"))
        start_ns = _telemetry_int(time.get("Start Timestamp(us)"), US_TO_NS, rounded=True)
        _, kind = classify.classify_observed_kernel_signature(name, "")
        if kind is not None and start_ns is not None and (wire is not None or payload is not None):
            yield _CommTelemetry(name, kind, start_ns, wire, payload)

def _trace_telemetry(path: Path) -> Iterator[_CommTelemetry]:
    for event in _trace_events(path):
        args = event.get("args")
        if event.get("ph") != "X" or not _json_object(args):
            continue
        wire = _telemetry_int(args.get("wire_bytes"))
        payload = _telemetry_int(args.get("payload_bytes"))
        count = _telemetry_int(args.get("count")) if payload is None else None
        if wire is None and payload is None and count is None:
            continue
        name = str(event.get("name", ""))
        _, kind = classify.classify_observed_kernel_signature(name, str(args.get("task_type", "")))
        start_ns = _telemetry_int(event.get("ts"), US_TO_NS, rounded=True)
        if kind is None or start_ns is None:
            continue
        shard = False
        if count is not None and (width := _element_bytes(str(args.get("data_type")))) is not None:
            payload = count * width
            # HcclAllGather counts the send shard and HcclReduceScatter the receive shard.
            shard = kind in {"allgather", "reducescatter"}
            if shard and (rank_size := _telemetry_int(args.get("rank_size"))):
                payload *= rank_size
                shard = False
        if wire is not None or payload is not None:
            yield _CommTelemetry(name, kind, start_ns, wire, payload, shard)

def _attach_comm_telemetry(rows: tuple[ObservedKernelRecord, ...], path: Path,
                           telemetry: Iterator[_CommTelemetry]) -> tuple[ObservedKernelRecord, ...]:
    candidates: defaultdict[ReconciliationCollectiveKind, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row.collective_kind is not None:
            candidates[row.collective_kind].append(index)

    def start_ns(index: int) -> int:
        return rows[index].start_ns

    for indices in candidates.values():
        indices.sort(key=start_ns)
    matched: defaultdict[int, set[_CommTelemetry]] = defaultdict(set)
    wrappers, _ = classify.hccl_wrapper_pairs(rows)
    for event in telemetry:
        indices = candidates.get(event.kind, [])
        begin = bisect_left(indices, event.start_ns - _COMM_TIMESTAMP_TOLERANCE_NS, key=start_ns)
        end = bisect_right(indices, event.start_ns + _COMM_TIMESTAMP_TOLERANCE_NS, key=start_ns)
        nearby = indices[begin:end]
        name = event.name.casefold()
        named = [i for i in nearby if rows[i].name.casefold() == name]
        targets = {wrappers.get(i, i) for i in (named or nearby)}
        if len(targets) == 1:
            matched[targets.pop()].add(event)
    if not matched:
        return rows
    digest, enriched = sha256_file(path), list(rows)
    for index, measurements in matched.items():
        if len(measurements) != 1:
            continue
        event = measurements.pop()
        row = rows[index]
        enriched[index] = replace(
            row, wire_bytes=row.wire_bytes if row.wire_bytes is not None else event.wire_bytes,
            payload_bytes=event.payload_bytes if event.payload_bytes is not None else row.payload_bytes,
            payload_is_shard=event.payload_is_shard if event.payload_bytes is not None else row.payload_is_shard,
            supporting_capture_sha256s=tuple(dict.fromkeys((*row.supporting_capture_sha256s, digest))),
        )
    return tuple(enriched)

# Runner boundaries
_CSV_PHASES: dict[str, ReconciliationStepPhase] = {
    "prefill": "prefill", "decode": "decode", "mixed": "mixed", "denoise": "denoise",
}


PREFILL_INPUTS = "prepare_prefill_inputs_kernel"
STEP_POSITIONS = "prepare_pos_seq_lens_kernel"
STEP_POST_UPDATE = "post_update_kernel"
_RUNNER_PAUSE_NS = 50_000_000
_RUNNER_STATE_PUBLICATIONS = {"_scatter_num_accepted_kernel", "postprocess_mamba_fused_kernel"}

class RunnerIteration(NamedTuple):
    start: int
    stop: int
    commit: int | None
    batch: int | None
    phase: ReconciliationStepPhase | None

def _runner_input_start(rows: tuple[ObservedKernelRecord, ...], position: int) -> tuple[int, bool]:
    prefill = _prefill_request_shape(rows, position) is not None
    start = position - 1 if prefill else position
    if start > 0 and rows[start - 1].name == "_expand_idx_mapping_kernel":
        start -= 1
    elif start >= 2 and (rows[start - 2].kernel_type, rows[start - 1].kernel_type) == ("Range", "ZerosLike"):
        start -= 2
    while start > 0 and rows[start - 1].name in {"_apply_write_kernel", "_zero_kv_blocks_kernel"}:
        if rows[start].start_ns - rows[start - 1].interval_ns[1] > _RUNNER_PAUSE_NS:
            break
        start -= 1
    return start, prefill

def _prefill_request_shape(rows: Sequence[ObservedKernelRecord], position: int) -> tuple[int, ...] | None:
    if not position:
        return None
    prior, shapes = rows[position - 1], rows[position].input_shapes
    if prior.name.removeprefix("_") == PREFILL_INPUTS and prior.input_shapes and shapes:
        return shapes[0] if prior.input_shapes[0] == shapes[0] else None
    return None

def runner_iteration_windows(rows: tuple[ObservedKernelRecord, ...]) -> tuple[RunnerIteration, ...]:
    """Read scheduler preparation and state commits independently of forward structure."""
    if any(row.step and row.step.step_id and not row.step.inferred for row in rows):
        return tuple(_native_iterations(rows))
    positions = [index for index, row in enumerate(rows) if row.name.removeprefix("_") == STEP_POSITIONS]
    if not positions:
        return ()
    inputs = [_runner_input_start(rows, index) for index in positions]
    stops = [start for start, _ in inputs[1:]] + [len(rows)]
    windows = []
    for position, (start, prefill), stop in zip(positions, inputs, stops, strict=True):
        shapes = rows[position].input_shapes
        batch = prod(shapes[0]) if shapes and shapes[0] else None
        commit = next((i + 1 for i in range(start, stop) if rows[i].name.removeprefix("_") == STEP_POST_UPDATE), None)
        while commit is not None and commit < stop and rows[commit].name in _RUNNER_STATE_PUBLICATIONS:
            commit += 1
        windows.append(RunnerIteration(start, stop, commit, batch, "prefill" if prefill else None))
    return tuple(windows)

def _native_iterations(rows: tuple[ObservedKernelRecord, ...]) -> Iterator[RunnerIteration]:
    def native_key(entry: tuple[int, ObservedKernelRecord]) -> tuple[str, str]:
        _, row = entry
        step = row.step
        return (row.capture_window_id, step.step_id) if step is not None and not step.inferred else ("", "")

    for _, entries in groupby(enumerate(rows), key=native_key):
        start, row = next(entries)
        if (step := row.step) and step.step_id and not step.inferred:
            stop = start + 1 + sum(1 for _ in entries)
            yield RunnerIteration(start, stop, stop if step.complete else None, None, step.phase)

def runner_structure_markers(rows: tuple[ObservedKernelRecord, ...],
                             windows: tuple[RunnerIteration, ...]) -> tuple[StepMarker, ...]:
    """Expose native iteration and sharded proposer sampler markers to the detector."""
    markers = []
    for start, stop, commit, _, _ in windows:
        step = rows[start].step
        if step and not step.inferred and step.complete:
            markers.append(StepMarker(start, rows[start].start_ns, max(row.interval_ns[1] for row in rows[start:stop])))
            continue
        if commit is None or commit == stop:
            continue
        # For TP-sharded EAGLE, the post-gather sampler closes the pass.
        left = rows[commit].start_ns
        for i in range(commit, stop):
            row = rows[i]
            if row.start_ns - rows[i - 1].interval_ns[1] > _RUNNER_PAUSE_NS:
                break
            if row.kernel_type == "ArgMaxV2":
                markers.append(StepMarker(i, left, row.interval_ns[1]))
                left = row.interval_ns[1]
    return tuple(markers)

def proposal_publication_stop(rows: tuple[ObservedKernelRecord, ...], start: int, stop: int) -> int | None:
    """Find the proposer token-matrix write and its runner readback."""
    sampler = next((i for i in range(start, stop)
                    if rows[i].kernel_type == "ArgMaxV2"
                    or rows[i].name.startswith(("_selector_walk_kernel", "_selector_topk_kernel"))), start - 1)
    written = False
    for index in range(sampler + 1, stop):
        row = rows[index]
        if row.start_ns - rows[index - 1].interval_ns[1] > _RUNNER_PAUSE_NS:
            break
        if row.kernel_type == "IndexPutV2":
            written = True
        elif written and row.kernel_type == "Index":
            return index + 1
    return None

def annotate_runner_steps(observed: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    """Use vLLM V2 input preparation and sampler state update as iteration boundaries."""
    if not any(row.name.removeprefix("_") == STEP_POSITIONS for row in observed):
        return observed
    rows = list(observed)
    active: int | None = None
    phase: ReconciliationStepPhase | None = None
    has_prefill = previous_step_ended = False
    def finish(start: int, stop: int, *, complete: bool) -> None:
        window = rows[start:stop]
        bounds = (window[0].start_ns, max(row.interval_ns[1] for row in window))
        inferred = ObservedTraceStep(str(bounds[0]), phase, bounds_ns=bounds, complete=complete, inferred=True)
        for index, row in enumerate(window, start):
            explicit = row.step
            if explicit and explicit.step_id:
                continue
            declared = explicit.phase if explicit else None
            if (declared == "decode" and has_prefill) or (declared == "prefill" and phase == "decode"):
                declared = "mixed"
            step = replace(inferred, phase=declared or phase, query_tokens=explicit.query_tokens) if explicit else inferred
            rows[index] = replace(row, step=step)

    for index, row in enumerate(rows):
        marker = row.name.removeprefix("_")
        if marker == STEP_POSITIONS:
            # Consecutive preparation with the same request mapping belongs to the target runner.
            requests = _prefill_request_shape(rows, index)
            prefill = bool(requests)
            start = index - 1 if prefill else index
            if active is not None:
                finish(active, start, complete=False)
            if prefill:
                # Only a single request certifies pure prefill from this marker.
                phase = "prefill" if requests == (1,) else None
            else:
                phase = "decode" if previous_step_ended else None
            active, has_prefill = start, prefill
            previous_step_ended = False
        elif marker == STEP_POST_UPDATE:
            if active is not None:
                finish(active, index + 1, complete=True)
            active = None
            previous_step_ended = True
    if active is not None:
        finish(active, len(rows), complete=False)
    return tuple(rows)

# Kernel CSV input
def _time_column(columns: Mapping[str, str], *kinds: str) -> tuple[str, int] | None:
    return next(((columns[label], scale) for kind in kinds for unit, scale in _CSV_TIME_SCALE.items()
                 for label in (f"{kind}({unit})", f"{kind}{unit}") if label in columns), None)

def _decimal_ns(value: object, scale: int = US_TO_NS) -> Decimal:
    ns = Decimal(str(value).strip()) * scale
    if not ns.is_finite():
        raise ValueError("non_finite_capture_time")
    return ns

def _input_shapes(text: str, path: Path, line: int) -> tuple[tuple[int, ...], ...] | None:
    if text in _NULL_CSV_VALUES:
        return None
    try:
        return tuple(tuple(map(int, shape.split(","))) if shape else () for shape in text.split(";"))
    except ValueError as exc:
        raise ValueError(f"capture_csv_input_shapes_invalid:{path.name}:line={line}:{text!r}") from exc

def _column_text(row: Mapping[str, str], columns: Mapping[str, str], *keys: str, unquote: bool = False) -> str:
    value = next((row[columns[key]].strip() for key in keys if key in columns), "")
    return value.strip('"') if unquote else value

def _csv_values(values: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in values.split(";")) if values else ()

def _csv_rows(path: Path) -> Iterator[ObservedKernelRecord]:
    opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
    deadline = time.monotonic() + _CSV_TIMEOUT_S
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True, restval="")
        header = reader.fieldnames or ()
        columns = {"".join(c for c in label.lower() if c.isalnum() or c in "()"): label for label in header}
        metadata = {"".join(filter(str.isalnum, label.casefold())): label for label in header}
        start = _time_column(columns, "taskstarttime", "starttime", "taskstart")
        stop = _time_column(columns, "taskendtime", "endtime", "taskstop")
        duration = _time_column(columns, "duration", "taskduration", "tasktime")
        end = duration or stop
        wait = _time_column(columns, "waittime", "taskwaittime")
        name = next((columns[key] for key in ("name", "opname", "kernelname") if key in columns), None)
        if name is None or start is None or end is None:
            raise ValueError(f"capture_csv_schema_unsupported:{path.name}")
        pmu_columns = [label for label in columns.values()
                       if label.casefold().startswith(("aic_", "aiv_", "aicore_", "cube_utilization"))]
        pmu_columns.extend(label for label in header if label.strip().casefold() in _LEGACY_PMU_RATIOS)
        time_counters = tuple(label for label in columns.values() if label.endswith("_time(us)"))
        for index, csv_row in enumerate(reader):
            row: dict[str, str] = csv_row
            if index >= _MAX_CSV_ROWS:
                raise ValueError(f"capture_csv_row_budget_exceeded:{path.name}:{_MAX_CSV_ROWS}")
            if index % _CSV_DEADLINE_CHECK_ROWS == 0 and time.monotonic() > deadline:
                raise TimeoutError(f"capture_csv_timeout:{path.name}")
            start_ns = _decimal_ns(row[start[0]], start[1])
            end_value = _decimal_ns(row[end[0]], end[1])
            if start_ns < 0:
                raise ValueError(f"capture_csv_negative_start:{path.name}:{reader.line_num}")
            duration_ns = end_value - start_ns if duration is None else end_value
            if duration_ns < 0:
                raise ValueError(f"capture_csv_negative_duration:{path.name}:{reader.line_num}")
            wait_ns = (round(_decimal_ns(row[wait[0]], wait[1]))
                       if wait is not None and row[wait[0]].strip() not in _NULL_CSV_VALUES else None)

            text = partial(_column_text, row, columns, unquote=True)
            meta = partial(_column_text, row, metadata)
            timings = {label: float(row[label]) for label in time_counters
                       if row[label] not in _NULL_CSV_VALUES}
            kernel_name, kind = row[name].strip(), text("type", "optype", "kerneltype")
            family, collective = classify.classify_observed_kernel_signature(kernel_name, kind)
            raw_core = text("acceleratorcore", "coretype", "tasktype", "kerneltype").strip().upper()
            core = _CORES.get(raw_core)
            if raw_core == "SDMA":
                family = "sdma"
            if family == "hccl_aicpu_schedule":
                core = "AICPU"
            elif collective is not None and kernel_name.casefold() == "aivkernel":
                core = "HCCL"
            counters = tuple((label, row[label]) for label in pmu_columns)
            by_name = {label.casefold(): value for label, value in counters}
            pmu = reconciliation.ObservedKernelPMU(
                _optional_id(text("blockdim", "blocknum"), strip=False),
                _optional_id(text("mixblocknum"), strip=False),
                _optional_id(by_name.get("aic_total_cycles")), _valid_counter(timings.get("aicore_time(us)")),
                _optional_id(by_name.get("aiv_total_cycles")), _valid_counter(timings.get("aiv_time(us)")), counters, raw_core,
            )
            step = ObservedTraceStep(meta("iterationid", "stepid", "iteration", "step"),
                                     _CSV_PHASES.get(meta("stepphase", "phase").casefold()),
                                     _optional_id(meta("querytokens", "numquerytokens", "numscheduledtokens")) or None)
            payload = _telemetry_int(meta("payloadbytes"))
            observed = ObservedKernelRecord(
                kernel_name, kind, core, round(start_ns), round(duration_ns) / US_TO_NS,
                wait_ns / US_TO_NS if wait_ns is not None else None,
                _input_shapes(text("inputshapes"), path, reader.line_num), family=family,
                collective_kind=collective, pmu=pmu, input_formats=_csv_values(text("inputformats")),
                input_dtypes=_csv_values(text("inputdatatypes", "inputdtypes")), output_shapes=text("outputshapes"),
                output_dtypes=_csv_values(text("outputdatatypes", "outputdtypes")),
                output_formats=_csv_values(text("outputformats")), device_id=_id(text("deviceid", "device")),
                stream_id=_id(text("streamid", "stream")), task_id=_id(text("taskid")),
                event_gen=_id(text("eventgen", "eventgeneration")), parent_edge_id=text("parentedgeid"),
                capture_window_id=text("capturewindowid", "windowid"), source_filename=path.name,
                source_row_index=index, step=step if step.step_id or step.phase or step.query_tokens else None,
                duration_ns=round(duration_ns), wire_bytes=_telemetry_int(meta("wirebytes")),
                payload_bytes=payload, graph_model_id=text("modelid") or None,
                correlation_id=text("correlationid"),
            )
            if classify.is_superkernel(observed):
                # Receipt columns are optional on ordinary msprof exports.
                digest = meta("compilerreceiptsha256")
                if digest and "dcciafterkernelend" in metadata:
                    observed = replace(observed, superkernel_admission=SuperKernelAdmissionEvidence(
                        meta("superkernelregionid"), meta("superkernelabisymbol"), meta("compilerrevision"),
                        digest, _csv_values(meta("dcciafterkernelend", unquote=True)),
                    ))
                observed = classify.with_observed_signature(observed)
            if observed.collective_kind is not None and payload is None:
                size, shard = _tensor_payload(observed)
                observed = replace(observed, payload_bytes=size, payload_is_shard=shard)
            yield observed

def _valid_counter(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) and value >= 0 else None

def _optional_id(value: str | None, *, strip: bool = True) -> int | None:
    if value is None:
        return None
    text = value.strip() if strip else value
    return int(text) if text.isdecimal() else None

def _read_kernel_csv(path: Path) -> tuple[ObservedKernelRecord, ...]:
    return annotate_runner_steps(tuple(sorted(_csv_rows(path), key=lambda row: row.start_ns)))

def _rank_csv_siblings(path: Path) -> tuple[Path, ...]:
    match = _RANK_CSV_NAME.fullmatch(path.name)
    if match is None:
        return ()
    prefix, index, suffix = match.groups("")
    if int(index) >= _LEGACY_RANK_COHORT_SIZE:
        return ()
    paths = tuple(path.with_name(f"{prefix}{rank}{suffix}") for rank in range(_LEGACY_RANK_COHORT_SIZE))
    return paths if all(peer.is_file() for peer in paths) else ()

def _rank_occurrences(rows: tuple[ObservedKernelRecord, ...]) -> dict[tuple[ReconciliationCollectiveKind, str, str], list[int]]:
    joined, _ = classify.hccl_wrapper_pairs(rows)
    tags = {child: rows[wrapper].name for wrapper, child in joined.items()}
    occurrences: defaultdict[tuple[ReconciliationCollectiveKind, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if (row.collective_kind is None or index in joined or row.duration_us <= 0
                or row.collective_kind == "pp_p2p"):
            continue
        tag = tags.get(index, row.name)
        step_id = row.step.step_id if row.step is not None and not row.step.inferred else ""
        occurrences[row.collective_kind, tag.casefold(), step_id].append(index)
    return occurrences

def _attach_rank_durations(path: Path, paths: Sequence[Path],
                           rows: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    if len(paths) < 2 or path not in paths or len(set(paths)) != len(paths):
        return rows
    seals = tuple(sha256_file(peer) for peer in paths)
    if len(set(seals)) != len(seals):
        return rows
    peers = tuple(rows if peer == path else _read_kernel_csv(peer) for peer in paths)
    if any(len({row.device_id for row in peer if row.device_id >= 0}) > 1 for peer in peers):
        return rows
    indices = tuple(_rank_occurrences(peer) for peer in peers)
    primary = paths.index(path)
    supporting = tuple(seal for rank, seal in enumerate(seals) if rank != primary)
    enriched = list(rows)
    for key, source in indices[primary].items():
        matches = [index.get(key, []) for index in indices]
        if all(len(match) == 1 for match in matches):
            index, = source
            row = rows[index]
            enriched[index] = replace(
                row, rank_durations_us=tuple(peer[match[0]].duration_us for peer, match in zip(peers, matches, strict=True)),
                rank_csv_evidence=True,
                supporting_capture_sha256s=tuple(dict.fromkeys((*row.supporting_capture_sha256s, *supporting))),
            )
    return tuple(enriched)

def read_kernel_details(path: Path, *, rank_csvs: Sequence[Path] | None = None) -> tuple[ObservedKernelRecord, ...]:
    """Read one rank and join telemetry using explicit peers or a complete legacy cohort."""
    rows = _read_kernel_csv(path)
    if any(row.collective_kind is not None for row in rows):
        for name, telemetry in (("communication.json", _communication_telemetry), ("trace_view.json", _trace_telemetry)):
            if (companion := path.with_name(name)).is_file():
                rows = _attach_comm_telemetry(rows, companion, telemetry(companion))
        paths = _rank_csv_siblings(path) if rank_csvs is None else rank_csvs
        if paths:
            rows = _attach_rank_durations(path, paths, rows)
    return rows

# Capture accounting and ledger
def restrict_capture(bundle: ObservedStepBundle, rows: tuple[ObservedKernelRecord, ...]) -> ObservedStepBundle:
    """Keep only the selected interval's evidence and rebuild device accounting."""
    if bundle.scope in {"model", "body"}:
        rows = _exclude_categorical_sampler_tail(rows)
    device, normalized_records = capture_device_rows(replace(bundle, kernels=rows, non_kernel_records=()))
    spans = [row.interval_ns for row in device if row.core_type != "LAUNCH"]
    if not spans:
        return replace(bundle, kernels=rows, accounting=ObservedStepAccounting(0, 0, 0, 0, 0),
                       clock_samples=(), non_kernel_records=normalized_records, trace_origin_ns=0, exposed_buckets_us=())
    start = min(left for left, _ in spans)
    stop = max(right for _, right in spans)
    records = tuple(record for record in bundle.non_kernel_records
                    if start <= record.start_ns < stop and record.start_ns + record.duration_ns <= stop
                    or (record.record_kind in {"hccl_aicpu_schedule", "hccl_wrapper", "event_wait"}
                        and record.start_ns < stop and record.start_ns + record.duration_ns > start))
    # The last clock change before the window is still in force at its start.
    initial_clock = max((sample.start_ns for sample in bundle.clock_samples if sample.start_ns <= start),
                        default=start)
    clock = tuple(sample for sample in bundle.clock_samples if initial_clock <= sample.start_ns < stop)
    compute = [row.interval_ns for row in device
               if row.core_type not in ("LAUNCH", "HCCL") and row.collective_kind is None]
    span, busy = stop - start, classify.union_ns(spans)
    activity = sum(right - left for left, right in spans)
    accounting = ObservedStepAccounting(span / US_TO_NS, busy / US_TO_NS, activity / US_TO_NS,
                                   (busy - classify.union_ns(compute)) / US_TO_NS, (span - busy) / US_TO_NS)
    return replace(bundle, kernels=device, accounting=accounting, clock_samples=clock,
                   non_kernel_records=tuple(dict.fromkeys((*records, *normalized_records))),
                   trace_origin_ns=start, exposed_buckets_us=())

def capture_device_rows(bundle: ObservedStepBundle) -> tuple[tuple[ObservedKernelRecord, ...], tuple[ObservedNonKernelRecord, ...]]:
    """Join unique same-interval wrapper/child pairs and preserve causal metadata."""
    rows, schedules = strip_hccl_aicpu_schedule_rows(
        tuple(
            replace(row, family="hccl_aicpu_schedule")
            if row.family is None and classify.classify_observed_kernel_signature(row.name, row.kernel_type)[0]
            == "hccl_aicpu_schedule" else row
            for row in bundle.kernels
        ),
        bundle.capture_sha256, bundle.rank,
    )
    joined, ambiguous = classify.hccl_wrapper_pairs(rows)
    by_child = {child: rows[wrapper] for wrapper, child in joined.items()}
    ledger = [*bundle.non_kernel_records, *schedules]
    device = []
    for index, row in enumerate(rows):
        kind: reconciliation.NonKernelRecordKind | None = None
        status: reconciliation.NonKernelJoinStatus = "matched"
        if index in joined or index in ambiguous:
            kind, status = "hccl_wrapper", "ambiguous" if index in ambiguous else "matched"
        elif _event_wait(row.name, row.kernel_type):
            kind = "event_wait"
        elif row.family == "sdma":
            kind = "sdma"
        elif row.family == "unknown":
            kind, status = "unknown_cann_op", "unmatched"
        if kind is not None:
            start, end = row.interval_ns
            ledger.append(ObservedNonKernelRecord(
                kind, row.name, row.capture_window_id or bundle.capture_sha256, bundle.rank, row.device_id,
                row.stream_id, row.task_id, row.event_gen, row.parent_edge_id, start, end - start, status,
            ))
        if index in joined or kind == "event_wait":
            continue
        if wrapper := by_child.get(index):
            if row.collective_kind is None:
                row = classify.with_observed_signature(row)
            row = merge_hccl_aiv_wrapper_pair(wrapper, row)
        elif row.name.casefold().startswith("hcom_"):
            if row.collective_kind is None:
                row = classify.with_observed_signature(row)
            group, seq = parse_hccl_wrapper_identity(row.name)
            row = replace(
                row, hccl_group_name=row.hccl_group_name or group,
                hccl_op_seq=row.hccl_op_seq if row.hccl_op_seq is not None else seq,
            )
        device.append(row)
    return tuple(device), tuple(dict.fromkeys(ledger))

def seal_ledger(
    records: tuple[ObservedNonKernelRecord, ...], directory: Path | None, inline_budget_bytes: int,
) -> tuple[tuple[ObservedNonKernelRecord, ...], LedgerSidecar | None]:
    if inline_budget_bytes < 0:
        raise ValueError("non_kernel_ledger_invalid_budget")
    data = canonical_bytes({"records": [asdict(record) for record in records], "schema_version": _LEGACY_LEDGER_SCHEMA})
    if len(data) <= inline_budget_bytes:
        return records, None
    if directory is None:
        raise ValueError("non_kernel_ledger_sidecar_directory_required")
    digest = hashlib.sha256(data).hexdigest()
    name = f"non-kernel-ledger-{digest}.json"
    atomic_write_bytes(directory / name, data)
    counts = Counter(record.record_kind for record in records)
    return (), LedgerSidecar(name, digest, tuple(sorted(counts.items())))

def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(label)
    return float(value)

def decode_accounting(row: Mapping[str, object]) -> ObservedStepAccounting:
    def micros(key: str) -> float:
        label = f"invalid_profiler_accounting:{key}"
        value = _number(row[key], label) * MS_TO_US
        if not isfinite(value) or value < 0:
            raise ValueError(label)
        return value
    def ratio(key: str) -> float | None:
        value = row.get(key)
        return None if value is None else _number(value, f"invalid_profiler_accounting:{key}")
    blocks = row.get("block_union_ms")
    return ObservedStepAccounting(
        micros("observed_event_span_ms"), micros("device_busy_union_ms"), micros("device_activity_sum_ms"),
        micros("exposed_comm_ms"), micros("device_uncovered_ms"),
        micros("host_dispatch_gap_ms") if row.get("host_dispatch_gap_ms") is not None else None,
        micros("largest_internal_bubble_ms") if row.get("largest_internal_bubble_ms") is not None else None,
        ratio("underfeed_bubble_ratio"), micros("exposed_aicpu_ms") if row.get("exposed_aicpu_ms") is not None else None,
        ratio("aicpu_exposed_ratio"), tuple(sorted(
            (name, _number(value, f"invalid_profiler_accounting:{name}") * MS_TO_US) for name, value in blocks.items()
        )) if _json_object(blocks) else (),
    )

# Trace causality
def read_trace_causality(path: Path, bundle: ObservedStepBundle) -> ObservedStepBundle:
    """Attach trace waits, regions, communication telemetry and rank-local clocks."""
    samples = []
    records = list(bundle.non_kernel_records)
    for event in _trace_events(path):
        raw_args = event.get("args")
        args = raw_args if _json_object(raw_args) else {}
        if _id(args.get("rank", args.get("rank_id", bundle.rank))) != bundle.rank or event.get("ts") is None:
            continue
        name = str(event.get("name", ""))
        start_ns = round(_decimal_ns(event["ts"]))
        mhz = None if bundle.clock_samples else _trace_clock_mhz(name, event.get("ph"), args)
        if mhz is not None:
            samples.append(reconciliation.ClockIntervalSample(start_ns, mhz))
        elif _event_wait(name, str(args.get("task_type", ""))):
            records.append(ObservedNonKernelRecord(
                "event_wait", name, str(args.get("capture_window_id") or bundle.capture_sha256), bundle.rank,
                _id(args.get("device_id")), _id(args.get("stream_id")), _id(args.get("task_id")),
                _id(args.get("event_gen")), str(args.get("parent_edge_id") or ""), start_ns,
                round(_decimal_ns(event.get("dur", 0))),
            ))
    kernels = associate_trace_regions(path, bundle.kernels)
    if any(row.collective_kind is not None for row in kernels):
        kernels = _attach_comm_telemetry(kernels, path, _trace_telemetry(path))
    return replace(bundle, kernels=kernels, clock_samples=bundle.clock_samples or tuple(samples),
                   non_kernel_records=tuple(records))

def associate_trace_regions(path: Path, kernels: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    """Attach explicit region IDs from matching complete trace events."""
    regions: dict[tuple[str, int], str] = {}
    for event in _trace_events(path):
        args = event.get("args")
        region = args.get("semantic_region_id") if _json_object(args) else None
        if event.get("ph") == "X" and isinstance(region, str) and region:
            key = (str(event["name"]), round(_decimal_ns(event["ts"])))
            if regions.setdefault(key, region) != region:
                raise ValueError(f"ambiguous_trace_region:{key}")
    return tuple(replace(row, region_id=regions.get((row.name, row.start_ns), row.region_id)) for row in kernels)

# Steady decode selection
def structure_event_for_kernel(index: int, row: ObservedKernelRecord) -> trace_structure.StructureEvent:
    """Project the trace structure fields needed to recognize an observed kernel role."""
    event = trace_structure.structure_event(
        row_index=index, start_ns=row.start_ns, end_ns=row.interval_ns[1],
        op_type=row.kernel_type, name=row.name,
        stream_id=str(row.stream_id) if row.stream_id >= 0 else "",
        device_id=str(row.device_id),
        model_id=None if row.graph_model_id in _UNAVAILABLE_MODEL_IDS else row.graph_model_id,
        descriptors=(
            ";".join(",".join(map(str, shape)) for shape in row.input_shapes or ()),
            ";".join(row.input_dtypes), ";".join(row.input_formats),
            row.output_shapes, ";".join(row.output_dtypes), ";".join(row.output_formats),
        ),
    )
    direction = classify.pp_direction(row.kernel_type, row.name)
    return replace(event, role=direction) if direction and event.role != direction else event


def _detected_forwards(
    rows: tuple[ObservedKernelRecord, ...], windows: tuple[RunnerIteration, ...],
) -> tuple[DetectedForward, ...]:
    events = (structure_event_for_kernel(index, row) for index, row in enumerate(rows)
              if row.family != "hccl_aicpu_schedule")
    return trace_structure.detect_structure(events, runner_structure_markers(rows, windows)).forwards


def terminal_head_indices(
    rows: tuple[ObservedKernelRecord, ...], predicted: tuple[ExpectedKernelSpec, ...],
) -> frozenset[int]:
    """Locate vocabulary projections when multiple modeled heads can close separate forwards."""
    if sum(kernel.family in {"logits", "lm_head"} for kernel in predicted) <= 1:
        return frozenset()
    return frozenset(
        forward.row_indices[-1] for forward in _detected_forwards(rows, runner_iteration_windows(rows))
        if forward.complete and forward.endpoint == "lm_head" and forward.component in {"backbone", "draft"}
    )


def _forward_stop(rows: tuple[ObservedKernelRecord, ...], forward: DetectedForward, limit: int) -> int:
    stop = forward.row_indices[-1] + 1
    if forward.endpoint == "lm_head":
        # A TP logits collective can follow the head projection before sampling starts.
        for index in range(stop, limit):
            row = rows[index]
            family, kind = classify.classify_observed_kernel_signature(row.name, row.kernel_type)
            if (row.collective_kind or kind) in {"allgather", "allreduce"}:
                stop = index + 1
            elif family != "hccl_aicpu_schedule" and not _event_wait(row.name, row.kernel_type):
                break
    return stop


def _owned_indices(
    rows: tuple[ObservedKernelRecord, ...], forward: DetectedForward, left: int, right: int,
) -> tuple[int, ...]:
    if forward.endpoint != "pp_send":
        return tuple(range(left, right))
    first_send = forward.row_indices[-1]
    for index in reversed(forward.row_indices):
        event = structure_event_for_kernel(index, rows[index])
        if event.role in {"attention", "gdn", "kda", "ffn", "matrix", "receive", "embedding"}:
            break
        if event.role == "send":
            first_send = index
    # The return collective can start on its own stream between the two sends.
    return tuple(i for i in range(left, right) if i < first_send or (
        rows[i].collective_kind or classify.classify_observed_kernel_signature(rows[i].name, rows[i].kernel_type)[1]
    ) != "broadcast")


def model_forward_rows(rows: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    """Bound a selected iteration to its backbone and complete proposal forwards."""
    windows = runner_iteration_windows(rows)
    forwards = _detected_forwards(rows, windows)
    backbones = tuple(f for f in forwards if f.component == "backbone")
    if len(backbones) != 1:
        return rows
    forward = backbones[0]
    if not forward.complete or forward.endpoint == "step_marker":
        return rows
    last, limit = forward, len(rows)
    if forward.endpoint == "lm_head":
        for window in windows:
            if window.start <= forward.row_indices[0] < window.stop:
                limit = window.stop
                # The runner state commit can precede all of the draft passes.
                last = max((f for f in forwards if f.component == "draft" and f.complete
                            and forward.row_indices[-1] < f.row_indices[0] and f.row_indices[-1] < limit),
                           key=lambda f: f.row_indices[-1], default=forward)
                break
    return tuple(rows[i] for i in _owned_indices(
        rows, forward, forward.row_indices[0], _forward_stop(rows, last, limit),
    ))


def _exclude_categorical_sampler_tail(rows: tuple[ObservedKernelRecord, ...]) -> tuple[ObservedKernelRecord, ...]:
    """Bound a standalone decode forward at its vocabulary projection for reconciliation."""
    if not any(row.name.casefold() in trace_structure.CATEGORICAL_SAMPLER_KERNELS
               or row.kernel_type.casefold() in trace_structure.CATEGORICAL_SAMPLER_KERNELS for row in rows):
        return rows
    windows = runner_iteration_windows(rows)
    if len(windows) != 1 or windows[0].commit != len(rows) or windows[0].phase not in {None, "decode"}:
        return rows
    events = tuple(structure_event_for_kernel(index, row) for index, row in enumerate(rows))
    forwards = trace_structure.detect_structure(events, runner_structure_markers(rows, windows)).forwards
    if len(forwards) != 1:
        return rows
    forward = forwards[0]
    if not forward.complete or forward.endpoint != "lm_head" or forward.component != "backbone":
        return rows
    stop = forward.row_indices[-1] + 1
    tail = {event.role for event in events[stop:]}
    if ("sampling" in tail and tail <= {"auxiliary", "sampling"}
            and not any(row.collective_kind is not None for row in rows[stop:])):
        return rows[:stop]
    return rows


_BODY_ENTRY_NORMS = frozenset({
    "rmsnorm", "addrmsnorm", "addrmsnormv2", "addrmsnormbias", "qnorm",
    "rmsnormquant", "addrmsnormquant", "addrmsnormdynamicquant",
    "addrmsnormdynamicquantv2", "addrmsnormdynamicmxquant",
})
_BACKBONE_ENTRY_END = frozenset({"attention", "kda", "gdn", "ffn", "send"})
_LAYER_IN_REGION = re.compile(r"(?:^|[._:/-])layers?[._:/-]?(\d+)(?:$|[._:/-])")
_MATRIX_SHAPE = re.compile(r"\s*([0-9]+)\s*,\s*[0-9]+\s*")


def _geometry_operator(row: ObservedKernelRecord) -> str:
    return re.sub(r"[^a-z0-9]", "", strip_cann_host_api_prefix(row.kernel_type or row.name).casefold())


def _allgather_expands_rows(
    shapes: tuple[tuple[int, ...], ...], output: re.Match[str] | None, fallback: int,
) -> bool:
    return (output is not None and int(output[1]) > fallback) or any(
        len(shape) == 2 and shape[0] > fallback for shape in shapes
    )


def extract_observed_body_rows(rows: Sequence[ObservedKernelRecord]) -> int | None:
    """Read the token axis of backbone entry norms before the first layer mixer."""
    anchors: set[int] = set()
    padded = False
    embedding_seen = unshaped_allgather = False
    fallback = embed_width = None
    for index, row in enumerate(rows):
        event = structure_event_for_kernel(index, row)
        if event.role in _BACKBONE_ENTRY_END:
            break
        operator = _geometry_operator(row)
        shapes = row.input_shapes or ()
        if operator == "padv3":
            padded = True
        elif embedding_seen and (row.collective_kind == "allgather" or operator == "allgather"
                                 or operator.startswith("hcomallgather")):
            output = _MATRIX_SHAPE.fullmatch(row.output_shapes.strip('" ').partition(";")[0])
            if fallback is not None and _allgather_expands_rows(shapes, output, fallback):
                padded = True
            elif output is None or not any(len(shape) == 2 for shape in shapes):
                unshaped_allgather = True
        elif (unshaped_allgather and operator == "gatherv2" and event.role != "embedding"
              and fallback is not None and shapes and len(shapes[0]) == 2 and shapes[0][0] > fallback
              and (embed_width is None or shapes[0][1] == embed_width)):
            padded = True
        if event.role == "embedding":
            embedding_seen = True
            if event.vocab_width:
                embed_width = event.output_width
            elif shapes and len(shapes[0]) == 2:
                embed_width = shapes[0][1]
            if fallback is None and shapes:
                # Static fusion exposes the id cast ahead of the vocabulary table.
                if classify.is_superkernel(row) and event.vocab_width:
                    fallback = prod(shapes[0])
                elif len(shapes) > 1 and shapes[1]:
                    fallback = prod(shapes[1])
        elif event.role == "receive" and shapes and len(shapes[0]) >= 2:
            if fallback is None:
                fallback = shapes[0][0]
            embed_width = embed_width or shapes[0][-1]
        layer = _LAYER_IN_REGION.search(row.region_id or "")
        if (operator in _BODY_ENTRY_NORMS and shapes and len(shapes[0]) in (2, 3)
                and shapes[0][0] > 0 and (layer is None or int(layer[1]) == 0)):
            activation = shapes[0]
            # Flattened Q/K head norms have a head-width channel axis. A
            # rank-three norm still exposes its token axis separately.
            if len(activation) == 3 or not embed_width or activation[-1] == embed_width:
                anchors.add(activation[0])
    if len(anchors) > 1:
        raise AmbiguousObservedBatchGeometry(tuple(anchors))
    if anchors:
        return anchors.pop()
    declared = next((row.step.query_tokens for row in rows if row.step and row.step.query_tokens is not None), None)
    return declared if declared is not None else None if padded else fallback


class _DecodeStep(NamedTuple):
    window_index: int
    left: int
    right: int
    start: int
    end: int
    forward: DetectedForward
    drafts: tuple[DetectedForward, ...]
    batch: int | None
    queries: int | None
    row_count: int

    @property
    def regime(self) -> tuple[int | None, int | None, int, tuple[int, ...]]:
        return self.batch, self.queries, self.forward.layer_count, tuple(draft.layer_count for draft in self.drafts)

def select_steady_decode_step(
    bundle: ObservedStepBundle, *, expected_layers: int | None = None, phase: str = "decode",
    expected_batch_size: int | None = None, declared_mode: str | None = None,
    execution_slice: ReconciliationExecutionSlice | None = None, output_tokens: int | None = None,
) -> ObservedStepSelection:
    """Select the lower median of a steady rank-local decode regime."""
    rows = bundle.kernels
    if not rows:
        return ObservedStepSelection("unavailable", "empty_csv")
    if phase not in {"decode", "verify"}:
        return ObservedStepSelection("unavailable", "prefill_only" if phase == "prefill" else "no_complete_steps_for_phase")

    if len({row.device_id for row in rows if row.device_id >= 0}) > 1:
        return ObservedStepSelection("unavailable", "ambiguous_membership")
    dispatch = execution_slice or bundle.capture_mode
    if declared_mode == "EAGER" and dispatch != "eager":
        return ObservedStepSelection("unavailable", "contradictory_metadata")

    windows = runner_iteration_windows(rows)
    if windows and all(window.phase == "prefill" for window in windows):
        return ObservedStepSelection("unavailable", "prefill_only")
    if output_tokens is not None and output_tokens <= _SHORT_OUTPUT_TOKENS:
        return ObservedStepSelection("unavailable", "short_output")
    forwards = _detected_forwards(rows, windows)
    if not windows:
        # Pipeline stages can close directly on the detector's send endpoint.
        windows = tuple(
            RunnerIteration(f.row_indices[0], f.row_indices[-1] + 1, f.row_indices[-1] + 1, None, None)
            for f in forwards if f.endpoint == "pp_send"
        )
    if not windows:
        return ObservedStepSelection("unavailable", "missing_step_markers")

    regimes: list[list[_DecodeStep]] = []
    current: list[_DecodeStep] = []
    forward_index = 0
    reason = "missing_step_markers"
    prefill_only = True
    opaque_decode = False
    for index, window in enumerate(windows):
        left, right, commit, batch, window_phase = window
        first = forward_index
        while forward_index < len(forwards) and forwards[forward_index].row_indices[0] < right:
            forward_index += 1
        bodies = tuple(f for f in forwards[first:forward_index] if f.row_indices[0] >= left)
        prefill = window_phase == "prefill" or any(
            row.kernel_type.casefold().startswith("promptflashattention") for row in rows[left:commit or right]
        )
        if prefill or window_phase not in {None, "decode"}:
            prefill_only &= prefill
            if not prefill and reason == "missing_step_markers":
                reason = "no_complete_steps_for_phase"
            continue
        prefill_only = False
        if not bodies or bodies[0].component != "backbone":
            opaque_decode |= any(classify.is_superkernel(row) for row in rows[left:commit or right])
            continue
        forward = bodies[0]
        drafts = bodies[1:] if forward.endpoint != "pp_send" else ()
        if (not forward.complete or (expected_layers is not None and forward.layer_count != expected_layers)
                or (forward.endpoint == "pp_send" and forward.row_indices[-1] >= right)
                or any(not f.complete or f.component != "draft" for f in drafts)):
            opaque_decode |= any(classify.is_superkernel(row) for row in rows[left:commit or right])
            reason = "truncated_layer_cycle"
            continue
        if dispatch == "eager" and forward.graph_model_ids:
            return ObservedStepSelection("unavailable", "contradictory_metadata")
        if forward.endpoint == "pp_send":
            commit = forward.row_indices[-1] + 1
        try:
            queries = extract_observed_body_rows(tuple(rows[i] for i in forward.row_indices))
        except AmbiguousObservedBatchGeometry:
            return ObservedStepSelection("unavailable", "ambiguous_observed_batch_geometry")
        if queries is None:
            queries = next((row.step.query_tokens for row in rows[left:commit]
                            if row.step is not None and row.step.query_tokens is not None), None)
        batch = batch or expected_batch_size or (queries if not drafts else None)
        if expected_batch_size is not None and batch != expected_batch_size:
            reason = "batch_size_mismatch"
            continue
        if drafts:
            commit = proposal_publication_stop(rows, drafts[-1].row_indices[-1] + 1, right)
        if commit is None or forward.row_indices[-1] >= commit:
            reason = "missing_terminal"
            continue
        if drafts and (not batch or not queries or queries <= batch):
            continue
        owned = tuple(rows[i] for i in _owned_indices(rows, forward, left, commit))
        device, _ = capture_device_rows(replace(bundle, kernels=owned, non_kernel_records=()))
        bounds = device or owned
        step = _DecodeStep(index, left, commit, min(row.start_ns for row in bounds),
                           max(row.interval_ns[1] for row in bounds), forward, drafts, batch, queries, len(owned))
        if (not current or current[-1].window_index != index - 1 or step.regime != current[-1].regime
                or rows[step.left].capture_window_id != rows[current[-1].left].capture_window_id):
            current = []
            regimes.append(current)
        current.append(step)

    for regime in reversed(regimes):
        # A bundle may already be cropped to a single complete iteration.
        if len(regime) == 1 and len(windows) != 1:
            reason = "warmup_only"
            continue
        steady = regime[1:] if len(regime) > 1 else regime
        count, frequency = Counter(step.row_count for step in steady).most_common(1)[0]
        eligible = [step for step in steady if frequency * 2 <= len(steady)
                    or abs(step.row_count - count) * _ROW_COUNT_TOLERANCE_INVERSE <= count]
        ordered = sorted(eligible, key=lambda step: (step.end - step.start, step.start))
        return _step_telemetry(bundle, ordered[(len(ordered) - 1) // 2], len(ordered))
    if opaque_decode and reason in {"missing_step_markers", "truncated_layer_cycle"}:
        reason = "superkernel_unmodeled"
    return ObservedStepSelection("unavailable", "prefill_only" if prefill_only else reason)

def _step_telemetry(bundle: ObservedStepBundle, step: _DecodeStep, count: int) -> ObservedStepSelection:
    rows = bundle.kernels
    owned_indices = _owned_indices(rows, step.forward, step.left, step.right)
    owned = tuple(rows[i] for i in owned_indices)
    device, _ = capture_device_rows(replace(bundle, kernels=owned))
    forward_stop = _forward_stop(rows, step.forward, step.right)
    forward, _ = capture_device_rows(replace(bundle, kernels=tuple(
        rows[i] for i in _owned_indices(rows, step.forward, step.forward.row_indices[0], forward_stop)
    )))
    spans = [row.interval_ns for row in forward if row.core_type != "LAUNCH"]
    busy = classify.union_ns(spans)
    span = max(end for _, end in spans) - min(start for start, _ in spans) if spans else 0
    allreduces = [row.interval_ns[1] - row.start_ns for row in forward if row.collective_kind == "allreduce"]
    skew = sum(max(0, duration - median(allreduces[2:])) for duration in allreduces[:2]) if len(allreduces) >= _MIN_SKEW_ALLREDUCES else 0.0
    draft_span = max(0, step.end - step.drafts[0].start_ns) / MS_TO_NS if step.drafts else 0.0
    forward_end = max((end for _, end in spans), default=step.forward.end_ns)
    return ObservedStepSelection(
        "selected", selected_step_index=step.window_index, candidate_count=count,
        row_indices=tuple(row.source_row_index if row.source_row_index is not None else index
                          for index, row in zip(owned_indices, owned, strict=True)),
        start_ns=step.start, end_ns=step.end, layer_count=step.forward.layer_count,
        draft_layer_counts=tuple(item.layer_count for item in step.drafts),
        device_op_count=sum(row.core_type != "LAUNCH" for row in device),
        forward_device_span_ms=span / MS_TO_NS, forward_device_busy_ms=busy / MS_TO_NS,
        inter_kernel_gap_ms=(span - busy) / MS_TO_NS, collective_entry_skew_ms=skew / MS_TO_NS,
        draft_proposal_span_ms=draft_span, step_post_forward_ms=max(0, step.end - forward_end) / MS_TO_NS,
        observed_batch_size=step.batch, observed_query_tokens=step.queries,
    )
