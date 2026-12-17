# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only projection of sealed Sim timing and telemetry into Ascend trace lanes."""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from operator import itemgetter
from typing import Literal, TypedDict, TypeGuard

from mindie_agent.sim.export.kernel_catalog import classify_stream_index, strip_op_prefix
from mindie_agent.sim.ir.origin_receipt import NonKernelRecordLedger
from mindie_agent.sim.ir.pipeline_schedule import PipeSpan, RationalTick
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Metric, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_value,
    project_json,
    wire_number,
)
from mindie_agent.sim.schema.report import (
    COLLECTIVE_FAMILIES,
    GIB_BYTES,
    ExportBundle,
    OccurrenceBound,
    OperatorExportRow,
    TraceScheduleEntry,
    op_exposed_int_ns,
)
from mindie_agent.sim.schema.report import (
    TraceExportSummary as TraceExportSummary,
)

from .public_view import normalize_graph_mode, project_delivery, project_export_surface

TRACE_EXPORT_RECEIPT_SCHEMA = "mindie-sim.msprof-trace-receipt/2"
MAX_COUNTER_SAMPLES = 512
MAX_PIPE_SPANS = 96
NS_PER_US = 1000

PID_FRAMEWORK = 0
PID_HOST_DISPATCH = 1
TID_FW_ENGINE = 0
TID_FW_LAYER_MSTX = 1
TID_FW_SUBMODULE_MSTX = 2
TID_FW_HOST_LAUNCH = 1
TID_HOST_BUBBLE = 3
TID_LAYER_BRACKETS = 5

_HARDWARE, _SERVICES, _REGIONS, _COUNTERS, _PIPES = (10, 20, 30, 40, 50)
_DEVICE_PROCESSES = {
    _HARDWARE: "Ascend Hardware",
    _SERVICES: "HCCL / SDMA / AICPU",
    _REGIONS: "Subgraph / Fusion MSTX & Overlap",
    _COUNTERS: "Hardware Counters",
    _PIPES: "Tier-B Intra-Kernel DaVinci Pipe Trace",
}
_PIPE_NAMES = {
    "aic_cube": "AICube", "aic_mte1": "AIC MTE1", "aic_mte2": "AIC MTE2",
    "aic_fixpipe": "Fixpipe", "aic_scalar": "AIC Scalar", "aiv_vec": "AIVec",
    "aiv_mte2": "AIV MTE2", "aiv_mte3": "AIV MTE3", "aiv_scalar": "AIV Scalar",
    "aicpu": "AICPU", "sdma": "SDMA", "hccl_wire": "HCCL Wire", "host_dispatch": "Host Dispatch",
}
_PIPE_LANES = {pipe: (tid, name) for tid, (pipe, name) in enumerate(_PIPE_NAMES.items())}
_OVERLAP_NAMES = ("Computing", "Communication", "Communication(Not Overlapped)", "Free")
_COUNTER_NAMES = ("HBM_BW_GBps", "Cube_Util_Pct", "Vector_Util_Pct", "Resident_GiB", "Workspace_Delta_GiB")
MSPROF_PROCESS_SPEC = {
    "Python / Host Runtime": ((0, "ModelRunner"), (1, "Model Layer Scope (MSTX)")),
    "CANN Runtime / Host Dispatch": (
        (0, "ACLGraph Launch/Replay"), (1, "Eager Task Dispatch"), (2, "Host H2D/DMA Control"),
        (TID_HOST_BUBBLE, "Exposed Host Bubbles"),
    ),
    _DEVICE_PROCESSES[_HARDWARE]: ((0, "AICube"), (1, "AIVec"), (2, "Stream 1 MSO")),
    _DEVICE_PROCESSES[_SERVICES]: ((0, "HCCL"), (1, "SDMA"), (2, "AICPU")),
    _DEVICE_PROCESSES[_REGIONS]: (*enumerate(_OVERLAP_NAMES), (4, "Subgraph / Fusion MSTX"), (TID_LAYER_BRACKETS, "Model Layer Scope (MSTX)")),
    _DEVICE_PROCESSES[_COUNTERS]: tuple(enumerate(_COUNTER_NAMES)),
    _DEVICE_PROCESSES[_PIPES]: (*_PIPE_LANES.values(), (len(_PIPE_LANES), "Folded Steady Band")),
}

_Event = dict[str, PlainJsonValue]
_Lane = tuple[int, int]
_Endpoint = tuple[int, int, float]
_Interval = tuple[float, float]
_Coordinate = tuple[int, int, int]
_OccurrenceKey = tuple[int, int, int, str]
_FlowKind = Literal[
    "HostToDevice", "STARS_EventSync", "NotifyRecord_Wait", "AICPUToDevice", "Barrier",
    "HardEvent_SetWaitFlag", "FFTS_CrossCore",
]


def _ns(value_us: float) -> int:
    return round(value_us * NS_PER_US)


def _coordinate(op: OperatorExportRow) -> _Coordinate:
    rank = op.occurrence.rank
    return op.occurrence.replica, op.occurrence.stage, rank.value if rank.present else 0


def _service(op: OperatorExportRow) -> str:
    kind = (op.core_type or op.task_type).upper()
    if (op.h2d_bytes or op.d2h_bytes or kind in {"SDMA", "H2D", "D2H", "DMA"}
            or op.family == "engram_rh2d" or op.implementation == "engram_uva_h2d"):
        return "SDMA"
    if (kind == "HCCL" or op.task_type.upper() == "HCCL" or op.family.lower() in COLLECTIVE_FAMILIES
            or op.ascend_kernel.lower().startswith("hccl")):
        return "HCCL"
    if kind in {"AICPU", "AI_CPU"}:
        return "AICPU"
    return "Kernel"


class TracePidAllocator:
    """Assign disjoint host and device lanes and record the lanes actually used."""

    def __init__(self, stack_label: str = "", coordinates: Iterable[_Coordinate] = ()) -> None:
        coords = sorted(set(coordinates))
        ranks = {coord[2] for coord in coords}
        self._dies = ({coord: coord[2] for coord in coords} if len(ranks) == len(coords)
                      else {coord: die for die, coord in enumerate(coords)})
        self._process_names = {
            PID_FRAMEWORK: stack_label or "Python / Host Runtime",
            PID_HOST_DISPATCH: "CANN Runtime / Host Dispatch",
        }
        self._threads: dict[_Lane, str] = {}

    @staticmethod
    def device_pid(die: int, offset: int) -> int:
        if die < 0 or offset not in _DEVICE_PROCESSES:
            raise ValueError(f"invalid trace device lane: {die}, {offset}")
        return 100 * (die + 1) + offset

    def die(self, op: OperatorExportRow) -> int:
        coordinate = _coordinate(op)
        return self._dies.get(coordinate, coordinate[2])

    def host(self, tid: int, *, dispatch: bool = False) -> _Lane:
        pid = PID_HOST_DISPATCH if dispatch else PID_FRAMEWORK
        spec = "CANN Runtime / Host Dispatch" if dispatch else "Python / Host Runtime"
        self._threads[pid, tid] = dict(MSPROF_PROCESS_SPEC[spec])[tid]
        return pid, tid

    def device(self, die: int, offset: int, tid: int, name: str | None = None) -> _Lane:
        pid = self.device_pid(die, offset)
        process = _DEVICE_PROCESSES[offset]
        self._process_names[pid] = f"Device {die} · {process}"
        self._threads[pid, tid] = name if name is not None else dict(MSPROF_PROCESS_SPEC[process])[tid]
        return pid, tid

    def operator(self, op: OperatorExportRow, die: int | None = None) -> _Lane:
        die = self.die(op) if die is None else die
        service = _service(op)
        if service != "Kernel":
            return self.device(die, _SERVICES, ("HCCL", "SDMA", "AICPU").index(service))
        return self.hardware(die, op.stream_index, vector=(op.core_type.upper() in {"AIV", "AI_VECTOR_CORE"}
                              or op.task_type.upper() == "AI_VECTOR_CORE" or (op.vector_ops > 0 and not op.flops)))

    def hardware(self, die: int, stream: int, *, vector: bool = False) -> _Lane:
        if stream == 0:
            return self.device(die, _HARDWARE, int(vector))
        if stream == 1:
            return self.device(die, _HARDWARE, 2)
        return self.device(die, _HARDWARE, stream + 1, f"Stream {stream}")

    def metadata(self) -> Iterator[_Event]:
        for pid in sorted({pid for pid, _ in self._threads}):
            yield {"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
                   "args": {"name": self._process_names[pid]}}
            yield {"ph": "M", "name": "process_sort_index", "pid": pid, "tid": 0,
                   "args": {"sort_index": pid}}
        for (pid, tid), name in sorted(self._threads.items()):
            yield {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}}
            yield {"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": tid, "args": {"sort_index": tid}}


class FlowIdRegistry:
    """Allocate one deterministic Chrome Trace ID per causal source/destination pair."""

    def __init__(self) -> None:
        self._next_id = 1

    def connect(
        self, sync_kind: _FlowKind, sources: Sequence[_Endpoint], destinations: Sequence[_Endpoint],
        **details: PlainJsonValue,
    ) -> Iterator[_Event]:
        args: _Event = {"sync_kind": sync_kind, **details}
        for src_pid, src_tid, src_ts in sources:
            for dst_pid, dst_tid, dst_ts in destinations:
                if _ns(dst_ts) < _ns(src_ts):
                    raise ValueError(f"reverse {sync_kind} trace flow: {src_ts} -> {dst_ts}")
                flow_id = self._next_id
                self._next_id += 1
                yield {"name": sync_kind, "cat": sync_kind, "ph": "s", "id": flow_id,
                       "pid": src_pid, "tid": src_tid, "ts": src_ts, "args": args}
                yield {"name": sync_kind, "cat": sync_kind, "ph": "f", "id": flow_id, "bp": "e",
                       "pid": dst_pid, "tid": dst_tid, "ts": dst_ts, "args": args}


def _span(name: str, category: str, lane: _Lane, start: float, end: float, **args: PlainJsonValue) -> _Event:
    pid, tid = lane
    return {"name": name, "cat": category, "ph": "X", "pid": pid, "tid": tid,
            "ts": start, "dur": end - start, "args": args}


def _instant(name: str, category: str, lane: _Lane, ts: float, **args: PlainJsonValue) -> _Event:
    return {"name": name, "cat": category, "ph": "i", "s": "t", "pid": lane[0], "tid": lane[1],
            "ts": ts, "args": args}


def _event_args(event: _Event) -> _Event:
    args = event["args"]
    if not isinstance(args, dict):
        raise ModelingError("invalid_trace_event_arguments")
    return args


def _final_event(event: _Event) -> _Event:
    if isinstance(start := event.get("ts"), (int, float)):
        start_ns = _ns(start)
        if isinstance(duration := event.get("dur"), (int, float)):
            event["dur"] = (_ns(start + duration) - start_ns) / NS_PER_US
        event["ts"] = start_ns / NS_PER_US
    return event


@dataclass(frozen=True, slots=True)
class _OperatorSite:
    op: OperatorExportRow
    start_ns: int
    duration_ns: int
    layer_label: str
    entry_index: int = 0
    representative: bool = True
    layer_index: Slot[int] = EMPTY_SLOT

    @property
    def start(self) -> float:
        return self.start_ns / NS_PER_US

    @property
    def end(self) -> float:
        return (self.start_ns + self.duration_ns) / NS_PER_US


_ENTRY_STEP_RE = re.compile(r"\[Step\s+(\d+)\]")


def _layer_record(entry: TraceScheduleEntry, bundle: ExportBundle) -> Mapping[str, JsonValue]:
    match = _ENTRY_STEP_RE.search(entry.label)
    suffix = f"_step{entry.label[match.start(1):match.end(1)]}" if match is not None else ""
    if entry.archetype_id in {"target_embed", "target_tail", "draft_pre", "draft_tail"}:
        key, layer = entry.archetype_id, -1
    elif not entry.full_layer_index.present:
        return {}
    else:
        key = "draft_context_kv" if entry.archetype_id == "draft_context_kv" else entry.scope
        layer = entry.full_layer_index.value
    records = bundle.per_layer_timings
    if suffix and (record := records.get((key + suffix, layer))) is not None:
        return record
    return records.get((key, layer), {})


_LayerValue = JsonValue | OccurrenceBound | Sequence[JsonValue | None]


def _is_layer_map(value: JsonValue | None) -> TypeGuard[Mapping[Hashable, _LayerValue]]:
    # The sealed Python receipt includes native site keys, tuples and bounds.
    return isinstance(value, Mapping)


def _layer_map(record: Mapping[str, JsonValue], field: str) -> Mapping[Hashable, _LayerValue]:
    value = record.get(field)
    if _is_layer_map(value):
        return value
    if value is None:
        return {}
    raise ModelingError(f"invalid_trace_layer_map:{field}")


def _trace_site_name(key: Hashable) -> str:
    if isinstance(key, tuple) and len(key) == 4:
        name: Hashable = key[-1]
        if isinstance(name, str):
            return name
    raise ModelingError("invalid_trace_site_key")


def _is_layer_sequence(value: _LayerValue) -> TypeGuard[Sequence[JsonValue | None]]:
    return isinstance(value, (list, tuple))


def _exact_site(value: _LayerValue) -> tuple[int, int, int, int, Metric[float]]:
    if _is_layer_sequence(value):
        match value:
            case [int() as start, int() as end, int() as exposed, int() as lower, None]:
                return start, end, exposed, lower, Metric.unobserved()
            case [int() as start, int() as end, int() as exposed, int() as lower, (int() | float()) as vector_mfu]:
                return start, end, exposed, lower, Metric.present(vector_mfu)
    raise ModelingError("invalid_trace_exact_site")


class _OperatorChanges(TypedDict, total=False):
    flops: float
    vector_ops: float
    hbm_read_bytes: float
    hbm_write_bytes: float
    hbm_total_bytes: float
    mte2_bytes: float
    mte3_bytes: float
    fixpipe_bytes: float
    link_bytes: float
    cube_peak_flops_per_s: float
    l_star_ns: int
    dominant_bound: str
    bound_display: str
    exposed_ns: int
    vec_mfu_pct: Metric[float]


def _work_changes(work: _LayerValue | None) -> _OperatorChanges:
    if work is None:
        return {}
    if not _is_layer_sequence(work):
        raise ModelingError("invalid_trace_occurrence_work")
    match work:
        case [(int() | float()) as flops, (int() | float()) as vector_ops,
              (int() | float()) as read, (int() | float()) as write,
              (int() | float()) as total, (int() | float()) as mte2,
              (int() | float()) as mte3, (int() | float()) as fixpipe,
              (int() | float()) as link, (int() | float()) as peak, *_]:
            return {
                "flops": flops, "vector_ops": vector_ops, "hbm_read_bytes": read,
                "hbm_write_bytes": write, "hbm_total_bytes": total, "mte2_bytes": mte2,
                "mte3_bytes": mte3, "fixpipe_bytes": fixpipe, "link_bytes": link, "cube_peak_flops_per_s": peak,
            }
    if len(work) < 10:
        return {}
    raise ModelingError("invalid_trace_occurrence_work")


def _scheduled_sites(bundle: ExportBundle) -> Iterator[_OperatorSite]:
    counts = Counter(entry.archetype_id for entry in bundle.full_trace_schedule)
    ops_by_archetype: dict[str, list[OperatorExportRow]] = defaultdict(list)
    for op in bundle.operators:
        ops_by_archetype[op.archetype_id or op.layer_label].append(op)
    archetypes = {archetype.archetype_id: archetype for archetype in bundle.archetypes}
    starts = {key: min(op.start_us for op in ops) for key, ops in ops_by_archetype.items()}
    cursor = 0.0
    seen_detail: set[_OccurrenceKey] = set()
    for index, entry in enumerate(bundle.full_trace_schedule):
        key = entry.archetype_id
        ops = ops_by_archetype.get(key)
        if not ops:
            continue
        arch = archetypes.get(key)
        base = starts[key]
        record = _layer_record(entry, bundle)
        layer_start = wire_number(record.get("start_us", cursor), "invalid_trace_layer_start")
        span = record.get("span_us")
        layer_span = wire_number(span, "invalid_trace_layer_span") if span else (
            arch.single_span_us if arch else 0.0
        )
        if layer_span <= 0:
            layer_span = max(op.end_us for op in ops) - base
        cursor = max(cursor, layer_start + layer_span)
        timings = _layer_map(record, "ops")
        exact_sites = _layer_map(record, "trace_sites")
        exact_op_ids = {_trace_site_name(site) for site in exact_sites}
        work_by_site = _layer_map(record, "ops_work")
        bounds = _layer_map(record, "ops_bound")
        exposure = _layer_map(record, "ops_exposed")
        for source in ops:
            site = strip_op_prefix(source.op_id)
            if timings and site not in timings:
                continue
            timing = timings.get(site)
            if timing is None:
                relative, duration = source.start_us - base, source.dur_us
            elif _is_layer_sequence(timing) and len(timing) == 2:
                raw_relative, raw_duration = timing
                if not isinstance(raw_relative, (int, float)) or not isinstance(raw_duration, (int, float)):
                    raise ModelingError("invalid_trace_site_timing")
                relative, duration = raw_relative, raw_duration
            else:
                raise ModelingError("invalid_trace_site_timing")
            rank = source.occurrence.rank
            exact = exact_sites.get((
                source.occurrence.replica, source.occurrence.stage, rank.value if rank.present else None, site,
            ))
            if exact is None and site in exact_op_ids:
                continue
            changes = _work_changes(work_by_site.get(site))
            bound = bounds.get(site)
            if isinstance(bound, OccurrenceBound):
                changes["l_star_ns"] = _ns(bound.l_star_us)
                changes["dominant_bound"] = bound.dominant_bound
                changes["bound_display"] = bound.bound_display
            elif bound is not None:
                raise ModelingError("invalid_trace_occurrence_bound")
            exposed = exposure.get(site)
            if isinstance(exposed, (int, float)):
                changes["exposed_ns"] = _ns(exposed)
            elif exposed is not None:
                raise ModelingError("invalid_trace_occurrence_exposure")
            if exact is not None:
                start_ns, end_ns, exposed_ns, lower_ns, vector_mfu = _exact_site(exact)
                changes["exposed_ns"] = exposed_ns
                changes["l_star_ns"] = lower_ns
                changes["vec_mfu_pct"] = vector_mfu
            else:
                start_ns = _ns(layer_start + relative)
                end_ns = _ns(layer_start + relative + duration)
            op = replace(source, dur_us=duration, **changes) if changes or duration != source.dur_us else source
            scheduled_count = counts[key]
            repeats = max(1, op.repeat_count // scheduled_count) if op.repeat_count % scheduled_count == 0 else 1
            occurrence_key = (*_coordinate(op), op.occurrence.op_id)
            representative = (occurrence_key not in seen_detail and (not op.layer.present
                              or entry.full_layer_index.entries == op.layer.entries or scheduled_count == 1))
            if representative:
                seen_detail.add(occurrence_key)
            duration_ns = end_ns - start_ns
            for repeat in range(repeats):
                yield _OperatorSite(op, start_ns + repeat * duration_ns, duration_ns, entry.label, index,
                                    representative and repeat == 0, entry.full_layer_index)


def _operator_args(bundle: ExportBundle, site: _OperatorSite, task_id: int) -> _Event:
    op = site.op
    schedule = op.pipeline_schedule
    simulated = schedule.present and op.pmu_source == "simulated_model"
    duration_ns = site.duration_ns
    lower_ns = op.l_star_ns
    if not 0 <= lower_ns <= duration_ns:
        raise ModelingError(f"trace_occurrence_bound_outside_duration:{op.op_id}:{lower_ns}:{duration_ns}")
    physical_gap_ns = duration_ns - lower_ns
    duration_us = duration_ns / NS_PER_US
    lower_us = lower_ns / NS_PER_US
    ratio = duration_us / lower_us if lower_us else None
    args: _Event = {
        "Model Name": bundle.model_name, "Hardware SKU": bundle.hardware_sku, "Phase": bundle.phase,
        "Task Type": op.task_type, "Stream Id": op.stream_index, "Task Id": task_id,
        "Layer": site.layer_label, "Submodule": op.submodule, "Ascend Kernel": op.ascend_kernel,
        "Kernel Backend": op.kernel_backend, "Shapes & Dtype": op.tensor_contract,
        "FLOPs": op.flops, "Vector Ops": op.vector_ops, "HBM Read (B)": op.hbm_read_bytes,
        "HBM Write (B)": op.hbm_write_bytes, "HBM Total (B)": op.hbm_total_bytes,
        "Link Bytes (B)": op.link_bytes, "Bottleneck": op.bound_display or op.dominant_bound,
        "duration_ns": duration_ns, "l_star_ns": lower_ns, "physical_gap_ns": physical_gap_ns,
        "duration_over_l_star": ratio, "exposed_gap_ns": max(0, op.exposed_ns - lower_ns),
        "critical_path_exposure_ns": op.exposed_ns,
        "host_submit_ns": op.host_submit_ns, "descriptor_issue_ns": op.descriptor_issue_ns,
        "L* Physical Lower Bound (us)": lower_us, "Sim Pred (us)": duration_us,
        "Gap vs L* (us)": physical_gap_ns / NS_PER_US, "Physical-Limit Gap Ratio (T_pred / L*)": ratio,
        "PMU Source": op.pmu_source,
    }
    ratios = (
        ("sim_aic_mac_ratio", op.sim_aic_mac_ratio, schedule.value.aic_mac_ratio if simulated else None),
        ("sim_aic_mte1_ratio", op.sim_aic_mte1_ratio, schedule.value.aic_mte1_ratio if simulated else None),
        ("sim_aic_mte2_active_ratio", op.sim_aic_mte2_active_ratio, schedule.value.aic_mte2_ratio if simulated else None),
        ("sim_aic_mte2_stall_ratio", op.sim_aic_mte2_stall_ratio, None),
        ("sim_aic_fixpipe_ratio", op.sim_aic_fixpipe_ratio, schedule.value.aic_fixpipe_ratio if simulated else None),
        ("sim_aic_scalar_ratio", op.sim_aic_scalar_ratio, schedule.value.aic_scalar_ratio if simulated else None),
        ("sim_aiv_vec_ratio", op.sim_aiv_vec_ratio, schedule.value.aiv_vec_ratio if simulated else None),
        ("sim_aiv_mte2_active_ratio", op.sim_aiv_mte2_active_ratio, schedule.value.aiv_mte2_ratio if simulated else None),
        ("sim_aiv_mte2_stall_ratio", op.sim_aiv_mte2_stall_ratio, None),
        ("sim_aiv_mte3_ratio", op.sim_aiv_mte3_ratio, schedule.value.aiv_mte3_ratio if simulated else None),
        ("flag_wait_ratio", op.flag_wait_ratio, schedule.value.flag_wait_ratio if simulated else None),
        ("cv_sync_wait_ratio", op.cv_sync_wait_ratio, schedule.value.cv_sync_wait_ratio if simulated else None),
    )
    for name, metric, scheduled_value in ratios:
        value = metric.value if metric.status == "present" else None
        if metric.status == "unobserved":
            value = scheduled_value
        if value is not None or name in {"sim_aic_mte2_active_ratio", "sim_aic_mte2_stall_ratio",
                                         "flag_wait_ratio", "cv_sync_wait_ratio"}:
            args[name] = value
    if op.obs_msprof_pmu.status == "present":
        args["obs_msprof_pmu"] = {key: value for key, value in op.obs_msprof_pmu.value.items()}
    if bundle.calibration_basis.present and op.measured_kernels:
        args["observation_status"] = plain_json_value(project_json(bundle.calibration_basis.value["status"]))
        observations: list[PlainJsonValue] = []
        for row in op.measured_kernels:
            fields: _Event = asdict(row)
            observations.append(fields)
        args["observed_kernels"] = observations
    if simulated:
        args["sim_hbm_stall_ratio"] = schedule.value.hbm_stall_ratio
    if op.measured_sum_us.status == "present":
        args["Measured (us)"] = op.measured_sum_us.value
        args["Measured Kernels"] = len(op.measured_kernels)
    if op.ape_pct.status == "present":
        args["APE (%)"] = op.ape_pct.value
    return args


def _tick_us(tick: RationalTick) -> float:
    return tick.num_ns / (tick.den * NS_PER_US)


def _pipe_phase(span: PipeSpan, steady_tiles: Mapping[int, str]) -> str | None:
    if span.kind == "tile_setup":
        return "Setup"
    if span.kind == "tile_drain":
        return "Drain"
    return steady_tiles.get(span.tile_index)


def _tier_b_events(
    site: _OperatorSite, die: int, task_id: int, lanes: TracePidAllocator, flows: FlowIdRegistry,
) -> Iterator[_Event]:
    if not site.op.pipeline_schedule.present:
        return
    schedule = site.op.pipeline_schedule.value
    if site.duration_ns != schedule.duration_ns:
        return

    def span_start(pair: tuple[int, PipeSpan]) -> tuple[float, int]:
        index, span = pair
        return _tick_us(span.start_tick), index

    spans = sorted(enumerate(schedule.spans), key=span_start)
    steady_tiles = {span.tile_index: None for _, span in spans if span.kind not in {"tile_setup", "tile_drain"}}
    steady_phases = {tile: f"Steady {index}" for index, tile in enumerate(tuple(steady_tiles)[:2], 1)}
    fold_interval: Slot[_Interval] = EMPTY_SLOT
    if schedule.periodic_fold.present:
        fold = schedule.periodic_fold.value
        fold_start = _tick_us(fold.anchor_tick)
        fold_duration = _tick_us(fold.period_tick) * fold.repeats
        if fold_duration > 0 and fold_start >= 0 and _ns(fold_start + fold_duration) <= schedule.duration_ns:
            fold_interval = Slot.of((fold_start, fold_duration))
    # Reserve the fold vertex and keep setup/drain if a legacy schedule exceeds the ring bound.
    selected = [(index, span, phase) for index, span in spans if (phase := _pipe_phase(span, steady_phases))]
    def is_steady(row: tuple[int, PipeSpan, str]) -> bool:
        return row[2].startswith("Steady")

    selected.sort(key=is_steady)
    endpoints: dict[int, tuple[_Endpoint, _Endpoint]] = {}
    for index, span, phase in selected[:MAX_PIPE_SPANS - int(fold_interval.present)]:
        begin, end = _tick_us(span.start_tick), _tick_us(span.end_tick)
        if not 0 <= begin < end or _ns(end) > schedule.duration_ns:
            continue
        tid, _ = _PIPE_LANES[span.pipe]
        lane = lanes.device(die, _PIPES, tid)
        start, finish = site.start + begin, site.start + end
        endpoints[index] = ((*lane, start), (*lane, finish))
        yield _span(phase, "DaVinci Pipe", lane, start, finish, task_id=task_id, pipe=span.pipe,
                    kind=span.kind, tile_index=span.tile_index, ping_pong_slot=span.ping_pong_slot)
    if fold_interval.present:
        fold = schedule.periodic_fold.value
        fold_start, fold_duration = fold_interval.value
        lane = lanes.device(die, _PIPES, len(_PIPE_LANES))
        yield _span("Folded Steady Band", "DaVinci Pipe", lane, site.start + fold_start,
                    site.start + fold_start + fold_duration, task_id=task_id, repeats=fold.repeats,
                    period_us=_tick_us(fold.period_tick))
    for edge in schedule.sync_edges:
        if edge.src_span_idx in endpoints and edge.dst_span_idx in endpoints:
            yield from flows.connect(edge.sync_kind, (endpoints[edge.src_span_idx][1],),
                                     (endpoints[edge.dst_span_idx][0],), task_id=task_id)


@dataclass(frozen=True, slots=True)
class _Launch:
    name: str
    tid: int
    ts: float
    duration: float
    model_us: float | None
    issue: float
    timed: bool
    destinations: dict[_Lane, float]


def _collect_launch(
    bundle: ExportBundle, site: _OperatorSite, lane: _Lane, launches: dict[tuple[int, str, float], _Launch],
) -> None:
    op = site.op
    mode = normalize_graph_mode(op.capture_mode or bundle.graph_capture_mode, bundle.phase)
    if _service(op) == "SDMA":
        tid, name, model = 2, "aclrtMemcpyAsync", bundle.h2d_startup_us
    elif mode == "full" or (mode == "piecewise" and op.capture_segment_id):
        tid, name, model = 0, "aclGraphLaunch", bundle.graph_launch_us
    else:
        tid, name, model = 1, "aclrtLaunchKernel", bundle.host_launch_us
    has_issue = site.representative and op.descriptor_issue_ns > op.host_submit_ns
    timed = has_issue
    ts = op.host_submit_ns / NS_PER_US if timed else site.start
    issue = op.descriptor_issue_ns / NS_PER_US if timed else ts
    duration = (issue - ts) if timed else 0.0
    if tid != 0:
        key = tid, str(len(launches)), ts
    elif op.capture_segment_id:
        key = tid, op.capture_segment_id, float(site.entry_index)
    else:
        key = tid, op.model_scope, 0.0
    launch = launches.get(key)
    if launch is None:
        launch = _Launch(name, tid, ts, duration, model, issue, timed, {})
        launches[key] = launch
    else:
        min_dst = min(launch.destinations.values()) if launch.destinations else site.start
        wants_replace = (timed and not launch.timed) or (timed == launch.timed and ts < launch.ts)
        if wants_replace and _ns(issue) <= _ns(min(min_dst, site.start)):
            launch = _Launch(name, tid, ts, duration, model, issue, timed, launch.destinations)
            launches[key] = launch
        elif _ns(launch.issue) > _ns(site.start):
            # Cannot causally merge an earlier destination onto a later graph issue; emit a separate launch.
            sep_key = (tid, f"{key[1]}#{len(launches)}", ts)
            launch = _Launch(name, tid, ts, duration, model, issue, timed, {})
            launches[sep_key] = launch
    launch.destinations[lane] = min(site.start, launch.destinations.get(lane, site.start))


def _host_events(
    launches: Iterable[_Launch], lanes: TracePidAllocator, flows: FlowIdRegistry, display_floor_us: float | None,
) -> Iterator[_Event]:
    def launch_key(launch: _Launch) -> tuple[int, float]:
        return launch.tid, launch.ts

    ordered = sorted(launches, key=launch_key)
    for index, launch in enumerate(ordered):
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        next_ts = following.ts if following and following.tid == launch.tid else None
        gap_ns = _ns(next_ts) - _ns(launch.ts) if next_ts is not None else float("inf")
        lane = lanes.host(launch.tid, dispatch=True)
        args: _Event = {"model_launch_us": launch.model_us, "host_timing": "sealed" if launch.timed else "unavailable"}
        if launch.timed:
            args.update(host_submit_ns=_ns(launch.ts), descriptor_issue_ns=_ns(launch.issue))
        if launch.timed:
            duration = launch.duration
            if display_floor_us is not None and gap_ns >= NS_PER_US:
                duration = min(max(duration, display_floor_us), (gap_ns - 1) / NS_PER_US)
            end = launch.ts + duration
            if 0 < _ns(end) - _ns(launch.ts) <= gap_ns and (display_floor_us is None or gap_ns >= NS_PER_US):
                yield _span(launch.name, "Runtime", lane, launch.ts, end, **args)
            else:
                yield _instant(launch.name, "Runtime", lane, launch.ts, **args)
        else:
            yield _instant(launch.name, "Runtime", lane, launch.ts, **args)
        yield from flows.connect("HostToDevice", ((*lane, launch.issue),),
                                 tuple((*target, ts) for target, ts in launch.destinations.items()),
                                 launch=launch.name)


def _stream_events(bundle: ExportBundle, lanes: TracePidAllocator, flows: FlowIdRegistry) -> Iterator[_Event]:
    ops = {(*_coordinate(op), op.occurrence.op_id): op for op in bundle.operators}
    stream_ops = {(lanes.die(op), name): op for op in bundle.operators for name in (op.stream, op.stream_domain) if name}

    def endpoint(die: int, stream: str, key: _OccurrenceKey, ts_ns: int) -> _Endpoint:
        if (op := ops.get(key) or stream_ops.get((die, stream))) is not None:
            lane = lanes.operator(op, die)
        else:
            name = stream.lower()
            if name in {"aicpu", "sdma", "hccl"}:
                lane = lanes.device(die, _SERVICES, ("hccl", "sdma", "aicpu").index(name))
            else:
                lane = lanes.hardware(die, classify_stream_index(name, "", ""), vector="aiv" in name)
        return *lane, ts_ns / NS_PER_US

    for edge in bundle.stream_sync_edges:
        source = endpoint(edge.src_die, edge.src_stream, edge.src_occurrence_key, edge.src_ts_ns)
        destination = endpoint(edge.dst_die, edge.dst_stream, edge.dst_occurrence_key, edge.dst_ts_ns)
        yield from flows.connect(edge.sync_kind, (source,), (destination,), edge_id=edge.edge_id,
                                 capture_segment_id=edge.capture_segment_id)


def _union(intervals: Iterable[_Interval]) -> Iterator[_Interval]:
    lo = hi = 0.0
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if start > hi:
            if hi > lo:
                yield lo, hi
            lo = start
        hi = max(hi, end)
    if hi > lo:
        yield lo, hi


def _difference(intervals: Iterable[_Interval], blockers: Sequence[_Interval]) -> Iterator[_Interval]:
    remaining = iter(blockers)
    block = next(remaining, None)
    for start, end in intervals:
        while block is not None and block[0] < end:
            if start < block[0]:
                yield start, block[0]
            start = max(start, block[1])
            if block[1] > end:
                break
            block = next(remaining, None)
        if start < end:
            yield start, end


def _overlap_events(
    busy: Mapping[int, Mapping[str, list[_Interval]]], lanes: TracePidAllocator, step_end: float,
) -> Iterator[_Event]:
    for die, tracks in sorted(busy.items()):
        comp, comm = tuple(_union(tracks.get("Kernel", []))), tuple(_union(tracks.get("HCCL", [])))
        union = tuple(_union(interval for intervals in tracks.values() for interval in intervals))
        groups = (comp, comm, _difference(comm, comp), _difference(((0.0, step_end),), union))
        for tid, (name, intervals) in enumerate(zip(_OVERLAP_NAMES, groups, strict=True)):
            for start, end in intervals:
                if _ns(start) < _ns(end):
                    yield _span(name, "Overlap", lanes.device(die, _REGIONS, tid), start, end)


def _counter_vertices(
    intervals: Sequence[tuple[float, float, float]], *, additive: bool = False,
) -> list[tuple[float, float]]:
    """Project the maximum (or additive sum for workspace) sealed active value at each interval boundary."""
    if additive:
        deltas: defaultdict[float, float] = defaultdict(float)
        for lo, hi, val in intervals:
            if hi > lo:
                deltas[lo] += val
                deltas[hi] -= val
        if not deltas:
            return []
        edges = sorted(deltas)
        vertices: list[tuple[float, float]] = []
        running = 0.0
        for ts in edges:
            running += deltas[ts]
            value = 0.0 if abs(running) < 1e-12 else running
            if not vertices or value != vertices[-1][1] or ts == edges[-1]:
                vertices.append((ts, value))
        return vertices
    starts = iter(sorted(intervals))
    pending = next(starts, None)
    active: list[tuple[float, float]] = []
    vertices = []
    edges = sorted({bound for lo, hi, _ in intervals for bound in (lo, hi)})
    for ts in edges:
        while pending is not None and pending[0] <= ts:
            heapq.heappush(active, (-pending[2], pending[1]))
            pending = next(starts, None)
        while active and active[0][1] <= ts:
            heapq.heappop(active)
        value = -active[0][0] if active else 0.0
        if not vertices or value != vertices[-1][1] or ts == edges[-1]:
            vertices.append((ts, value))
    return vertices


def _preserve_extrema(vertices: Sequence[tuple[float, float]]) -> Iterator[tuple[float, float]]:
    if len(vertices) <= MAX_COUNTER_SAMPLES:
        yield from vertices
        return
    yield vertices[0]
    buckets = (MAX_COUNTER_SAMPLES - 2) // 2
    inner = len(vertices) - 2
    for index in range(buckets):
        group = vertices[1 + index * inner // buckets:1 + (index + 1) * inner // buckets]
        yield from sorted({min(group, key=itemgetter(1)), max(group, key=itemgetter(1))})
    yield vertices[-1]


def _counter_events(
    bundle: ExportBundle, lanes: TracePidAllocator, stages: Mapping[int, int],
    counters: Mapping[tuple[int, int], list[tuple[float, float, float]]], step_end: float,
) -> Iterator[_Event]:
    budgets = {row.stage: row for row in bundle.memory_ledger.stage_budgets}
    for die, stage in sorted(stages.items()):
        budget = budgets.get(stage)
        for tid, key in enumerate(_COUNTER_NAMES):
            points = counters.get((die, tid))
            if key == "Resident_GiB" and budget is not None:
                resident = (budget.total_hbm_bytes - budget.workspace_peak_bytes) / GIB_BYTES
                vertices = [(0.0, resident), (step_end, resident)] if step_end > 0 else [(0.0, resident)]
            elif points:
                vertices = _counter_vertices(points, additive=(key == "Workspace_Delta_GiB"))
            else:
                continue
            pid, _ = lanes.device(die, _COUNTERS, tid)
            for ts, value in _preserve_extrema(vertices):
                yield {"name": key, "ph": "C", "pid": pid, "tid": tid, "ts": ts, "args": {key: value}}


def _record_counters(
    bundle: ExportBundle, site: _OperatorSite, die: int, counters: dict[tuple[int, int], list[tuple[float, float, float]]],
) -> None:
    op = site.op
    microarch = op.microarch
    peak_bw = bundle.hardware_peaks.get("hbm_peak_bytes_per_s")
    hbm_bw = (op.mbu_pct.value * peak_bw / 100_000_000_000
              if op.mbu_pct.status == "present" and peak_bw is not None and peak_bw > 0
              else microarch.value.achieved_bw_gbps if microarch.present else None)
    for tid, value in ((0, hbm_bw), (1, op.mfu_pct.value if op.mfu_pct.status == "present" else None),
                       (2, op.vec_mfu_pct.value if op.vec_mfu_pct.status == "present" else None),
                       (4, microarch.value.workspace_bytes / GIB_BYTES if microarch.present else None)):
        if value is not None:
            counters[die, tid].append((site.start, site.end, value))


# Private JSON rows carry ledger data through the existing immutable TraceProjection.chunks seam.
_LEDGER_RECORD_KEY = "_mindie_sim_non_kernel_record"
_LEDGER_HEADER_KEY = "_mindie_sim_non_kernel_ledger"
_LEDGER_PHASE = "non_kernel_ledger_payload"
_LEDGER_CLOSE = b"\n]}\n"
_LEDGER_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _ledger_header(schema: str) -> bytes:
    return b'{"schema_version":' + _LEDGER_ENCODER.encode(schema).encode() + b',"records":[\n'


def _ledger_filename(digest: str) -> str:
    return f"non_kernel_ledger.{digest}.json"


def _ledger_summary(ledger_slot: Slot[NonKernelRecordLedger]) -> tuple[_Event, _Event | None]:
    if not ledger_slot.present:
        return {"record_count": 0, "by_kind": {}, "by_join_status": {}}, None
    ledger = ledger_slot.value
    counts: Counter[str] = Counter()
    joins: Counter[str] = Counter()
    header = _ledger_header(ledger.schema_version)
    digest = sha256(header)
    size = len(header) + len(_LEDGER_CLOSE)
    for index, record in enumerate(ledger.records):
        fields: _Event = asdict(record)
        item = _LEDGER_ENCODER.encode(fields).encode()
        if index:
            digest.update(b",\n")
            size += 2
        digest.update(item)
        size += len(item)
        counts[record.record_kind] += 1
        joins[record.join_status] += 1
    digest.update(_LEDGER_CLOSE)
    checksum = digest.hexdigest()
    ref: _Event = {"role": "non_kernel_ledger_json", "schema": ledger.schema_version, "rel_path": _ledger_filename(checksum),
           "sha256": checksum, "bytes_written": size}
    return {
        "record_count": len(ledger.records),
        "by_kind": {key: count for key, count in counts.items()},
        "by_join_status": {key: count for key, count in joins.items()},
    }, ref


def _run_metadata(bundle: ExportBundle, *, include_pipe_lanes: bool) -> _Event:
    surface = project_export_surface(bundle)
    delivery: _Event = project_delivery(surface)
    if bundle.kpi_receipt.present:
        kpis = bundle.kpi_receipt.value
        step, idle, lower = kpis.step_span_ns, kpis.idle_or_wait_ns, kpis.step_l_star_ns
        operator_exposed = sum(op.exposed_ns for op in bundle.operators)
        host = kpis.non_operator_host_bubble_ns(operator_exposed)
        residual = step - idle - operator_exposed - host
    else:
        step = bundle.step_span_ns or _ns(bundle.step_span_us)
        idle = bundle.idle_or_wait_ns
        host = 0
        lower = bundle.step_l_star_ns or _ns(bundle.step_l_star_lean_us)
        residual = step - idle - sum(op_exposed_int_ns(op, op.repeat_count) for op in bundle.operators)
    ledger_summary, ledger_ref = _ledger_summary(bundle.non_kernel_ledger)
    return {"name": "mindie_sim_run_metadata", "ph": "M", "pid": PID_FRAMEWORK, "tid": TID_FW_ENGINE,
            "args": {"clock_domain": "simulated_monotonic", "stack_label": bundle.stack_label or "Python / Host Runtime",
                     "step_span_ns": step, "idle_or_wait_ns": idle, "exposed_host_bubble_ns": host,
                     "step_l_star_ns": lower,
                     "step_conservation_err_ns": residual, "non_kernel_ledger_summary": ledger_summary,
                     "non_kernel_ledger_ref": ledger_ref, "delivery": delivery,
                     "timing_scope": "counterfactual_diagnostic" if delivery.get("hbm_feasible") is False else "evaluated_step",
                     "observation": plain_json_value(project_json(surface.calibration_basis)), "archetype_count": len(bundle.archetypes),
                     "pipe_lanes": "disabled" if not include_pipe_lanes else (
                         "scheduled_intervals" if any(op.pipeline_schedule.present and op.pipeline_schedule.value.spans
                                                      for op in bundle.operators) else "unavailable"
                     )}}


def _host_bubble_events(
    lanes: TracePidAllocator, launches: Iterable[_Launch], device_intervals: Sequence[_Interval], bubble_ns: int,
    step_end: float,
) -> Iterator[_Event]:
    busy = tuple(_union(device_intervals))
    dispatch = tuple(_difference(
        _union((launch.ts, launch.issue) for launch in launches if launch.timed),
        busy,
    ))
    for intervals in (dispatch, tuple(_difference(((0.0, step_end),), busy))):
        if sum(_ns(end) - _ns(start) for start, end in intervals) == bubble_ns:
            for start, end in intervals:
                yield _span("exposed_host_bubble", "Framework", lanes.host(TID_HOST_BUBBLE, dispatch=True), start, end,
                            duration_ns=_ns(end) - _ns(start), time_basis="sealed")
            return
    yield _span("exposed_host_bubble", "Framework", lanes.host(TID_HOST_BUBBLE, dispatch=True),
                0.0, bubble_ns / NS_PER_US, duration_ns=bubble_ns, time_basis="step_total")


def _service_tracks() -> defaultdict[str, list[_Interval]]:
    return defaultdict(list)


def _iter_events(
    bundle: ExportBundle, run_metadata: _Event, *, include_pipe_lanes: bool, include_counters: bool,
    include_overlap: bool, display_floor_us: float | None,
) -> Iterator[_Event]:
    lanes = TracePidAllocator(bundle.stack_label, map(_coordinate, bundle.operators))
    flows = FlowIdRegistry()
    yield run_metadata
    metadata_args = _event_args(run_metadata)
    step_ns = metadata_args["step_span_ns"]
    host_bubble_ns = metadata_args["exposed_host_bubble_ns"]
    if not isinstance(step_ns, int) or not isinstance(host_bubble_ns, int):
        raise ModelingError("invalid_trace_run_timing")
    step_end = step_ns / NS_PER_US
    yield _span("ModelRunner.execute_model", "Framework", lanes.host(TID_FW_ENGINE), 0.0, step_end,
                Model=bundle.model_name, Hardware=bundle.hardware_sku,
                **{"Graph Capture": normalize_graph_mode(bundle.graph_capture_mode, bundle.phase)})
    sites = _scheduled_sites(bundle) if bundle.full_trace_schedule else (
        _OperatorSite(
            op, op.start_ns if op.end_ns else _ns(op.start_us),
            op.end_ns - op.start_ns if op.end_ns else op.dur_ns,
            op.layer_label or op.archetype_title, layer_index=op.layer,
        )
        for op in bundle.operators
    )
    pipelines = {pipe.owner: pipe for pipe in bundle.pipelines}
    launches: dict[tuple[int, str, float], _Launch] = {}
    busy: defaultdict[int, defaultdict[str, list[_Interval]]] = defaultdict(_service_tracks)
    device_intervals: list[_Interval] = []
    counters: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    stages: dict[int, int] = {}
    layer_brackets: dict[tuple[int, str, int], tuple[str, float, float]] = {}
    region_intervals: dict[tuple[int, int, str, str], list[_Interval]] = defaultdict(list)
    for task_id, site in enumerate(sites, 1):
        op = site.op
        die = lanes.die(op)
        stages[die] = op.occurrence.stage
        lane = lanes.operator(op)
        service = _service(op)
        kernel = op.ascend_kernel or op.logical_role or op.canonical_op_key
        tag = strip_op_prefix(op.op_id)
        name = f"{kernel} [{tag}]" if kernel and tag and kernel != tag else kernel or tag or op.op_id
        args = _operator_args(bundle, site, task_id)
        if pipe := pipelines.get(op.occurrence):
            args["Fused Phases"] = len(pipe.phases)
            args["Fused Members"] = ",".join(pipe.member_op_ids)
        yield _span(name, "Communication" if service == "HCCL" else service, lane, site.start, site.end, **args)
        _collect_launch(bundle, site, lane, launches)
        if include_pipe_lanes and (site.representative or bundle.trace_pipe_detail_mode == "all_occurrences"):
            yield from _tier_b_events(site, die, task_id, lanes, flows)
        if site.end > site.start:
            interval = site.start, site.end
            if include_overlap:
                busy[die][service].append(interval)
            if host_bubble_ns:
                device_intervals.append(interval)
            if include_counters:
                _record_counters(bundle, site, die, counters)
            if site.layer_index.present:
                layer_key = die, op.model_scope, site.layer_index.value
                label, start, end = layer_brackets.get(layer_key, (site.layer_label, site.start, site.end))
                layer_brackets[layer_key] = label, min(start, site.start), max(end, site.end)
            if region := op.subgraph_region or op.submodule:
                region_intervals[die, site.entry_index, site.layer_label, region].append(interval)
    yield from _host_events(launches.values(), lanes, flows, display_floor_us)
    if host_bubble_ns:
        yield from _host_bubble_events(lanes, launches.values(), device_intervals, host_bubble_ns, step_end)
    yield from _stream_events(bundle, lanes, flows)
    layers = (
        (start, end, die, layer, label)
        for (die, _, layer), (label, start, end) in layer_brackets.items()
    )
    for start, end, die, layer, label in sorted(layers):
        yield _span(label or f"Layer {layer}", "MSTX_Layer", lanes.device(die, _REGIONS, TID_LAYER_BRACKETS),
                    start, end, Layer=layer, Die=die)
    # A layer can resume after a different entry has run on the same
    # device. Merge each region independently, then order spans by clock.
    regions = (
        (start, end, die, label, region)
        for (die, _, label, region), intervals in region_intervals.items()
        for start, end in _union(intervals)
    )
    for start, end, die, label, region in sorted(regions):
        yield _span(region, "MSTX_Subgraph", lanes.device(die, _REGIONS, 4), start, end, Layer=label)
    if include_overlap:
        yield from _overlap_events(busy, lanes, step_end)
    if include_counters:
        yield from _counter_events(bundle, lanes, stages, counters, step_end)
    yield from lanes.metadata()


def iter_msprof_trace_events(
    bundle: ExportBundle, *, include_pipe_lanes: bool = True, include_counters: bool = True,
    include_overlap: bool = True, display_floor_us: float | None = None,
) -> Iterator[_Event]:
    """Yield final Trace Event Format events with timestamps and endpoints rounded to ns."""
    for event in _iter_events(bundle, _run_metadata(bundle, include_pipe_lanes=include_pipe_lanes), include_pipe_lanes=include_pipe_lanes,
                              include_counters=include_counters, include_overlap=include_overlap,
                              display_floor_us=display_floor_us):
        yield _final_event(event)


def _iter_msprof_trace_json_lines(
    bundle: ExportBundle, *, encode: Callable[[_Event], str], include_pipe_lanes: bool,
    include_counters: bool, include_overlap: bool,
) -> Iterator[tuple[str, str]]:
    events = iter_msprof_trace_events(bundle, include_pipe_lanes=include_pipe_lanes,
                                      include_counters=include_counters, include_overlap=include_overlap)
    metadata = next(events)
    if bundle.non_kernel_ledger.present:
        yield _LEDGER_PHASE, encode({_LEDGER_HEADER_KEY: _event_args(metadata)["non_kernel_ledger_ref"]})
        for record in bundle.non_kernel_ledger.value.records:
            fields: _Event = asdict(record)
            yield _LEDGER_PHASE, f'{{"{_LEDGER_RECORD_KEY}":{_LEDGER_ENCODER.encode(fields)}}}'
    yield "M", encode(metadata)
    for event in events:
        phase = event["ph"]
        if not isinstance(phase, str):
            raise ModelingError("invalid_trace_event_phase")
        yield phase, encode(event)


__all__ = [
    "FlowIdRegistry", "MSPROF_PROCESS_SPEC", "PID_FRAMEWORK", "TID_FW_ENGINE", "TID_FW_HOST_LAUNCH",
    "TID_FW_LAYER_MSTX", "TID_FW_SUBMODULE_MSTX", "TRACE_EXPORT_RECEIPT_SCHEMA", "TracePidAllocator",
    "iter_msprof_trace_events",
]
