# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the published Ascend lanes, clocks, telemetry, and ledger payload."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, fields, replace
from hashlib import sha256

import pytest
from _support.kernel_invocation import probe_admission
from mindie_agent.contracts.stage_e_admission import CertificationScope, SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.export.trace_exporter import export_msprof_trace
from mindie_agent.sim.export.trace_projection import (
    MAX_COUNTER_SAMPLES,
    FlowIdRegistry,
    TracePidAllocator,
    iter_msprof_trace_events,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    NonKernelRecord,
    NonKernelRecordLedger,
    StepStreamSyncEdge,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.pipeline_schedule import (
    KernelMicroarchTelemetry,
    KernelPipelineSchedule,
    PeriodicFoldSummary,
    PipeSpan,
    PipeSyncEdge,
    RationalTick,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.origin import OriginExportBundle
from mindie_agent.sim.public.reporting import export_msprof_trace as export_report_trace
from mindie_agent.sim.reporting import prepare_trace
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.report import (
    GIB_BYTES,
    NS_PER_US,
    ExportBundle,
    LayerArchetypeSpec,
    TraceScheduleEntry,
)
from mindie_agent.sim.schema.step import NS_PER_MS, NS_PER_SECOND
from test_html_json_brief2_parity import build_export_fixture

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


@pytest.fixture(name="bundle")
def _export_fixture() -> ExportBundle:
    return build_export_fixture()


def seal_synthetic_bundle(bundle: ExportBundle) -> OriginExportBundle:
    """Back the synthetic operator rows and KPI claims with a consistent receipt."""
    kpis = bundle.kpi_receipt.value
    span_ns = kpis.step_span_ns
    tokens = bundle.tokens_per_seq * bundle.sequences
    cluster_tps = tokens / (span_ns / NS_PER_SECOND)
    per_die_tps = cluster_tps / kpis.allocated_dies
    summary = StepSummaryMetrics(
        step_span_us=span_ns / NS_PER_US, l_star_step_us=kpis.step_l_star_ns / NS_PER_US,
        overlap_efficiency=0, mfu=0, mbu=0, link_util=0, effective_tokens_per_step=tokens,
        tpot_ms=Metric.unobserved(), ttft_ms=Metric.not_applicable(),
        goodput_prefill_tps_per_die=0, goodput_decode_tps_per_die=per_die_tps,
        step_span_ns=span_ns, idle_or_wait_ns=kpis.idle_or_wait_ns,
        exposed_cube_us=kpis.exposed_cube_ns / NS_PER_US, exposed_vector_us=kpis.exposed_vector_ns / NS_PER_US,
        exposed_hbm_us=kpis.exposed_hbm_ns / NS_PER_US, exposed_comm_us=kpis.exposed_comm_ns / NS_PER_US,
        exposed_aicpu_us=kpis.exposed_aicpu_ns / NS_PER_US,
        exposed_host_bubble_us=kpis.exposed_host_bubble_ns / NS_PER_US,
        allocated_dies=kpis.allocated_dies, used_dies=kpis.used_dies,
        goodput_cluster_tps=cluster_tps, goodput_tps_per_allocated_die=per_die_tps,
        goodput_tps_per_used_die=cluster_tps / kpis.used_dies,
    )
    case = parse_case(api.compose_case("qwen3-8b", bundle.hardware_sku, options={"admission_mode": _PROBE, "tp": kpis.allocated_dies, "layers": 1}))
    hardware = resolve_hardware_env(case.machine)
    graph_id = canonical_sha256(project_json(bundle.operators))
    phase = "prefill" if bundle.phase == "prefill" else "decode"
    width = (bundle.tokens_per_seq, bundle.tokens_per_seq)
    scope = CertificationScope(
        f"tp={kpis.allocated_dies}", phase, "eager", (), 1, (bundle.sequences, bundle.sequences),
        (bundle.context_tokens, bundle.context_tokens), width if phase == "decode" else (0, 0),
        width if phase == "prefill" else (0, 0),
    )
    admission = probe_admission(bundle.model_name, graph_id, hardware.canonical_sku, scope)
    memory = bundle.memory_ledger
    receipt = EvaluatedOriginReceipt(
        graph_id, hardware, "model", (),
        MemoryCapacityReceipt(
            memory.die_hbm_capacity_bytes, memory.usable_hbm_bytes, 0, 0, 0, memory.max_stage_hbm_bytes,
            memory.max_stage_hbm_bytes, memory.usable_hbm_bytes - memory.max_stage_hbm_bytes, memory.fits_hbm,
        ),
        summary, Metric.unobserved(),
        admission_mode=admission.admission_mode, provenance_tier=admission.provenance_tier,
        five_tuple_key=Slot.of(admission.five_tuple_key), scope_sha256=admission.scope_sha256,
        ledger_sha256=admission.ledger_sha256,
    )
    kpis = replace(
        kpis, step_latency_ms=Metric.present(span_ns / NS_PER_MS), goodput_cluster_tps=Metric.present(cluster_tps),
        goodput_tps_per_allocated_die=Metric.present(per_die_tps),
        goodput_tps_per_used_die=Metric.present(summary.goodput_tps_per_used_die),
    )
    values = {field.name: getattr(bundle, field.name) for field in fields(ExportBundle)}
    values.update(
        graph_id=graph_id, step_span_ns=span_ns, step_span_us=summary.step_span_us, throughput_tokens_per_s=cluster_tps,
        throughput_per_die_tokens_per_s=per_die_tps, kpi_receipt=Slot.of(kpis),
        origin_receipt_sha256=receipt.receipt_sha256, winner_origin_sha256=receipt.receipt_sha256,
        evaluated_origins=(receipt,),
    )
    return OriginExportBundle(**values)


def _flows(events):
    pairs = defaultdict(dict)
    for event in events:
        phase = event["ph"]
        if phase in {"s", "f"}:
            assert phase not in pairs[event["id"]]
            pairs[event["id"]][phase] = event
    for pair in pairs.values():
        assert pair.keys() == {"s", "f"}
        assert pair["s"]["name"] == pair["f"]["name"] == pair["s"]["args"]["sync_kind"]
        assert pair["s"]["ts"] <= pair["f"]["ts"]
        assert pair["f"]["bp"] == "e"
    return pairs


def test_ascend_processes_have_only_active_threads_and_no_fabricated_pipes(bundle, tmp_path):
    aic, aiv, dma, collective = bundle.operators
    aiv = replace(aiv, stream_index=1, start_us=8, end_us=9)
    dma = replace(dma, h2d_bytes=1024, start_us=2, end_us=3, descriptor_issue_ns=275)
    collective = replace(collective, task_type="HCCL", occurrence=replace(collective.occurrence, rank=Slot.of(2)),
                         start_us=3, end_us=4)
    bundle = replace(bundle, operators=(aic, aiv, dma, collective), graph_capture_mode="FULL_DECODE_ONLY")
    bundle = seal_synthetic_bundle(bundle)
    target = tmp_path / "trace_view.json"
    receipt = export_report_trace(bundle, target)
    events = json.loads(target.read_bytes())
    names = {event["pid"]: event["args"]["name"] for event in events if event["name"] == "process_name"}
    assert names[0] == "Neutral Stack"
    assert names[1] == "CANN Runtime / Host Dispatch"
    assert names[110] == "Device 0 · Ascend Hardware"
    assert names[120] == "Device 0 · HCCL / SDMA / AICPU"
    assert names[130] == "Device 0 · Subgraph / Fusion MSTX & Overlap"
    assert names[140] == "Device 0 · Hardware Counters"
    assert names[320] == "Device 2 · HCCL / SDMA / AICPU"
    assert TracePidAllocator.device_pid(0, 50) == 150
    assert not any(event["pid"] % 100 == 50 for event in events)
    assert {(event["pid"], event["tid"]) for event in events if event["ph"] != "M"} == {
        (event["pid"], event["tid"]) for event in events if event["name"] == "thread_name"
    }
    assert "FULL_DECODE_ONLY" not in target.read_text() and receipt.total_events == len(events)
    assert [(event["ts"], event["dur"]) for event in events if event.get("cat") == "MSTX_Subgraph"
            and event["pid"] == 130] == [(0, 1), (2, 1), (8, 1)]
    assert _flows(events) and receipt.bytes_written == target.stat().st_size
    fallback = next(event for event in iter_msprof_trace_events(replace(bundle, stack_label=""))
                    if event["name"] == "process_name" and event["pid"] == 0)
    assert fallback["args"]["name"] == "Python / Host Runtime"


def test_host_launches_use_forward_sealed_times_and_exact_durations(bundle):
    ops = tuple(replace(op, start_us=ts + 0.8, end_us=ts + 1.8, host_submit_ns=round(ts * 1000),
                        descriptor_issue_ns=round(ts * 1000) + 237)
                for op, ts in zip(bundle.operators, (0.0, 2.0, 4.0, 4.5), strict=True))
    bundle = replace(bundle, operators=ops, graph_capture_mode="eager", host_launch_us=0.23735)

    def launches(events):
        return [event for event in events if event.get("cat") == "Runtime"]

    events = list(iter_msprof_trace_events(bundle))
    default = launches(events)
    assert [event["ts"] for event in default] == [0.0, 2.0, 4.0, 4.5]
    assert all(event["dur"] == 0.237 and event["pid"] == 1 and event["tid"] == 1 for event in default)
    assert all(event["args"]["model_launch_us"] == 0.23735 for event in default)
    assert [pair["s"]["ts"] for pair in _flows(events).values()] == [0.237, 2.237, 4.237, 4.737]
    visible = launches(iter_msprof_trace_events(bundle, display_floor_us=10.0))
    assert [event.get("dur") for event in visible] == [1.999, 1.999, None, 10.0]
    assert visible[2]["ph"] == "i"
    unavailable = replace(ops[0], descriptor_issue_ns=0)
    marker, *_ = launches(iter_msprof_trace_events(replace(bundle, operators=(unavailable,))))
    assert (marker["ph"], marker["ts"], marker["args"]["host_timing"]) == ("i", unavailable.start_us, "unavailable")


def test_stream_and_pipe_flows_keep_exact_kind_and_distinct_ids(bundle, tmp_path):
    a, b, c, observed = bundle.operators
    a = replace(a, start_us=1.0, end_us=13.0, dur_us=12.0, dur_ns=12000,
                sim_aic_mte2_active_ratio=Metric.present(0.37), sim_aic_mte2_stall_ratio=Metric.present(0.13),
                flag_wait_ratio=Metric.present(0.2), cv_sync_wait_ratio=Metric.present(0.1))
    b = replace(b, occurrence=replace(b.occurrence, rank=Slot.of(1)), start_us=13.0, end_us=14.0)
    c = replace(c, occurrence=replace(c.occurrence, rank=Slot.of(2)), start_us=13.0, end_us=14.0)
    observed = replace(observed, pmu_source="observed_msprof", obs_msprof_pmu=Metric.present({"aic_mte2_ratio": 0.72}),
                       start_us=14.0, end_us=15.0)
    schedule = KernelPipelineSchedule(
        (0, 0, 0, a.op_id), 12000,
        (
            PipeSpan("aic_mte2", "tile_setup", RationalTick(0), RationalTick(3001, 3)),
            PipeSpan("aic_cube", "service", RationalTick(1000), RationalTick(2000), tile_index=1),
            PipeSpan("aiv_vec", "cv_sync_wait", RationalTick(2000), RationalTick(3000), tile_index=2),
            PipeSpan("aiv_vec", "service", RationalTick(9000), RationalTick(10000), tile_index=3),
            PipeSpan("aiv_mte3", "tile_drain", RationalTick(11000), RationalTick(12000)),
        ),
        (PipeSyncEdge(0, 1, "HardEvent_SetWaitFlag"), PipeSyncEdge(1, 2, "FFTS_CrossCore")),
        Slot.of(PeriodicFoldSummary(RationalTick(3000), RationalTick(1000), 8)),
    )
    a = replace(a, pipeline_schedule=Slot.of(schedule))

    def edge(identifier, kind, src, dest):
        src_rank = src.occurrence.rank.value_or(0)
        dest_rank = dest.occurrence.rank.value_or(0)
        return StepStreamSyncEdge(identifier, kind, src_rank, src.stream, (0, 0, src_rank, src.op_id),
                                  13000, dest_rank, dest.stream, (0, 0, dest_rank, dest.op_id), 13000)

    edges = (edge(1, "STARS_EventSync", a, b), edge(2, "NotifyRecord_Wait", a, c),
             edge(3, "AICPUToDevice", a, c), edge(4, "Barrier", a, b), edge(4, "Barrier", a, c),
             edge(4, "Barrier", b, c))
    bundle = replace(bundle, operators=(a, b, c, observed), stream_sync_edges=edges)
    trace = tmp_path / "trace_view.json"
    receipt = export_msprof_trace(prepare_trace(seal_synthetic_bundle(bundle)), trace)
    events = json.loads(trace.read_bytes())
    pairs = _flows(events)
    assert receipt.flow_pairs == len(pairs)
    assert {pair["s"]["name"] for pair in pairs.values()} == {
        "HardEvent_SetWaitFlag", "FFTS_CrossCore", "STARS_EventSync", "NotifyRecord_Wait", "AICPUToDevice",
        "Barrier", "HostToDevice",
    }
    for pair in pairs.values():
        if pair["s"]["name"] in {"HardEvent_SetWaitFlag", "FFTS_CrossCore"}:
            assert {event["pid"] for event in pair.values()} == {150}
    assert len([pair for pair in pairs.values() if pair["s"]["name"] == "Barrier"]) == 3
    bars = [event for event in events if event.get("cat") == "DaVinci Pipe"]
    assert {event["name"]: (event["ts"], event["dur"]) for event in bars} == {
        "Setup": (1, 1), "Steady 1": (2, 1), "Steady 2": (3, 1), "Folded Steady Band": (4, 8), "Drain": (12, 1),
    }
    sim, obs = [event["args"] for event in events if event.get("cat") == "Kernel"][::3]
    assert sim["PMU Source"] == "simulated_model" and obs["PMU Source"] == "observed_msprof"
    assert (sim["sim_aic_mte2_active_ratio"], sim["sim_aic_mte2_stall_ratio"],
            sim["flag_wait_ratio"], sim["cv_sync_wait_ratio"]) == (0.37, 0.13, 0.2, 0.1)
    assert obs["obs_msprof_pmu"]["aic_mte2_ratio"] == 0.72 and obs["sim_aic_mte2_active_ratio"] is None
    assert len(_flows(FlowIdRegistry().connect("Barrier", ((110, 0, 1.0), (210, 0, 1.0)),
                                               ((310, 0, 1.0), (410, 0, 1.0))))) == 4
    with pytest.raises(ValueError, match="reverse Barrier"):
        list(FlowIdRegistry().connect("Barrier", ((110, 0, 2.0),), ((210, 0, 1.0),)))


def test_scheduled_sites_preserve_recorded_timings_and_tier_b_span_cap(bundle):
    op = bundle.operators[0]
    spans = tuple(PipeSpan("aic_cube", "service", RationalTick(i * 8), RationalTick(i * 8 + 8))
                  for i in range(110))
    op = replace(op, archetype_id="arch", repeat_count=2, layer=Slot.of(4),
                 pipeline_schedule=Slot.of(KernelPipelineSchedule((0, 0, 0, op.op_id), 1000, spans)))
    bundle = replace(bundle, operators=(op,), archetypes=(LayerArchetypeSpec(
        "arch", "target", "Dense", "D", 2, (4, 5), "4–5", Slot.of(4), 100.0),),
        full_trace_schedule=(TraceScheduleEntry("arch", "target", "Layer 4", Slot.of(4)),
                             TraceScheduleEntry("arch", "target", "Layer 5", Slot.of(5))),
        per_layer_timings={
            ("target", 4): {"start_us": 0, "span_us": 100, "ops": {op.op_id: (3.0, 1.0)}},
            ("target", 5): {"start_us": 100, "span_us": 100, "ops": {op.op_id: (11.0, 2.0)}},
        })
    events = list(iter_msprof_trace_events(bundle))
    assert [(event["ts"], event["dur"]) for event in events if event.get("cat") == "MSTX_Layer"] == [
        (3, 1), (111, 2),
    ]
    pipes = [event for event in events if event.get("cat") == "DaVinci Pipe"]
    assert len(pipes) == 96
    assert all(3 <= event["ts"] < 4 for event in pipes)


def test_hbm_counter_tracks_are_single_key_and_preserve_extrema(bundle):
    op = bundle.operators[0]
    ops = tuple(replace(op, start_us=i * 2, end_us=i * 2 + 1, hbm_write_bytes=6 * GIB_BYTES,
                        microarch=Slot.of(KernelMicroarchTelemetry(workspace_bytes=(3 if i == 317 else 1) * GIB_BYTES)),
                        mfu_pct=Metric.present(97.0 if i == 499 else 12.0))
                for i in range(700))
    budget = replace(bundle.memory_ledger.stage_budgets[0], total_hbm_bytes=12 * GIB_BYTES,
                     workspace_peak_bytes=3 * GIB_BYTES)
    memory = replace(bundle.memory_ledger, stage_budgets=(budget,))
    bundle = replace(bundle, operators=ops, memory_ledger=memory,
                     kpi_receipt=Slot.of(replace(bundle.kpi_receipt.value, step_span_ns=1_400_000, idle_or_wait_ns=200_000)))
    tracks = defaultdict(list)
    for event in iter_msprof_trace_events(bundle):
        if event["ph"] == "C":
            assert event["pid"] == 140 and list(event["args"]) == [event["name"]]
            tracks[event["name"]].append(event["args"][event["name"]])
    assert set(tracks) == {"Resident_GiB", "Workspace_Delta_GiB", "Cube_Util_Pct", "HBM_BW_GBps"}
    assert all(len(values) <= MAX_COUNTER_SAMPLES for values in tracks.values())
    assert tracks["Resident_GiB"] == [9, 9]
    assert min(tracks["Workspace_Delta_GiB"]) == 0 and max(tracks["Workspace_Delta_GiB"]) == 3
    assert max(tracks["Cube_Util_Pct"]) == 97


@pytest.mark.parametrize("trace_format", ("msprof", "perfetto"))
def test_external_ledger_digest_and_atomic_publish(bundle, tmp_path, trace_format):
    record = NonKernelRecord("event_wait", "事件", "window-1", 0, 0, 5, 88, 3, "edge-1", 500, 0, "ambiguous")
    ledger = NonKernelRecordLedger(tuple(replace(record, task_id=i) for i in range(600)))
    bundle = replace(bundle, non_kernel_ledger=Slot.of(ledger))
    projection = prepare_trace(seal_synthetic_bundle(bundle), trace_format=trace_format)
    output = tmp_path / "trace_view.json"
    receipt = export_msprof_trace(projection, output)
    original = output.read_bytes()
    events = json.loads(original)
    if trace_format == "perfetto":
        events = events["traceEvents"]
    [run] = [event["args"] for event in events if event["name"] == "mindie_sim_run_metadata"]
    assert run["clock_domain"] == "simulated_monotonic" and run["stack_label"] == "Neutral Stack"
    assert (run["step_span_ns"], run["idle_or_wait_ns"], run["step_l_star_ns"],
            run["step_conservation_err_ns"]) == (1_234_567, 34_567, 1_000_000, 0)
    assert run["non_kernel_ledger_summary"] == {
        "record_count": 600, "by_kind": {"event_wait": 600}, "by_join_status": {"ambiguous": 600},
    }
    ref = run["non_kernel_ledger_ref"]
    sidecar = tmp_path / ref["rel_path"]
    data = sidecar.read_bytes()
    assert ref["role"] == "non_kernel_ledger_json" and ref["sha256"] == sha256(data).hexdigest()
    assert ref["bytes_written"] == len(data)
    assert json.loads(data) == {"schema_version": ledger.schema_version, "records": list(map(asdict, ledger.records))}
    assert b"window-1" not in original and receipt.total_events == len(events) and receipt.bytes_written < 25_000_000
    chunks = tuple(chunk.replace(b"window-1", b"window-2", 1) for chunk in projection.chunks)
    with pytest.raises(ValueError, match="non-kernel ledger digest or size mismatch"):
        export_msprof_trace(replace(projection, chunks=chunks), output)
    assert output.read_bytes() == original and sidecar.read_bytes() == data
    assert not list(tmp_path.glob("*.tmp"))


def test_trace_budget_failure_keeps_previous_publish(bundle, tmp_path):
    output = tmp_path / "trace_view.json"
    output.write_bytes(b"[]\n")
    projection = replace(prepare_trace(seal_synthetic_bundle(bundle)), chunks=(b" " * 25_000_000,))
    with pytest.raises(ValueError, match="smaller than 25 MB"):
        export_msprof_trace(projection, output)
    assert output.read_bytes() == b"[]\n" and list(tmp_path.iterdir()) == [output]


def test_rt_s1b_exp3_none_launch_reverse_flow_incomplete_timing_and_workspace_sum(bundle):
    # P0-1: None host_launch_us/graph_launch_us/h2d_startup_us with display_floor_us None and 10.0
    none_bundle = replace(bundle, host_launch_us=None, graph_launch_us=None, h2d_startup_us=None)
    assert list(iter_msprof_trace_events(none_bundle, display_floor_us=None))
    assert list(iter_msprof_trace_events(none_bundle, display_floor_us=10.0))

    # P0-2: full graph launch never raises reverse HostToDevice flow on mixed untimed/later-issued ops
    op0 = replace(bundle.operators[0], start_us=1.0, end_us=2.0, host_submit_ns=0, descriptor_issue_ns=0)
    op1 = replace(bundle.operators[1], start_us=5.0, end_us=6.0, host_submit_ns=3000, descriptor_issue_ns=4000)
    mixed = replace(bundle, operators=(op0, op1), graph_capture_mode="full")
    assert list(iter_msprof_trace_events(mixed))
    op2 = replace(bundle.operators[0], start_us=1.0, end_us=2.0, host_submit_ns=100, descriptor_issue_ns=500)
    op3 = replace(bundle.operators[1], start_us=3.0, end_us=4.0, stream_index=1, host_submit_ns=50, descriptor_issue_ns=2000)
    assert list(iter_msprof_trace_events(replace(bundle, operators=(op2, op3), graph_capture_mode="full")))

    # P1-1: host_submit_ns > 0 with descriptor_issue_ns == 0 must emit unavailable instant, not fabricated span
    incomp = replace(bundle.operators[0], start_us=1.5, end_us=2.5, host_submit_ns=1000, descriptor_issue_ns=0)
    evts = [e for e in iter_msprof_trace_events(replace(bundle, operators=(incomp,), graph_capture_mode="eager", host_launch_us=2.0)) if e.get("cat") == "Runtime"]
    assert evts and evts[0]["ph"] == "i" and evts[0]["args"]["host_timing"] == "unavailable"

    # P1-2: concurrent multi-stream Workspace_Delta_GiB sums active workspaces (2 + 1 = 3 GiB)
    s0 = replace(bundle.operators[0], start_us=0.0, end_us=10.0, dur_us=10.0, dur_ns=10000, stream_index=0, microarch=Slot.of(replace(bundle.operators[0].microarch.value, workspace_bytes=2 * (1 << 30))))
    s1 = replace(bundle.operators[1], occurrence=replace(bundle.operators[0].occurrence, op_id="op_ws_s1"), start_us=2.0, end_us=8.0, dur_us=6.0, dur_ns=6000, stream_index=1, microarch=Slot.of(replace(bundle.operators[1].microarch.value, workspace_bytes=1 * (1 << 30))))
    ws = [e["args"]["Workspace_Delta_GiB"] for e in iter_msprof_trace_events(replace(bundle, operators=(s0, s1))) if e.get("ph") == "C" and e.get("name") == "Workspace_Delta_GiB"]
    assert max(ws) == pytest.approx(3.0)
