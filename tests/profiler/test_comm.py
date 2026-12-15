# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise vendor totals, replica identity, and rank-local communication."""

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze.collective_readiness import read_collective_readiness
from mindie_agent.profiler.cli.comm import main
from mindie_agent.profiler.sources.errors import ProfilerSchemaError

pytestmark = pytest.mark.tier1

_HEADER = "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us)\n"
_OP = "hcom_allReduce_AicpuKernel_503_0_1"


def _write_sidecar(path: Path, start_us=10, elapsed_ms=0.01):
    sidecar = {
        "Communication Time Info": {"Start Timestamp(us)": start_us, "Elapse Time(ms)": elapsed_ms,
                                    "Wait Time(ms)": 0.001},
        "Communication Bandwidth Info": {"UB": {
            "Transit Size(MB)": 18.350303999999998, "Transit Time(ms)": 0.473894, "Bandwidth(GB/s)": 38.7224,
            "Size Distribution": {"0.000008": [28, 0.069731], "1.31072": [14, 0.404163]},
        }},
    }
    path.write_text(json.dumps({"step": {"collective": {_OP + "@id": sidecar, "Total Op Info": sidecar}, "p2p": {}}}),
                    encoding="utf-8")


def _write_rank(path: Path, device: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "kernel_details.csv").write_text(
        _HEADER + f"{device},{_OP},hcom_allReduce,COMMUNICATION,10,10,1\n"
        f"{device},HcclLaunchAicpuKernel,HcclLaunchAicpuKernel,AI_CPU,11,4,0\n"
        f"{device},MatMul,MatMul,AI_CORE,18,5,0\n", encoding="utf-8",
    )


def _write_trace(path: Path):
    path.write_text(json.dumps({"traceEvents": [{
        "name": _OP, "cat": "hccl", "ph": "X", "ts": 10, "dur": 10,
        "args": {"payload_bytes": 2048, "communicator": "id", "device_id": 0},
    }]}), encoding="utf-8")


def test_analyze_reports_vendor_collective_without_matching_kernel(tmp_path):
    from mindie_agent.profiler.analyze.analyze import analyze_profile

    rank_dir = tmp_path / "rank_0"
    rank_dir.mkdir()
    (rank_dir / "kernel_details_arm.csv").write_text(
        _HEADER + "0,MatMul,MatMul,AI_CORE,18,5,0\n", encoding="utf-8",
    )
    _write_sidecar(rank_dir / "communication.json")

    report = analyze_profile(tmp_path, full_range=True)
    assert report["communication"] == {
        "status": "observed",
        "ranks": {"rank_0": {"source": "communication.json", "operation_count": 1,
                             "collective_counts": {"allreduce": 1}, "elapsed_ns_sum": 10_000}},
    }


def test_one_physical_collective_with_csv_trace_and_sidecar(tmp_path):
    rank_dir = tmp_path / "rank_0"
    _write_rank(rank_dir, 0)
    trace = rank_dir / "trace_view.json"
    _write_trace(trace)
    trace_only = read_collective_readiness(trace, source="trace")["communication"]["ranks"]["rank_0"]
    assert trace_only["collective_counts"] == {"allreduce": 1}
    _write_sidecar(rank_dir / "communication.json")
    rank = read_collective_readiness(tmp_path)["communication"]["ranks"]["rank_0"]
    assert rank["collective_counts"] == {"allreduce": 1}
    assert rank["coverage"]["trace_matched"] == 1
    assert rank["coverage"]["sidecar_matched"] == 1
    assert rank["coverage"]["launch_children_joined"] == 1
    assert rank["overlap_fraction"] == pytest.approx(0.2)
    assert rank["wait_ns_sum"] == 1000
    op = rank["first_by_kind"]["allreduce"]
    assert op["payload_bytes"] == 2048
    transit, = op["transits"]
    assert (transit["bytes"], transit["packet_bytes"], transit["duration_ms"]) == (18_350_304, 18_350_304, 0.473894)
    assert transit["gb_s"] == pytest.approx(38.7224, abs=0.00003)


def test_windowing_and_positive_tp1_absence(tmp_path):
    rank_dir = tmp_path / "rank_0"
    _write_rank(rank_dir, 0)
    _write_sidecar(rank_dir / "communication.json")
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "capture_id": "single_rank", "parallel_strategy": {"tp": 1, "dp": 1},
    }), encoding="utf-8")
    report = read_collective_readiness(tmp_path, windows_by_rank={"rank_0": [(21_000, 23_000)]})
    communication = report["communication"]
    rank = communication["ranks"]["rank_0"]
    assert communication["status"] == "not_applicable"
    assert rank["operation_count"] == 0
    assert rank["overlap_fraction"] is None
    assert rank["coverage"]["sidecar_out_of_window"] == 1


@pytest.mark.parametrize("op", ["DispatchFFNCombine", "DispatchFFNCombineW4A8", "DispatchFFNCombineBF16",
                                "aclnnDispatchFFNCombineW4A8", "_C_ascend.dispatch_ffn_combine"])
def test_fused_expert_work_is_not_pure_communication(tmp_path: Path, op: str) -> None:
    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.classify import classify_event

    assert not classify_event(name=op, op_type=op, core="MIX_AIC").is_comm
    assert classify_event(name=op, table="COMMUNICATION_OP").is_comm
    assert classify_event(name="MoeDistributeDispatch", op_type="MoeDistributeDispatch").is_comm
    assert classify_event(name="MoeDistributeCombine", op_type="MoeDistributeCombine").is_comm
    rank = tmp_path / "rank_0"
    rank.mkdir()
    (rank / "kernel_details.csv").write_text(
        _HEADER + f"0,{op},{op},MIX_AIC,10,300,0\n"
        "0,AivKernel,hcom_allGather_,AI_VECTOR_CORE,310,16,0\n"
        "0,AivKernel,hcom_allReduce_,AI_VECTOR_CORE,326,12,0\n", encoding="utf-8",
    )
    window, = analyze_profile(tmp_path, full_range=True)["window_accounting"]
    assert window["comm_event_count"] == 2
    assert window["exposed_comm_ms"] == pytest.approx(0.028)
    assert window["device_busy_union_ms"] == pytest.approx(0.328)


def test_local_broadcast_and_aiv_children_do_not_add_collectives(tmp_path):
    from mindie_agent.profiler.analyze.classify import classify_event

    source = tmp_path / "kernel_details_rank0.csv"
    source.write_text(
        _HEADER + "0,hcom_allReduce__097_0_1,hcom_allReduce_,COMMUNICATION,10,10,1\n"
        "0,AivKernel,hcom_allReduce_,COMMUNICATION,10,10,1\n"
        "0,BroadcastTo,BroadcastTo,AI_VECTOR_CORE,25,5,4\n",
        encoding="utf-8",
    )
    rank = read_collective_readiness(source, source="csv")["communication"]["ranks"]["rank_0"]
    assert rank["collective_counts"] == {"allreduce": 1}
    assert rank["comm_union_ns"] == rank["exposed_comm_union_ns"] == 10_000
    assert rank["wait_ns_sum"] == 1_000
    assert rank["coverage"]["launch_children_joined"] == 1
    launch = classify_event(name="BroadcastTo", op_type="BroadcastTo", core="AI_VECTOR_CORE")
    assert (launch.is_comm, launch.execution_engine, launch.block) == (False, "aiv", "Copy_Layout")


def test_replica_straggler_uses_elapsed_durations_without_clock_alignment(tmp_path):
    for index, start, elapsed in ((0, 10, 10), (1, 90, 5)):
        rank = tmp_path / f"rank_{index}"
        rank.mkdir()
        (rank / "kernel_details.csv").write_text(
            _HEADER + f"{index},{_OP},hcom_allReduce,COMMUNICATION,{start},{elapsed},1\n",
        )
        _write_sidecar(rank / "communication.json", start_us=start, elapsed_ms=elapsed / 1000)
    (tmp_path / "capture_meta.json").write_text(json.dumps({"parallel_strategy": {"tp": 2, "dp": 1}}))
    result = read_collective_readiness(tmp_path, source="csv")["communication"]
    replica, = result["replicas"]
    assert result["cross_rank_clock_aligned"] is False
    assert replica["matched_collective_counts"] == {"allreduce": 1}
    spread = replica["straggler"]["first_by_kind"]["allreduce"]
    assert spread["duration_ns_by_rank"] == {"rank_0": 10_000, "rank_1": 5_000}
    assert spread["duration_ratio"] == 2.0
    assert spread["duration_spread_ns"] == 5_000
    assert (spread["fastest_rank"], spread["slowest_rank"]) == ("rank_1", "rank_0")


def test_replica_straggler_maximizes_absolute_duration_gap(tmp_path):
    wide_op = "hcom_allReduce_AicpuKernel_503_1_1"
    for index, durations in enumerate(((10, 100), (1, 120))):
        rank = tmp_path / f"rank_{index}"
        rank.mkdir()
        rows, collective = [], {}
        for start, op, duration in zip((10, 200), (_OP, wide_op), durations, strict=True):
            rows.append(f"{index},{op},hcom_allReduce,COMMUNICATION,{start},{duration},0\n")
            collective[op + "@id"] = {
                "Communication Time Info": {"Start Timestamp(us)": start, "Elapse Time(ms)": duration / 1000},
            }
        (rank / "kernel_details.csv").write_text(_HEADER + "".join(rows), encoding="utf-8")
        (rank / "communication.json").write_text(json.dumps({"step": {"collective": collective}}), encoding="utf-8")
    report = read_collective_readiness(tmp_path, source="csv")["communication"]
    replica, = report["replicas"]
    assert replica["matched_collective_counts"] == {"allreduce": 2}
    straggler = replica["straggler"]
    assert straggler["first_by_kind"]["allreduce"]["duration_ratio"] == 10.0
    assert straggler["max_spread_by_kind"]["allreduce"] == {
        "operation": wide_op, "scope": "step", "communicator": "id",
        "fastest_rank": "rank_0", "slowest_rank": "rank_1",
        "duration_ns_by_rank": {"rank_0": 100_000, "rank_1": 120_000},
        "duration_ratio": 1.2, "duration_spread_ns": 20_000,
        "wire_est_us": 100, "entry_skew_us": 20, "entry_skew_us_by_rank": {"rank_0": 0, "rank_1": 20},
        "entry_skew_unavailable_reason": None,
    }


def test_analyze_budgets_readiness_for_each_csv_rank(tmp_path):
    from mindie_agent.profiler.analyze import analyze, collective_readiness

    for index in range(2):
        _write_rank(tmp_path / f"rank_{index}", index)
    read = collective_readiness.read_collective_readiness
    deadlines = []

    def observe_readiness(frame, event, _arg):
        if event == "call" and frame.f_code is read.__code__:
            deadlines.append(frame.f_locals["timeout_s"])

    previous = sys.getprofile()
    sys.setprofile(observe_readiness)
    try:
        report = analyze.analyze_profile(tmp_path, full_range=True, source="csv",
                                         csv_timeout_s=7.0, query_timeout_s=0.1)
    finally:
        sys.setprofile(previous)
    assert deadlines == [15.0]
    assert report["collective_readiness"]["status"] == "observed"


def test_malformed_required_sidecar_is_a_profiler_error(tmp_path):
    rank_dir = tmp_path / "rank_0"
    _write_rank(rank_dir, 0)
    (rank_dir / "communication.json").write_text('{"step":{"collective":{"hcom_allReduce":{}}}}', encoding="utf-8")
    with pytest.raises(ProfilerSchemaError, match="Communication Time Info"):
        read_collective_readiness(tmp_path)


def test_explicit_rank_map_resolves_ambiguous_replica_evidence(tmp_path, capsys):
    root = tmp_path / "capture"
    for device in (3, 5):
        _write_rank(root / f"rank0_{device}_ascend_pt", device)
    ranks = read_collective_readiness(root)["communication"]
    assert ranks["replicas"] == []
    assert "replica_membership_unavailable_supply_rank_map" in ranks["limitations"]
    mapping = tmp_path / "rank-map.json"
    mapping.write_text(json.dumps({"ranks": [
        {"rank_id": rank_id, "replica": index, "local_rank": 0, "device": rank["device"]}
        for index, (rank_id, rank) in enumerate(ranks["ranks"].items())
    ]}), encoding="utf-8")
    assert main(["--root", str(root), "--full-range", "--rank-map", str(mapping)]) == 0
    mapped = json.loads(capsys.readouterr().out)
    assert [item["participant_count"] for item in mapped["replicas"]] == [1, 1]
    assert {rank["basis"] for rank in mapped["ranks"].values()} == {"explicit_rank_map"}


@pytest.mark.parametrize(("name", "counts", "bytes_by_device", "overlap"), [
    ("qwen4b_tp8", (2555, 35), {0: 7_315_869_288}, {0: 0.03589030947}),
    ("qwen4b_dp2_tp4", (2482, 34), {0: 3_570_297_120, 4: 4_760_540_448},
     {0: 0.00968344458, 4: 0.01163792325}),
])
@pytest.mark.skipif(not os.environ.get("PASS3_CORPUS"), reason="W13 capture archive is unavailable")
def test_w13_archive_full_scope(tmp_path, capsys, name, counts, bytes_by_device, overlap):
    archive = os.environ["PASS3_CORPUS"]
    root, = Path(archive).glob(f"b4_12_companions/*w13/{name}")
    output = tmp_path / "comm.json"
    assert main(["--root", str(root), "--full-range", "--output", str(output)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert len(receipt["sha256"]) == 64
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["transport_coverage"] == "complete"
    assert result["cross_rank_clock_aligned"] is False
    assert len(result["replicas"]) == len(bytes_by_device)
    assert [entry["participant_count"] for entry in result["replicas"]] == [8 // len(bytes_by_device)] * len(bytes_by_device)
    for group in result["replicas"]:
        assert group["matched_collective_counts"] == dict(zip(("allreduce", "allgather"), counts, strict=True))
    for rank in result["ranks"].values():
        device = rank["device"]
        if device in bytes_by_device:
            assert rank["transit_bytes_by_transport"]["UB"] == bytes_by_device[device]
            assert rank["overlap_fraction"] == pytest.approx(overlap[device])
    if name == "qwen4b_tp8":
        first = result["ranks"]["rank_0"]["first_by_kind"]["allreduce"]["transits"][0]
        assert first["bytes"] == first["packet_bytes"] == 18_350_304
        assert first["duration_ms"] == 0.473894


def test_c7_analysis_uses_normalized_traffic_and_local_windows(tmp_path):
    from mindie_agent.profiler.analyze.analyze import analyze_profile

    for rank in (0, 1):
        rank_dir = tmp_path / f"rank_{rank}"
        _write_rank(rank_dir, rank)
        _write_sidecar(rank_dir / "communication.json")
    result = analyze_profile(tmp_path, full_range=True, source="csv")
    communication = result["collective_readiness"]["communication"]
    replica, = communication["replicas"]
    assert replica["matched_collective_counts"] == {"allreduce": 1}
    by_rank = result["step_accounting"]["by_rank"]
    assert len(by_rank) == 2
    for rank in by_rank:
        assert rank["comparison_complete"] is False
        window, = rank["local_communication_windows"]
        assert window["overlap_fraction"] == pytest.approx(0.2)
