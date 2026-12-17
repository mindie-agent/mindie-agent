# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L4 cold CLI, MCP stdio, offload closure, capture streaming and timeout DFX."""

import csv
import json
import sys
from dataclasses import replace
from hashlib import sha256
from statistics import median
from tarfile import open as open_tar
from time import perf_counter

import pytest
from mindie_agent.core.dfx_trace import parse_dfx_trace_sentinel
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.offload.executor import build_full_package_tarball
from mindie_agent.profiler.sources.storage_locks import exclusive_lock
from tests.gates.isolated_python import cold_commands
from tests.perf.conftest import QWEN_DENSE, QWEN_MOE, ROOT, Workload

pytestmark = pytest.mark.tier1
CLI_BUDGET_MS = 150.0
ARCHIVE_BUDGETS = {"sim": (8 * 2**20, 3500), "profiler": (2 * 2**20, 1200)}
SCALE_ROWS = 100_000


def _process(*args, cwd=ROOT, timeout=15, stdin=None, env=()):
    return run_owned(ProcessSpec((sys.executable, "-B", *args), Deadline.from_timeout(timeout),
                                 cwd=cwd, stdin_bytes=stdin, env_overrides=tuple(env)))


def _imports(stderr):
    modules = []
    for line in stderr.decode(errors="replace").splitlines():
        if line.startswith("import time:") and "self [us]" not in line:
            own, cumulative, name = line.removeprefix("import time:").split("|", 2)
            modules.append({"module": name.strip(), "self_ms": int(own) / 1000,
                            "cumulative_ms": int(cumulative) / 1000})
    package_timings = [row for row in modules if row["module"] in {
        "mindie_agent", "mindie_agent.cli.main", "mindie_agent.sim", "mindie_agent.sim.cli",
        "mindie_agent.profiler", "mindie_agent.profiler.cli.main",
    }]
    return {"package_timings": package_timings,
            "slowest_imports": sorted(modules, key=lambda row: row["self_ms"], reverse=True)[:12]}


@pytest.mark.parametrize("family", ["profiler", "sim"])
def test_cold_cli_help_budget(family, perf):
    perf.scenario(QWEN_DENSE if family == "sim" else QWEN_MOE)
    with perf.stage(f"{family}/cold_help"):
        elapsed = []
        commands = ((sys.executable, "-B", "-m", "mindie_agent", family, "--help"),) * 3
        for result in cold_commands(commands, timeout_s=15, cwd=ROOT):
            perf.check("exit_code", 0, result.exit_code, culprit=f"cli: {family} --help",
                       details=result.stderr[-2000:])
            perf.check("usage_emitted", True, "usage:" in result.stdout.lower(), culprit=f"cli: {family} --help")
            elapsed.append(result.elapsed_ms)
        measured = median(elapsed)
        details = {"samples_ms": elapsed, "statistic": "median of fresh Python processes", "imports": {}}
        if measured >= CLI_BUDGET_MS:
            profile = _process("-X", "importtime", "-m", "mindie_agent", family, "--help")
            details["imports"] = _imports(profile.stderr)
            details["profiled_elapsed_ms"] = profile.elapsed_ms
        perf.check("cold_cli_ms", CLI_BUDGET_MS, measured, relation="lt",
                   culprit=f"cli: mindie_agent.{family} package initialization", details=details)


def test_mcp_tools_list_payload_cap(perf):
    perf.scenario(Workload("ascend-tool-catalog", "cpu", tp=1, batch=1, seq_len=0, layers=0))
    with perf.stage("mcp/initialize_and_tools_list"):
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "perf", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
        frames = b"".join((json.dumps(message) + "\n").encode() for message in requests)
        result = _process("-m", "mindie_agent", "mcp", "serve", stdin=frames,
                          env=(("MINDIE_DISABLE_UPDATE_CHECK", "1"),))
        perf.check("mcp_exit_code", 0, result.exit_code, culprit="mcp stdio",
                   details=result.stderr.decode(errors="replace")[-1500:])
        replies = {message["id"]: message for message in map(json.loads, result.stdout.splitlines())}
        perf.check("mcp_reply_ids", [1, 2], sorted(replies), culprit="mcp stdio frames")
        tools = replies[2]["result"]["tools"]
        perf.check("mcp_tool_count", 11, len(tools), culprit="mcp tools/list resident tool surface")
        payload = json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()
        perf.check("mcp_tools_list_payload_bytes", 6500, len(payload), relation="le",
                   culprit="mcp tools/list encoded tool schemas", details=[tool["name"] for tool in tools])
        perf.check("mcp_response_bytes", 8192, max(map(len, result.stdout.splitlines())), relation="lt",
                   culprit="mcp stdio JSON-RPC frame")


@pytest.mark.parametrize("engine", ["sim", "profiler"])
def test_no_pip_offload_engine_archive(engine, tmp_path, perf):
    perf.scenario(QWEN_DENSE if engine == "sim" else QWEN_MOE, "scale")
    with perf.stage(f"offload/{engine}/archive_build"):
        target = tmp_path / "engine.tar.gz"
        start = perf_counter()
        digest, members = build_full_package_tarball(ROOT / "mindie_agent", target, engine=engine)
        build_ms = (perf_counter() - start) * 1000
        bytes_budget, build_budget_ms = ARCHIVE_BUDGETS[engine]
        perf.check("archive_build_ms", build_budget_ms, build_ms, relation="lt", culprit=f"serialization: {engine} tar.gz")
        perf.check("archive_bytes", bytes_budget, target.stat().st_size, relation="lt",
                   culprit=f"serialization: {engine} engine-only tar.gz", details={"members": len(members)})
        perf.check("archive_sha256", digest, sha256(target.read_bytes()).hexdigest(), culprit=f"offload/{engine}")
        required = {f"mindie_agent/{p}/__init__.py" for p in (engine, "contracts", "core")}
        required.add(f"mindie_agent/{engine}/__main__.py")
        perf.check("archive_missing_runtime_members", [], sorted(required - set(members)), culprit=f"offload/{engine}")
        allowed = {engine, "contracts", "core"}
        unexpected = [member for member in members if member != "mindie_agent/__init__.py"
                      and member.split("/")[1] not in allowed]
        perf.check("archive_unrelated_members", [], unexpected, culprit=f"offload/{engine} closure")
        with open_tar(target, "r:gz") as archive:
            perf.check("archive_member_index", list(members), archive.getnames(), culprit=f"offload/{engine} tar index")
            extracted = tmp_path / "no-pip"
            for item in archive.getmembers():
                destination = extracted / item.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as entry:
                    destination.write_bytes(entry.read())
    with perf.stage(f"offload/{engine}/uninstalled_entry_point"):
        result = _process("-m", f"mindie_agent.{engine}", "--help", cwd=extracted,
                          env=(("PYTHONPATH", str(extracted)),))
        perf.check("offload_no_pip_exit_code", 0, result.exit_code, culprit=f"offload/{engine} __main__",
                   details=result.stderr.decode(errors="replace")[-1600:])
        perf.check("offload_no_pip_usage", True, b"usage:" in result.stdout.lower(), culprit=f"offload/{engine}")


_STREAM_SCRIPT = """
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
start = perf_counter()
source = CsvSource(probe_csv(sys.argv[1]), rank_id='0', rank_index=0)
count = duration_ns = 0
for event in source.iter_events(strict=True, timeout_s=20):
    count += 1
    duration_ns += event.duration_ns
elapsed = perf_counter() - start
if sys.platform == "linux":
    # VmHWM measures this executable since exec. getrusage can inherit the
    # parent pytest process high-water mark through the managed fork.
    status = Path("/proc/self/status").read_text().splitlines()
    rss_mib = int(next(row.split()[1] for row in status if row.startswith("VmHWM:"))) / 1024
else:
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(json.dumps({'rows': count, 'duration_ns': duration_ns, 'rows_s': count / elapsed,
                  'rss_mib': rss_mib}))
"""


def _write_scale_capture(output):
    capture = ROOT / "tests/profiler/fixtures/kernel_inventory/a3_kernel_details.csv"
    with capture.open(newline="", encoding="utf-8") as stream:
        header, *rows = csv.reader(stream)
    task, start, duration = (header.index(key) for key in ("Task ID", "Start Time(us)", "Duration(us)"))
    expected_duration = 0
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for index in range(SCALE_ROWS):
            row = rows[index % len(rows)].copy()
            row[task] = str(index + 1)
            row[start] = str(1000 * index)
            expected_duration += round(float(row[duration]) * 1000)
            writer.writerow(row)
    return expected_duration


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="ru_maxrss requires Linux or macOS")
def test_stream_100k_cann_kernel_rows_under_rss_and_throughput_budgets(tmp_path, perf):
    perf.scenario(Workload("a3-decode-attn-capture", "Ascend910_9362", tp=1, batch=4, seq_len=126976), "scale")
    capture = tmp_path / "kernel_details.csv"
    with perf.stage("capture/generate_100k_cann_rows"):
        expected_duration = _write_scale_capture(capture)
    with perf.stage("capture/stream_kernel_details"):
        result = _process("-c", _STREAM_SCRIPT, str(capture), timeout=24)
        culprit = "scale: CsvSource.iter_events(kernel_details.csv)"
        perf.check("stream_exit_code", 0, result.exit_code, culprit=culprit,
                   details=result.stderr.decode(errors="replace")[-2000:])
        sample = json.loads(result.stdout)
        perf.check("stream_rows", SCALE_ROWS, sample["rows"], culprit=culprit)
        perf.check("stream_duration_checksum_ns", expected_duration, sample["duration_ns"], culprit=culprit)
        perf.check("peak_rss_mib", 512, sample["rss_mib"], relation="lt", culprit=culprit)
        perf.check("rows_per_second", 10_000, sample["rows_s"], relation="ge", culprit=culprit)


_LOCK_SCRIPT = """
import sys
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.errors import ProfilerLockTimeoutError
from mindie_agent.profiler.sources.storage_locks import exclusive_lock
try:
    with exclusive_lock(sys.argv[1], require_os=True, timeout_s=float(sys.argv[2])):
        sys.exit(0)
except ProfilerLockTimeoutError as error:
    _dfx_trace.emit_child_error(error, exit_code=3)
    _dfx_trace.emit_sentinel(command='analyze', exit_code=3)
    sys.exit(3)
"""


def test_real_profiler_lock_stall_reports_dfx_and_owned_timeout(tmp_path, perf):
    perf.scenario(replace(QWEN_MOE, model="qwen3-30b-a3b/capture-cache"), "scale")
    lock = tmp_path / "kernel-index.lock"
    env = (("MINDIE_DFX_TRACE", "1"), ("MINDIE_DFX_OP_ID", "w2c-profiler-lock"))
    with exclusive_lock(lock, require_os=True) as held:
        perf.check("parent_lock_held", True, held, culprit=lock.name)
        with perf.stage("profiler/lock_contention"):
            result = _process("-c", _LOCK_SCRIPT, str(lock), "0.2", env=env)
            stderr = result.stderr.decode(errors="replace")
            perf.check("lock_wait_exit_code", 3, result.exit_code, culprit=lock.name, details=stderr)
            trace = parse_dfx_trace_sentinel(stderr)
            perf.check("lock_timeout_dfx_op_id", "w2c-profiler-lock", trace["op_id"], culprit=lock.name)
            perf.check("lock_timeout_dfx_reason", True,
                       any(reason.startswith("lock_timeout") for reason in trace["degraded_reasons"]),
                       culprit=lock.name, details=trace)
            perf.check("lock_wait_ms", 180, trace["lock_wait_ms"], relation="ge", culprit=lock.name)
        with perf.stage("profiler/process_deadline"):
            result = _process("-c", _LOCK_SCRIPT, str(lock), "10", timeout=0.4, env=env)
            perf.check("owned_process_timed_out", True, result.timed_out, culprit=f"process deadline: {lock.name}")
            perf.check("owned_timeout_elapsed_ms", 1500, result.elapsed_ms, relation="lt", culprit=lock.name)
    with perf.stage("profiler/lock_recovery"):
        recovered = _process("-c", _LOCK_SCRIPT, str(lock), "0.2", env=env)
        perf.check("lock_recovery_exit_code", 0, recovered.exit_code, culprit=lock.name)


@pytest.mark.parametrize("as_json", [False, True])
def test_placed_sim_cli_requires_a_worker_document(tmp_path, capsys, as_json):
    from mindie_agent.integrations import sim_adapter

    assert sim_adapter.run_placed_cli(("catalog", "--hardware"), "local", force_local=True, as_json=as_json) == 0
    text = capsys.readouterr().out
    result = json.loads(text)
    catalog = result["payload"] if as_json else result
    assert catalog["schema"] == "mindie-sim.catalog/2" and catalog["hardware"]

    report = tmp_path / "catalog.json"
    assert sim_adapter.run_placed_cli(
        ("catalog", "--hardware", "--format", "json", "--output", str(report)),
        "local", force_local=True, as_json=as_json,
    ) == 0
    capsys.readouterr()
    assert json.loads(report.read_text(encoding="utf-8"))["hardware"] == catalog["hardware"]

    assert sim_adapter.run_placed_cli(
        ("catalog", "--hardware", "--help"), "local", force_local=True, as_json=as_json,
    ) != 0
    captured = capsys.readouterr()
    if as_json:
        missing = json.loads(captured.out)
        assert missing["error_code"] == "SIM_RESULT_MISSING"
        assert missing["outcome"] == "failed"
    else:
        assert "SIM_RESULT_MISSING" in captured.err


def test_placed_sim_rejects_failed_outcome_even_with_exit_zero(monkeypatch, capsys):
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.integrations import runner, sim_adapter
    from mindie_agent.integrations.api import IntegrationOutcome

    worker = _process("-m", "mindie_agent.sim", "catalog", "--hardware", "--format", "json")
    assert worker.exit_code == 0
    actual = json.loads(worker.stdout)
    monkeypatch.setattr(runner, "run_typed", lambda *_: IntegrationOutcome(OutcomeState.FAILED, 0, actual))
    code = sim_adapter.run_placed_cli(
        ("catalog", "--hardware"), "worker.example", force_local=False, as_json=True,
    )
    assert code != 0
    result = json.loads(capsys.readouterr().out)
    assert result["error_code"] == "SIM_EXECUTION_FAILED" and result["outcome"] == "failed"


@pytest.mark.parametrize(
    ("worker_outcome", "document", "expected_error"),
    [
        ("succeeded", None, "FABRIC_PROBE_RESULT_MISSING"),
        ("succeeded", {"schema": "mindie-fabric-probe-plan/3", "status": "admitted"}, "FABRIC_PROBE_RESULT_MISSING"),
        ("failed", {"schema": "mindie-fabric-probe-plan/3", "status": "admitted"}, "FABRIC_PROBE_FAILED"),
    ],
)
def test_remote_fabric_probe_checks_typed_outcome_and_result(
    worker_outcome, document, expected_error, monkeypatch,
):
    from io import StringIO

    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.integrations import profiler_adapter, runner
    from mindie_agent.integrations.api import IntegrationOutcome

    calls = []

    def remote_boundary(request, target, _budget):
        calls.append((request.engine, request.argv[0], target.host, target.tier))
        return IntegrationOutcome(OutcomeState(worker_outcome), 0, document)

    monkeypatch.setattr(runner, "run_typed", remote_boundary)
    output = StringIO()
    result = profiler_adapter.run_remote_fabric_probe(
        ("--world-size", "2"), "worker.example", 10, as_json=True, stdout=output,
    )
    assert result != 0
    assert calls == [("profiler", "fabric-probe", "worker.example", "T3")]
    response = json.loads(output.getvalue())
    assert response["error_code"] == expected_error
    assert response["outcome"] == "failed"


def test_visible_count_and_hccl_launcher_fail_if_runtime_is_broken(tmp_path, monkeypatch):
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.integrations.profiler_adapter import (
        detect_visible_npu_count,
        launch_single_host_hccl_probe,
    )

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,2")
    assert detect_visible_npu_count() == 2
    for invalid in ("0,0", "0,wrong", "0,,2", ""):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", invalid)
        with pytest.raises(MindieCoreError) as exc:
            detect_visible_npu_count()
        assert exc.value.error_code == "NPU_DEVICE_COUNT_UNAVAILABLE"

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    torch = tmp_path / "torch"
    launcher = torch / "distributed"
    launcher.mkdir(parents=True)
    (torch / "__init__.py").write_text("from types import SimpleNamespace\nnpu = SimpleNamespace()\n", encoding="utf-8")
    (launcher / "__init__.py").touch()
    (launcher / "run.py").touch()
    (tmp_path / "torch_npu.py").write_text("raise ImportError('fixture runtime unavailable')\n", encoding="utf-8")
    with pytest.raises(MindieCoreError) as exc:
        detect_visible_npu_count()
    assert exc.value.error_code == "NPU_DEVICE_COUNT_UNAVAILABLE"

    raw_prefix = tmp_path / "samples"
    probe = tmp_path / "probe.py"
    probe.write_text("from pathlib import Path\nPath(__file__).with_suffix('.started').touch()\n", encoding="utf-8")
    with pytest.raises(MindieCoreError) as exc:
        launch_single_host_hccl_probe(
            script_path=probe, samples_prefix=raw_prefix, abort_file=tmp_path / "abort",
            world_size=2, budget_s=8, cancel_token=None,
        )
    assert exc.value.error_code == "HCCL_RANK_LAUNCHER_UNAVAILABLE"
    assert not probe.with_suffix(".started").exists()
    assert not list(tmp_path.glob("samples*"))

    (tmp_path / "torch_npu.py").write_text("from torch import npu\nnpu.device_count = lambda: -1\n", encoding="utf-8")
    with pytest.raises(MindieCoreError) as exc:
        detect_visible_npu_count()
    assert exc.value.error_code == "NPU_DEVICE_COUNT_UNAVAILABLE"
    (tmp_path / "torch_npu.py").write_text("from torch import npu\nnpu.device_count = lambda: 3\n", encoding="utf-8")
    assert detect_visible_npu_count() == 3


def test_profiling_window_selection_agrees_for_real_local_and_remote_analysis(tmp_path):
    import shlex

    from mindie_agent.integrations.profile_analysis import run_inplace_profile_analysis
    from mindie_agent.integrations.profiler_adapter import analyze_trace_for_calibration
    from mindie_agent.offload.executor import RemoteExecResult
    from mindie_agent.offload.router import RemoteHostCandidate
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    capture = tmp_path / "kernel_details.csv"
    capture.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        "RmsNorm,RmsNorm,AI_VECTOR_CORE,5,10,1,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ProfilerUsageError):
        analyze_trace_for_calibration(capture, timeout_s=10)
    calibration = analyze_trace_for_calibration(capture, timeout_s=10, selection="full_range")
    assert calibration["calibration_window_selection"] == "full_range"
    assert calibration["window_accounting"][0]["event_count"] == 1

    commands = []

    def run_remote_worker(_host, command, _cwd, _timeout):
        tokens = shlex.split(command)
        args = tokens[tokens.index("-m"):]
        commands.append(args)
        result = _process(*args)
        return RemoteExecResult(
            result.exit_code == 0, result.exit_code, result.stdout.decode(), result.stderr.decode(),
        )

    host = "worker.example"
    remote = {
        "host": host, "machines": [RemoteHostCandidate(host, host, cpu_cores=64, ram_gib=128)],
        "remote_runner": run_remote_worker,
    }
    assert run_inplace_profile_analysis(capture)["ok"] is False
    assert run_inplace_profile_analysis(capture, **remote)["ok"] is False
    assert "--auto-step" in commands[-1] and "--auto-step-fallback" not in commands[-1]
    local = run_inplace_profile_analysis(capture, full_range=True)
    placed = run_inplace_profile_analysis(capture, full_range=True, **remote)
    assert local["ok"] is placed["ok"] is True
    assert local["explicit_window"] == placed["explicit_window"] == "--full-range"
    assert local["decomposition"] == placed["decomposition"]
    assert "--auto-step" not in commands[-1] and "--full-range" in commands[-1]
    conflicting = run_inplace_profile_analysis(capture, auto_step=True, full_range=True, **remote)
    assert conflicting["error_code"] == "INPLACE_ANALYSIS_USAGE_ERROR"
    assert len(commands) == 2


def test_sim_advisor_preserves_only_declared_solver_provenance(tmp_path):
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.integrations import sim_adapter

    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 1024, "intermediate_size": 2816,
        "num_hidden_layers": 1, "num_attention_heads": 8, "num_key_value_heads": 4,
        "vocab_size": 32000, "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    options = {
        "sku": "Ascend910_9362", "num_devices": 1, "layers": 1, "prompt_tokens": 64, "output_tokens": 4,
        "tpot_slo_ms": 1000.0, "pinned_parallel": {"tp": 1, "dp": 1, "ep": 1, "pp": 1},
        "max_sequences_per_dp": 4, "granted_workers": 1, "render_launch": False,
    }
    ranking = sim_adapter.rank_sim_advisor_strategies("qwen3-8b", **options)
    assert ranking["provenance"] == "sim-builtin-baseline"
    assert ranking["solve"]["feasible"] is True
    actual = ranking["solve"]
    assert sim_adapter._honest_solve_provenance(actual) == "sim-builtin-baseline"
    damaged = dict(actual)
    damaged.pop("provenance")
    with pytest.raises(MindieCoreError) as exc:
        sim_adapter._honest_solve_provenance(damaged)
    assert exc.value.error_code == "SIM_SOLVE_PROVENANCE_INVALID"

    damaged.update(provenance="user-calibrated-bundle", calibration_overlay={"applied": False})
    with pytest.raises(MindieCoreError) as exc:
        sim_adapter._honest_solve_provenance(damaged)
    assert exc.value.error_code == "SIM_SOLVE_PROVENANCE_INVALID"

    with pytest.raises(MindieCoreError) as exc:
        sim_adapter.solve_sim_deployment({
            "model_id": "custom:fixture",
            "sim_config_projection": {"layers": 1},
        }, sku="Ascend910_9362")
    assert exc.value.error_code == "SIM_RESOLVED_MODEL_INPUT_UNSUPPORTED"


def test_sim_ceiling_refuses_opposite_or_unavailable_phase_plan():
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.integrations import sim_adapter

    with pytest.raises(MindieCoreError) as exc:
        sim_adapter.run_sim_model_ceiling(
            "qwen3-32b", sku="Ascend910_9362", deployment_mode="pd_decode",
            efficiency_kwargs={"phase": "prefill"},
        )
    assert exc.value.error_code == "SIM_CEILING_PHASE_PLAN_CONFLICT"

    with pytest.raises(MindieCoreError) as exc:
        sim_adapter.run_sim_model_ceiling(
            "qwen3-32b", sku="Ascend910_9362", deployment_mode="pd_prefill",
            efficiency_kwargs={"phase": "decode"},
        )
    assert exc.value.error_code == "SIM_CEILING_PHASE_PLAN_CONFLICT"


def test_remote_fabric_adapter_renders_only_a_matching_worker_schema(monkeypatch):
    from io import StringIO

    from mindie_agent.integrations import profiler_adapter, runner
    from mindie_agent.integrations.api import IntegrationOutcome

    command = ("--world-size", "2", "--ranks-per-node", "2", "--nodes", "1")
    worker = _process("-m", "mindie_agent.profiler", "fabric-probe", *command)
    assert worker.exit_code == 0, worker.stderr
    document = json.loads(worker.stdout)
    monkeypatch.setattr(runner, "run_typed", lambda *_: IntegrationOutcome(
        worker.outcome, worker.exit_code, document,
    ))

    output = StringIO()
    assert profiler_adapter.run_remote_fabric_probe(
        command, "worker.example", 10, as_json=True, stdout=output,
    ) == 0
    receipt = json.loads(output.getvalue())
    assert receipt["payload"]["plan_id"] == document["plan_id"]
    assert receipt["payload"]["world_size"] == 2

    output = StringIO()
    assert profiler_adapter.run_remote_fabric_probe(
        (*command, "--samples", "samples.jsonl"), "worker.example", 10, as_json=True, stdout=output,
    ) != 0
    assert json.loads(output.getvalue())["error_code"] == "FABRIC_PROBE_RESULT_MISSING"
