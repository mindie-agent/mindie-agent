# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for archived Ascend faults and debugger artifacts."""

from __future__ import annotations

import hashlib
import json
import struct
import tarfile
from collections import namedtuple
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.debugger.capsule import load_capsule, save_capsule, verify_capsule_checksums
from mindie_agent.debugger.error_codes import decode_cann_error_code
from mindie_agent.debugger.storage_graph import ArchivedTensor
from mindie_agent.debugger.triage import triage_stream
from mindie_agent.debugger.watch_ring import WatchRingBuffer
from tests.debugger import import_cpu_torch

pytestmark = pytest.mark.tier0


def _json_file(directory: Path, name: str, payload: object) -> Path:
    path = directory / name
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return path


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _command(capsys: pytest.CaptureFixture[str], *args: str, exit_code: int = 0):
    assert main(["dbg", *args, "--json"]) == exit_code
    captured = capsys.readouterr()
    assert not captured.err
    return json.loads(captured.out, parse_constant=_reject_nonfinite)


@pytest.mark.parametrize(
    ("code", "symbol"),
    [
        ("161001", "ACLNN_ERR_PARAM_NULLPTR"),
        ("207001", "ACL_ERROR_RT_MEMORY_ALLOCATION"),
        ("207008", "ACL_ERROR_RT_NO_STREAM_RESOURCE"),
        ("507009", "ACL_ERROR_RT_TASK_TYPE_NOT_SUPPORT"),
        ("507011", "ACL_ERROR_RT_MODEL_EXECUTE"),
        ("507015", "ACL_ERROR_RT_AICORE_EXCEPTION"),
        ("507018", "ACL_ERROR_RT_AICPU_EXCEPTION"),
        ("507899", "ACL_ERROR_RT_DRV_INTERNAL_ERROR"),
        ("507903", "ACL_ERROR_RT_STREAM_CAPTURE_INVALIDATED"),
        ("EL0009", "Insufficient_Stream_Resources"),
    ],
)
def test_cann_definitions_have_versioned_sources(code: str, symbol: str) -> None:
    decoded = decode_cann_error_code(code)
    assert decoded.symbol == symbol
    assert decoded.documented and decoded.source_version and decoded.source_url
    assert "HCCL" not in decoded.subsystem
    report = triage_stream([f"[ERROR] {code}"])
    assert report.root_cause_code == code
    assert report.next_actions[0] == decoded.next_actions[0]


@pytest.mark.parametrize("header", [
    "[ERROR] RUNTIME(207008,python):2026-12-03-02:50:00.123.456 [task.cc:525]18247",
    "[ERROR] RUNTIME(18247,python):2026-12-03-02:50:00.123.456 [task.cc:525]207008",
    "RUNTIME(207008,python):2026-12-03-02:50:00.123.456 [task.cc:525]18247",
    "RUNTIME-CORE(207008,python):2026-12-03-02:50:00.123.456 [task.cc:525]18247",
])
def test_triage_excludes_plog_ids_from_fault_code_candidates(header: str) -> None:
    report = triage_stream([
        f"{header} PrintErrorInfo: AICore execution failed, device_id=0, "
        "stream_id=38, task_id=901, retCode=507015, kernel_name=FusedMatMul_12.",
    ])
    assert (report.root_cause_category, report.root_cause_code) == ("aicore_exception", "507015")
    assert report.next_actions[0] == (
        "Inspect the failing operator and task for localized memory-transfer or compute evidence."
    )


@pytest.mark.parametrize("field", ["pid=", "pid ", "ppid=", "process-id ", "tid=", "thread_id="])
def test_triage_excludes_process_and_thread_ids_from_fault_codes(field: str) -> None:
    line = f"[ERROR] {field}207008 worker disconnected unexpectedly"
    report = triage_stream([line])
    assert (report.root_cause_category, report.root_cause_code) == ("unclassified_error", None)
    assert report.top_events[0].summary == line
    assert report.next_actions == ("Inspect the original traceback and earlier events on the same rank.",)
    coded = triage_stream([f"{line} retCode=507015 rank_id=0"])
    assert (coded.root_cause_category, coded.root_cause_code, coded.root_cause_rank) == (
        "aicore_exception", "507015", 0,
    )


@pytest.mark.parametrize("suffix", ["failed to start", "startup timeout"])
def test_triage_and_decoder_recognize_hccp_startup_error(suffix: str) -> None:
    report = triage_stream([
        "[ERROR] HCCL(18201,python):2026-12-03-02:50:30.123.456 [hccp.cc:842]18247 "
        f"HcclCommInitRootInfo: EJ0001: The device HCCP process {suffix}, rank_id=0, device_id=0.",
    ])
    decoded = decode_cann_error_code("EJ0001")
    assert (decoded.recognized, decoded.documented, decoded.subsystem) == (True, True, "HCCL/Initialization")
    assert decoded.summary == "The device's HCCP process failed to start."
    assert (report.root_cause_category, report.root_cause_code, report.root_cause_rank) == (
        "hccl_transport_or_init_error", "EJ0001", 0,
    )
    assert report.next_actions[0] == decoded.next_actions[0] == (
        "Export the device logs with msnpureport and inspect the first HCCP error on the failing device."
    )


def test_triage_rank_zero_device_memory_exhaustion() -> None:
    report = triage_stream([
        "[rank0]: Traceback (most recent call last):",
        "[rank0]: RuntimeError: NPU device memory exhausted while allocating 1 GiB",
    ])
    assert (report.root_cause_category, report.root_cause_rank, report.root_cause_code) == ("hbm_oom", 0, None)
    assert report.top_events[0].line_number == 2
    assert report.next_actions[1].endswith("and lower batch/KV cache allocation.")


@pytest.mark.parametrize("device", ["CPU device", "host-device"])
def test_triage_rank_zero_host_memory_exhaustion(device: str) -> None:
    line = f"[rank0]: RuntimeError: {device} memory exhausted while allocating 1 GiB"
    report = triage_stream([line])
    assert (report.root_cause_category, report.root_cause_rank, report.root_cause_code) == (
        "host_oom", 0, None,
    )
    assert report.top_events[0].summary == f"[rank_id: 0] {line}"
    assert report.next_actions[0] == "Inspect kernel OOM logs, process RSS, and cgroup memory limits."


def test_triage_prioritizes_root_operation_and_groups_same_task() -> None:
    report = triage_stream([
        "2026-04-01-12:00:00.335.810 [rank0] [ERROR] EZ9999 507011 Model execute failed",
        "2026-04-01-12:00:00.335.888 [rank0] [ERROR] AICore exception task_id=17 stream_id=3 op=PagedAttention",
        "2026-04-01-12:00:00.335.890 [rank0] [ERROR] Vector core error task_id=17 stream_id=3 507015",
        "2026-04-01-12:00:00.335.895 [rank0] MTE2 detail task_id=17 stream_id=3",
        "2026-04-01-12:00:00.335.900 [rank1] [ERROR] AICore exception task_id=17 stream_id=3 MTE3",
        "2026-04-01-12:00:00.336.100 [rank0] [ERROR] AICore exception task_id=18 stream_id=3 CUBE",
        "2026-04-01-12:00:00.337.000 [rank1] [ERROR] EL0004 HCCL notify wait timeout",
    ])
    assert report.root_cause_rank == 0
    assert report.root_cause_timestamp == "2026-04-01T12:00:00.335888"
    assert report.root_cause_code == "507015"
    primary = report.top_events[0]
    assert "PagedAttention" in primary.summary
    assert primary.aicore_subunit == "VEC/MTE2"
    assert len([e for e in report.top_events if e.category == "aicore_exception"]) == 3
    assert {e.error_code for e in report.top_events} >= {"507015", "507011", "EL0004"}
    assert any("EL0004" in line for line in report.cascading_timeout_lines)


def test_triage_preserves_allocation_and_capture_context() -> None:
    memory = triage_stream([
        "[rank0] [ERROR] rtMalloc failed, code=207001, requested=3221225472, free=2048",
    ])
    assert memory.root_cause_category == "hbm_oom"
    assert "requested=3221225472" in memory.top_events[0].context_excerpt[0]
    stream = triage_stream([
        "[rank0] [ERROR] Model execute failed",
        "[rank0] [ERROR] AclmdlRICaptureBegin failed: 207008 Insufficient_Stream_Resources(EL0009)",
    ])
    assert stream.root_cause_category == "stream_resource_exhaustion"
    assert "EL0009" in stream.top_events[0].context_excerpt[-1]
    capture = triage_stream([
        "[rank0] [ERROR] 507903 Capture invalidated",
        "[rank0] [ERROR] 507009 Task type not supported, op=MlaProlog",
    ])
    assert [event.error_code for event in capture.top_events] == ["507009", "507903"]


def test_triage_distinguishes_positive_nan_telemetry_from_healthy_shutdown() -> None:
    healthy = "[rank0] [INFO] EngineCore shutdown complete, tokens=[4,19,7], attn_nan=0"
    assert triage_stream([healthy]).status == "no_fault_found"
    report = triage_stream([healthy, "[rank0] [INFO] runtime_guard: attn_nan=32768"])
    assert report.root_cause_category == "numerical_nan_inf_or_determinism_drift"
    assert report.root_cause_rank == 0
    unknown = triage_stream(["[rank0] [ERROR] worker receipt could not be collected"])
    assert unknown.top_events[0].severity == "error"
    assert unknown.top_events[0].category == "unclassified_error"


def test_public_debugger_help_lists_real_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dbg", "--help"]) == 0
    help_text = capsys.readouterr().out
    for command in ("precision", "compare-traces", "aclgraph", "capsule", "memory", "watchpoint"):
        assert command in help_text
    assert main(["dbg", "aclgraph", "--help"]) == 0
    assert "guard" in capsys.readouterr().out
    assert main(["dbg", "capsule", "--help"]) == 0
    assert "redact" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["precision", "compare-traces"])
def test_cli_tensor_comparison_reports_dtype_shape_and_gate(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = _json_file(tmp_path, "base.json", {"dtype": "bfloat16", "values": [[1, 2], [3, 4]]})
    target = _json_file(tmp_path, "target.json", {"dtype": "float32", "values": [[1, 2], [3, 4.5]]})
    report_path = tmp_path / "result.json"
    envelope = _command(
        capsys, command, str(baseline), str(target), "--fail-on-divergence", "--output", str(report_path),
        exit_code=4,
    )
    assert envelope["error_code"] == "NUMERICAL_DIVERGENCE"
    payload = envelope["payload"]
    assert payload == json.loads(report_path.read_text(encoding="utf-8"))
    diff, = payload["diffs"]
    assert (diff["baseline_dtype"], diff["target_dtype"]) == ("bfloat16", "float32")
    assert diff["max_delta"] == pytest.approx(0.5)
    assert diff["baseline_shape"] == diff["target_shape"] == [2, 2]

    target = _json_file(tmp_path, "rank1.json", {"dtype": "float32", "values": [1, 2, 3, 4]})
    shape, = _command(capsys, command, str(baseline), str(target))["payload"]["diffs"]
    assert shape["numeric_issue"] == "shape_or_dtype_mismatch" and shape["target_shape"] == [4]
    assert all(shape[key] is None for key in ("max_delta", "median_delta", "rel_l2_err", "cosine_sim"))


@pytest.mark.parametrize("flag,value", [("--atol", "nan"), ("--rtol", "inf"), ("--atol", "-0.1")])
def test_cli_requires_finite_nonnegative_tolerances(
    flag: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    data = _json_file(tmp_path, "data.json", {"values": [1]})
    result = _command(capsys, "precision", str(data), str(data), flag, value, exit_code=2)
    assert "finite and non-negative" in result["message"]


def _write_numpy(path: Path, descr: str, shape: tuple[int, ...], data: bytes) -> None:
    header = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}}}\n".encode()
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data)


def test_precision_reads_safetensors_and_numpy_with_exact_integer_deltas(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    raw = struct.pack("<Q", 2**63 + 11)
    header = b'{"router":{"dtype":"U64","shape":[1],"data_offsets":[0,8]}}'
    baseline = tmp_path / "router.safetensors"
    baseline.write_bytes(struct.pack("<Q", len(header)) + header + raw)
    target = tmp_path / "router.npy"
    _write_numpy(target, ">u8", (1,), struct.pack(">Q", 2**63 + 12))
    result = _command(capsys, "precision", str(baseline), str(target), "--atol", "0", "--rtol", "0")
    diff, = result["payload"]["diffs"]
    assert diff["baseline_dtype"] == diff["target_dtype"] == "uint64"
    assert diff["max_delta"] == 1 and diff["numeric_issue"] == "value_diverged"


def test_compare_traces_reports_nonfinite_unused_slots_without_diverging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = _json_file(tmp_path, "base.json", {
        "dtype": "float32", "shape": [2, 2], "values": [1, 2, 3, 4], "valid_length": 3,
    })
    target = _json_file(tmp_path, "target.json", {
        "dtype": "float32", "shape": [2, 2], "values": [1, 2, 3, "NaN"], "valid_length": 3,
    })
    report = _command(capsys, "compare-traces", str(baseline), str(target))["payload"]
    assert report["status"] == "ok"
    diff, = report["diffs"]
    assert diff["unused_slot_status"] == "nonfinite_pollution"
    assert diff["nonfinite_mismatch_count"] == 0


def test_capsule_cli_redacts_nested_metadata_and_reseals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = _json_file(tmp_path, "base.json", {"router": {"dtype": "bfloat16", "values": [1, 2]}})
    target = _json_file(tmp_path, "target.json", {"router": {"dtype": "float32", "values": [2, 4]}})
    test_address = ".".join(map(str, (10, 81, 2, 9)))
    metadata = _json_file(tmp_path, "metadata.json", {
        "nested": [{"password": "temporary-secret-sentinel",
                    "source": "loading /home/alice/private-project/model",
                    "caller": "audit-person@example.org",
                    "notes": "connected to audit.private.example",
                    "address": test_address}],
    })
    capsule = tmp_path / "capture.tar"
    _command(capsys, "capsule", "create", str(baseline), "--post", str(target), "--metadata", str(metadata),
             "--output", str(capsule))
    redacted = tmp_path / "redacted"
    _command(capsys, "capsule", "redact", str(capsule), "--output", str(redacted))
    before, after = load_capsule(capsule), load_capsule(redacted)
    assert list(before.pre_blocks.values()) == list(after.pre_blocks.values())
    assert list(before.post_blocks.values()) == list(after.post_blocks.values())
    members = verify_capsule_checksums(redacted)
    assert members["manifest.json"] == hashlib.sha256((redacted / "manifest.json").read_bytes()).hexdigest()
    for name in members:
        data = (redacted / name).read_bytes()
        assert all(token not in data for token in (
            b"temporary-secret-sentinel", b"private-project", test_address.encode(),
            b"audit-person@example.org", b"audit.private.example",
        ))
    with tarfile.open(capsule) as archive:
        assert all(not member.uname and not member.gname for member in archive.getmembers())
        manifest = archive.extractfile("manifest.json")
        assert manifest is not None
        assert b"audit-person@example.org" not in manifest.read()

    selected = ("--baseline-member", "$.tensors.router", "--target-member", "$.tensors.router")
    same = _command(capsys, "compare-traces", str(capsule), str(redacted), *selected)
    assert same["payload"]["status"] == "ok"
    changed = _command(capsys, "precision", str(redacted), str(redacted), *selected, "--target-phase", "post")
    assert changed["payload"]["diffs"][0]["target_dtype"] == "float32"
    manifest = redacted / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    rejected = tmp_path / "rejected"
    err = _command(capsys, "capsule", "redact", str(redacted), "--output", str(rejected), exit_code=2)
    assert "SHA-256 mismatch" in err["message"]
    assert not rejected.exists()


def test_redact_scrubs_auxiliary_data_without_touching_tensor_encoding(tmp_path: Path) -> None:
    from mindie_agent.debugger.capsule import redact_capsule

    payload = bytes.fromhex("0100c07f000080ff")
    tensor = ArchivedTensor("float32", (2,), payload)
    capsule, output = tmp_path / "capture", tmp_path / "redacted"
    metadata = namedtuple("Metadata", "password label")("temporary-secret-sentinel", "example")
    save_capsule(capsule, {"bytes": b"opaque" * 17000, "tensor": tensor, "metadata": metadata}, compression="none")
    manifest = redact_capsule(capsule, output)
    loaded = load_capsule(output)
    assert loaded.pre_tree["bytes"] == b""
    assert loaded.pre_tree["metadata"].label == "example"
    assert "temporary-secret-sentinel" not in manifest.pre_tree_json
    assert list(loaded.pre_blocks.values()) == [payload]
    assert len(loaded.verified_files) == 2
    assert manifest.pre_storage_index[0].sha256 == hashlib.sha256(payload).hexdigest()


def test_redacted_capsule_tar_scrubs_absolute_paths_from_both_trees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = (
        "/srv/private/deploy/config.json", "/opt/private/operator.so", "/var/log/private.log",
        "/data/Private Models/Model SilverCedar_Deployment.safetensors", "/mnt/private/worker",
        "/home/" "private/conf", "/Users/" "private/trace", "/arbitrary-root/worker.log",
        r"D:\Private Models\Model SecretVertex_Inventory.xlsx", r"\\share\private\CobaltHarbor_Cost.csv",
        "/srv/team:42/private/model", "/srv/team: private/model.bin",
    )
    colon_paths = (
        ("/srv/Private Folder/Plan SilverCedar_Deployment.safetensors", ": permission denied"),
        ("/srv/Private Folder/Plan SilverCedar_Deployment.safetensors", ":42"),
        (r"C:\Private Folder\Plan SecretVertex_Inventory.xlsx", ": locked"),
        (r"\\private-share\Team Folder\Plan CobaltHarbor_Cost.csv", ": denied"),
    )
    network = ("10." "23.45.67", "192.168." "71.23", "fd00:" ":1234", "worker-17." "internal")
    ipv4_a, ipv4_b, ipv6, host = network
    public_url = "https://example.org/docs"
    message = "\n".join((
        *paths, *(f"{path}{suffix}" for path, suffix in colon_paths), f"{ipv4_a}.", f"{ipv4_b}...", ipv6, host,
        public_url,
    ))
    raw, clean = tmp_path / "raw.tar", tmp_path / "redacted.tar"
    save_capsule(raw, {"log": message}, post_tree={"metadata": {"path": message}}, compression="none")
    _command(capsys, "capsule", "redact", str(raw), str(clean))
    with tarfile.open(clean) as archive:
        manifest_bytes = archive.extractfile(archive.getmember("manifest.json")).read()
    manifest = json.loads(manifest_bytes)
    for field in ("pre_tree_json", "post_tree_json"):
        tree = manifest[field]
        assert tree.count("[REDACTED:PATH]") == len(paths) + len(colon_paths)
        assert all(f"[REDACTED:PATH]{suffix}" in tree for _, suffix in colon_paths)
        assert tree.count("[REDACTED:PRIVATE_IP]") == 2
        assert tree.count("[REDACTED:PRIVATE_IPV6]") == 1
        assert tree.count("[REDACTED:INTERNAL_HOST]") == 1
        assert tree.count(public_url) == 1
        assert all(marker not in tree for marker in (
            "/srv/", "/opt/", "/var/", "/data/", "/mnt/", "/home/", "/Users/", "/arbitrary-root/",
            "SilverCedar_Deployment.safetensors", "SecretVertex_Inventory.xlsx", "CobaltHarbor_Cost.csv",
            *network,
        ))
    assert len(load_capsule(clean).verified_files) == 2


def _storage(ptr: int = 4096, allocation: str | None = "allocation-1", digest: str = "0") -> dict:
    return {"scope": "process-run-17", "tensors": [
        {"name": "state", "device": "npu:0", "data_ptr": ptr, "nbytes": 32,
         "allocation_id": allocation, "sha256": digest * 64},
    ]}


def test_memory_and_watchpoint_require_actual_storage_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    source = _storage()
    source["tensors"].append({**source["tensors"][0], "name": "alias"})
    before = _json_file(tmp_path, "before.json", source)
    after = _json_file(tmp_path, "after.json", _storage(digest="1"))
    inventory = _command(capsys, "memory", str(before), str(after))["payload"]
    assert inventory["before"] == {"tensors": 2, "storages": 1, "observed_bytes": 32,
                                   "alias_groups": [["state", "alias"]]}
    one = _command(capsys, "watchpoint", str(before), "--name", "state")["payload"]
    assert one == [{"name": "state", "status": "unavailable", "bytes_changed": None}]
    paired = _command(capsys, "watchpoint", str(before), str(after), "--name", "state")["payload"]
    assert paired == [{"name": "state", "status": "same_storage_bytes_changed", "bytes_changed": True}]
    other = _json_file(tmp_path, "other.json", _storage(ptr=8192))
    rebound = _command(capsys, "watchpoint", str(before), str(other), "--name", "state")["payload"]
    assert rebound[0]["status"] == "rebound_storage"
    unconfirmed = _json_file(tmp_path, "unconfirmed.json", _storage(allocation=None, digest="1"))
    uncertain = _command(capsys, "watchpoint", str(before), str(unconfirmed), "--name", "state")["payload"]
    assert uncertain[0]["status"] == "unavailable"


def test_graph_guard_and_replay_report_only_observed_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    operations = _json_file(tmp_path, "operations.json", {"operations": [
        {"op": "item"},
        {"op": "to", "source_device": "npu:0", "target_device": "cpu"},
        {"op": "cpu"},
        {"op": "nonzero", "capture": False},
    ]})
    guard = _command(capsys, "aclgraph", "guard", str(operations))["payload"]
    assert guard["status"] == "capture_hazard"
    assert guard["operations_checked"] == 2 and guard["unevaluated_transfers"] == 1
    assert {v["kind"] for v in guard["violations"]} == {"item", "d2h_to_cpu_transfer"}
    replay = _json_file(tmp_path, "events.json", {"traceEvents": [
        {"name": "aclmdlRIExecuteAsync", "ph": "X", "ts": 30, "graph_id": "g", "storage": _storage()},
        {"name": "aclmdlRICaptureEnd", "ph": "X", "ts": 10, "graph_id": "g", "storage": _storage()},
        {"name": "aclmdlRIExecuteAsync", "ph": "X", "ts": 40, "graph_id": "missing-capture"},
        {"name": "aclmdlRIExecuteAsync", "ph": "E", "ts": 45, "graph_id": "g"},
    ]})
    report = _command(capsys, "aclgraph", "replay", str(replay))["payload"]
    assert (report["records_scanned"], report["captures_observed"], report["replays_observed"]) == (4, 1, 2)
    assert report["replays_with_pointer_evidence"] == 1 and report["pointer_stable"] is None
    assert [event["timestamp"] for event in report["sequence"]] == [10, 30, 40]
    assert [event["pointer_stable"] for event in report["sequence"]] == [None, True, None]


def test_watch_ring_all_nan_exports_strict_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    ring = WatchRingBuffer(capacity=3)
    ring.watch(torch.full((32768,), float("nan"), dtype=torch.bfloat16), name="attention", step=0)
    ring.watch(torch.tensor([float("nan"), 0.0]), name="finite-zero", step=1)
    ring.watch(torch.zeros(2), name="masked", step=2, valid_length=0)
    output = tmp_path / "watch.json"
    snapshot = ring.export_json(output)
    records = json.loads(output.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)["records"]
    first, second, third = records
    assert first["nan_count"] == 32768 and first["finite_count"] == 0
    assert snapshot.records[0].l2_norm is None
    for key in ("min_val", "max_val", "abs_max", "l2_norm", "argmax"):
        assert first[key] is None and third[key] is None
    assert second["argmax"] == 1 and second["l2_norm"] == 0.0


def test_precision_selects_strided_capsule_member_without_decoding_other_dtypes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    backing = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    selected = backing[1:4:2, 1:6:2]
    target = _json_file(tmp_path, "reference.json", {"dtype": "float32", "values": selected.tolist()})
    source = tmp_path / "capsule"
    save_capsule(
        source, {"view": selected, "other": torch.tensor([1j], dtype=torch.complex64)}, compression="none",
    )
    result = _command(capsys, "precision", str(source), str(target), "--baseline-member", "$.view")
    diff, = result["payload"]["diffs"]
    assert diff["baseline_shape"] == [2, 3]
    assert diff["max_delta"] == 0 and diff["status"] == "ok"


def test_static_tensor_cannot_prove_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base, target = tmp_path / "base.npy", tmp_path / "target.npy"
    _write_numpy(base, "<f4", (1,), struct.pack("<f", 1))
    _write_numpy(target, "<f4", (1,), struct.pack("<f", 2))
    inventory = _command(capsys, "memory", str(base))["payload"]
    assert inventory["storage_identity"] is None
    assert inventory["before"] == [{"name": "$", "dtype": "float32", "shape": [1], "logical_bytes": 4}]
    one, = _command(capsys, "watchpoint", str(base))["payload"]
    both, = _command(capsys, "watchpoint", str(base), str(target))["payload"]
    assert one == {"name": "$", "status": "unavailable", "bytes_changed": None}
    assert both == {"name": "$", "status": "unavailable", "bytes_changed": True}


def test_graph_launch_and_kernel_rows_show_distinct_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    config = _json_file(tmp_path, "capture_meta.json", {
        "env": {"ASCEND_LAUNCH_BLOCKING": "1"},
        "serve_argv": ["serve", "--compilation-config", json.dumps({
            "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 4, 8],
        })],
    })
    guard = _command(capsys, "aclgraph", "guard", str(config))["payload"]
    assert guard["operations_checked"] == 0
    assert guard["violations"][0]["kind"] == "launch_blocking"

    kernel_csv = tmp_path / "kernel_details_rank0.csv"
    kernel_csv.write_text("Name,Task ID,Stream ID\nMatMul,1,3\nCast,2,3\n", encoding="utf-8")
    replay = _command(capsys, "aclgraph", "replay", str(config), str(kernel_csv))["payload"]
    assert replay["source_kind"] == "kernel_csv" and replay["records_scanned"] == 2
    assert replay["status"] == "insufficient_evidence" and replay["pointer_stable"] is None
    assert replay["sequence"] == [] and replay["launch"]["capture_sizes"] == [1, 4, 8]


def test_capsule_cli_captures_and_redacts_utf8_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "trace.log"
    log.write_text("[ERROR] loading /home/alice/project-sentinel/model\n", encoding="utf-8")
    source, output = tmp_path / "source.tar", tmp_path / "public.tar"
    _command(capsys, "capsule", "create", "--file", str(log), "--output", str(source))
    _command(capsys, "capsule", "redact", str(source), str(output))
    assert "project-sentinel" not in load_capsule(source).pre_tree["log"]
    assert "project-sentinel" not in load_capsule(output).pre_tree["log"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_capsule_redacts_path_metadata_keys_values_and_preserves_log_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], newline: str,
) -> None:
    model = "/srv/team-a/model.bin"
    config = r"D:\\Users\\alice\\private-team\\config.json"
    mask = "[REDACTED:PATH]"
    paths = {
        "bracketed": "/home/" "alice/[private-tenant-a]/model.bin",
        "parenthesized": "/home/" "alice/project(private-tenant-b)/model.bin",
        "comma": "/home/" "alice/run,private-tenant-c/checkpoint.bin",
        "root-bracketed": "/[private-tenant-d]",
        "windows-native": r"C:\Users\alice\Private Team\private-tenant-e\model.bin",
        "windows-escaped": r"D:\\Users\\bob\\private-team\\private-tenant-f\\model.bin",
        "windows-forward": "E:/uSeRs/tester/Private Team/private-tenant-g/model.bin",
        "windows-mixed": r"F:/Users\testuser\Private Team/private-tenant-h\model.bin",
    }
    values = {**paths, model: "model load failed", config: "config loaded", f"{mask}#2": "existing key"}
    metadata = _json_file(tmp_path, "metadata.json", values)
    log = tmp_path / "trace.log"
    extensionless = model.removesuffix(".bin")
    lines = [
        f"[ERROR] checkpoint={model} retCode=507015 rank_id=0 config={config}",
        *(f"open {path}" for path in paths.values()),
        f"[ERROR] failed loading {extensionless}: ACL error 507015",
        f"open {extensionless}:42",
        f"open ({model})",
        "open /a.bin, /b.bin",
    ]
    log.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    raw, output = tmp_path / "raw.tar", tmp_path / "redacted.tar"
    _command(capsys, "capsule", "create", "--file", str(log), "--metadata", str(metadata),
             "--compression", "none", "--output", str(raw))
    _command(capsys, "capsule", "redact", str(raw), str(output))
    before, after = load_capsule(raw), load_capsule(output)
    assert before.pre_tree == after.pre_tree
    assert after.pre_tree == {
        "log": newline.join([
            f"[ERROR] checkpoint={mask} retCode=507015 rank_id=0 config={mask}",
            *([f"open {mask}"] * len(paths)),
            f"[ERROR] failed loading {mask}: ACL error 507015",
            f"open {mask}:42",
            f"open ({mask})",
            f"open {mask}, {mask}",
        ]) + newline,
        "metadata": {
            **dict.fromkeys(paths, mask), mask: "model load failed",
            f"{mask}#3": "config loaded", f"{mask}#2": "existing key",
        },
    }
    assert set(after.verified_files) == {"manifest.json", after.manifest.pre_blob.file}


def test_triage_groups_device_details_and_later_operator_wrapper() -> None:
    report = triage_stream([
        "[ERROR] RUNTIME PrintCoreInfo: device exception details",
        "  fftsplus aivector error, core id 13",
        "[ERROR] RUNTIME PrintCoreInfo: extended error fields",
        "  errStr: illegal address in MTE instruction",
        "[ERROR] RUNTIME CheckSmmuFault: fault present",
        "[ERROR] Aicore kernel execute failed",
        "  device_id=4 stream_id=12 task_id=269 fault kernel_name=ScatterKernel",
        "# Operator-level error",
        "[ERROR] OP: OpName:[ScatterOp] launch failed with 507015",
    ])
    assert report.root_cause_code == "507015"
    assert report.root_cause_rank is None
    assert report.top_events[0].aicore_subunit == "VEC/MTE"
    assert any("ScatterOp" in line for line in report.top_events[0].context_excerpt)
    assert len([event for event in report.top_events if event.category == "aicore_exception"]) == 1


def test_triage_ranks_mla_parameter_evidence_above_wrapper() -> None:
    report = triage_stream([
        "[rank0]: RuntimeError: EZ9999: inner error",
        "[rank0]: EZ9999: 2025-05-27-06:52:12.455.807 unsupported MLA head ratio 8 [FUNC:CheckMlaAttrs]",
    ])
    assert report.root_cause_category == "operator_input_validation"
    assert report.root_cause_rank == 0
    assert report.root_cause_timestamp == "2025-05-27T06:52:12.455807"
    assert "head ratio" in report.next_actions[0]


def test_triage_cann_plog_bracket_tid_and_public_cli_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Canonical Ascend CANN `[file.cc:line]TID` lines match --tid in API and public CLI."""
    from mindie_agent.cli.workflows import run_dbg_cli
    from mindie_agent.debugger.triage import triage_ascend_plog

    pid = 4242
    proc_root = tmp_path / "proc"
    proc_dir = proc_root / str(pid)
    proc_dir.mkdir(parents=True)
    (proc_dir / "environ").write_bytes(b"HCCL_SOCKET_IFNAME=eth0\0")
    (proc_dir / "maps").write_bytes(b"")
    log_path = tmp_path / "cann_mixed_tid.log"
    log_path.write_text(
        f"[ERROR] RUNTIME({pid},python3):2026-04-01-12:00:00.100.000 [hccl.cc:42]11111 ReportError: EJ0001 hccp init failed\n"
        f"[ERROR] RUNTIME({pid},python3):2026-04-01-12:00:00.200.000 [engine.cc:99]67890 ReportError: 507015 AI Core execution exception\n",
        encoding="utf-8",
    )
    rep = triage_ascend_plog(files=[log_path], pid=pid, tid=67890, proc_root=proc_root)
    assert rep.root_cause_code == "507015"
    assert rep.root_cause_category == "aicore_exception"
    assert rep.proc_audit is not None and rep.proc_audit.pid == pid

    rc = run_dbg_cli(
        ["triage", "--file", str(log_path), "--tid", "67890", "--json"],
        kb_lookup=lambda _terms: ([], None),
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["root_cause_code"] == "507015"
    assert payload["root_cause_category"] == "aicore_exception"
