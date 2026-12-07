# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for debugger triage, precision, and capture reports."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.workflows import run_dbg_cli
from mindie_agent.core.outcome import Deadline, MindieCoreError, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.debugger import triage, watchpoint
from mindie_agent.debugger.aclgraph import (
    ACLGraphAddressTracker,
    ACLGraphCaptureGuard,
    ACLGraphDumper,
)
from mindie_agent.debugger.capsule import (
    CapsuleError,
    CapsuleIntegrityError,
    _capture_rng_and_flags,
    load_capsule,
    save_capsule,
)
from mindie_agent.debugger.cli import cmd_compare_traces, cmd_triage
from mindie_agent.debugger.error_codes import decode_cann_error_code
from mindie_agent.debugger.fp32_reference import run_fp32_reference
from mindie_agent.debugger.lockstep import (
    MAX_REPORT_JSON_BYTES,
    FakeQuantContract,
    JitterAccumulator,
    LockstepDiffer,
    run_with_fake_quant,
)
from mindie_agent.debugger.storage_graph import (
    StorageGraph,
    UnsupportedTensorLayoutError,
    compare_tensors,
)
from mindie_agent.debugger.trace_compare import (
    TraceSizeLimitExceededError,
    compare_traces_json,
    summarize_watch_json,
)
from mindie_agent.debugger.watch_ring import WatchRingBuffer
from tests.debugger import import_cpu_torch, run_remote_script

pytestmark = pytest.mark.tier0
REPO_ROOT = Path(__file__).resolve().parents[2]


def _remote_runner(_target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
    result = run_remote_script(script, payload)
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")
    return json.loads(result.stdout)


@pytest.mark.parametrize("source", ["root", "files"])
def test_remote_triage_reports_unopened_explicit_path(source: str, tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    paths = {"root": missing} if source == "root" else {"files": [missing]}
    with pytest.raises(MindieCoreError, match="No remote log files could be opened") as error:
        triage.triage_ascend_plog(target_spec="remote-npu", remote_runner=_remote_runner, **paths)
    assert error.value.error_code == "NO_FILES_FOUND"
    assert missing.name in str(error.value)
    assert "--file" in (error.value.remediation or "")


@pytest.mark.parametrize(
    ("text", "status", "category", "code"),
    [
        ("HBM memory exhausted", "diagnosed", "hbm_oom", None),
        ("x" * 600 + " 507015 MTE2", "diagnosed", "aicore_exception", "507015"),
        (
            "INFO HCCL_SOCKET_IFNAME=eth0\nINFO ACLGraph capture complete (torch.npu.graph)",
            "no_fault_found",
            None,
            None,
        ),
        (
            "2026-04-01 12:00:00 rank=0 detected NaN\n2026-04-01 12:00:01 rank=1 507011 task wait timeout",
            "diagnosed",
            "numerical_nan_inf_or_determinism_drift",
            None,
        ),
        (
            "2026-04-01 12:00:01 rank=1 207008\n2026-04-01 12:00:00 rank=0 HBM memory exhausted",
            "diagnosed",
            "hbm_oom",
            None,
        ),
    ],
)
def test_remote_triage_signatures_match_local(
    text: str,
    status: str,
    category: str | None,
    code: str | None,
    tmp_path: Path,
) -> None:
    path = tmp_path / "plog.log"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    local = triage.triage_ascend_plog(files=[path])
    remote = triage.triage_ascend_plog(
        target_spec="remote-npu",
        files=[path],
        remote_runner=_remote_runner,
    )
    for report in (local, remote):
        assert (report.status, report.root_cause_category, report.root_cause_code) == (
            status,
            category,
            code,
        )
        if code == "507015":
            assert report.top_events[0].aicore_subunit == "MTE2"
            assert len(report.top_events[0].context_excerpt[-1]) == 512
        if "507011" in text:
            assert report.root_cause_rank == 0
            assert any("507011" in line for line in report.cascading_timeout_lines)


def test_oom_hints_include_model_spec() -> None:
    command = "mindie-agent check checkpoint <model_spec> --per-die-hbm-gb <GB>"
    for actions in (
        triage.triage_ascend_plog(text="HBM memory exhausted").next_actions,
        decode_cann_error_code("EA0000").next_actions,
        decode_cann_error_code("207018").next_actions,
    ):
        assert any(command in action for action in actions)


@pytest.mark.parametrize("source", [["--stdin"], ["--text", "EA0000"]])
@pytest.mark.parametrize(
    "location", [["remote-npu"], ["--file", "/logs/plog"], ["--root", "/logs"]]
)
def test_triage_rejects_conflicting_sources(
    source: list[str],
    location: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cmd_triage([*location, *source, "--json"]) == 2
    message = json.loads(capsys.readouterr().out)["message"]
    assert source[0] in message
    assert (location[0] if location[0].startswith("--") else "positional target") in message


def test_dbg_triage_checks_sources_after_input_defaults(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    defaults = tmp_path / "defaults.json"
    defaults.write_text('{"stdin": true, "files": ["/logs/plog"]}', encoding="utf-8", newline="\n")
    assert run_dbg_cli(["triage", "remote-npu", "--input-file", str(defaults), "--json"]) == 2
    message = json.loads(capsys.readouterr().out)["message"]
    assert all(source in message for source in ("--stdin", "--file", "positional target"))


def test_restore_and_healing_reject_mismatched_storage_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    reference = torch.tensor([10.0, 20.0])
    target = torch.tensor([1.0, 99.0])
    ref_view, tgt_view = reference[1:], target[:1]
    with pytest.raises(UnsupportedTensorLayoutError, match="storage_view_layout_mismatch"):
        StorageGraph.restore_in_place(StorageGraph.capture(ref_view), tgt_view)

    ref_model = torch.nn.Sequential(torch.nn.Identity())
    tgt_model = torch.nn.Sequential(torch.nn.Identity())
    diff = LockstepDiffer(heal=True, bisect_mode="leaf")
    with pytest.raises(UnsupportedTensorLayoutError, match="lockstep_storage_restore_failed"):
        diff.compare(ref_model, tgt_model, lambda model: model(ref_view), tgt_run_fn=lambda model: model(tgt_view))
    assert target.tolist() == [1.0, 99.0]


def test_coarse_to_fine_keeps_block_divergence_when_leaves_match(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)

    class Block(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.leaf = torch.nn.Identity()
            self.value = value

        def forward(self, x: Any) -> Any:
            return self.leaf(x) * self.value

    class Model(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.layers = torch.nn.Sequential(Block(value))

        def forward(self, x: Any) -> Any:
            return self.layers(x)

    report = LockstepDiffer(bisect_mode="coarse_to_fine").compare(
        Model(1.0), Model(8.0), lambda model: model(torch.ones(1)),
    )
    assert report.status == "diverged"
    assert report.bisection_stage == "block"
    assert report.first_divergent_path == "layers.0"


def test_fp32_reference_preserves_aliasing_across_args_and_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    tensor = torch.tensor([1.0, 2.0], dtype=torch.float16)

    def mutate(first: Any, *, second: Any) -> Any:
        assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
        first[0] = 7.0
        return second

    report = run_fp32_reference(
        mutate, (tensor,), {"second": tensor},
        baseline_output=torch.tensor([7.0, 2.0]), memory_budget_bytes=8,
    )
    assert report.status == "ok"
    assert report.estimated_extra_fp32_bytes == 8
    assert tensor.tolist() == [1.0, 2.0]


def test_fp32_reference_rebuilds_strided_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    tensor = torch.arange(5, dtype=torch.float16)

    def mutate(first: Any, second: Any) -> Any:
        assert first.stride() == (2,) and second.storage_offset() == 2
        first.add_(10.0)
        return second

    report = run_fp32_reference(
        mutate,
        (tensor[::2], tensor[2:4]),
        baseline_output=torch.tensor([12.0, 3.0]),
    )
    assert report.status == "ok" and report.estimated_extra_fp32_bytes == 20
    assert tensor.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_watchpoint_preserves_mutation_step_with_defer_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensor = torch.tensor([1.0], device=device)
    watch = watchpoint.MemoryWatchpoint(torch_mod=torch)
    watch.watch("tensor", tensor)
    tensor.fill_(2.0)
    first_check = watch.check(step=1, defer_sync=True, update_baseline_on_mutation=False)
    tensor.fill_(1.0)
    assert watch.check(step=2, defer_sync=True) == ()
    (diff,) = watch.report()
    assert diff.step == 1 and diff.watched_name == "tensor"
    assert diff.bytes_transferred_d2h == 0
    if device == "cuda":
        assert first_check == ()
        assert diff.observed_sha256 is None
        assert "Deferred device checksum" in diff.note
    else:
        assert first_check == (diff,)
        assert diff.observed_sha256 == hashlib.sha256(struct.pack("<f", 2.0)).hexdigest()


def _reject_nonfinite(token: str) -> None:
    pytest.fail(f"Non-finite JSON constant: {token}")


def test_trace_evidence_and_strict_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline, target, output = (tmp_path / f"{name}.json" for name in ("base", "target", "out"))
    baseline.write_text(
        json.dumps(
            {
                "shape": {"shape": [1, 2], "values": [1, 2]},
                "summary": {"representation": "summary", "mean": 1.0},
                "length": {"values": [1, 2]},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    target.write_text(
        json.dumps(
            {
                "shape": {"shape": [2, 1], "values": [1, 2]},
                "summary": {"representation": "summary", "mean": 1.0},
                "length": {"values": [1]},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    assert cmd_compare_traces([str(baseline), str(target), "--json", "--output", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_nonfinite)["payload"]
    assert payload == json.loads(
        output.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite
    )
    assert payload["status"] == "diverged"
    assert [diff["status"] for diff in payload["diffs"]] == [
        "diverged",
        "ok",
        "diverged",
    ]
    assert payload["diffs"][0]["numeric_issue"] == "shape_or_dtype_mismatch"
    assert payload["diffs"][2]["numeric_issue"] == "shape_or_dtype_mismatch"
    assert payload["diffs"][2]["max_delta"] is None


def test_trace_pair_shares_one_byte_budget(tmp_path: Path) -> None:
    baseline, target = tmp_path / "base.json", tmp_path / "target.json"
    for path in (baseline, target):
        path.write_bytes(b'{"layer":[1]}')
    total = baseline.stat().st_size + target.stat().st_size
    assert compare_traces_json(baseline, target, max_bytes=total).status == "ok"
    with pytest.raises(TraceSizeLimitExceededError, match="Trim the input"):
        compare_traces_json(baseline, target, max_bytes=total - 1)


def test_empty_traces_have_no_numerical_evidence(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="empty traces"):
        compare_traces_json(path, path)


def test_lockstep_budget_caps_divergent_diffs_and_frontier(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    paths = [f"layer_{n:03d}_" + "超" * 30 for n in range(210)]

    def make_model(weight: float) -> Any:
        layers = torch.nn.Sequential()
        for path in paths:
            layer = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.constant_(layer.weight, weight)
            layers.add_module(path, layer)
        return layers

    report = LockstepDiffer(bisect_mode="leaf").compare(
        make_model(1.0), make_model(8.0), lambda model: model(torch.ones(1)),
    )
    assert (
        len(json.dumps(asdict(report), ensure_ascii=False).encode("utf-8")) <= MAX_REPORT_JSON_BYTES
    )
    assert report.first_divergent_path == paths[0] == report.module_diffs[0].canonical_path
    assert report.total_modules_compared == len(paths)
    assert report.omitted_diffs_count == len(paths) - len(report.module_diffs) > 0
    assert len(report.frontier_paths) < len(paths)


def test_aclgraph_replay_checks_lengths_and_exact_sentinel() -> None:
    tracker = ACLGraphAddressTracker()
    report = tracker.verify_replay_inputs(
        {},
        slot_mapping=[0, -2],
        num_actual_tokens=1,
        local_slot_mask=[1],
        block_table=[[0]],
        seq_lens=[1, 1],
        block_size=4,
    )
    assert report.status == "violation"
    assert {item.kind for item in report.violations} == {
        "local_slot_mask_length_mismatch",
        "block_table_length_mismatch",
        "unmasked_padded_slot_mapping",
    }


def test_aclgraph_guard_reports_unavailable_instrumentation() -> None:
    probe = """
from mindie_agent.debugger.aclgraph import ACLGraphCaptureGuard

with ACLGraphCaptureGuard() as guard:
    report = guard.report()
assert report.status == "error"
assert report.error_code == "instrumentation_unavailable"
assert "TorchFunctionMode" in report.error_message
assert "ModuleNotFoundError" in report.error_message
"""
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-E", "-S", "-B", "-c", probe),
        cwd=REPO_ROOT,
        deadline=Deadline.from_timeout(10),
    ))
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")


def test_aclgraph_dumper_reports_missing_eager_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    model = torch.nn.Sequential(torch.nn.Identity())
    dumper = ACLGraphDumper(include=("0",), max_steps=1, max_snapshot_numel=1)
    assert dumper.attach(model) == ("0",)
    model(torch.ones(1))
    report = dumper.compare_with_eager({})
    assert report.status == "error" and report.error_code == "missing_eager_layers"
    assert "0" in (report.error_message or "")
    dumper.close()


def test_aclgraph_guard_reports_user_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)

    def user_script() -> None:
        raise RuntimeError("user_kernel_crash")

    result, report = ACLGraphCaptureGuard(strict=True, torch_mod=torch).run_callable(
        user_script
    )
    assert result is None
    assert report.status == "error" and report.error_code == "user_script_exception"
    assert "user_kernel_crash" in (report.error_message or "")


def test_triage_discovery_failure_blocks_a_clean_verdict(tmp_path: Path) -> None:
    good = tmp_path / "plog-readable.log"
    good.write_text("2026-04-01 12:00:00 [INFO] stream synchronized\n", encoding="utf-8", newline="\n")
    dangling = tmp_path / "plog-dangling.log"
    try:
        dangling.symlink_to(tmp_path / "rotated-away.log")
    except TimeoutError:
        raise
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"File symlinks are unavailable: {exc}")

    def scan() -> tuple[Any, Any]:
        return (
            triage.triage_ascend_plog(root=tmp_path),
            triage.triage_ascend_plog(target_spec=f"remote-npu:{tmp_path}", remote_runner=_remote_runner),
        )

    for report in scan():
        assert report.status == "error"
        assert report.files_scanned == 1
        assert report.bytes_scanned == good.stat().st_size
        assert "Log coverage incomplete" in report.next_actions[0]
        assert dangling.name in report.next_actions[0]

    good.write_text(
        "2026-04-01 12:00:00 [ERROR] EA0000 NPU out of memory\n", encoding="utf-8", newline="\n"
    )
    for report in scan():
        assert report.status == "diagnosed" and report.root_cause_code == "EA0000"
        assert "Log coverage incomplete" in report.next_actions[0]


def test_triage_discovery_reports_an_unreadable_directory(tmp_path: Path) -> None:
    good = tmp_path / "plog-readable.log"
    good.write_text("[INFO] stream synchronized\n", encoding="utf-8", newline="\n")
    restricted = tmp_path / "restricted"
    restricted.mkdir()
    (restricted / "plog-rank2.log").write_text(
        "EA0000 NPU out of memory\n", encoding="utf-8", newline="\n"
    )
    restricted.chmod(0)
    try:
        if os.access(restricted, os.R_OK):
            if not sys.platform.startswith("linux"):
                pytest.skip("Requires enforced directory read permissions or Linux setpriv")
            setpriv = shutil.which("setpriv")
            if setpriv is None:
                pytest.skip("Requires Linux setpriv when running with read-bypass capabilities")
            # Keep the test user and remove only the capabilities that bypass file permissions.
            probe = """
import json
import sys
from dataclasses import asdict

from mindie_agent.debugger.triage import triage_ascend_plog

print(json.dumps(asdict(triage_ascend_plog(root=sys.argv[1]))))
"""
            result = run_owned(ProcessSpec(
                argv=(
                    setpriv, "--bounding-set=-dac_override,-dac_read_search", "--",
                    sys.executable, "-B", "-c", probe, str(tmp_path),
                ),
                cwd=REPO_ROOT,
                deadline=Deadline.from_timeout(10),
            ))
            assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")
            report = json.loads(result.stdout)
        else:
            report = asdict(triage.triage_ascend_plog(root=tmp_path))
        assert report["status"] == "error" and report["files_scanned"] == 1
        assert "Cannot scan log directory" in report["next_actions"][0]
    finally:
        restricted.chmod(0o700)


def test_remote_triage_zero_discovered_and_partial_requested_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(tmp_path))
    empty = triage.triage_ascend_plog(target_spec="remote-npu", remote_runner=_remote_runner)
    assert empty.status == "error"
    assert (empty.files_scanned, empty.bytes_scanned) == (0, 0)
    assert "No log bytes scanned" in empty.next_actions[0]

    log = tmp_path / "plog-readable.log"
    log.write_text("[INFO] no outstanding tasks\n", encoding="utf-8", newline="\n")
    unavailable = tmp_path / "plog-rotated.log"
    unavailable.mkdir()
    partial = triage.triage_ascend_plog(
        target_spec="remote-npu", files=[log, unavailable], remote_runner=_remote_runner,
    )
    assert partial.status == "error" and partial.files_scanned == 1
    assert unavailable.name in partial.next_actions[0]
    assert "Cannot read log file" in partial.next_actions[0]


def test_triage_marks_missing_maps_as_unconfirmed_locally_and_remotely(tmp_path: Path) -> None:
    pid_dir = tmp_path / "proc" / "4321"
    pid_dir.mkdir(parents=True)
    (pid_dir / "environ").write_bytes(b"ASCEND_RT_VISIBLE_DEVICES=2\0")
    maps = pid_dir / "maps"
    maps.write_bytes(b"")
    log = tmp_path / "plog-rank2.log"
    log.write_text("[ERROR] pid=4321 507015 AICORE_ERROR MTE2\n", encoding="utf-8", newline="\n")

    def scan() -> tuple[Any, Any]:
        return (
            triage.triage_ascend_plog(files=[log], pid=4321, proc_root=pid_dir.parent),
            triage.triage_ascend_plog(
                target_spec="remote-npu", files=[log], pid=4321, proc_root=pid_dir.parent,
                remote_runner=_remote_runner,
            ),
        )

    for report in scan():
        assert report.root_cause_code == "507015"
        assert report.proc_audit.env_drift_warnings == ()
    maps.unlink()
    for report in scan():
        assert report.root_cause_code == "507015"
        audit = report.proc_audit
        assert audit.ascend_env == (("ASCEND_RT_VISIBLE_DEVICES", "2"),)
        assert audit.loaded_ascend_libs == ()
        assert "Process maps unavailable" in audit.env_drift_warnings[0]
        assert "unconfirmed" in audit.env_drift_warnings[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "obsolete"),
        ("status", None),
        ("files_scanned", True),
        ("files_scanned", 0),
        ("bytes_scanned", 0),
        ("scan_complete", False),
        ("top_events", [False]),
    ],
)
def test_remote_triage_rejects_corrupt_scan_evidence(field: str, value: Any, tmp_path: Path) -> None:
    log = tmp_path / "plog.log"
    log.write_text("[INFO] stream synchronized\n", encoding="utf-8", newline="\n")

    def damaged_report(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        report = _remote_runner(target, script, payload)
        assert report["status"] == "no_fault_found" and report["files_scanned"] == 1
        if value is None:
            del report[field]
        else:
            report[field] = value
        return report

    with pytest.raises(ValueError, match="remote triage"):
        triage.triage_ascend_plog(target_spec="remote-npu", files=[log], remote_runner=damaged_report)


@pytest.mark.parametrize("value", [None, ["corrupted"], {"magnitude": 2}])
def test_trace_compare_rejects_a_malformed_vector_even_with_matching_summaries(tmp_path: Path, value: Any) -> None:
    baseline, target = tmp_path / "baseline.json", tmp_path / "target.json"
    baseline.write_text(
        json.dumps({"q_proj": {"values": [0, 2], "l2_norm": 2}}), encoding="utf-8", newline="\n"
    )
    target.write_text(
        json.dumps({"q_proj": {"values": value, "l2_norm": 2}}), encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError, match="requires a valid value vector"):
        compare_traces_json(baseline, target)
    target.write_text(
        json.dumps({"q_proj": {"representation": "summary", "l2_norm": 2}}),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="mismatched baseline and target representations"):
        compare_traces_json(baseline, target)


@pytest.mark.parametrize(
    "invalid",
    [{"l2_norm": 2}, {"values": ["unreadable"]}, {"has_nan": False}, {"has_nan": "false", "has_inf": False}],
)
def test_watch_summary_rejects_evidence_free_records_even_after_latch(tmp_path: Path, invalid: dict[str, Any]) -> None:
    watch = tmp_path / "watch.json"
    watch.write_text(json.dumps([
        {"name": "q_proj", "step": 10, "values": [1, "nan"]},
        {"name": "k_proj", "step": 11, **invalid},
    ]), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="Invalid watch record 'k_proj'"):
        summarize_watch_json(watch, latch=True)


def test_determinism_required_capsule_refuses_missing_cpu_rng(tmp_path: Path) -> None:
    probe = """
import sys
from pathlib import Path

from mindie_agent.debugger.capsule import CapsuleError, load_capsule, save_capsule
from mindie_agent.debugger.storage_graph import ArchivedTensor

archive = Path(sys.argv[1])
tensor = ArchivedTensor.from_values("float32", (1,), [1.0])
try:
    save_capsule(archive, (tensor,), det_lock=True, compression="none")
except CapsuleError as exc:
    assert exc.code == "capsule_rng_capture_failed"
    assert "cpu RNG state unavailable" in str(exc)
    assert isinstance(exc.__cause__, TypeError)
else:
    raise AssertionError("Determinism lock accepted a capture without CPU RNG state")
assert not archive.exists()

manifest = save_capsule(archive, (tensor,), compression="none")
assert dict(manifest.runtime_flags)["rng_capture_status"] == "torch_unavailable"
loaded = load_capsule(
    archive,
    tensor_factory=lambda view, _entry, data: ArchivedTensor(view["dtype"], tuple(view["shape"]), data),
)
assert loaded.pre_tree == (tensor,)
"""
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-E", "-S", "-B", "-c", probe, str(tmp_path / "capture.mcap.tar")),
        cwd=REPO_ROOT,
        deadline=Deadline.from_timeout(10),
    ))
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")


@pytest.mark.parametrize("backend", ["cuda", "npu"])
def test_determinism_lock_refuses_missing_device_rng(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    # The first out-of-range CUDA index has no generator even with CUDA installed.
    device = f"cuda:{torch.cuda.device_count()}" if backend == "cuda" else "npu:3"
    with pytest.raises(CapsuleError, match=f"{device} RNG state unavailable") as failure:
        _capture_rng_and_flags({device}, det_lock=True, torch_mod=torch)
    assert failure.value.code == "capsule_rng_capture_failed"
    if backend == "npu":
        assert isinstance(failure.value.__cause__, TypeError)
        assert str(failure.value.__cause__) == "get_rng_state is unavailable"
    cpu_rng, device_rngs, flags, effective, _ = _capture_rng_and_flags({device}, det_lock=False, torch_mod=torch)
    assert cpu_rng and device_rngs == () and effective is False
    assert dict(flags)["rng_capture_status"] == "incomplete"
    assert f"{device} RNG state unavailable" in dict(flags)["rng_capture_issue"]


@pytest.mark.parametrize("saved_device", [None, "", "cpu:broken"])
def test_capsule_requires_valid_view_device_or_explicit_override(
    saved_device: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    capsule = tmp_path / "capture"
    save_capsule(capsule, torch.tensor([3.0, 11.0]), compression="none")
    manifest_path = capsule / "manifest.json"
    document = json.loads(manifest_path.read_bytes())
    view = json.loads(document["pre_tree_json"])
    if saved_device is None:
        del view["device"]
    else:
        view["device"] = saved_device
    document["pre_tree_json"] = json.dumps(view)
    manifest_path.write_text(json.dumps(document), encoding="utf-8", newline="\n")
    sums = capsule / "SHA256SUMS"
    revised = [
        f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  manifest.json"
        if line.endswith("  manifest.json") else line
        for line in sums.read_text(encoding="utf-8").splitlines()
    ]
    sums.write_text("\n".join(revised) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(CapsuleIntegrityError, match="Invalid tensor device"):
        load_capsule(capsule, reconstruct_tensors=True)
    restored = load_capsule(capsule, reconstruct_tensors=True, target_device="cpu")
    assert restored.pre_tree.tolist() == [3.0, 11.0]
    assert restored.pre_tree.device.type == "cpu"


def test_fake_quant_forward_failure_runs_once_and_restores_live_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)

    class Stateful(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.2, 1.0]))
            self.calls = 0

        def forward(self, x: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                assert self.weight[0].item() != pytest.approx(0.2)
                raise RuntimeError("user forward rejected activation")
            return x * self.weight

    model = Stateful()
    original_weight = model.weight
    contract = FakeQuantContract(module_path="projection", weight_bits=4, quant_scheme="per_tensor")
    with pytest.raises(RuntimeError, match="user forward rejected activation"):
        run_with_fake_quant(model, (torch.ones(2),), contract=contract)
    assert model.calls == 1
    assert model.weight is original_weight
    assert original_weight.tolist() == pytest.approx([0.2, 1.0])


def test_lockstep_requires_explicit_mode_to_substitute_reference_output(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)

    class Emit(torch.nn.Module):
        def __init__(self, output: Any) -> None:
            super().__init__()
            self.output = output

        def forward(self) -> Any:
            return self.output

    class Consumer(torch.nn.Module):
        def __init__(self, output: Any) -> None:
            super().__init__()
            self.projection = Emit(output)
            self.received = []

        def forward(self) -> None:
            self.received.append(self.projection())

    reference = (torch.tensor([9.0]), torch.tensor([11.0]))
    target = torch.tensor([2.0])
    ref_model, tgt_model = Consumer(reference), Consumer(target)
    with pytest.raises(UnsupportedTensorLayoutError, match="Live target leaf index 1 out of range"):
        LockstepDiffer().compare(ref_model, tgt_model, lambda model: model())
    assert tgt_model.received == []
    assert target.tolist() == [2.0]

    report = LockstepDiffer(heal_mode="reference_output").compare(ref_model, tgt_model, lambda model: model())
    assert report.module_diffs[0].healed is True
    assert tgt_model.received[0] is reference


def test_real_tensor_metrics_reject_sequences_and_jitter_shape_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)

    a = torch.tensor([1.0 + 2j])
    b = torch.tensor([1.0 + 5j])
    result = compare_tensors(a, b)
    assert result.numeric_issue == "value_diverged" and result.max_abs_err == 3.0
    with pytest.raises(TypeError, match="torch.Tensor"):
        compare_tensors(torch.ones(1), [1.0])

    accumulator = JitterAccumulator()
    accumulator.update(torch.tensor([1.0, 10.0]))
    with pytest.raises(TypeError, match="torch.Tensor"):
        accumulator.update([2.0, 10.0])
    with pytest.raises(ValueError, match="observation shape"):
        accumulator.update(torch.tensor([[2.0, 10.0]]))
    accumulator.update(torch.tensor([3.0, 10.0]))
    assert accumulator.summary().count == 2
    assert accumulator.summary().max_range == 2.0


def test_aclgraph_operator_failure_propagates_and_has_no_write_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    from torch.utils._python_dispatch import TorchDispatchMode

    class WriteFailure(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func == torch.ops.aten.index_copy_.default:
                raise RuntimeError("index_copy backend declined the write")
            return func(*args, **(kwargs or {}))

    model = torch.nn.Sequential(torch.nn.Identity())
    dumper = ACLGraphDumper(include=("0",), max_steps=2, max_snapshot_numel=2)
    with WriteFailure(), pytest.raises(RuntimeError, match="declined the write"):
        dumper.attach(model)
    assert dumper.matched_layers == () and dumper.index_copy_writes == 0

    dumper.attach(model)
    model(torch.tensor([3.0, 4.0]))
    dumper.advance_step()
    with WriteFailure(), pytest.raises(RuntimeError, match="declined the write"):
        model(torch.tensor([7.0, 11.0]))
    assert dumper.index_copy_writes == 1
    assert dumper.get_slot_buffer("0").tolist() == [[3.0, 4.0], [0.0, 0.0]]
    dumper.close()


def test_watch_native_norm_failure_preserves_previous_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    from torch.utils._python_dispatch import TorchDispatchMode

    class NormFailure(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func == torch.ops.aten.linalg_vector_norm.default:
                raise RuntimeError("native vector norm failed")
            return func(*args, **(kwargs or {}))

    ring = WatchRingBuffer(capacity=1)
    ring.watch(torch.tensor([3.0, 4.0], dtype=torch.float16), name="previous")
    with NormFailure(), pytest.raises(RuntimeError, match="native vector norm failed"):
        ring.watch(torch.tensor([7.0, 11.0], dtype=torch.float16), name="unconfirmed")
    (record,) = ring.readout().records
    assert ring.write_count == 1
    assert (record.name, record.l2_norm, record.l2_reduction) == ("previous", 5.0, "linalg.vector_norm")
