# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""E2E integration Suite 3: coord lease -> offload T3 subreaper & sim screen -> exp ledger/AB-BA/HAR-33."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import shutil
import struct
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
from mindie_agent.core.api import (
    Deadline,
    OutcomeState,
    ProcessSpec,
    SpawnSpec,
    resolve_git,
    run_owned,
    spawn_owned,
)
from mindie_agent.core.artifacts import RunArtifactRef
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp.api import ExperimentFingerprint
from mindie_agent.exp.evaluator import UnmeasuredCompositeSpeedupError, assess_stagnation
from mindie_agent.exp.ledger import (
    EvidenceIntent,
    ExperimentLedger,
    RecordCommitReceipt,
    build_experiment_fingerprint,
)
from mindie_agent.integrations.api import SimScreenEntry, SimScreenResult
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import build_t3_start_spec, submit_t3_background_job
from mindie_agent.offload.router import (
    OffloadRoutingError,
    parse_lease_receipt,
    route_workload,
)
from mindie_agent.remote.api import (
    JobLifecycleState,
    LeaseAttachment,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.subreaper_daemon import uds_call
from tests.cli.test_workflows import pr_ab_artifact
from tests.exp.test_ledger_custody import WORKLOAD, qualified_trials

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBREAPER_SCRIPT = REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"

SAMPLE_A2_IDLE_4_CARDS = """
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.0                   Version: 23.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:81:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 2     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:41:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 3     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:01:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""


def _wait_for_uds_ready(sock_path: Path, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                return uds_call(sock_path, {"op": "ping"}, timeout_s=2.0)
            except Exception as exc:
                last_err = exc
        time.sleep(0.02)
    raise AssertionError(f"subreaper_daemon did not become ready at {sock_path}: {last_err}")


@contextlib.contextmanager
def _running_subreaper(tmp_path: Path) -> Iterator[Path]:
    """Launch a real local subreaper_daemon subprocess with macOS-safe <104B UDS sun_path."""
    run_dir = tmp_path / "sr"
    jobs_dir = tmp_path / "jobs"
    sock_path = run_dir / "daemon.sock"
    short_tmp_dir: Path | None = None
    if len(str(sock_path).encode("utf-8")) >= 98:
        short_tmp_dir = Path(tempfile.mkdtemp(prefix="msr-t3-", dir=None if sys.platform == "win32" else "/tmp"))
        run_dir = short_tmp_dir
        sock_path = run_dir / "daemon.sock"

    proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable,
                "-I",
                "-u",
                str(SUBREAPER_SCRIPT),
                "--run-dir",
                str(run_dir),
                "--jobs-dir",
                str(jobs_dir),
                "--idle-exit-s",
                "30",
            ),
            stdin_pipe=False,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    try:
        pong = _wait_for_uds_ready(sock_path)
        assert pong["ok"] is True and pong["protocol"] == 2
        yield sock_path
    finally:
        if sock_path.exists():
            with contextlib.suppress(Exception):
                uds_call(sock_path, {"op": "shutdown"}, timeout_s=2.0)
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()
        if short_tmp_dir is not None and short_tmp_dir.exists():
            shutil.rmtree(short_tmp_dir, ignore_errors=True)


def _init_git_repo(repo_dir: Path) -> Path:
    """Create a real local Git repository with an initial commit."""
    git_bin = resolve_git()
    assert git_bin and git_bin.is_file(), "git executable is required for E2E fingerprint tests"
    repo_dir.mkdir(parents=True, exist_ok=True)
    for args in (
        ("init", "-b", "main"),
        ("config", "user.name", "E2E Tester"),
        ("config", "user.email", "e2e@example.com"),
    ):
        res = run_owned(
            ProcessSpec(
                argv=(str(git_bin), "-C", str(repo_dir), *args),
                deadline=Deadline.from_timeout(10.0, cleanup_grace_s=0.0),
            )
        )
        assert res.outcome is OutcomeState.SUCCEEDED, res.stderr.decode("utf-8", "replace")
    (repo_dir / "kernel.py").write_text("VALUE = 0\n", encoding="utf-8")
    _git_commit(repo_dir, "initial")
    return repo_dir


def _git_commit(repo_dir: Path, message: str) -> str:
    git_bin = resolve_git()
    assert git_bin and git_bin.is_file()
    for args in (
        ("add", "."),
        ("commit", "-m", message),
    ):
        res = run_owned(
            ProcessSpec(
                argv=(str(git_bin), "-C", str(repo_dir), *args),
                deadline=Deadline.from_timeout(10.0, cleanup_grace_s=0.0),
            )
        )
        assert res.outcome is OutcomeState.SUCCEEDED, res.stderr.decode("utf-8", "replace")
    head = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(repo_dir), "rev-parse", "HEAD"),
            deadline=Deadline.from_timeout(10.0, cleanup_grace_s=0.0),
        )
    )
    assert head.outcome is OutcomeState.SUCCEEDED
    return head.stdout.decode("utf-8").strip()


def _run_mindie_cli(*args: str, cwd: Path | None = None) -> tuple[int, str, str]:
    """Execute `python -m mindie_agent ...` as a real isolated subprocess."""
    env_overrides = (
        ("PYTHONPATH", str(REPO_ROOT)),
        ("PYTHONUTF8", "1"),
    )
    res = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent", *args),
            cwd=cwd,
            env_overrides=env_overrides,
            deadline=Deadline.from_timeout(20.0, cleanup_grace_s=1.0),
            max_capture_bytes=2 * 1024 * 1024,
        )
    )
    return (
        int(res.exit_code),
        res.stdout.decode("utf-8", errors="replace"),
        res.stderr.decode("utf-8", errors="replace"),
    )


def _worker_load_evidence(library: Path, exp_id: str, run_id: str) -> tuple[EvidenceIntent, ...]:
    elf_digest = hashlib.sha256(library.read_bytes()).hexdigest()
    receipt = library.with_name(f"{exp_id}-worker-load.json")
    receipt_schema = "mindie-worker-load-receipt/1"
    content = json.dumps({
        "schema": receipt_schema, "run_id": run_id, "worker_pid": 1234,
        "loaded": True, "loaded_path": str(library), "elf_sha256": elf_digest,
    }).encode("utf-8")
    receipt.write_bytes(content)
    created_at = "2026-11-29T00:00:00Z"
    return (
        EvidenceIntent(RunArtifactRef("loaded_so", "elf", str(library), elf_digest, created_at, exp_id)),
        EvidenceIntent(RunArtifactRef(
            "worker_load_receipt", receipt_schema, str(receipt), hashlib.sha256(content).hexdigest(),
            created_at, exp_id, run_id,
        )),
    )


def _record_ab_measurement(
    ledger: ExperimentLedger,
    campaign_id: str,
    *,
    exp_id: str,
    fingerprint: ExperimentFingerprint,
    baseline_source_digest: str,
    candidate_metric: float,
    candidate_id: str | None = None,
    unbalanced: bool = False,
    thermal_throttled: bool = False,
    worker_library: Path | None = None,
    **record_options: Any,
) -> RecordCommitReceipt:
    trials = tuple(
        dataclasses.replace(
            trial, baseline_source_digest=baseline_source_digest, baseline_metric=1000.0,
            candidate_metric=candidate_metric,
        )
        for trial in qualified_trials(fingerprint, candidate_id or exp_id, card_seconds=12.0)
    )
    if unbalanced:
        trials = tuple(dataclasses.replace(trial, order="AB") for trial in trials)
    if thermal_throttled:
        trials = (dataclasses.replace(trials[0], thermal_throttled=True), *trials[1:])
    run_ids = tuple(trial.candidate_run_id for trial in trials if trial.candidate_run_id is not None)
    measurement = pr_ab_artifact(ledger.db_path.with_name(f"{exp_id}-pr-ab.json"), exp_id, trials)
    evidence = (measurement,)
    if worker_library is not None:
        evidence += _worker_load_evidence(worker_library, exp_id, run_ids[0])
    if record_options.get("parent_exp_ids"):
        record_options.setdefault("joint_measurement_digest", f"sha256:{measurement.ref.sha256}")
    record_options.setdefault("build_purpose", "release")

    receipt = ledger.record_experiment(
        campaign_id, exp_id=exp_id, fingerprint=fingerprint, baseline_source_digest=baseline_source_digest,
        trials=trials, run_ids=run_ids, workload_id=WORKLOAD, candidate_id=candidate_id,
        compile_ok=True, oracle_passed=True, generalization_ok=True, evidence=evidence,
        require_loaded_so=worker_library is not None, **record_options,
    )
    verification = ledger.verify_experiment(campaign_id, exp_id)
    assert not verification.problems, verification.problems
    return receipt


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is a POSIX/Linux remote daemon")
def test_coord_lease_receipt_to_offload_t3_subreaper_execution_e2e(tmp_path: Path) -> None:
    """Real HostQueue SQLite lease -> mindie-lease-receipt/1 -> offload T3 -> real subreaper child."""
    hq_dir = tmp_path / "hq-v2"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("0\n", encoding="utf-8")

    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": SAMPLE_A2_IDLE_4_CARDS,
            "_test_listening_ports": [],
            "_test_protected_regular_path": str(prot_file),
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(hq_dir))
    machine = MachineRecord(
        alias="a2-t3-host",
        ssh_host="192.0.2.2",
        ssh_port=22,
        ssh_user="tester",
    )

    receipt = client.submit_acquire(
        LeaseRequest(
            host_alias="a2-t3-host",
            owner="e2e-offload-t3",
            mode="exclusive",
            requested_count=2,
            service_port_count=1,
            container_name="mindie-worker-01",
            expected_epoch="auto",
        ),
        machine=machine,
    )
    try:
        assert receipt.schema_version == "mindie-lease-receipt/1"
        assert receipt.state == "active"
        assert receipt.submission_state == "confirmed"
        assert receipt.allowed_phy_ids == (0, 1)
        assert receipt.ascend_rt_visible_devices == "0,1"
        assert receipt.fence_token >= 1
        assert receipt.coordination_epoch
        assert len(receipt.service_ports) == 1
        assert transport.upload_count == 1

        # Persist real mindie-lease-receipt/1 JSON and verify cross-repo schema contract.
        lease_file = tmp_path / "lease_receipt.json"
        lease_payload = receipt.to_receipt_dict()
        lease_file.write_text(json.dumps(lease_payload, indent=2) + "\n", encoding="utf-8")

        # Parse both file path and LeaseReceipt object and verify identical LeaseEnvInjection.
        inj_from_file = parse_lease_receipt(lease_file)
        inj_from_obj = parse_lease_receipt(receipt)
        assert inj_from_file == inj_from_obj
        assert inj_from_file.lease_id == receipt.lease_id
        assert inj_from_file.fence_token == receipt.fence_token
        assert inj_from_file.coordination_epoch == receipt.coordination_epoch
        assert inj_from_file.host == "a2-t3-host"
        assert inj_from_file.container == "mindie-worker-01"
        assert inj_from_file.allowed_phy_ids == (0, 1)
        assert inj_from_file.ascend_rt_visible_devices == "0,1"

        # Fail-fast guards: sim banned from T3; T3 without lease rejected; mismatched visible devices rejected.
        with pytest.raises(ValueError, match="CPU-only simulation"):
            OffloadPolicy(
                tier=WorkloadTier.T3,
                command_domain="sim",
                command_name="sweep",
                requires_npu_lease=True,
            )
        t3_policy = OffloadPolicy(
            tier=WorkloadTier.T3,
            command_domain="profiler",
            command_name="capture",
            requires_npu_lease=True,
        )
        with pytest.raises(OffloadRoutingError) as missing_exc:
            route_workload(t3_policy, lease_receipt=None)
        assert missing_exc.value.error_code == "MISSING_LEASE_RECEIPT"

        tampered = dict(lease_payload)
        tampered["ascend_rt_visible_devices"] = "0,3"
        with pytest.raises(OffloadRoutingError) as mismatch_exc:
            parse_lease_receipt(tampered)
        assert mismatch_exc.value.error_code == "INVALID_LEASE_RECEIPT"

        # Route real T3 decision and inspect build_t3_start_spec.
        decision = route_workload(t3_policy, lease_receipt=lease_file)
        assert decision.tier is WorkloadTier.T3
        assert decision.location == "remote"
        assert decision.target_host == "a2-t3-host"
        assert decision.target_container == "mindie-worker-01"
        assert decision.use_subreaper_background is True
        assert decision.lease_injection == inj_from_file

        proof_path = tmp_path / "t3_child_proof.json"
        probe_script = tmp_path / "t3_workload_probe.py"
        probe_script.write_text(
            "\n".join(
                [
                    "import json, os, sys",
                    "from pathlib import Path",
                    f"out = Path({str(proof_path)!r})",
                    "payload = {",
                    "    'argv': sys.argv[1:],",
                    "    'ASCEND_RT_VISIBLE_DEVICES': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),",
                    "    'MINDIE_LEASE_ID': os.environ.get('MINDIE_LEASE_ID'),",
                    "    'MINDIE_FENCE_TOKEN': os.environ.get('MINDIE_FENCE_TOKEN'),",
                    "    'CUSTOM_TRACE_TAG': os.environ.get('CUSTOM_TRACE_TAG'),",
                    "}",
                    "out.write_text(json.dumps(payload), encoding='utf-8')",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        base_cmd = f"{sys.executable} -I {probe_script}"
        spec, attachment, exit_hook = build_t3_start_spec(
            decision,
            base_cmd,
            job_id="t3_e2e_job_01",
            cwd=str(tmp_path),
            extra_env=(("CUSTOM_TRACE_TAG", "suite3-live"),),
            host_state_dir=str(hq_dir),
        )
        assert spec.gated is True
        assert attachment.lease_id == receipt.lease_id
        assert attachment.fence_token == receipt.fence_token
        assert attachment.coordination_epoch == receipt.coordination_epoch
        assert attachment.db_path == str(hq_dir / "queue.sqlite3")
        assert exit_hook.kind == "hostqueue_release"
        assert exit_hook.lease_id == receipt.lease_id
        # BRG-05 / RT-17: profiler:capture is strictly env-only (no --allowed-phy-ids / --fence-token CLI flags).
        assert "--allowed-phy-ids" not in spec.command
        assert "--fence-token" not in spec.command
        spec_env = dict(spec.extra_env)
        assert spec_env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
        assert spec_env["MINDIE_FENCE_TOKEN"] == str(receipt.fence_token)
        assert spec_env["MINDIE_LEASE_ID"] == receipt.lease_id

        # Explicit allowlisted command (e.g. bench:abi) injects --allowed-phy-ids but still never --fence-token.
        abi_spec, _, _ = build_t3_start_spec(
            decision,
            base_cmd,
            job_id="t3_e2e_abi_01",
            cwd=str(tmp_path),
            host_state_dir=str(hq_dir),
            command_key="bench:abi",
        )
        assert "--allowed-phy-ids 0,1" in abi_spec.command
        assert "--fence-token" not in abi_spec.command

        # Submit through submit_t3_background_job into a REAL local subreaper_daemon over UDS.
        with _running_subreaper(tmp_path) as sock_path:

            def _uds_prepare(target: str | TargetSpec, start_spec: SubreaperStartSpec) -> RemoteJobState:
                resp = uds_call(
                    sock_path,
                    {
                        "op": "prepare",
                        "job_id": start_spec.job_id,
                        "command": start_spec.command,
                        "cwd": start_spec.cwd,
                        "yield_ms": start_spec.yield_ms,
                        "timeout_ms": start_spec.timeout_ms,
                        "extra_env": [list(pair) for pair in start_spec.extra_env],
                        "gated": True,
                        "description": start_spec.description,
                    },
                )
                assert resp.get("ok") is True, f"prepare failed: {resp}"
                return RemoteJobState(
                    job_id=str(resp["job_id"]),
                    target_key=str(target),
                    state=JobLifecycleState.PREPARED,
                )

            def _uds_go(
                target: str | TargetSpec,
                job_id: str,
                extra_env: tuple[tuple[str, str], ...],
                lease_att: LeaseAttachment | None,
                hooks: tuple[SubreaperExitHook, ...],
            ) -> RemoteJobState:
                resp = uds_call(
                    sock_path,
                    {
                        "op": "go",
                        "job_id": job_id,
                        "extra_env": [list(pair) for pair in extra_env],
                        "lease_attachment": dataclasses.asdict(lease_att) if lease_att else None,
                        "exit_hooks": [dataclasses.asdict(h) for h in hooks],
                    },
                )
                assert resp.get("ok") is True, f"go failed: {resp}"
                return RemoteJobState(
                    job_id=job_id,
                    target_key=str(target),
                    state=JobLifecycleState.RUNNING,
                    pid=resp.get("pid"),
                )

            offload_rcpt = submit_t3_background_job(
                decision,
                base_cmd,
                job_id="t3_e2e_job_01",
                cwd=str(tmp_path),
                extra_env=(("CUSTOM_TRACE_TAG", "suite3-live"),),
                host_state_dir=str(hq_dir),
                prepare_fn=_uds_prepare,
                go_fn=_uds_go,
            )
            assert offload_rcpt.outcome is OutcomeState.SUCCEEDED
            assert offload_rcpt.exit_code == 0
            assert offload_rcpt.remote_job_id == "t3_e2e_job_01"

            # Wait for the real subreaper child process to finish and inspect injected argv + env.
            wait_deadline = time.monotonic() + 8.0
            final_status: dict[str, Any] = {}
            job_info: dict[str, Any] = {}
            while time.monotonic() < wait_deadline:
                final_status = uds_call(sock_path, {"op": "status", "job_id": "t3_e2e_job_01"})
                job_info = final_status.get("job") if isinstance(final_status.get("job"), dict) else {}
                if job_info.get("state") in ("completed", "failed", "killed"):
                    break
                time.sleep(0.03)

            assert job_info.get("state") == "completed", f"unexpected job state: {final_status}"
            assert job_info.get("exit_code") == 0
            assert proof_path.is_file(), "T3 child process did not write its execution proof"
            proof = json.loads(proof_path.read_text(encoding="utf-8"))
            assert proof["argv"] == []
            assert proof["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
            assert proof["MINDIE_LEASE_ID"] == receipt.lease_id
            assert proof["MINDIE_FENCE_TOKEN"] == str(receipt.fence_token)
            assert proof["CUSTOM_TRACE_TAG"] == "suite3-live"

        # Verify 2-node Gang mindie-lease-receipt/1 gated CLI flags & env overrides.
        gang_payload = {
            **lease_payload,
            "nnodes": 2,
            "node_rank": 1,
            "master_addr": "192.0.2.2",
            "master_port": 29500,
            "gang": {
                "master_addr": "192.0.2.2",
                "master_port": 29500,
                "nnodes": 2,
                "node_rank": 1,
                "nproc_per_node": 2,
            },
        }
        gang_inj = parse_lease_receipt(gang_payload)
        assert gang_inj.nnodes == 2 and gang_inj.node_rank == 1
        assert gang_inj.master_addr == "192.0.2.2" and gang_inj.master_port == 29500
        assert gang_inj.cli_flags() == ()
        assert gang_inj.cli_flags(command_key="bench:abi") == ("--allowed-phy-ids", "0,1")
        gang_env = dict(gang_inj.env_overrides())
        assert gang_env["MASTER_ADDR"] == "192.0.2.2"
        assert gang_env["MASTER_PORT"] == "29500"
        assert gang_env["NNODES"] == "2"
        assert gang_env["NODE_RANK"] == "1"
    finally:
        with contextlib.suppress(Exception):
            client.release(
                machine,
                lease_id=receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
            )


@pytest.mark.tier1
def test_sim_screen_to_exp_ledger_presubmit_and_ab_ba_gate_e2e(tmp_path: Path) -> None:
    """Real sim screen (pass/screened_out/pending) -> CLI exp screen-import/gate -> SQLite AB/BA gate."""
    github_pat = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"

    repo_dir = _init_git_repo(tmp_path / "work_repo")
    so_path = tmp_path / "libcustom_attn.so"
    # Minimal AArch64 shared ELF fixture with load and dynamic segments.
    elf = bytearray(64 + 2 * 56)
    elf[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHIQQQIHHHHHH", elf, 16, 3, 183, 1, 0, 64, 0, 0, 64, 56, 2, 0, 0, 0)
    struct.pack_into("<IIQQQQQQ", elf, 64, 1, 4, 0, 0, 0, len(elf), len(elf), 1)
    struct.pack_into("<IIQQQQQQ", elf, 120, 2, 4, 120, 0, 0, 56, 56, 8)
    so_path.write_bytes(elf)

    # 1. Compute genuine COOE-05 + COOE-06 fingerprint with real git + real .so SHA + secret redaction.
    fp_base = build_experiment_fingerprint(
        repo_dir,
        config_key="tp4_ep1_bf16_base",
        native_libs=(so_path,),
        env={
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3",
            "MINDIE_API_TOKEN": github_pat,
            "UNRELATED_SHELL_VAR": "must_be_filtered",
        },
    )
    assert fp_base.source_digest.startswith("sha256:")
    assert len(fp_base.loaded_so_sha256) == 1
    assert fp_base.loaded_so_sha256[0].sha256 == hashlib.sha256(so_path.read_bytes()).hexdigest()
    env_dict = dict(fp_base.redacted_env)
    assert "UNRELATED_SHELL_VAR" not in env_dict
    assert env_dict["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert github_pat not in env_dict.get("MINDIE_API_TOKEN", "")

    # Advance repo to a real candidate commit so source_digest differs from baseline.
    (repo_dir / "kernel.py").write_text("VALUE = 1  # fused_qk_norm\n", encoding="utf-8")
    _git_commit(repo_dir, "cand-pass optimization")
    fp_cand = build_experiment_fingerprint(
        repo_dir,
        config_key="cand-pass",
        native_libs=(so_path,),
    )
    assert fp_cand.source_digest != fp_base.source_digest

    # 2. Construct typed SimScreenResult with feasible candidates, proved OOM, and two infra errors.
    with pytest.raises(ValueError, match="infra error"):
        SimScreenEntry(
            candidate_id="bad-infra-screened-out",
            status="screened_out",
            hbm_feasible=False,
            predicted_metric=None,
            reject_reason="hbm_oom",
            infra_error_reason="timeout:ssh",
        )
    screen_res = SimScreenResult(
        metric_name="throughput_tok_s",
        direction="maximize",
        baseline_metric=1000.0,
        candidates=(
            SimScreenEntry(
                candidate_id="cand-pass",
                status="pass",
                hbm_feasible=True,
                predicted_metric=1320.0,
                baseline_metric=1000.0,
                predicted_ratio=1.32,
                hbm_used_gib=44.5,
                hbm_budget_gib=64.0,
            ),
            SimScreenEntry(
                candidate_id="cand-oom",
                status="screened_out",
                hbm_feasible=False,
                predicted_metric=None,
                baseline_metric=1000.0,
                hbm_used_gib=74.2,
                hbm_budget_gib=64.0,
                reject_reason="hbm_oom",
            ),
            SimScreenEntry(
                candidate_id="cand-worse",
                status="pass",
                hbm_feasible=True,
                predicted_metric=860.0,
                baseline_metric=1000.0,
                predicted_ratio=0.86,
                hbm_used_gib=32.0,
                hbm_budget_gib=64.0,
            ),
            SimScreenEntry(
                candidate_id="cand-infra-timeout",
                status="pending",
                hbm_feasible=None,
                predicted_metric=None,
                infra_error_reason="timeout:SSH control master timed out during remote sim",
            ),
            SimScreenEntry(
                candidate_id="cand-infra-capgap",
                status="pending",
                hbm_feasible=None,
                predicted_metric=None,
                infra_error_reason="capability_gap:operator fused_moe_v3 not supported in catalog",
            ),
        ),
    )

    # 3. Serialize sim-screen-result/1 JSON and import through real `mindie-agent exp` CLI subprocesses.
    screen_file = tmp_path / "sim_screen_result.json"
    screen_dict = dataclasses.asdict(screen_res)
    screen_file.write_text(json.dumps(screen_dict, indent=2) + "\n", encoding="utf-8")

    ledger_db = tmp_path / "exp-ledger.sqlite3"
    progress_md = tmp_path / "PROGRESS.md"
    campaign_id = "camp-e2e-suite3"

    rc_init, out_init, err_init = _run_mindie_cli(
        "exp",
        "init",
        "--ledger",
        str(ledger_db),
        "--progress",
        str(progress_md),
        "--campaign",
        campaign_id,
        "--goal",
        "Boost Qwen2.5-72B decode tok/s on A3",
        "--min-speedup",
        "1.05",
        "--max-runs",
        "5",
        "--json",
    )
    assert rc_init == 0, f"exp init failed: stdout={out_init} stderr={err_init}"
    assert json.loads(out_init)["outcome"] == "succeeded"

    rc_imp, out_imp, err_imp = _run_mindie_cli(
        "exp",
        "screen-import",
        "--ledger",
        str(ledger_db),
        "--progress",
        str(progress_md),
        "--campaign",
        campaign_id,
        "--screen-file",
        str(screen_file),
        "--json",
    )
    assert rc_imp == 0, f"exp screen-import failed: stdout={out_imp} stderr={err_imp}"
    imp_payload = json.loads(out_imp)["payload"]
    assert imp_payload["imported_total"] == 5
    assert imp_payload["queued_count"] == 2
    assert imp_payload["screened_out_count"] == 1
    assert imp_payload["pending_preserved_count"] == 2

    # 4. Pre-submission gate CLI exit codes: 0=submit (pass & pending), 3=screened_out.
    conditions = {"sku": "A3", "batch": "8"}
    scope_file = tmp_path / "scope.json"
    scope_file.write_text(json.dumps(conditions), encoding="utf-8")
    rc_pass, out_pass, _ = _run_mindie_cli(
        "exp",
        "gate",
        "--ledger",
        str(ledger_db),
        "--campaign",
        campaign_id,
        "--source-digest",
        fp_cand.source_digest,
        "--config-key",
        "cand-pass",
        "--candidate-id",
        "cand-pass",
        "--scope-json",
        str(scope_file),
        "--json",
    )
    assert rc_pass == 0
    pass_decision = json.loads(out_pass)["payload"]
    assert pass_decision["decision"] == "submit"
    supported_exp_id = pass_decision["exp_id"]

    rc_oom, out_oom, _ = _run_mindie_cli(
        "exp",
        "gate",
        "--ledger",
        str(ledger_db),
        "--campaign",
        campaign_id,
        "--source-digest",
        fp_cand.source_digest,
        "--config-key",
        "cand-oom",
        "--candidate-id",
        "cand-oom",
        "--json",
    )
    assert rc_oom == 3
    assert json.loads(out_oom)["payload"]["decision"] == "screened_out"

    rc_oom_ov, out_oom_ov, _ = _run_mindie_cli(
        "exp",
        "gate",
        "--ledger",
        str(ledger_db),
        "--campaign",
        campaign_id,
        "--source-digest",
        fp_cand.source_digest,
        "--config-key",
        "cand-oom",
        "--candidate-id",
        "cand-oom",
        "--force-override",
        "--json",
    )
    assert rc_oom_ov == 0
    assert json.loads(out_oom_ov)["payload"]["decision"] == "submit"

    # Pending infra error MUST pass presubmit gate (anti-false-rejection).
    rc_pend, out_pend, _ = _run_mindie_cli(
        "exp",
        "gate",
        "--ledger",
        str(ledger_db),
        "--campaign",
        campaign_id,
        "--source-digest",
        fp_cand.source_digest,
        "--config-key",
        "cand-infra-timeout",
        "--candidate-id",
        "cand-infra-timeout",
        "--json",
    )
    assert rc_pend == 0
    pend_dec = json.loads(out_pend)["payload"]
    assert pend_dec["decision"] == "submit"
    assert "pending" in pend_dec["reason"].lower()

    # 5. Seed a recovery block in PROGRESS.md and verify it survives recording the five-block experiment.
    existing_progress = progress_md.read_text(encoding="utf-8")
    custom_inflight = (
        "<!-- mindie:in_flight_runs:start -->\n"
        "## In-Flight Runs (Recovery)\n\n"
        "- active_job=t3_recovery_sentinel_42\n"
        "<!-- mindie:in_flight_runs:end -->"
    )
    start_m = "<!-- mindie:in_flight_runs:start -->"
    end_m = "<!-- mindie:in_flight_runs:end -->"
    s_idx = existing_progress.index(start_m)
    e_idx = existing_progress.index(end_m) + len(end_m)
    progress_md.write_text(
        existing_progress[:s_idx] + custom_inflight + existing_progress[e_idx:],
        encoding="utf-8",
    )

    ledger = ExperimentLedger(ledger_db, progress_path=progress_md)
    rec_supported = _record_ab_measurement(
        ledger,
        campaign_id,
        exp_id=supported_exp_id,
        hypothesis="Fused QK norm increases decode tok/s >= 25%",
        fingerprint=fp_cand,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1280.0,
        conditions=conditions,
        candidate_id="cand-pass",
        worker_library=so_path,
    )
    gv = rec_supported.record.gate_verdict
    assert gv.verdict == "supported"
    assert gv.outcome == "verified"
    assert gv.distill_ready is True
    assert gv.independent_block_count == 5
    assert gv.speedup_ratio is not None and gv.speedup_ratio >= 1.25
    assert gv.ci_lower_ratio is not None and gv.ci_lower_ratio > 1.0
    assert rec_supported.progress_unconfirmed is False

    # Verify PROGRESS.md preserved the in-flight recovery block & SQLite marked cand-pass measured.
    updated_progress = progress_md.read_text(encoding="utf-8")
    assert "active_job=t3_recovery_sentinel_42" in updated_progress
    assert supported_exp_id in updated_progress

    conn = open_database(ledger_db, policy=SqlitePolicy(readonly=True, create=False))
    assert conn is not None
    with contextlib.closing(conn):
        row = conn.execute(
            "SELECT screen_state, linked_exp_id FROM screen_candidates "
            "WHERE campaign_id = ? AND candidate_id = ?",
            (campaign_id, "cand-pass"),
        ).fetchone()
        assert row == ("measured", supported_exp_id)

    # 6. Deduplication gate blocks re-running the identical settled fingerprint (exit 3).
    dup_gate = ledger.check_presubmit_gate(
        campaign_id,
        source_digest=fp_cand.source_digest,
        config_key="cand-pass",
        conditions=conditions,
    )
    assert dup_gate.decision == "duplicate"
    assert dup_gate.prior_exp_id == supported_exp_id
    assert dup_gate.prior_verdict == "supported"

    # 7. AB/BA gate integrity checks: unbalanced AB-only, thermal throttle, identical source, guard regression.
    rec_unbal = _record_ab_measurement(
        ledger,
        campaign_id,
        exp_id="exp-002-unbalanced",
        hypothesis="Unbalanced AB-only must be inconclusive",
        fingerprint=fp_cand,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1300.0,
        unbalanced=True,
        conditions={"sku": "A3", "batch": "16"},
    )
    assert rec_unbal.record.gate_verdict.verdict == "inconclusive"
    assert rec_unbal.record.gate_verdict.outcome == "measurement_invalid"
    assert "unbalanced_ab_ba_order:expected_both_AB_and_BA" in rec_unbal.record.gate_verdict.problems

    rec_throt = _record_ab_measurement(
        ledger,
        campaign_id,
        exp_id="exp-003-throttled",
        hypothesis="Thermal throttle invalidates measurement",
        fingerprint=fp_cand,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1300.0,
        thermal_throttled=True,
        conditions={"sku": "A3", "batch": "32"},
    )
    assert rec_throt.record.gate_verdict.verdict == "inconclusive"
    assert rec_throt.record.gate_verdict.outcome == "measurement_invalid"
    assert "round_1_thermal_throttled" in rec_throt.record.gate_verdict.problems

    rec_same_src = _record_ab_measurement(
        ledger,
        campaign_id,
        exp_id="exp-004-same-src",
        hypothesis="Identical source_digest vs baseline must fail Gate 2",
        fingerprint=fp_cand,
        baseline_source_digest=fp_cand.source_digest,
        candidate_metric=1280.0,
        conditions={"sku": "A3", "batch": "64"},
    )
    assert rec_same_src.record.gate_verdict.verdict == "inconclusive"
    assert "source_digest_identical_to_baseline" in rec_same_src.record.gate_verdict.problems

    rec_guard = _record_ab_measurement(
        ledger,
        campaign_id,
        exp_id="exp-005-guard-reg",
        hypothesis="Guard workload regression must be refuted at Gate 3",
        fingerprint=fp_cand,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1300.0,
        guard_workloads=[{"name": "prefill_8k", "speedup_ratio": 0.91}],
        conditions={"sku": "A3", "batch": "128"},
    )
    assert rec_guard.record.gate_verdict.verdict == "refuted"
    assert rec_guard.record.gate_verdict.outcome == "guard_regression"

    # 8. Hard budget cap (max_runs=5 reached) -> presubmit gate returns budget_exhausted.
    budget_gate = ledger.check_presubmit_gate(
        campaign_id,
        source_digest=fp_base.source_digest,
        config_key="fresh-config-after-cap",
    )
    assert budget_gate.decision == "budget_exhausted"
    assert budget_gate.budget.spent_runs == 5

    # 9. Audit JSONL export round-trips all 5 committed records.
    export_path = tmp_path / "campaign_export.jsonl"
    jsonl_text = ledger.export_jsonl(campaign_id, output_path=export_path)
    exported_rows = [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]
    assert len(exported_rows) == 5
    assert all(r["schema_version"] == "mindie-exp-record/1" for r in exported_rows)
    assert export_path.is_file()


@pytest.mark.tier1
def test_exp_ledger_anti_multiply_ban_and_har33_stagnation_e2e(tmp_path: Path) -> None:
    """Real SQLite ledger + Git commits: anti-speedup-multiplication ban & HAR-33 stagnation detection."""
    repo_dir = _init_git_repo(tmp_path / "har33_repo")
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3", progress_path=tmp_path / "PROGRESS.md")

    def _next_commit_fp(label: str, config_key: str) -> ExperimentFingerprint:
        (repo_dir / "kernel.py").write_text(f"LABEL = {label!r}\n", encoding="utf-8")
        _git_commit(repo_dir, label)
        return build_experiment_fingerprint(repo_dir, config_key=config_key)

    fp_base = build_experiment_fingerprint(repo_dir, config_key="base")
    fp_p1 = _next_commit_fp("parent_opt_1", "opt-p1")
    fp_p2 = _next_commit_fp("parent_opt_2", "opt-p2")
    fp_stack = _next_commit_fp("stacked_p1_p2", "opt-stacked")

    # ------------------------------------------------------------------
    # Part A: Anti-unmeasured-speedup-multiplication ban (SRS-EXP-F04)
    # ------------------------------------------------------------------
    camp_comp = "camp-composite-guard"
    ledger.init_campaign(camp_comp, goal="Verify composite joint measurement gate", min_speedup_ratio=1.05)

    p1_res = _record_ab_measurement(
        ledger,
        camp_comp,
        exp_id="exp-p1",
        hypothesis="Opt 1 speeds up attention by 12%",
        fingerprint=fp_p1,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1120.0,
    )
    p2_res = _record_ab_measurement(
        ledger,
        camp_comp,
        exp_id="exp-p2",
        hypothesis="Opt 2 speeds up MoE routing by 10%",
        fingerprint=fp_p2,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1100.0,
    )
    assert p1_res.record.gate_verdict.verdict == "supported"
    assert p2_res.record.gate_verdict.verdict == "supported"
    p1_digest = p1_res.record.joint_measurement_digest
    assert p1_digest and len(bytes.fromhex(p1_digest.removeprefix("sha256:"))) == 32
    assert p1_digest != p2_res.record.joint_measurement_digest

    # 1) Explicit product estimate forbidden -> raises UnmeasuredCompositeSpeedupError & rolls back.
    with pytest.raises(UnmeasuredCompositeSpeedupError, match="Multiplying"):
        ledger.record_experiment(
            camp_comp,
            exp_id="exp-bad-product",
            hypothesis="Claim 1.12 * 1.10 = 1.232 without joint run",
            fingerprint=fp_stack,
            baseline_source_digest=fp_base.source_digest,
            parent_exp_ids=("exp-p1", "exp-p2"),
            claimed_speedup_ratio=1.232,
            estimated_by_product=True,
        )

    # 2) Multi-parent stacked patch without joint AB/BA trials or digest forbidden.
    with pytest.raises(UnmeasuredCompositeSpeedupError):
        ledger.record_experiment(
            camp_comp,
            exp_id="exp-bad-no-trials",
            hypothesis="Missing fresh joint AB/BA trials",
            fingerprint=fp_stack,
            baseline_source_digest=fp_base.source_digest,
            parent_exp_ids=("exp-p1", "exp-p2"),
            claimed_speedup_ratio=1.20,
            trials=(),
            joint_measurement_digest=None,
        )

    # 3) Reusing parent measurement digest forbidden.
    with pytest.raises(UnmeasuredCompositeSpeedupError, match="reuses a parent measurement"):
        _record_ab_measurement(
            ledger,
            camp_comp,
            exp_id="exp-bad-reused-digest",
            hypothesis="Reusing parent digest instead of fresh joint measurement",
            fingerprint=fp_stack,
            baseline_source_digest=fp_base.source_digest,
            parent_exp_ids=("exp-p1", "exp-p2"),
            candidate_metric=1210.0,
            joint_measurement_digest=p1_digest,
        )

    # 4) All-zero joint_measurement_digest forbidden.
    with pytest.raises(UnmeasuredCompositeSpeedupError):
        _record_ab_measurement(
            ledger,
            camp_comp,
            exp_id="exp-bad-zero-digest",
            hypothesis="All-zero fake joint digest",
            fingerprint=fp_stack,
            baseline_source_digest=fp_base.source_digest,
            parent_exp_ids=("exp-p1", "exp-p2"),
            candidate_metric=1210.0,
            joint_measurement_digest="sha256:" + "0" * 64,
        )

    # Confirm all 4 rejected writes rolled back completely (still exactly 2 experiments in SQLite).
    assert len(ledger.list_experiments(camp_comp)) == 2

    # 5) Fresh joint AB/BA measurement + unique non-zero digest + ablation_retained=True succeeds.
    good_joint = _record_ab_measurement(
        ledger,
        camp_comp,
        exp_id="exp-joint-verified",
        hypothesis="Fresh joint AB/BA of p1+p2 with ablation verified",
        fingerprint=fp_stack,
        baseline_source_digest=fp_base.source_digest,
        parent_exp_ids=("exp-p1", "exp-p2"),
        candidate_metric=1220.0,
        ablation_retained=True,
    )
    assert good_joint.record.gate_verdict.verdict == "supported"
    assert good_joint.record.gate_verdict.joint_measurement_verified is True
    assert good_joint.record.gate_verdict.distill_ready is True
    assert len(ledger.list_experiments(camp_comp)) == 3

    # ------------------------------------------------------------------
    # Part B: HAR-33 model-free stagnation detection vs infra failure repair
    # ------------------------------------------------------------------
    camp_stag = "camp-har33-stagnation"
    ledger.init_campaign(camp_stag, goal="Verify HAR-33 infra vs algorithmic stall")

    st0 = ledger.get_campaign_status(camp_stag)
    assert st0.stagnation.status == "no_attempts"
    assert st0.stagnation.algorithmic_stagnation is False

    # 3 consecutive infra failures -> MUST emit repair_execution_conditions (NEVER stalled).
    for idx, rstatus in enumerate(("timeout", "infra_failed", "compile_failed"), start=1):
        fp_inf = _next_commit_fp(f"infra_attempt_{idx}", f"cfg-infra-{idx}")
        ledger.record_experiment(
            camp_stag,
            exp_id=f"exp-infra-{idx}",
            hypothesis=f"Infra fault #{idx}",
            fingerprint=fp_inf,
            baseline_source_digest=fp_base.source_digest,
            run_status=rstatus,  # type: ignore[arg-type]
            compile_ok=(rstatus != "compile_failed"),
        )

    st_infra = ledger.get_campaign_status(camp_stag)
    assert st_infra.stagnation.status == "repair_execution_conditions"
    assert st_infra.stagnation.algorithmic_stagnation is False
    assert st_infra.stagnation.infra_failure_count == 3
    assert st_infra.stagnation.stalled_count == 0
    assert st_infra.stagnation.recommended_action == "repair_environment"

    # 2 distinct refuted commits -> monitoring (2/3).
    fp_ref1 = _next_commit_fp("refuted_algo_1", "cfg-ref-1")
    fp_ref2 = _next_commit_fp("refuted_algo_2", "cfg-ref-2")
    for eid, fp_ref in (("exp-ref-1", fp_ref1), ("exp-ref-2", fp_ref2)):
        res = _record_ab_measurement(
            ledger,
            camp_stag,
            exp_id=eid,
            hypothesis="Attempt that regresses throughput",
            fingerprint=fp_ref,
            baseline_source_digest=fp_base.source_digest,
            candidate_metric=920.0,
        )
        assert res.record.gate_verdict.verdict == "refuted"

    st_mon = ledger.get_campaign_status(camp_stag)
    assert st_mon.stagnation.status == "monitoring"
    assert st_mon.stagnation.stalled_count == 2
    assert st_mon.stagnation.algorithmic_stagnation is False

    # Re-refuting the SAME source_digest with a different config must NOT push stalled_count to 3.
    fp_ref2_same_src = build_experiment_fingerprint(repo_dir, config_key="cfg-ref-2-alt")
    assert fp_ref2_same_src.source_digest == fp_ref2.source_digest
    _record_ab_measurement(
        ledger,
        camp_stag,
        exp_id="exp-ref-2-dup-hash",
        hypothesis="Same commit with tweaked config still refuted",
        fingerprint=fp_ref2_same_src,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=930.0,
    )
    st_dup = ledger.get_campaign_status(camp_stag)
    assert st_dup.stagnation.status == "monitoring"
    assert st_dup.stagnation.stalled_count == 2
    assert st_dup.stagnation.algorithmic_stagnation is False

    # 3rd DISTINCT refuted source digest triggers HAR-33 algorithmic stagnation (`stalled`).
    fp_ref3 = _next_commit_fp("refuted_algo_3", "cfg-ref-3")
    _record_ab_measurement(
        ledger,
        camp_stag,
        exp_id="exp-ref-3",
        hypothesis="Third distinct algorithmic attempt refuted",
        fingerprint=fp_ref3,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=910.0,
    )
    records_stalled = ledger.list_experiments(camp_stag)
    t0 = time.perf_counter()
    verdict_stalled = assess_stagnation(records_stalled, consecutive_limit=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"HAR-33 stagnation scan too slow: {elapsed_ms:.2f}ms"
    assert verdict_stalled.status == "stalled"
    assert verdict_stalled.algorithmic_stagnation is True
    assert verdict_stalled.promotion_ready is True
    assert verdict_stalled.stalled_count == 3
    assert len(verdict_stalled.distinct_refuted_hashes) == 3
    assert verdict_stalled.recommended_action == "pivot_optimization_direction"
    assert verdict_stalled.infra_failure_count == 3

    # A new verified improvement resets the consecutive stagnation streak back to progressing.
    fp_breakthrough = _next_commit_fp("breakthrough_opt", "cfg-win")
    win = _record_ab_measurement(
        ledger,
        camp_stag,
        exp_id="exp-win",
        hypothesis="Breakthrough kernel fusion beats baseline by 18%",
        fingerprint=fp_breakthrough,
        baseline_source_digest=fp_base.source_digest,
        candidate_metric=1180.0,
    )
    assert win.record.gate_verdict.verdict == "supported"
    st_prog = ledger.get_campaign_status(camp_stag)
    assert st_prog.stagnation.status == "progressing"
    assert st_prog.stagnation.algorithmic_stagnation is False
    assert st_prog.stagnation.stalled_count == 0
    assert st_prog.best_supported and st_prog.best_supported.exp_id == "exp-win"
