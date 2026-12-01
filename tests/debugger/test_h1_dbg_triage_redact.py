# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for debugger triage redaction and capsule external bytes blobs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.redact import redact_local
from mindie_agent.debugger import capsule as cap
from mindie_agent.debugger.cli import cmd_triage
from mindie_agent.debugger.triage import audit_proc_pid, triage_ascend_plog


def _isolate_mindie_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    data_home = tmp_path / "data"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))
    return data_home


_VLLM_API_KEY = "sk-" + "proj-abcdef1234567890abcdef12"
_HF_TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
_CUSTOM_HF_TOKEN = "custom_hf_" + "secret_12345"
_PROXY_PASSWORD = "ProxyPass" + "999"
_HOME_PATH = "/home/alice"
_VLLM_ENV_SECRET = "vllm_secret_key_" + "99887766"
_HOST_IP = "192.0.2.40"
_PROXY_IP = "198.51.100.9"
_PEER_IP = "203.0.113.100"

SEEDED_SECRETS: tuple[str, ...] = (
    _VLLM_ENV_SECRET,
    _VLLM_API_KEY,
    _HF_TOKEN,
    _CUSTOM_HF_TOKEN,
    f"corpuser:{_PROXY_PASSWORD}",
    "rack06",
    "rack-08",
    "rack_12",
)


@pytest.mark.tier1
def test_h1_triage_redacts_secrets_proxy_and_rackids_in_report_stdout_and_spill(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CTX06-DBG-TRIAGE-REDACT-001: Triage redacts credentials and rack IDs before JSON and spill writes."""
    data_home = _isolate_mindie_env(monkeypatch, tmp_path)

    # 1. Build a log file with >=25 fault events and context lines carrying every seeded secret so
    # the serialized JSON payload exceeds 16 KiB and triggers $MINDIE_DATA_HOME/spills/*.json!
    log_file = tmp_path / "plog_rack06_rank0.log"
    lines: list[str] = []
    for idx in range(28):
        lines.append(
            f"2026-11-29 10:00:{idx:02d}.001 [INFO] env VLLM_API_KEY={_VLLM_ENV_SECRET} "
            f"HUGGING_FACE_HUB_TOKEN={_HF_TOKEN} host={_HOST_IP} node=rack06"
        )
        lines.append(
            f"2026-11-29 10:00:{idx:02d}.002 [INFO] proxy=http://corpuser:{_PROXY_PASSWORD}@{_PROXY_IP}:8080 "
            f"VLLM_API_KEY={_VLLM_API_KEY} HUGGING_FACE_HUB_TOKEN={_CUSTOM_HF_TOKEN}"
        )
        lines.append(
            f"2026-11-29 10:00:{idx:02d}.003 [ERROR] [rank_id: {idx % 8}] RTS 507015 AICORE_ERROR MTE2 "
            f"on rack-08 / rack_12 peer={_PEER_IP} path={_HOME_PATH}/rack06/model_{idx}.bin "
            + ("diag_pad_" * 14)
        )
        lines.append(
            f"2026-11-29 10:00:{idx:02d}.500 [ERROR] [rank_id: 7] EL0004 HCCL_EXEC_TIMEOUT waiting for "
            f"{_HOST_IP} rack06 proxy http://corpuser:{_PROXY_PASSWORD}@{_PROXY_IP}:8080"
        )
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Fake /proc/<pid>/{environ,maps} audit containing a rack ID and documentation IP
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "4242"
    pid_dir.mkdir(parents=True)
    (pid_dir / "environ").write_bytes(
        b"\x00".join(
            [
                f"ASCEND_PROCESS_LOG_PATH={_HOME_PATH}/rack06/{_HOST_IP}/logs".encode(),
                b"HCCL_SOCKET_IFNAME=eth0",
                f"ASCEND_CUSTOM_OPP_PATH={_HOME_PATH}/rack-08/opp".encode(),
            ]
        )
    )
    (pid_dir / "maps").write_text(
        f"7f000000-7f001000 r-xp 00000000 00:00 0 {_HOME_PATH}/rack06/libascendcl.so\n",
        encoding="utf-8",
    )

    proc_audit = audit_proc_pid(4242, proc_root=proc_root)
    audit_blob = json.dumps(
        {
            "env": proc_audit.ascend_env,
            "warn": proc_audit.env_drift_warnings,
            "libs": proc_audit.loaded_ascend_libs,
        }
    )
    for secret in ("rack06", "rack-08", _HOME_PATH):
        assert secret not in audit_blob, f"ProcAuditSummary leaked {secret!r}: {audit_blob}"

    # 3. Direct triage_ascend_plog report redaction (local + remote decode)
    rep = triage_ascend_plog(files=[log_file], pid=4242, proc_root=proc_root)
    assert rep.status == "diagnosed"
    assert rep.top_events
    rep_blob = json.dumps(
        {
            "events": [
                {
                    "source_file": e.source_file,
                    "summary": e.summary,
                    "excerpt": e.context_excerpt,
                }
                for e in rep.top_events
            ],
            "cascading": rep.cascading_timeout_lines,
            "actions": rep.next_actions,
        }
    )
    for secret in (*SEEDED_SECRETS, _HOME_PATH):
        assert secret not in rep_blob, f"TriageReport leaked {secret!r}"

    def _fake_remote_runner(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        del target, script, payload
        return {
            "schema": "mindie-triage/2",
            "status": "diagnosed",
            "executed_remotely": True,
            "root_cause_category": "aicore_exception",
            "root_cause_code": "507015",
            "root_cause_rank": 0,
            "root_cause_timestamp": "2026-11-29T10:00:01",
            "domain": "aicore_compute_or_memory_fault",
            "peak_rss_kib": None,
            "files_required": 1,
            "scan_complete": True,
            "proc_audit": None,
            "files_scanned": 1,
            "bytes_scanned": 512,
            "top_events": [
                {
                    "rank_id": 0,
                    "timestamp": "2026-11-29T10:00:01",
                    "category": "aicore_exception",
                    "severity": "critical",
                    "error_code": "507015",
                    "aicore_subunit": "MTE2",
                    "source_file": f"{_HOME_PATH}/rack06/plog.log",
                    "line_number": 10,
                    "summary": f"VLLM_API_KEY={_VLLM_ENV_SECRET} peer={_HOST_IP} on rack-08",
                    "context_excerpt": [
                        f"HUGGING_FACE_HUB_TOKEN={_HF_TOKEN}",
                        f"proxy=http://corpuser:{_PROXY_PASSWORD}@{_PROXY_IP}:8080",
                    ],
                }
            ],
            "cascading_timeout_lines": [f"EL0004 timeout waiting for rack_12 {_PEER_IP}"],
            "next_actions": [f"Check node rack06 at {_HOST_IP}"],
        }

    remote_rep = triage_ascend_plog(target_spec="rack06:/var/log/ascend", remote_runner=_fake_remote_runner)
    remote_blob = json.dumps(
        {
            "events": [
                {"source_file": e.source_file, "summary": e.summary, "excerpt": e.context_excerpt}
                for e in remote_rep.top_events
            ],
            "cascading": remote_rep.cascading_timeout_lines,
            "actions": remote_rep.next_actions,
        }
    )
    assert _PEER_IP in remote_blob
    for secret in (_VLLM_ENV_SECRET, _HF_TOKEN, f"corpuser:{_PROXY_PASSWORD}", "rack06", "rack-08", "rack_12", _HOME_PATH):
        assert secret not in remote_blob, f"Remote TriageReport leaked {secret!r}"

    # 4. CLI cmd_triage --json triggers spill (>16 KiB) and BOTH stdout AND spill file MUST have 0 leaks!
    rc = cmd_triage(["--file", str(log_file), "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    stdout_text = captured.out
    env = json.loads(stdout_text)
    assert env["spill"] is not None, "Expected >16 KiB triage payload to trigger spill write"
    spill_path = Path(env["spill"]["path"])
    assert spill_path.is_file()
    assert spill_path.parent == data_home / "spills"
    spill_text = spill_path.read_text(encoding="utf-8")

    for label, blob in (("stdout", stdout_text), ("spill", spill_text)):
        for secret in (*SEEDED_SECRETS, _HOME_PATH):
            assert secret not in blob, f"CLI triage {label} leaked {secret!r}"
        res, _ = redact_local(blob)
        assert not res.findings, f"CLI triage {label} still had redact_local findings: {res.findings}"


@pytest.mark.tier1
def test_h1_capsule_stores_large_raw_bytes_as_external_verified_blobs(tmp_path: Path) -> None:
    """RC3A-PROD02-CAPSULE-BYTES-RSS-001: Large bytes (>64 KiB) stored as external blobs, not base64 in manifest.json."""
    rng = random.Random(20261129)
    large_bytes = rng.randbytes(256 * 1024)
    large_bytearray = bytearray(rng.randbytes(128 * 1024))
    small_bytes = b"small-inline-bytes"

    tree = {
        "large_b": large_bytes,
        "large_ba": large_bytearray,
        "small_b": small_bytes,
        "meta": {"tag": "h1-capsule-blob-test"},
    }

    cap_dir = tmp_path / "cap_dir"
    cap.save_capsule(cap_dir, tree, post_tree={"dup": large_bytes}, compression="none")

    manifest_size = (cap_dir / "manifest.json").stat().st_size
    assert manifest_size < 16 * 1024, (
        f"manifest.json bloated to {manifest_size} B (large bytes were base64-inlined instead of externalized)"
    )
    sums_text = (cap_dir / "SHA256SUMS").read_text(encoding="utf-8")
    bin_files = sorted(p.name for p in cap_dir.glob("bytes_*.bin"))
    assert len(bin_files) == 2, f"Expected 2 external binary blobs (deduped across pre/post), got {bin_files}"
    for bname in bin_files:
        assert bname in sums_text, f"External blob {bname} missing from SHA256SUMS"

    loaded = cap.load_capsule(cap_dir)
    assert type(loaded.pre_tree["large_b"]) is bytes
    assert loaded.pre_tree["large_b"] == large_bytes
    assert type(loaded.pre_tree["large_ba"]) is bytearray
    assert loaded.pre_tree["large_ba"] == large_bytearray
    assert loaded.pre_tree["small_b"] == small_bytes
    assert loaded.post_tree["dup"] == large_bytes

    # .mcap.tar archive round-trip works identically
    tar_path = tmp_path / "cap.mcap.tar"
    cap.save_capsule(tar_path, tree, compression="none")
    loaded_tar = cap.load_capsule(tar_path)
    assert loaded_tar.pre_tree["large_b"] == large_bytes
    assert loaded_tar.pre_tree["large_ba"] == large_bytearray

    # Tampering with an external blob MUST fail checksum verification
    tampered = cap_dir / bin_files[0]
    raw = bytearray(tampered.read_bytes())
    raw[0] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(cap.CapsuleIntegrityError):
        cap.load_capsule(cap_dir)
