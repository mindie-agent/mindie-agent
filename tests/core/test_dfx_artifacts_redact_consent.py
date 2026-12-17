# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify diagnostic artifacts, host and runtime metadata, redaction, and consent."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mindie_agent.core import (
    consent,
    host_spec,
    observability,
    outcome,
    platform,
    redact,
    result,
    runtime,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# 1. DFX Contracts: outcome, result, observability, lazy dfx_trace, artifacts
# =============================================================================


@pytest.mark.tier0
def test_effect_state_degraded_reason_spill_pointer_and_tool_result_invariants() -> None:
    """DFX §1.3 + Swarm U §4.3: EffectState, DegradedReason, SpillPointer, 7 DFX fields (NO diag_ref)."""
    assert [e.value for e in outcome.EffectState] == ["not_applied", "completed", "failed", "unknown"]

    err = outcome.LockContentionError(Path("/tmp/x.lock"))
    assert err.effect_state is outcome.EffectState.NOT_APPLIED
    assert err.retryable is True

    corrupt = outcome.StateCorruptError(Path("/tmp/bad.json"), "Expecting value")
    assert corrupt.error_code == "STATE_CORRUPT"
    assert corrupt.effect_state is outcome.EffectState.NOT_APPLIED
    assert corrupt.retryable is False
    assert corrupt.exit_code is outcome.ExitCode.RUNTIME_ERROR

    reason = result.DegradedReason(
        code="sim_accel_fallback",
        component="sim",
        fallback_used="python_fallback",
        original_error="libmindie_sim_accel.so missing",
        impact="slower runtime",
        stage="solver",
    )
    spill = result.SpillPointer(
        path="/tmp/spill.json",
        bytes=24_000,
        sha256="a" * 64,
        preview_fields=("hosts", "summary"),
    )
    base = result.ToolResult(
        outcome=outcome.OutcomeState.SUCCEEDED,
        op_id="op_test01",
        payload={"ok": True},
        spill=spill,
        effect_state=outcome.EffectState.COMPLETED,
    )
    assert not hasattr(base, "diag_ref"), "ToolResult MUST NOT define redundant diag_ref field"
    assert base.degraded is False
    assert base.degraded_reasons == ()

    degraded = result.attach_degraded_reason(base, reason)
    assert degraded.degraded is True
    assert degraded.degraded_reasons == (reason,)
    assert degraded.spill == spill

    # Invariant: degraded <-> bool(degraded_reasons)
    with pytest.raises(ValueError):
        result.ToolResult(outcome=outcome.OutcomeState.SUCCEEDED, op_id="op_bad1", degraded=True)
    with pytest.raises(ValueError):
        result.ToolResult(
            outcome=outcome.OutcomeState.SUCCEEDED,
            op_id="op_bad2",
            degraded=False,
            degraded_reasons=(reason,),
        )

    # Invariant: effect_state == UNKNOWN requires retryable=False and non-empty reconcile_command
    with pytest.raises(ValueError):
        result.ToolResult(
            outcome=outcome.OutcomeState.UNKNOWN,
            op_id="op_bad3",
            effect_state=outcome.EffectState.UNKNOWN,
            retryable=True,
            reconcile_command="ssh host ps -ef",
        )
    with pytest.raises(ValueError):
        result.ToolResult(
            outcome=outcome.OutcomeState.UNKNOWN,
            op_id="op_bad4",
            effect_state=outcome.EffectState.UNKNOWN,
            retryable=False,
            reconcile_command="",
        )

    valid_unknown = result.ToolResult(
        outcome=outcome.OutcomeState.UNKNOWN,
        op_id="op_ok_unknown",
        effect_state=outcome.EffectState.UNKNOWN,
        retryable=False,
        reconcile_command="mindie-agent lease status h1 --json",
        native_escape_hint="ssh h1 'npu-smi info'",
        original_error="SSH connection dropped mid-write",
    )
    assert valid_unknown.effect_state is outcome.EffectState.UNKNOWN


@pytest.mark.tier1
def test_op_trace_collector_phase_timer_and_explicit_outcome_override() -> None:
    """DFX §1.3 & MA-P0-01: ContextVar OpTraceCollector + set_trace_outcome overrides normal return."""
    captured: list[observability.OpTraceSnapshot] = []
    observability.register_trace_sink(lambda snap: captured.append(snap))
    try:
        with observability.trace_operation(
            "sim.report",
            surface="bridge",
            op_id="op_fixed1234",
            host_family="codex",
            slow_threshold_ms=5000.0,
        ) as collector:
            assert collector.op_id == "op_fixed1234"
            assert observability.get_active_trace() is collector
            with observability.phase_timer("solver_ms"):
                time.sleep(0.02)
            observability.record_phase_ms("model_load_ms", 12.5)
            observability.record_lock_wait("/tmp/a.lock", 4.2)
            observability.record_subprocess_exec(
                ["python3", "-m", 'mindie_agent.sim', "report"],
                exit_code=1,
                duration_ms=21.0,
                stderr_tail="failed on /Users/alice/secret.py",
            )
            observability.record_degraded("sim_fallback", "c11 missing -> python")
            observability.attach_domain_telemetry("sim_provenance", {"backend_used": "python_fallback"})
            # Non-exception return-value error must override default SUCCEEDED!
            observability.set_trace_outcome(
                outcome.OutcomeState.FAILED,
                error_code="SIM_FAILED",
                original_error="non-zero return without exception",
                effect_state=outcome.EffectState.NOT_APPLIED,
            )

        assert observability.get_active_trace() is None
        assert len(captured) == 1
        snap = captured[0]
        assert snap.op_id == "op_fixed1234"
        assert snap.outcome is outcome.OutcomeState.FAILED
        assert snap.error_code == "SIM_FAILED"
        assert snap.effect_state is outcome.EffectState.NOT_APPLIED
        assert snap.degraded is True
        assert snap.lock_wait_ms >= 4.2
        assert snap.lock_key == "/tmp/a.lock"
        timings = dict(snap.phase_timings_ms)
        assert "solver_ms" in timings and "model_load_ms" in timings and "total_ms" in timings
        assert snap.bottleneck_phase in timings and snap.bottleneck_phase != "total_ms"

        # Verify lazy core.dfx_trace builds redacted mindie-dfx-trace/1 event & parses sentinel
        from mindie_agent.core import dfx_trace

        event = dfx_trace.build_redacted_trace_event(snap)
        assert event.schema == "mindie-dfx-trace/1"
        assert event.op_id == "op_fixed1234"
        assert event.subprocess_summary is not None
        assert "/Users/alice/" not in event.subprocess_summary.stderr_tail
        line = event.to_json_line()
        parsed = json.loads(line)
        assert parsed["schema"] == "mindie-dfx-trace/1"
        assert parsed["op_id"] == "op_fixed1234"
        assert parsed["outcome"] == "failed"

        # Enforce <= 16,384 B cascade trimming on huge degraded_reasons / stderr
        huge_snap = observability.OpTraceSnapshot(
            op_id="op_huge",
            parent_op_id=None,
            surface="bridge",
            command_or_tool="sim.sweep",
            host_family="codex",
            outcome=outcome.OutcomeState.SUCCEEDED,
            effect_state=outcome.EffectState.NOT_APPLIED,
            degraded=True,
            degraded_reasons=tuple((f"code_{i}", "x" * 200) for i in range(150)),
            phase_timings_ms=(("solver_ms", 100.0), ("total_ms", 100.0)),
            bottleneck_phase="solver_ms",
            total_ms=100.0,
            slow_threshold_ms=5000.0,
            lock_wait_ms=0.0,
            lock_key=None,
            error_code=None,
            original_error=None,
            evidence_ref=None,
            subprocess_records=(),
            domain_telemetry=(),
        )
        trimmed_line = dfx_trace.build_redacted_trace_event(huge_snap).to_json_line(max_bytes=4096)
        assert len(trimmed_line.encode("utf-8")) <= 4096
        trimmed_obj = json.loads(trimmed_line)
        assert trimmed_obj["op_id"] == "op_huge"
        assert trimmed_obj["command_or_tool"] == "sim.sweep"

        child_env = dfx_trace.dfx_child_env("op_fixed1234")
        assert child_env["MINDIE_DFX_OP_ID"] == "op_fixed1234"
        parsed_sentinel = dfx_trace.parse_dfx_trace_sentinel(
            'some log\n__MINDIE_DFX_TRACE__ {"op_id":"op_fixed1234","solver_ms":12.3}\n'
        )
        assert parsed_sentinel is not None and parsed_sentinel["op_id"] == "op_fixed1234"
    finally:
        observability.register_trace_sink(None)


@pytest.mark.tier1
def test_core_artifacts_run_manifest_atomic_crud_and_corrupt_loud_fail(tmp_path: Path) -> None:
    """Swarm U §4.5: RunArtifactRef & RunManifest atomic CRUD + path traversal guard + Loud Fail."""
    from mindie_agent.core import artifacts

    assert artifacts.read_run_manifest("exp-001", data_home=tmp_path) is None
    ref1 = artifacts.RunArtifactRef(
        kind="sim_screen",
        schema="mindie-sim-screen/1",
        path=str(tmp_path / "sim.json"),
        sha256="a" * 64,
        created_at="2026-11-29T12:00:00Z",
        exp_id="exp-001",
        run_id="run-1",
        target_host="ascend-node-1",
    )
    manifest = artifacts.register_run_artifact(
        "exp-001",
        ref1,
        campaign_id="camp-1",
        active_run_id="run-1",
        data_home=tmp_path,
    )
    assert manifest.exp_id == "exp-001"
    assert manifest.campaign_id == "camp-1"
    assert manifest.refs == (ref1,)

    loaded = artifacts.read_run_manifest("exp-001", data_home=tmp_path)
    assert loaded == manifest

    campaign_path = artifacts.resolve_run_manifest_path("exp-001", campaign_id="camp-1", data_home=tmp_path)
    campaign_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(outcome.StateCorruptError):
        artifacts.read_run_manifest("exp-001", data_home=tmp_path)
    artifacts.write_run_manifest(manifest, data_home=tmp_path)

    other = artifacts.RunManifest("exp-001", campaign_id="camp-2")
    artifacts.write_run_manifest(other, data_home=tmp_path)
    with pytest.raises(ValueError, match="Ambiguous run manifest"):
        artifacts.read_run_manifest("exp-001", data_home=tmp_path)
    assert artifacts.read_run_manifest("exp-001", campaign_id="camp-1", data_home=tmp_path) == manifest
    assert artifacts.read_run_manifest("exp-001", campaign_id="missing", data_home=tmp_path) is None

    unscoped = artifacts.register_run_artifact("exp-001", ref1, data_home=tmp_path)
    assert unscoped.campaign_id is None
    assert artifacts.read_run_manifest("exp-001", data_home=tmp_path) == unscoped

    artifacts.write_active_campaign(
        exp_id="exp-001", campaign_id="camp-1", active_run_id="run-1", data_home=tmp_path
    )
    camp = artifacts.read_active_campaign(data_home=tmp_path)
    assert camp is not None and camp["exp_id"] == "exp-001"

    # Path traversal rejected
    with pytest.raises(ValueError):
        artifacts.resolve_run_manifest_path("../escape", data_home=tmp_path)

    # Corrupt manifest -> Loud Fail (StateCorruptError), disk untouched
    m_path = artifacts.resolve_run_manifest_path("exp-001", data_home=tmp_path)
    m_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(outcome.StateCorruptError) as exc_info:
        artifacts.read_run_manifest("exp-001", data_home=tmp_path)
    assert exc_info.value.error_code == "STATE_CORRUPT"
    assert m_path.read_text(encoding="utf-8") == "{corrupt"


@pytest.mark.tier1
def test_core_api_does_not_eagerly_import_lazy_tier2_modules() -> None:
    """Importing core.api leaves core.cli_kit, core.net, and core.dfx_trace unloaded."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    code = (
        "import sys, mindie_agent.core, mindie_agent.core.api\n"
        "for m in ('mindie_agent.core.cli_kit', 'mindie_agent.core.net', 'mindie_agent.core.dfx_trace'):\n"
        "    assert m not in sys.modules, f'Unexpectedly imported {m}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# =============================================================================
# 2. core/host_spec.py & core/runtime.py
# =============================================================================


@pytest.mark.tier1
def test_host_spec_sysfs_failure_returns_unknown_and_records_degraded_never_a2(
    tmp_path: Path,
) -> None:
    """MA-P0-11: a failed PCI scan reports an unknown architecture and degraded trace."""
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    (dev_dir / "davinci0").touch()
    (dev_dir / "davinci1").touch()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 4096 kB\nMemAvailable: 2048 kB\n", encoding="ascii")
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/\n", encoding="ascii")

    snaps: list[observability.OpTraceSnapshot] = []
    observability.register_trace_sink(snaps.append)
    try:
        with observability.trace_operation("host.detect"):
            spec = host_spec.detect_host_spec(
                platform_override=platform.PlatformKind.LINUX,
                meminfo_path=meminfo,
                cgroup_path=cgroup,
                cgroup_root=tmp_path,
                container_markers=(),
                proc_cgroup_path=cgroup,
                dev_dir=dev_dir,
                pci_devices_dir=tmp_path / "no_sysfs_pci",
            )
        assert spec.npu_arch == "unknown"
        assert spec.phy_ids == (0, 1)
        assert snaps and snaps[0].degraded is True
        assert any(code == "npu_arch_undetected" for code, _ in snaps[0].degraded_reasons)
    finally:
        observability.register_trace_sink(None)


@pytest.mark.tier1
def test_runtime_corrupt_pointers_json_loud_fails_without_modifying_disk(tmp_path: Path) -> None:
    """MA-P1 / DFX §1.2: corrupt runtime/pointers.json raises StateCorruptError loudly."""
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir()
    ptr = rt_dir / "pointers.json"
    ptr.write_text("{broken-json", encoding="utf-8")
    with pytest.raises(outcome.StateCorruptError) as exc_info:
        runtime.runtime_version_info(data_home=tmp_path)
    assert exc_info.value.error_code == "STATE_CORRUPT"
    assert ptr.read_text(encoding="utf-8") == "{broken-json"


# =============================================================================
# 3. core/redact.py & core/consent.py
# =============================================================================


@pytest.mark.tier1
def test_redact_json_quoted_secrets_headers_and_bare_home_paths() -> None:
    """REQ-009 / REQ-028: JSON-quoted secrets/headers, JSON-escaped Win paths, bare homes, IPv6 ULA."""
    json_password = "JsonSecret" + "Password99!"
    bearer_token = "abcdef" + "1234567890TOKENXYZ"
    api_key = "sk-" + "live-abcdef1234567890"
    ula = "fd00:" + ":1"
    corp_hostname = "api.svc.corp." + "internal"

    payload = json.dumps(
        {
            "password": json_password,
            "Authorization": f"Bearer {bearer_token}",
            "BasicAuth": "Authorization: Basic dXNlcjpwYXNzMTIzNDU2",
            "hw_ak": "HPUA9876543210ABCDEF",
            "hw_sk": "ZzYyXxWwVvUuTtSsRrQqPpOoNnMmLlKk12345678",
            "X-API-Key": api_key,
            "Cookie": "session_id=top_secret_cookie_val",
            "win_path": "C:\\Users\\" + r"winuser\code\app.py",
            "bare_win": "C:\\Users\\" + "barewin",
            "bare_mac": "/Users/" + "macdev",
            "bare_linux": "/home/" + "linuser",
            "ipv6_ula": ula,
            "corp_host": corp_hostname,
        },
        ensure_ascii=False,
    )
    extra = "HOME=/Users/" + "baremac\nUSERPROFILE=C:\\Users\\" + "winbare\nlink=fe80::1\n"
    res, _ = redact.redact_local(payload + "\n" + extra)
    out = res.redacted_text
    for leaked in (
        json_password,
        bearer_token,
        "dXNlcjpwYXNzMTIzNDU2",
        "HPUA9876543210ABCDEF",
        "ZzYyXxWwVvUuTtSsRrQqPpOoNnMmLlKk12345678",
        api_key,
        "top_secret_cookie_val",
        "winuser",
        "barewin",
        "macdev",
        "linuser",
        "baremac",
        "winbare",
        ula,
        "fe80::1",
        corp_hostname,
    ):
        assert leaked not in out, f"REQ-009/028 leak remained after redact_local: {leaked!r}\nout={out}"


@pytest.mark.case_timeout(60)
@pytest.mark.tier1
def test_scan_source_files_zero_false_positives_on_real_src_and_catches_injected_secrets(
    tmp_path: Path,
) -> None:
    'REQ-011: scan_source_files on real mindie_agent/ has 0 false positives while catching real leaks.'
    source_password = "RealHardcoded" + "Password123"
    github_pat = "ghp_" + "1234567890abcdefghij1234567890abcd"
    private_ip = "10." + "22.33.44"

    src_files = sorted(
        p for p in (REPO_ROOT / "mindie_agent").rglob("*.py") if "__pycache__" not in p.parts
    )
    assert len(src_files) > 20
    real_findings = redact.scan_source_files(src_files, repo_root=REPO_ROOT)
    assert real_findings == (), (
        f"scan_source_files produced {len(real_findings)} false positives on clean src/:\n"
        + "\n".join(f"  {f.rule_id} {f.path}:{f.line}:{f.col}" for f in real_findings[:15])
    )

    # Inject real-shaped secrets into a temp repo and verify ALL are caught
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    dirty = fake_repo / "leaky.py"
    dirty.write_text(
        f'DB_PASS = {{"password": "{source_password}"}}\n'
        f'API_TOKEN = "{github_pat}"\n'
        f"SSH_CFG = '''\nHostName {private_ip}\n'''\n"
        f"CONFIG = 'token={source_password}'\n"
        f'credentials = {{"token": "{source_password}"}}\n'
        f"CONFIG_BLOB = '''\ntoken = {source_password}\n'''\n",
        encoding="utf-8",
    )
    caught = redact.scan_source_files([dirty], repo_root=fake_repo)
    caught_rules = {f.rule_id for f in caught}
    assert "password_assignment" in caught_rules
    assert "r2_github_pat" in caught_rules
    assert "r4_ssh_hostname_cfg" in caught_rules or "r4_rfc1918_10" in caught_rules
    assert {1, 6, 7, 9} <= {finding.line for finding in caught if finding.rule_id == "password_assignment"}


@pytest.mark.tier1
def test_per_token_quantization_aliases_are_not_credentials(tmp_path: Path) -> None:
    source = tmp_path / "modes.py"
    source.write_text(
        'aliases = {"per_token": "per_token", "w8a8_pertoken": "w8a8_dynamic"}\n'
        'QUANT_MODE_HIF8_PERTOKEN = 8\n'
        'options = {"per_token": "credential_value", "w8a8_pertoken": "unknown"}\n'
        'api_token = "per_token"\n'
        'QUANT_MODE_HIF8_PERTOKEN = "credential_value"\n',
        encoding="utf-8",
    )
    findings = redact.scan_source_files([source], repo_root=tmp_path)
    assert [f.line for f in findings if f.rule_id == "password_assignment"] == [3, 3, 5]
    assert [f.line for f in findings if f.rule_id == "r2_env_secret_assign"] == [4]
    assert redact.redact_local('{"per_token": "per_token"}')[0].findings


@pytest.mark.tier1
def test_source_token_heuristics_preserve_credential_findings(tmp_path: Path) -> None:
    source = tmp_path / "tags.py"
    source.write_text(
        'group_token = "__GROUP_END__"\n'
        'render_token = "item" + "label"\n'
        'token = "203_" + render_token\n'
        'tags = {"token": "batch_ready", "format": "text"}\n'
        'labels = {"Display Token": "显示标记"}\n'
        'token = "q7"\n',
        encoding="utf-8",
    )
    assert redact.scan_source_files([source], repo_root=tmp_path) == ()

    long_value = "real_secret_value_1234567890"
    mixed_value = "D9f2_Kq8!s4Z"
    leaky = tmp_path / "leaky.py"
    leaky.write_text(
        'blob = """token = "q7"\n'
        'token = "__GROUP_END__"\n'
        '"""\n'
        """text = 'token = "q7"'\n"""
        '# token = "q7"\n'
        f'credentials = {{"token": "{long_value}"}}\n'
        'def load():\n'
        f'    token = "{mixed_value}"\n'
        """formatted = f'token = "q7"'\n"""
        'mode = "read"  # token = "q7"\n'
        'api_token = "q7"\n'
        'auth_token = "__GROUP_END__"\n'
        'access_token = "203_" + mode\n'
        'credentials = {"Bearer Token": "Auth Value", "password": "q7"}\n'
        'token = "' + "hf_" + 'AbC9"\n'
        'token = "' + "ghp_" + 'AbC9"\n'
        'token = "' + "sk-" + 'AbC9"\n'
        'token = "' + "AKIA" + 'ABCD"\n'
        f'token = "item" + "{mixed_value}"\n'
        'credentials = {"token": "' + "hf_" + 'abcd"}\n',
        encoding="utf-8",
    )
    broken = tmp_path / "broken.py"
    broken.write_text('token = "q7"\ndef broken(\n', encoding="utf-8")
    findings = redact.scan_source_files([leaky, broken], repo_root=tmp_path)
    assert {f.line for f in findings if f.path == "leaky.py"} == {1, 2, 4, 5, 6, *range(8, 21)}
    assert {f.line for f in findings if f.path == "broken.py"} == {1}

    for raw, sensitive in (
        ('token = "910_"', "910_"),
        ('token = "a5"', "a5"),
        ('{"token": "cache", "conv": 1}', "cache"),
        ("/home/alice/x", "alice"),
    ):
        result, _ = redact.redact_local(raw)
        assert result.findings and sensitive not in result.redacted_text


@pytest.mark.tier1
@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_scan_source_files_streams_python_above_byte_limit(tmp_path: Path, newline: bytes) -> None:
    prefix = b'token = "q7"' + newline + b"# "
    at_limit = prefix + "界".encode() * 3200
    small = tmp_path / "at_limit.py"
    small.write_bytes(at_limit)
    large = tmp_path / "above_limit.py"
    large.write_bytes(at_limit + b" ")

    findings = redact.scan_source_files(
        [small, large], repo_root=tmp_path, max_python_source_bytes=len(at_limit),
    )
    assert [(f.path, f.line, f.rule_id) for f in findings] == [
        ("above_limit.py", 1, "password_assignment"),
    ]


@pytest.mark.tier1
def test_consent_fail_closed_when_project_roots_set_and_project_path_is_none(tmp_path: Path) -> None:
    """REQ-026: evaluate_consent MUST fail-closed when project_roots is non-empty and project_path is None."""
    cfg = tmp_path / "cfg"
    proj = tmp_path / "authorized_repo"
    proj.mkdir()
    consent.write_consent(
        tier=consent.ConsentTier.CONTRIBUTE_ALL,
        project_roots=[str(proj)],
        updated_by="tester",
        config_home=cfg,
    )

    # Without project_path -> MUST fail-closed (WITHDRAWN)
    for action in ("kb_distill_local", "kb_publish_public", "diag_report_public"):
        decision = consent.evaluate_consent(action, project_path=None, config_home=cfg)  # type: ignore[arg-type]
        assert decision.state is consent.ConsentState.WITHDRAWN, (
            f"REQ-026 bypass: {action} returned {decision.state} when project_path=None with project_roots set"
        )
        assert "project_path_required" in decision.reason

    # With authorized project_path -> ALLOWED
    (proj / "sub").mkdir()
    ok = consent.evaluate_consent("diag_report_public", project_path=proj / "sub", config_home=cfg)
    assert ok.state is consent.ConsentState.ALLOWED
