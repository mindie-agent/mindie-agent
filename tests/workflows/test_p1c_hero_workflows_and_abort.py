# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify end-to-end workflow behavior and cooperative abort."""

from __future__ import annotations

import io
import json
import shlex
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.process import ProcessOutcome
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    OffloadRoutingError,
    RemoteHostCandidate,
)
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import (
    discover_calibration_bundle,
    run_calibrate_stack,
)
from mindie_agent.workflows.cli import main as workflow_cli_main
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    abort_campaign,
    request_campaign_abort,
)
from mindie_agent.workflows.model_advisor import (
    _normalize_launch_model_path,
    _SimWorkerError,
    inspect_model_blueprint,
    rank_parallel_strategies,
    render_launch_sheets,
    resolve_sku_profile,
    run_model_advisor,
)
from mindie_agent.workflows.model_ceiling import (
    CeilingUsageError,
    build_model_ceiling_campaign_spec,
    run_model_ceiling,
)
from mindie_agent.workflows.profile_capture import (
    ProfileCaptureUsageError,
    parse_profile_capture_spec,
)

from workflows.test_calibrate_stack_core import _run_cpu_calibration_worker


def _make_tiny_ckpt(root: Path) -> Path:
    model_dir = root / "qwen_tiny"
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen2",
        "hidden_size": 1024,
        "num_hidden_layers": 1,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "intermediate_size": 2816,
        "vocab_size": 32000,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    header = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [32000, 1024], "data_offsets": [0, 64]},
        "lm_head.weight": {"dtype": "BF16", "shape": [32000, 1024], "data_offsets": [64, 128]},
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    shard = model_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * 128)
    return model_dir


def _write_cal_bundle(
    data_home: Path,
    *,
    slug: str,
    sku: str,
    soc_arch: str = "A3",
    framework: str = "vllm-ascend@0.11.0",
    cann: str = "9.2",
) -> Path:
    bdir = data_home / "calibrations" / slug
    bdir.mkdir(parents=True, exist_ok=True)
    bpath = bdir / "calibration_bundle.v1.json"
    doc = {
        "schema": "mindie-calibration-bundle/1",
        "privacy_verified": True,
        "bundle_version": 1,
        "bundle_tier": "phase_b_sim_aligned",
        "stack_fingerprint": f"cal-{slug}",
        "generated_at_utc": "2026-11-30T00:00:00Z",
        "target_stack": {
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": "25.5.0",
            "framework": framework,
            "cann": cann,
        },
        "empirical_summary": {
            "l0_families": {"matmul": {"meas_p50_us": 95.0, "baseline_us": 100.0, "qualified": 4}},
            "hccl_summary": {"allreduce_bw_gbps": 180.0},
        },
        "sim_alignment": {
            "present": True,
            "phase": "phase_b_sim_aligned",
            "covered_families": ["hccl", "matmul"],
            "baseline_fallback_families": ["gmm", "mla", "fia", "moe", "norm", "quant", "recurrent", "dma"],
        },
    }
    doc["artifacts"] = []
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    bpath.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return bpath


@pytest.mark.tier1
def test_cooperative_campaign_abort_while_controller_holds_lock(tmp_path: Path) -> None:
    """request_campaign_abort() + abort_campaign() stop a live locked controller without deadlocking."""
    state_dir = tmp_path / "campaigns"
    cid = "wf-coop-abort-1"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id=cid,
        env_fingerprint_id="env-test",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0),
            WorkUnitSpec(unit_id="u2", stage_id="S1", unit_order=1, upstream_unit_ids=("u1",)),
        ),
    )

    u1_started = threading.Event()
    u1_release = threading.Event()
    executed: list[str] = []

    def _executor(ctx: UnitContext) -> UnitExecutionResult:
        executed.append(ctx.unit_spec.unit_id)
        if ctx.unit_spec.unit_id == "u1":
            u1_started.set()
            u1_release.wait(timeout=5.0)
            ctx.raise_if_cancelled()
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    holder: dict[str, Any] = {}

    def _run_bg() -> None:
        holder["summary"] = CampaignKernel(state_dir).run(
            spec,
            _executor,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            install_signal_handlers=False,
        )

    th = threading.Thread(target=_run_bg, daemon=True)
    th.start()
    assert u1_started.wait(timeout=5.0)

    # Write cooperative cancel request while controller holds campaign.lock!
    cancel_meta = request_campaign_abort(state_dir / cid, reason="operator stop")
    cancel_path = state_dir / cid / "cancel.request.json"
    assert isinstance(cancel_meta, dict)
    assert cancel_path.is_file()

    # abort_campaign() MUST NOT deadlock; once controller observes cancel.request.json it stops & yields lock!
    u1_release.set()
    abort_sum = abort_campaign(state_dir / cid, reason="operator stop", wait_for_controller_s=3.0)
    th.join(timeout=5.0)
    assert not th.is_alive()

    assert abort_sum.state is CampaignState.ABORTED
    assert holder["summary"].state is CampaignState.ABORTED
    assert holder["summary"].exit_code is ExitCode.CANCELLED
    assert executed == ["u1"]
    assert not cancel_path.exists()


@pytest.mark.tier0
def test_profile_capture_validates_required_inputs_before_dry_run_and_isolates_trace_dirs(tmp_path: Path) -> None:
    """Missing --command / --endpoint fail exit 2 even under --dry-run, and default trace dirs are isolated."""
    with pytest.raises(ProfileCaptureUsageError) as exc_msprof:
        parse_profile_capture_spec(None, mode="msprof")
    assert exc_msprof.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_msprof.value.error_code == "MISSING_CAPTURE_COMMAND"

    with pytest.raises(ProfileCaptureUsageError) as exc_http:
        parse_profile_capture_spec(None, mode="online_http")
    assert exc_http.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_http.value.error_code == "MISSING_HTTP_ENDPOINT"

    # CLI --dry-run with missing --command MUST exit 2 with 0 disk writes.
    iso_state = tmp_path / "state"
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = workflow_cli_main(
        ["profile-capture", "--mode", "msprof", "--dry-run", "--state-dir", str(iso_state), "--json"],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == int(ExitCode.USAGE_ERROR)
    assert not iso_state.exists()
    parsed_err = json.loads(out_buf.getvalue())
    assert parsed_err["error_code"] == "MISSING_CAPTURE_COMMAND"

    # Default output_dir is NOT shared `./profile_capture_out`.
    valid_spec = parse_profile_capture_spec(None, mode="msprof", command="python3 infer.py")
    assert valid_spec["output_dir_explicit"] is False
    assert valid_spec["output_dir"] != "./profile_capture_out"


@pytest.mark.tier1
def test_calibrate_stack_remote_host_dispatches_stages_1_to_3_via_ssh_and_lease(tmp_path: Path) -> None:
    """Execute the dispatched worker commands at the SSH boundary on a CPU-only host."""
    from mindie_agent.coord.api import LeaseReceipt

    worker_statuses: list[str] = []
    lease_events: list[str] = []

    lease_seq = 0

    class _FakeLeaseMgr:
        def acquire(self, host: str, *, cards: int = 1) -> LeaseReceipt:
            nonlocal lease_seq
            lease_seq += 1
            lease_events.append(f"acquire:{host}:{cards}")
            ids = tuple(range(cards))
            vis = ",".join(str(i) for i in ids)
            return LeaseReceipt(
                schema_version="mindie-lease-receipt/1",
                lease_id=f"lease-cal-rem-{lease_seq}",
                mode="exclusive",
                state="active",
                owner="tester",
                host="192.0.2.99",
                host_alias=host,
                container=None,
                canonical_host_id="192.0.2.99:22",
                coordination_epoch="ep-cal",
                fence_token=10 + lease_seq,
                allowed_phy_ids=ids,
                ascend_rt_visible_devices=vis,
                service_ports=(),
                compile_budget=None,
                master_addr=None,
                master_port=None,
                nnodes=1,
                node_rank=0,
                gang=None,
                nodes=(),
                expires_at="2099-01-01T00:00:00Z",
                submission_state="confirmed",
                resources_released=False,
            )

        def release(self, info: Any) -> None:
            lid = info["lease_id"] if isinstance(info, dict) else getattr(info, "lease_id", "")
            lease_events.append(f"release:{lid}")

    def _remote_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        assert host == "ascend-a2-live"
        assert cwd is None
        *prefix, interpreter, flag, script = shlex.split(cmd)
        assert (interpreter, flag) == ("python3", "-c")
        assignments: dict[str, str] = {}
        if prefix:
            assert prefix[0] == "env"
            for assignment in prefix[1:]:
                key, value = assignment.split("=", 1)
                assignments[key] = value
            assert assignments["MINDIE_LEASE_ID"] == f"lease-cal-rem-{lease_seq}"
            cards = int(lease_events[-1].rsplit(":", 1)[1])
            assert assignments["ASCEND_RT_VISIBLE_DEVICES"] == ",".join(map(str, range(cards)))
        result = _run_cpu_calibration_worker(
            script, cwd=tmp_path, env_overrides=tuple(assignments.items()), timeout_s=min(15.0, timeout_s),
        )
        receipt = json.loads(result.stdout)
        if assignments:
            assert receipt["status"] == "torch_npu_unavailable"
            worker_statuses.append("hccl_fabric" if "hostname" in receipt else "l0_curves")
        else:
            assert receipt["env"]["sku"] == "Ascend910B4-1"
            worker_statuses.append("env_abi")
        return result

    state_dir = tmp_path / "cal_state"
    out_dir = tmp_path / "cal_out"
    summary = run_calibrate_stack(
        framework="vllm-ascend@0.11",
        cann="auto",
        sku="Ascend910B4-1",
        host="ascend-a2-live",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        ranks=(2,),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="cal-rem-1", max_failures=64),
        enable_phase_b=False,
        with_1layer=False,
        remote_runner=_remote_runner,
        lease_manager=_FakeLeaseMgr(),
    )
    assert summary.state is CampaignState.FAILED
    units = CampaignKernel(state_dir).inspect(summary.campaign_id)["units"]
    stages = [unit["stage_id"] for unit in units]
    assert stages == worker_statuses
    assert set(stages) == {"env_abi", "l0_curves", "hccl_fabric"}
    assert units[0]["state"] == UnitState.SUCCEEDED.value
    for unit in units[1:]:
        assert unit["state"] == UnitState.FAILED_TERMINAL.value
        assert unit["last_error_code"] == "TORCH_NPU_UNAVAILABLE"
        assert unit["attempt_count"] == 1
    assert lease_events == [
        "acquire:ascend-a2-live:1",
        "release:lease-cal-rem-1",
        "acquire:ascend-a2-live:2",
        "release:lease-cal-rem-2",
    ]
    assert not (out_dir / "calibration_bundle.v1.json").exists()


@pytest.mark.tier1
def test_model_advisor_path_normalization_auto_cal_offload_and_sigsegv_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check path normalization, calibration discovery, offload routing, and crash handling."""
    model_dir = _make_tiny_ckpt(tmp_path)
    data_home = tmp_path / "data_home"
    bundle_path = _write_cal_bundle(data_home, slug="a3-vllm", sku="Ascend910_9392", soc_arch="A3")
    assert discover_calibration_bundle("Ascend910_9392", data_home=data_home) == bundle_path

    # Preserve host metadata while normalizing the checkpoint directory.
    bp = inspect_model_blueprint(model_dir)
    sku_prof = resolve_sku_profile("Ascend910_9392")
    model_path, host = _normalize_launch_model_path("ascend-a3:/models/qwen/config.json", bp.to_dict())
    assert (model_path, host) == ("/models/qwen", "ascend-a3")
    ranked_a = rank_parallel_strategies(
        bp, sku_prof, num_cards=1, use_sim=False, model_path=model_path,
        max_model_len=256, max_num_seqs=2, prompt_tokens=128, output_tokens=16,
    )
    assert ranked_a["recommended"]["feasible"] is True
    sheet = render_launch_sheets(ranked_a["sim_launch_config"])["vllm-ascend"]
    assert sheet["codec_verified"] is True
    assert "/models/qwen" in sheet["script"]
    assert "ascend-a3:/models/qwen" not in sheet["script"]

    # 2. Auto-discovery under $MINDIE_DATA_HOME/calibrations/ + --no-auto-calibration escape hatch.
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    out_auto = tmp_path / "adv_auto"
    s_auto = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        use_sim=False,
        num_cards=1, max_model_len=256, max_num_seqs=2, prompt_tokens=128, output_tokens=16,
        out_dir=out_auto,
        options=WorkflowRunOptions(state_dir=tmp_path / "st_auto", campaign_id="adv-auto-cal"),
    )
    assert s_auto.state is CampaignState.SUCCEEDED
    rep_auto = json.loads((out_auto / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_auto["calibration_overlay"]["auto_discovered"] is True
    assert rep_auto["calibration_overlay"]["bundle_path"] == str(bundle_path)
    assert any("auto_calibration_bundle_loaded" in w for w in rep_auto["warnings"])

    out_no_auto = tmp_path / "adv_no_auto"
    s_no = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        use_sim=False,
        auto_calibration=False,
        num_cards=1, max_model_len=256, max_num_seqs=2, prompt_tokens=128, output_tokens=16,
        out_dir=out_no_auto,
        options=WorkflowRunOptions(state_dir=tmp_path / "st_no_auto", campaign_id="adv-no-auto-cal"),
    )
    assert s_no.state is CampaignState.SUCCEEDED
    rep_no = json.loads((out_no_auto / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_no["calibration_overlay"]["applied"] is False
    assert rep_no["calibration_overlay"]["bundle_path"] is None

    # 3. RT-LIVE-001: Simulated SIGSEGV (rc=-11) in isolated worker never crashes parent CLI!
    def _fake_segv_run_owned(*_args: Any, **_kwargs: Any) -> ProcessOutcome:
        return ProcessOutcome(
            exit_code=-11,
            stdout=b"",
            stderr=b"Segmentation fault",
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=False,
            elapsed_ms=50.0,
            outcome=OutcomeState.FAILED,
        )

    monkeypatch.setattr("mindie_agent.workflows.model_advisor.run_owned", _fake_segv_run_owned)
    for use_sim in (None, True):
        with pytest.raises(_SimWorkerError) as segv_exc:
            rank_parallel_strategies(bp, sku_prof, num_cards=8, use_sim=use_sim)
        assert segv_exc.value.error_code == "SIM_WORKER_CRASHED"
        assert "SIGSEGV" in str(segv_exc.value)


@pytest.mark.tier1
def test_model_ceiling_bogus_catalog_guard_multi_sku_preview_and_offload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check dry-run catalog validation, multi-SKU previews, and the local workload guard."""
    # 1. Bogus catalog model ID MUST fail exit 2 even in --dry-run with 0 disk writes!
    state_bogus = tmp_path / "bogus_state"
    with pytest.raises(CeilingUsageError) as bad_cat:
        run_model_ceiling(
            model="totally-bogus-nonexistent-model-9999b",
            sku="Ascend910B4",
            options=WorkflowRunOptions(state_dir=state_bogus, dry_run=True),
        )
    assert bad_cat.value.exit_code == ExitCode.USAGE_ERROR
    assert bad_cat.value.error_code == "INVALID_ARGUMENTS"
    assert not state_bogus.exists()

    # 2. RT-LIVE-020: --skus Ascend910B4,Ascend910_9392 --analytical-preview preserves BOTH SKUs!
    model_dir = _make_tiny_ckpt(tmp_path)
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = workflow_cli_main(
        [
            "model-ceiling",
            "--model",
            str(model_dir),
            "--skus",
            "Ascend910B4,Ascend910_9392",
            "--analytical-only",
            "--dry-run",
            "--json",
        ],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0, err_buf.getvalue()
    doc = json.loads(out_buf.getvalue())
    payload = doc["payload"]
    assert payload["counts"]["would_execute"] == 2
    _, _, _, _, cells = build_model_ceiling_campaign_spec(
        model=model_dir, skus="Ascend910B4,Ascend910_9392", solve_mode="analytical_preview",
    )
    assert {cell.sku for cell in cells} == {"Ascend910B4", "Ascend910_9392"}

    # 3. Small machine without remote hosts + multi-cell causal grid -> HEAVY_LOCAL_WORKLOAD_GUARD (exit 2, 0 writes).
    small_mac = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=16.0,
        available_ram_gib=10.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    guard_state = tmp_path / "guard_state"
    with pytest.raises(OffloadRoutingError) as guard_exc:
        run_model_ceiling(
            model=model_dir,
            skus="Ascend910B4,Ascend910_9392",
            deployment_mode="colocated",
            solve_mode="modeling",
            local_probe=small_mac,
            offload_machines=(),
            options=WorkflowRunOptions(state_dir=guard_state, dry_run=False),
        )
    assert guard_exc.value.exit_code == ExitCode.USAGE_ERROR
    assert guard_exc.value.error_code == "HEAVY_LOCAL_WORKLOAD_GUARD"
    assert not guard_state.exists()

    # 4. With Tier-B remote host, model-ceiling auto-offloads CPU-only and records offload notice!
    remote_cmds: list[str] = []

    def _fake_remote_cell(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        remote_cmds.append(cmd)
        payload_out = {
            "ok": True,
            "result": {
                "provenance": "sim-builtin-baseline",
                "solve": {
                    "feasible": True,
                    "serving_plan": {"schema": "mindie-sim.serving-plan/2", "kpi_receipt": {
                        "ttft_service_ms": 120.0, "tpot_mean_ctx_ms": 18.0,
                        "goodput_tps_per_allocated_die": 55.0, "b_goodput_opt": 8,
                    }},
                    "recommended_deployment": {"best_configuration": {
                        "ttft_ms": 120.0, "effective_tpot_ms": 18.0,
                        "e2e_tps_per_die": 55.0, "prefill_rps_per_die": 9.375,
                        "b_feasible": 8,
                    }},
                    "memory_capacity_receipts": {"colocated": {
                        "fits_hbm": True, "total_used_bytes": 24 * (1 << 30),
                        "installed_hbm_bytes": 64 * (1 << 30), "usable_hbm_budget_bytes": 60 * (1 << 30),
                    }},
                },
            },
        }
        return RemoteExecResult(True, 0, json.dumps(payload_out), "\n__MINDIE_SHM_CLEANED__=1\n")

    tier_b = RemoteHostCandidate("solver-host", "solver.example", cpu_cores=32, ram_gib=31.0, available_ram_gib=31.0, c11_accel_cached=True)
    out_rem = tmp_path / "ceil_remote_out"
    s_rem = run_model_ceiling(
        model=model_dir,
        skus="Ascend910B4,Ascend910_9392",
        deployment_mode="colocated",
        solve_mode="modeling",
        local_probe=small_mac,
        offload_machines=(tier_b,),
        offload_remote_runner=_fake_remote_cell,
        out_dir=out_rem,
        options=WorkflowRunOptions(state_dir=tmp_path / "rem_state", campaign_id="ceil-rem-1"),
    )
    assert s_rem.state is CampaignState.SUCCEEDED
    assert len(remote_cmds) == 2
    rep_rem = json.loads((out_rem / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert rep_rem["offload"]["location"] == "remote"
    assert rep_rem["offload"]["target_host"] == "solver-host"
    assert "Auto-offloaded to solver-host" in str(rep_rem["offload"]["notice"])

    # 5. Harmonized CLI flags check across model-advisor & model-ceiling!
    out_adv, err_adv = io.StringIO(), io.StringIO()
    rc_adv = workflow_cli_main(
        [
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910B4",
            "--num-devices",
            "8",
            "--kv-cache-dtype",
            "bf16",
            "--analytical-preview",
            "--output",
            str(tmp_path / "harm_adv"),
            "--campaign",
            "harm-adv-1",
            "--no-auto-calibration",
            "--dry-run",
            "--state-dir",
            str(tmp_path / "harm_state"),
            "--json",
        ],
        stdout=out_adv,
        stderr=err_adv,
    )
    assert rc_adv == 0, err_adv.getvalue()

    out_ceil, err_ceil = io.StringIO(), io.StringIO()
    rc_ceil = workflow_cli_main(
        [
            "model-ceiling",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910B4",
            "--num-cards",
            "8",
            "--kv-dtype",
            "bf16",
            "--host",
            "local",
            "--force-local",
            "--no-auto-calibration",
            "--output",
            str(tmp_path / "harm_ceil"),
            "--campaign",
            "harm-ceil-1",
            "--dry-run",
            "--state-dir",
            str(tmp_path / "harm_state"),
            "--json",
        ],
        stdout=out_ceil,
        stderr=err_ceil,
    )
    assert rc_ceil == 0, err_ceil.getvalue()
