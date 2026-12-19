# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-hardware live E2E toolchain verification for autonomous Ascend optimization.

Exercises the exact control-plane + causal modeling + scheduling primitives that autonomous
harnesses (DSH, Codex, etc.) rely on against a live Ascend NPU host without mocks:
  1. `mindie-agent sim predict --step`, `sim explain`, and `sim compare --arm/--combine`
     end-to-end on real Ascend hardware specs & Python 3.11+.
  2. `mindie-agent remote` bare-host (`--host-only`) vs container (`--container`) execution.
  3. `mindie-agent lease` (`HostQueue`) 0-NPU `compile` slot auto-release, compact `status`,
     and dynamic free-die `acquire --service-port auto:2` + clean release (zero hardcoded die IDs).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

pytestmark = pytest.mark.live_npu

_MAX_LIVE_COMPACT_STATUS_BYTES = 2048


def _is_live_npu_enabled() -> bool:
    return os.environ.get("MINDIE_LIVE_NPU", "").strip() == "1"


def _has_local_ascend_npu() -> bool:
    return Path("/dev/davinci0").exists() or shutil.which("npu-smi") is not None


def _run_mindie_cli(args: list[str], *, env: dict[str, str] | None = None, timeout_s: float = 60.0) -> tuple[int, str, str]:
    overrides = tuple(sorted((env or {}).items()))
    res = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-m", "mindie_agent", *args),
            deadline=Deadline.from_timeout(timeout_s),
            env_overrides=overrides,
        )
    )
    rc = -1 if res.exit_code is None else int(res.exit_code)
    return rc, res.stdout.decode("utf-8", errors="replace"), res.stderr.decode("utf-8", errors="replace")


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
def test_live_e2e_sim_predict_explain_and_counterfactual_compare(request: pytest.FixtureRequest) -> None:
    """E2E: clean-sheet sim predict --step, explain, and compare run cleanly on Ascend SKU & Python 3.11+."""
    from tests.conftest import record_live_npu_case_evidence

    if not _is_live_npu_enabled():
        pytest.skip("Set MINDIE_LIVE_NPU=1 to run live E2E toolchain verification.")
    if not (_has_local_ascend_npu() or os.environ.get("MINDIE_LIVE_NPU_HOST", "").strip()):
        pytest.skip("Requires local Ascend NPU host or MINDIE_LIVE_NPU_HOST.")

    sku = os.environ.get("MINDIE_LIVE_SIM_SKU", "Ascend950DT_9582").strip() or "Ascend950DT_9582"
    model = os.environ.get("MINDIE_LIVE_SIM_MODEL", "qwen4-35b-a3b").strip() or "qwen4-35b-a3b"
    stack_pin = os.environ.get("MINDIE_LIVE_SIM_STACK_PIN", "qwen4-35b-a3b@cd01a021").strip()

    common = [
        "--model", model,
        "--hardware", sku,
        "--layers", "2",
        "--tp", "1", "--dp", "1", "--ep", "1", "--pp", "1",
        "--quant", "w4a8_mxfp",
        "--phase", "decode",
        "--bs", "40",
        "--ctx", "131072",
        "--json",
        "--stdout-only",
    ]
    if stack_pin:
        common.extend(["--stack-pin", stack_pin])

    rc_p, out_p, err_p = _run_mindie_cli(
        ["sim", "predict", "--step", "--admission-tier", "structural_probe", *common],
        timeout_s=45.0,
    )
    assert rc_p == 0, f"sim predict failed: rc={rc_p} stdout={out_p[:500]} stderr={err_p[:500]}"
    pred_doc = json.loads(out_p)
    assert pred_doc["outcome"] == "succeeded"

    rc_e, out_e, err_e = _run_mindie_cli(
        ["sim", "explain", "--admission-tier", "structural_probe", *common],
        timeout_s=45.0,
    )
    assert rc_e == 0, f"sim explain failed: rc={rc_e} stdout={out_e[:500]} stderr={err_e[:500]}"
    exp_doc = json.loads(out_e)
    assert exp_doc["outcome"] == "succeeded"

    rc_c, out_c, err_c = _run_mindie_cli(
        [
            "sim", "compare",
            "--admission-tier", "counterfactual_hypothesis",
            "--arm", "engram_npu:opt.engram_cpu_offload=false",
            "--arm", "mtp2:speculation.method=mtp,speculation.proposal_tokens=2,speculation.acceptance_length=2.4",
            "--combine", "combo:engram_npu+mtp2",
            *common,
        ],
        timeout_s=60.0,
    )
    assert rc_c == 0, f"sim compare failed: rc={rc_c} stdout={out_c[:500]} stderr={err_c[:500]}"
    cmp_doc = json.loads(out_c)
    assert cmp_doc["outcome"] == "succeeded"
    record_live_npu_case_evidence(
        request,
        execution_mode="eager",
        backend="torch_npu",
        cli_invoked=True,
    )


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
def test_live_e2e_remote_host_vs_container_and_hostqueue_leases(tmp_path: Path) -> None:
    """E2E: remote bare-host/container decoupling + live HostQueue compact status, compile slot & multi-port lease."""
    if not _is_live_npu_enabled():
        pytest.skip("Set MINDIE_LIVE_NPU=1 to run live E2E toolchain verification.")

    live_host = os.environ.get("MINDIE_LIVE_NPU_HOST", "").strip()
    machines_src = os.environ.get("MINDIE_LIVE_MACHINES_JSON", "").strip()
    live_container = os.environ.get("MINDIE_LIVE_CONTAINER", "").strip()
    if not live_host:
        pytest.skip("Set MINDIE_LIVE_NPU_HOST=<alias> (and MINDIE_LIVE_MACHINES_JSON if sandboxed) for live remote E2E.")

    env_overrides: dict[str, str] = {}
    if machines_src:
        src_path = Path(machines_src).expanduser()
        assert src_path.is_file(), f"MINDIE_LIVE_MACHINES_JSON not found: {src_path}"
        cfg_dir = tmp_path / "live_mindie_cfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, cfg_dir / "machines.json")
        env_overrides["MINDIE_CONFIG_HOME"] = str(cfg_dir)

    # 1. Bare-host execution via --host-only must bypass any container pinned on the alias
    rc_host, out_host, err_host = _run_mindie_cli(
        [
            "remote", "bash",
            "--target", live_host,
            "--host-only",
            "--command", "test ! -f /.dockerenv && echo LIVE_BARE_HOST_OK",
            "--json",
        ],
        env=env_overrides,
        timeout_s=30.0,
    )
    assert rc_host == 0, f"remote --host-only failed: stdout={out_host[:500]} stderr={err_host[:500]}"
    host_doc = json.loads(out_host)
    assert host_doc["payload"]["target_key"].endswith(":host")
    assert "LIVE_BARE_HOST_OK" in host_doc["payload"]["stdout"]

    # 2. Optional explicit container override when MINDIE_LIVE_CONTAINER is provided
    if live_container:
        rc_ctr, out_ctr, err_ctr = _run_mindie_cli(
            [
                "remote", "bash",
                "--target", live_host,
                "--container", live_container,
                "--command", "test -f /.dockerenv && echo LIVE_CONTAINER_OK",
                "--json",
            ],
            env=env_overrides,
            timeout_s=30.0,
        )
        assert rc_ctr == 0, f"remote --container failed: stdout={out_ctr[:500]} stderr={err_ctr[:500]}"
        ctr_doc = json.loads(out_ctr)
        assert "LIVE_CONTAINER_OK" in ctr_doc["payload"]["stdout"]

    # 3. Live HostQueue isolated state dir: 0-NPU compile slot -> subreaper auto-release -> compact status
    remote_state_dir = f"/tmp/mindie_live_e2e_{uuid.uuid4().hex[:12]}"
    try:
        rc_c, out_c, err_c = _run_mindie_cli(
            [
                "lease", "compile", live_host,
                "--host-state-dir", remote_state_dir,
                "--slots", "1",
                "--wait", "30",
                "--json",
                "--", "echo", "COMPILE_SLOT_OK",
            ],
            env=env_overrides,
            timeout_s=45.0,
        )
        assert rc_c == 0, f"lease compile failed: stdout={out_c[:500]} stderr={err_c[:500]}"
        comp_doc: dict[str, Any] = json.loads(out_c)
        assert comp_doc["ok"] is True
        assert int(comp_doc["clamped_jobs"]) > 0
        assert "MAX_JOBS" in comp_doc["compile_env"]
        compile_job_id = str(comp_doc["job_id"])
        assert compile_job_id

        rc_j, out_j, err_j = _run_mindie_cli(
            [
                "remote", "job", "status",
                "--target", live_host,
                "--host-only",
                "--job-id", compile_job_id,
                "--wait-ms", "15000",
                "--json",
            ],
            env=env_overrides,
            timeout_s=30.0,
        )
        assert rc_j == 0, f"remote job status failed: stdout={out_j[:500]} stderr={err_j[:500]}"

        rc_s, out_s, err_s = _run_mindie_cli(
            ["lease", "status", live_host, "--host-state-dir", remote_state_dir, "--json"],
            env=env_overrides,
            timeout_s=30.0,
        )
        assert rc_s == 0, f"lease status failed: stdout={out_s[:500]} stderr={err_s[:500]}"
        assert len(out_s.encode("utf-8")) < _MAX_LIVE_COMPACT_STATUS_BYTES
        status_doc: dict[str, Any] = json.loads(out_s)
        assert status_doc["ok"] is True
        assert status_doc["leases"] == []
        assert status_doc["compile_slots"] == []
        assert int(status_doc["history_count"]) >= 1

        # 4. Dynamic 1-die multi-port lease when a free die exists (never hardcode die IDs!)
        rc_a, out_a, err_a = _run_mindie_cli(
            [
                "lease", "acquire", live_host,
                "--host-state-dir", remote_state_dir,
                "--count", "1",
                "--service-port", "auto:2",
                "--ttl", "60",
                "--json",
            ],
            env=env_overrides,
            timeout_s=30.0,
        )
        if rc_a == 0:
            acq_doc: dict[str, Any] = json.loads(out_a)
            receipt: dict[str, Any] = acq_doc["receipt"]
            lease_id = str(receipt["lease_id"])
            try:
                ports = receipt.get("service_ports") or []
                assert len(ports) == 2 and len(set(ports)) == 2
                assert len(receipt.get("allowed_phy_ids") or []) == 1
            finally:
                rc_rel, out_rel, err_rel = _run_mindie_cli(
                    [
                        "lease", "release", lease_id,
                        "--target", live_host,
                        "--host-state-dir", remote_state_dir,
                        "--json",
                    ],
                    env=env_overrides,
                    timeout_s=30.0,
                )
                assert rc_rel == 0, f"lease release failed: stdout={out_rel[:500]} stderr={err_rel[:500]}"
    finally:
        _run_mindie_cli(
            [
                "remote", "bash",
                "--target", live_host,
                "--host-only",
                "--command", f"rm -rf {remote_state_dir}",
                "--json",
            ],
            env=env_overrides,
            timeout_s=20.0,
        )
