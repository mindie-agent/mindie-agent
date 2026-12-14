# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fleet admission checks against the committed timing matrix."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import textwrap
import time
from pathlib import Path

import pytest
from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.io import atomic_write_text
from scripts.l4 import live_verify

A3_TEST_HOST = "a3-admission-node"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_ssh_command(bin_dir: Path, script_body: str) -> Path:
    """Create a real cross-platform `ssh` executable (`ssh` on POSIX, signed distlib `ssh.exe` on Windows)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    body = textwrap.dedent(script_body).lstrip()
    if os.name == "nt":
        from pip._vendor.distlib.scripts import ScriptMaker

        src_dir = bin_dir / "_src"
        src_dir.mkdir(parents=True, exist_ok=True)
        src_script = src_dir / "ssh.py"
        src_script.write_text("#!python\n" + body, encoding="utf-8")
        maker = ScriptMaker(str(src_dir), str(bin_dir))
        maker.executable = sys.executable
        maker.make("ssh.py")
        return bin_dir / "ssh.exe"
    target = bin_dir / "ssh"
    target.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8", newline="\n")
    target.chmod(0o755)
    return target


@pytest.mark.parametrize("pin", [{"release": "another-release"}, {"build": "another-build"}])
def test_a3_preflight_enforces_explicit_host_pin_before_device_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: dict[str, str]
) -> None:
    hosts = {
        A3_TEST_HOST: {"family": "A3", "sku": "Ascend910_9362", "container": "test-container", "driver": pin},
        "a3-reserve-node": {"family": "A3", "priority": "reserve", "driver": pin},
    }
    cfg_home = Path(os.environ["MINDIE_CONFIG_HOME"])
    for alias in hosts:
        upsert_machine(
            MachineRecord(alias=alias, ssh_host=alias, ssh_user="tester"),
            config_home=cfg_home,
        )

    hq_state_root = tmp_path / "hq_state"
    ssh_calls_log = tmp_path / "ssh_calls.jsonl"
    ssh_calls_log.write_text("", encoding="utf-8")
    ssh_cfg = tmp_path / "ssh_cfg.json"
    ssh_cfg.write_text(
        json.dumps(
            {
                "repo_root": str(REPO_ROOT),
                "driver_info": live_verify.DRIVER_INFO,
                "hq_state_root": str(hq_state_root),
                "calls_log": str(ssh_calls_log),
            }
        ),
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    _install_ssh_command(
        bin_dir,
        f"""
        import json
        import sys
        from pathlib import Path

        cfg = json.loads(Path({str(ssh_cfg)!r}).read_text(encoding="utf-8"))
        args = sys.argv[1:]
        with Path(cfg["calls_log"]).open("a", encoding="utf-8") as log_fh:
            log_fh.write(json.dumps(args) + "\\n")
        if len(args) >= 2 and args[-2:] == ["cat", cfg["driver_info"]]:
            sys.stdout.write("Version=26.1.1\\nInnerversion=V100R001C10SPC009B220\\n")
            raise SystemExit(0)
        # HostQueueClient status over real LocalHostQueueTransport + SQLite
        sys.path.insert(0, cfg["repo_root"])
        from mindie_agent.coord.api import MachineRecord
        from mindie_agent.coord.host_queue_client import LocalHostQueueTransport, load_host_queue_payload

        req = json.load(sys.stdin)
        assert req["action"] == "status", req
        host = args[-2]
        state_dir = str(Path(cfg["hq_state_root"]) / host)
        remote_state_dir = req["host_state_dir"]
        req["host_state_dir"] = state_dir
        transport = LocalHostQueueTransport(python_executable=sys.executable)
        resp = transport.invoke(
            MachineRecord(alias=host, ssh_host=host, ssh_user="tester"),
            payload=load_host_queue_payload(),
            host_state_dir=state_dir,
            request=req,
            timeout_s=float(req.get("budget_s", 5.0)),
        )
        # Translate the queue directory back to its SSH-visible identity.
        assert resp["host_state_dir"] == state_dir, resp
        resp["host_state_dir"] = remote_state_dir
        sys.stdout.write(json.dumps(resp) + "\\n")
        """,
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    matrix_path = tmp_path / "matrix.json"
    matrix_doc = {
        "schema": "mindie-l4-live-matrix/1",
        "hosts": hosts,
        "budgets": {"probe_seconds": 5},
        "reusable_hardware_truth": {"subgraph_recollection_targets": {}},
        "cells": [{"id": "test-cell", "host": A3_TEST_HOST, "wave": "R3", "devices": [0], "topology": "single"}],
    }
    atomic_write_text(matrix_path, json.dumps(matrix_doc))

    args = argparse.Namespace(
        matrix=matrix_path,
        sku_family="A3",
        reference=None,
        lease=None,
        out=tmp_path / "preflight.json",
    )
    assert live_verify.preflight(args) == 1
    assert args.out.is_file()
    preflight_doc = live_verify.read(args.out)
    rows = preflight_doc["hosts"]
    assert rows == [
        {"host": host, "priority": info.get("priority", "required"), "state": "unrun", "reason": "Unavailable"}
        for host, info in sorted(hosts.items())
    ]
    recorded_calls = [
        json.loads(line) for line in ssh_calls_log.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(recorded_calls) >= len(hosts)
    assert all("npu-smi" not in call for call in recorded_calls)
    assert {
        call[-3] for call in recorded_calls if len(call) >= 3 and call[-2:] == ["cat", live_verify.DRIVER_INFO]
    } == set(hosts)


def test_a5_preflight_excludes_alarmed_dies_and_accepts_idle_hbm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = live_verify.A5_ALARMED_HOST
    doc = {
        "hosts": {host: {"family": "A5"}},
        "budgets": {"idle_sample_interval_seconds": 0, "probe_seconds": 5},
    }
    state_file = tmp_path / "a5_state.json"
    probes_log = tmp_path / "usage_probes.jsonl"
    probes_log.write_text("", encoding="utf-8")

    def _set_state(*, idle_used: int, mixed_health: bool) -> None:
        state_file.write_text(
            json.dumps({"idle_used": idle_used, "mixed_health": mixed_health, "host": host}),
            encoding="utf-8",
        )

    _set_state(idle_used=4915, mixed_health=False)
    bin_dir = tmp_path / "bin"
    _install_ssh_command(
        bin_dir,
        f"""
        import json
        import sys
        from pathlib import Path

        st = json.loads(Path({str(state_file)!r}).read_text(encoding="utf-8"))
        args = sys.argv[1:]
        idx = args.index(st["host"])
        target = args[idx]
        argv = tuple(args[idx + 1:])
        if argv == ("npu-smi", "info", "-t", "usages", "-i", "0"):
            with Path({str(probes_log)!r}).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(target) + "\\n")
            sys.stdout.write(
                "NPU ID                         : 0\\n"
                "Chip ID                        : 0\\n"
                "HBM Capacity(MB)               : 98304\\n"
                f"HBM Used(MB)                   : {{st['idle_used']}}\\n"
                "HBM Usage Rate(%)              : 5\\n"
            )
            raise SystemExit(0)
        assert argv == ("npu-smi", "info"), argv
        divider = "+===========================+===============+====================================================+"
        rows = [
            "| npu-smi 26.2.0                   Version: 26.2.0 |",
            "| NPU   Name                | Health        | Power(W)    Temp(C) |",
            "| Bus-Id                    | AICore(%)     | HBM-Usage(MB)      |",
            divider,
        ]
        mixed_health = bool(st["mixed_health"])
        for phy in range(8):
            health = "Alarm" if phy in (4, 6) or (mixed_health and phy == 2) else "OK"
            utilization = 12 if mixed_health and phy == 3 else 0
            hbm = "0 / 0" if phy == 0 else "4915 / 98304"
            rows += [
                f"| {{phy}}     Ascend950DT_9582    | {{health:<13}} | 112.4       41 |",
                f"| 0000:C{{phy}}:00.0              | {{utilization:<13}} | {{hbm}} |",
                divider,
            ]
        rows += [
            "| NPU   PID                 | Process name  | Process memory(MB) |",
            divider,
        ]
        if mixed_health:
            rows.append("| 1     77100               | vllm-engine   | 4096 |")
        else:
            rows.extend(f"| No running processes found in NPU {{phy}} |" for phy in range(8))
        rows.append(divider)
        sys.stdout.write("\\n".join(rows) + "\\n")
        """,
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    snapshots = live_verify.fresh_devices(doc, host, None, "A5", 1)
    assert [[die["phy"] for die in sample["devices"]] for sample in snapshots] == [list(range(4))] * 2
    assert [sample["devices"][0] for sample in snapshots] == [
        {"phy": 0, "card": 0, "soc": "Ascend950DT_9582", "free_mb": 93389, "used_mb": 4915}
    ] * 2
    usage_probes = [json.loads(line) for line in probes_log.read_text(encoding="utf-8").splitlines() if line]
    assert usage_probes == [host, host]
    assert set(snapshots[0]["hbm_usages_sha256"]) == {"0"}
    assert snapshots[0]["hbm_usages_sha256"] == snapshots[1]["hbm_usages_sha256"]
    for phy in (4, 6):
        with pytest.raises(ValueError, match="80F78C03 / ACSQ_check_fail"):
            live_verify.fresh_devices(doc, host, (phy,), "A5", 1)
    for phy in (5, 7):
        with pytest.raises(ValueError, match="outside the approved range"):
            live_verify.fresh_devices(doc, host, (phy,), "A5", 1)

    _set_state(idle_used=4915, mixed_health=True)
    snapshots = live_verify.fresh_devices(doc, host, None, "A5", 1)
    assert len(snapshots) == 2
    assert [[die["phy"] for die in sample["devices"]] for sample in snapshots] == [[0]] * 2
    assert all(sample["devices"][0]["used_mb"] == 4915 for sample in snapshots)
    assert all(sample["devices"][0]["free_mb"] == 93389 for sample in snapshots)
    _set_state(idle_used=6145, mixed_health=True)
    with pytest.raises(live_verify.Unavailable, match="HBM headroom"):
        live_verify.fresh_devices(doc, host, (0,), "A5", 1)


@pytest.mark.parametrize(
    ("release", "build", "tool"),
    [("26.1.1", "V100R001C10SPC009B220", "26.2.rc1"), ("26.2.rc1", "V100R001C12SPC001B242", "26.1.1")],
)
def test_a3_driver_identity_distinguishes_utility_and_runtime(release: str, build: str, tool: str) -> None:
    manifest = f"Version={release}\nInnerversion={build}\npackage_version={tool}\n"
    for pin in ({}, {"release": release}, {"build": build}):
        assert live_verify.driver_identity(manifest, "A3", pin) == [release, build]
    live_verify.verify_a3_smi_driver(f"| npu-smi {tool}       Version: {release} |", release)


@pytest.mark.parametrize(
    "manifest",
    ["Version=26.1.1", "Innerversion=x", "Version=26.1.1\nVersion=x\nInnerversion=y", "Version=unknown\nInnerversion=y"],
)
def test_a3_installation_requires_unambiguous_evidence(manifest: str) -> None:
    with pytest.raises(live_verify.Unavailable, match="requires a single"):
        live_verify.driver_identity(manifest, "A3", {})


@pytest.mark.parametrize("banner", ["", "| npu-smi 26.1.1 |", "npu-smi x Version: 26.1.1\nnpu-smi y Version: 26.1.1"])
def test_a3_runtime_requires_unambiguous_evidence(banner: str) -> None:
    with pytest.raises(live_verify.Unavailable, match="missing or ambiguous"):
        live_verify.verify_a3_smi_driver(banner, "26.1.1")


def test_a3_running_driver_must_match_install_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = {"hosts": {A3_TEST_HOST: {"family": "A3"}}, "budgets": {"probe_seconds": 5}}
    calls_log = tmp_path / "a3_running_calls.jsonl"
    calls_log.write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    _install_ssh_command(
        bin_dir,
        f"""
        import json
        import sys
        from pathlib import Path

        args = sys.argv[1:]
        idx = args.index({A3_TEST_HOST!r})
        argv = tuple(args[idx + 1:])
        with Path({str(calls_log)!r}).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(list(argv)) + "\\n")
        if argv == ("cat", {live_verify.DRIVER_INFO!r}):
            sys.stdout.write("Version=26.1.1\\nInnerversion=V100R001C10SPC009B220\\n")
        else:
            assert argv == ("npu-smi", "info"), argv
            sys.stdout.write("| npu-smi 26.1.1 Version: 26.2.rc1 |\\n")
        """,
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    with pytest.raises(live_verify.Unavailable, match="running driver differs"):
        live_verify.fresh_devices(doc, A3_TEST_HOST, (0,), "A3", 1)
    observed_argv = [
        tuple(json.loads(line)) for line in calls_log.read_text(encoding="utf-8").splitlines() if line
    ]
    assert observed_argv == [("cat", live_verify.DRIVER_INFO), ("npu-smi", "info")]


def test_hardware_truth_lock_rejects_same_size_archive_mutation(tmp_path: Path) -> None:
    doc, _ = live_verify.matrix(live_verify.DEFAULT_MATRIX)
    sources = doc["reusable_hardware_truth"]["hardware_truth_reused"]
    canonical = sources["canonical_sim_json"]
    canonical_root = live_verify.truth_locator(live_verify.REPO, canonical["path"])
    canonical.update(
        live_verify.tree_seal(canonical_root, "*.json")
        | {"primitive_captures": live_verify.primitive_captures(canonical_root)}
    )
    pod = sources["a5_dt_pod_historical_collectives"]
    pod_path = tmp_path / pod["path"]
    pod_path.parent.mkdir(parents=True)
    pod_path.write_bytes(b'{"world_size": 2}\n')
    pod.update(live_verify.pod_seal(pod_path))
    campaign = sources["a5_multinode_full_coverage"]
    campaign_dir = tmp_path / campaign["path"]
    campaign_dir.mkdir(parents=True)
    status = campaign_dir / "status.json"
    orig_bytes = b'{"status": "pass"}\n'
    mutated_bytes = b'{"status": "fail"}\n'
    assert len(orig_bytes) == len(mutated_bytes)
    status.write_bytes(orig_bytes)
    campaign.update(live_verify.tree_seal(campaign_dir))

    receipt = live_verify.verify_hardware_truth(doc, tmp_path)
    assert receipt["hardware_truth_reused"] == sources
    assert len(receipt["hardware_truth_reused"]["a5_multinode_full_coverage"]["tree_sha256"]) == 64
    assert receipt["hardware_truth_reused"]["a5_multinode_full_coverage"]["files"] == 1
    assert set(receipt["subgraph_recollection_targets"]) == {"R1", "R2"}
    status.write_bytes(mutated_bytes)
    with pytest.raises(ValueError, match="a5_multinode_full_coverage"):
        live_verify.verify_hardware_truth(doc, tmp_path)


@pytest.mark.live_npu
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1" or not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="requires an assigned NPU",
)
def test_graph_replay_observation() -> None:
    import torch
    import torch_npu

    sku = torch_npu.npu.get_device_name(0)
    family = detect_chip_family(sku)
    assert family in ("A3", "A5"), sku
    manifest = Path(live_verify.DRIVER_INFO).read_text(encoding="utf-8")
    release, *build = live_verify.driver_identity(manifest, family, {})
    info = live_verify.command(("npu-smi", "info"), 10).decode()
    live_verify.verify_a3_smi_driver(info, release)
    torch.npu.set_device(0)
    x = torch.ones(4096, device="npu:0", dtype=torch.float16)
    for _ in range(10):
        y = x + x
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y = x + x
    x.fill_(3)
    for _ in range(32):
        graph.replay()
    torch.npu.synchronize()
    assert torch.all(y == 6).item()
    samples = []
    for _ in range(9):
        start = time.monotonic_ns()
        for _ in range(128):
            graph.replay()
        torch.npu.synchronize()
        samples.append((time.monotonic_ns() - start) / 128_000)
    assert all(math.isfinite(x) and x > 0 for x in samples)
    observation = {"sku": sku, "family": family, "release": release, "batch_mean_us": samples}
    if build:
        observation["build"] = build[0]
    print("REPLAY_OBSERVATION", json.dumps({**observation, "median_us": statistics.median(samples)}))


def test_l4_refuses_tainted_dispatch_lineage_and_modified_taint_inventory(tmp_path: Path) -> None:
    def seal(path: str, document: dict) -> dict[str, str]:
        target = tmp_path / path
        target.write_text(json.dumps(document), encoding="utf-8")
        return {"path": path, "sha256": live_verify.sha(target)}

    build, wheel, contaminated = [live_verify.digest(key) for key in ("build", "wheel", "contaminated")]
    taint = seal("taint.json", {"schema": "mindie-l4-taint/1", "digests": [contaminated]})
    entry = {key: live_verify.digest(key) for key in ("case_sha256", "execution_sha256", "raw_sha256", "source_sha256")}
    dispatch = seal("dispatch.json", {
        "schema": "mindie-l4-untimed-dispatch/1", "wheel_sha256": wheel, "build_sha256": build,
        "entries": [{**entry, "lineage_sha256": [contaminated]}],
    })
    spec = {"taint": taint, "dispatch_allowlist": dispatch}
    with pytest.raises(ValueError, match="dispatch admission is tainted"):
        live_verify.allowlist(tmp_path, spec, wheel, build)
    seal("taint.json", {"schema": "mindie-l4-taint/1", "digests": [live_verify.digest("unrelated")]})
    with pytest.raises(ValueError, match="sealed file SHA-256 mismatch"):
        live_verify.allowlist(tmp_path, spec, wheel, build)


def test_r3_a_requires_driver_identity_and_observed_wait_evidence() -> None:
    from scripts.ci.check_r3_blind_holdout import _case_failures

    digest = live_verify.digest("capture")
    report = {
        "schema_version": "mindie-sim.reconciliation-report/2",
        "capture_uri": f"capture://lab/trial/{digest}", "capture_sha256": digest,
        "physical_plan_sha256": digest, "receipt_sha256": digest, "hardware_env_sha256": digest,
        "dvfs": {"dvfs_estimation_mode": "timestamped"},
        "waterfall": {"waterfall_residual_ns": 0, "integer_conservation_ns": 0, "flags": []},
        "disjoint_from_fit_lineage": True,
        "layer1_ops": [{"l_star_floor_breach": False}],
        "layer2_regions": [{"layer_index": 0, "pred_share_pct": 1, "obs_share_pct": 1}],
        "layer3_comms": [{"wire_bytes_ratio": 1}],
        "layer4_host_bubble": {"suspected_driver_wait_bias": False},
    }
    assert list(_case_failures({"report": report}, split="R3-A")) == ["L4 missing A3 driver identity"]
    for release in ("26.1.1", "26.2.rc1"):
        case = {"report": {**report, "driver_version": release}}
        assert list(_case_failures(case, split="R3-A")) == []
        case["report"]["layer4_host_bubble"] = {"suspected_driver_wait_bias": True}
        assert list(_case_failures(case, split="R3-A")) == ["L4 driver_wait_bias_detected"]
