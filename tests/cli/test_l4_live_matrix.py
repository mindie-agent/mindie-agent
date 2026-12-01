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

import argparse
import json
from types import SimpleNamespace

import pytest
from mindie_agent.core.io import atomic_write_text
from scripts.l4 import live_verify

A3_TEST_HOST = "a3-admission-node"


@pytest.mark.parametrize("version", ["26.1.1", "V100R001C10SPC009B220", "26.2.rc1 / 26.1.1"])
def test_a3_preflight_quarantines_driver_before_device_probe(tmp_path, monkeypatch, version):
    hosts = {
        A3_TEST_HOST: {"family": "A3", "sku": "Ascend910_9362", "container": "test-container"},
        "a3-reserve-node": {"family": "A3", "priority": "reserve"},
    }
    matrix_path = tmp_path / "matrix.json"
    matrix_doc = {
        "schema": "mindie-l4-live-matrix/1",
        "hosts": hosts,
        "a3_driver_quarantine": {"hosts": ["a3-excluded-node"]},
        "budgets": {"probe_seconds": 1},
        "reusable_hardware_truth": {"subgraph_recollection_targets": {}},
        "cells": [{"id": "test-cell", "host": A3_TEST_HOST, "wave": "R3", "devices": [0], "topology": "single"}],
    }
    atomic_write_text(matrix_path, json.dumps(matrix_doc))

    def probe(doc, host, *argv):
        assert doc["hosts"][host] == hosts[host]
        assert argv == ("cat", live_verify.DRIVER_INFO)
        return f"Version={version}\n".encode()

    def status(host, *, timeout_s):
        assert host in hosts and timeout_s == 1
        return {"ok": True}

    queue = SimpleNamespace(status=status)
    monkeypatch.setattr(live_verify, "authority", lambda: queue)
    monkeypatch.setattr(live_verify, "ssh", probe)
    args = argparse.Namespace(
        matrix=matrix_path,
        sku_family="A3",
        reference=None,
        lease=None,
        out=tmp_path / "preflight.json",
    )
    assert live_verify.preflight(args) == 1
    rows = live_verify.read(args.out)["hosts"]
    assert rows == [
        {"host": host, "priority": info.get("priority", "required"), "state": "unrun", "reason": "DriverQuarantined"}
        for host, info in sorted(hosts.items())
    ]


def test_a5_preflight_excludes_alarmed_dies_and_accepts_idle_hbm(monkeypatch):
    host = "a5-admission-node"
    doc = {"hosts": {host: {"family": "A5"}}, "budgets": {"idle_sample_interval_seconds": 0}}
    monkeypatch.setattr(live_verify, "A5_ALARMED_HOST", host)
    idle_used = 4915
    mixed_health = False
    usage_probes = []
    divider = "+===========================+===============+====================================================+"

    def ssh(_, target, *argv):
        assert target == host
        if argv == ("npu-smi", "info", "-t", "usages", "-i", "0"):
            usage_probes.append(target)
            return (
                "NPU ID                         : 0\n"
                "Chip ID                        : 0\n"
                "HBM Capacity(MB)               : 98304\n"
                f"HBM Used(MB)                   : {idle_used}\n"
                "HBM Usage Rate(%)              : 5\n"
            ).encode()
        assert argv == ("npu-smi", "info")
        rows = [
            "| npu-smi 26.2.0                   Version: 26.2.0 |",
            "| NPU   Name                | Health        | Power(W)    Temp(C) |",
            "| Bus-Id                    | AICore(%)     | HBM-Usage(MB)      |",
            divider,
        ]
        for phy in range(8):
            health = "Alarm" if phy in (4, 6) or (mixed_health and phy == 2) else "OK"
            utilization = 12 if mixed_health and phy == 3 else 0
            hbm = "0 / 0" if phy == 0 else "4915 / 98304"
            rows += [
                f"| {phy}     Ascend950DT_9582    | {health:<13} | 112.4       41 |",
                f"| 0000:C{phy}:00.0              | {utilization:<13} | {hbm} |",
                divider,
            ]
        rows += [
            "| NPU   PID                 | Process name  | Process memory(MB) |",
            divider,
        ]
        if mixed_health:
            rows.append("| 1     77100               | vllm-engine   | 4096 |")
        else:
            rows.extend(f"| No running processes found in NPU {phy} |" for phy in range(8))
        rows.append(divider)
        return "\n".join(rows).encode()

    monkeypatch.setattr(live_verify, "ssh", ssh)
    snapshots = live_verify.fresh_devices(doc, host, None, "A5", 1)
    assert [[die["phy"] for die in sample["devices"]] for sample in snapshots] == [list(range(4))] * 2
    assert [sample["devices"][0] for sample in snapshots] == [{
        "phy": 0, "card": 0, "soc": "Ascend950DT_9582", "free_mb": 93389, "used_mb": 4915,
    }] * 2
    assert usage_probes == [host, host]
    assert set(snapshots[0]["hbm_usages_sha256"]) == {"0"}
    assert snapshots[0]["hbm_usages_sha256"] == snapshots[1]["hbm_usages_sha256"]
    for phy in (4, 6):
        with pytest.raises(ValueError, match="80F78C03 / ACSQ_check_fail"):
            live_verify.fresh_devices(doc, host, (phy,), "A5", 1)
    for phy in (5, 7):
        with pytest.raises(ValueError, match="outside the approved range"):
            live_verify.fresh_devices(doc, host, (phy,), "A5", 1)

    mixed_health = True
    snapshots = live_verify.fresh_devices(doc, host, None, "A5", 1)
    assert [[die["phy"] for die in sample["devices"]] for sample in snapshots] == [[0]] * 2
    idle_used = 6145
    with pytest.raises(live_verify.Unavailable, match="HBM headroom"):
        live_verify.fresh_devices(doc, host, (0,), "A5", 1)


def test_a3_running_driver_quarantined_even_if_install_metadata_is_clean(monkeypatch):
    doc = {"hosts": {A3_TEST_HOST: {"family": "A3"}}}

    def probe(_, host, *argv):
        assert host == A3_TEST_HOST
        if argv == ("cat", live_verify.DRIVER_INFO):
            return b"Version=V100R001C12SPC001B242\n"
        assert argv == ("npu-smi", "info")
        return b"| npu-smi 26.1.1 |\n"

    monkeypatch.setattr(live_verify, "ssh", probe)
    with pytest.raises(live_verify.DriverQuarantined):
        live_verify.fresh_devices(doc, A3_TEST_HOST, (0,), "A3", 1)


def test_hardware_truth_lock_rejects_same_size_archive_mutation(tmp_path):
    doc, _ = live_verify.matrix(live_verify.DEFAULT_MATRIX)
    sources = doc["reusable_hardware_truth"]["hardware_truth_reused"]
    pod = sources["a5_dt_pod_historical_collectives"]
    pod_path = tmp_path / pod["path"]
    pod_path.parent.mkdir(parents=True)
    pod_path.write_bytes(b'{"world_size": 2}\n')
    pod.update(live_verify.pod_seal(pod_path))
    campaign = sources["a5_multinode_full_coverage"]
    campaign_dir = tmp_path / campaign["path"]
    campaign_dir.mkdir(parents=True)
    status = campaign_dir / "status.json"
    status.write_bytes(b'{"status": "pass"}\n')
    campaign.update(live_verify.tree_seal(campaign_dir))

    receipt = live_verify.verify_hardware_truth(doc, tmp_path)
    assert receipt["hardware_truth_reused"] == sources
    assert set(receipt["subgraph_recollection_targets"]) == {"R1", "R2"}
    status.write_bytes(b'{"status": "fail"}\n')
    with pytest.raises(ValueError, match="a5_multinode_full_coverage"):
        live_verify.verify_hardware_truth(doc, tmp_path)
