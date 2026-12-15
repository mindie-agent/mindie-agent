# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for anti-fragmentation buddy placement, compact lease status, and multi-port leases."""

from __future__ import annotations

from pathlib import Path

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import LeaseReceipt
from mindie_agent.coord.cli import _CliArgumentError, _parse_service_port_spec, build_coord_parser
from mindie_agent.coord.host_queue_client import build_subreaper_start_spec
from mindie_agent.coord.npu_smi_parser import parse_npu_smi

_SAMPLE_A5_8_DIES = "\n".join(
    [
        "+--------------------------------------------------------------------------------------------------+",
        "| npu-smi 26.3.0                           Version: 26.3.0                                         |",
        "+-------+---------------+---------------+----------------------------------------------------------+",
        "| NPU   Name            | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)      |",
        "| Chip  Device          | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)              |",
        "+=======+===============+===============+==========================================================+",
        *[
            f"| {i}     Ascend950DT     | OK            | 400.0       48                0    / 0                   |\n"
            f"| 0     {i}               | 0000:0{i}:00.0  | 0           0    / 0          4096 / 98304               |\n"
            "+-------+---------------+---------------+----------------------------------------------------------+"
            for i in range(8)
        ],
    ]
)


@pytest.mark.tier0
def test_buddy_picker_preserves_intact_pairs_and_quads() -> None:
    hw = {dev.phy_id: dev for dev in parse_npu_smi(_SAMPLE_A5_8_DIES)}
    assert len(hw) == 8
    # Die 6 busy -> single-die job picks orphan 7 instead of shattering [0,1,2,3].
    assert hqr._pick([0, 1, 2, 3, 4, 5, 7], 1, hw) == [7]
    # Pair [0,1] busy -> single-die job picks inside broken quad [2,3] instead of shattering [4,5,6,7].
    assert hqr._pick([2, 3, 4, 5, 6, 7], 1, hw) == [2]
    # Pair [0,1] busy -> 2-die job picks [2,3] inside broken quad instead of splitting [4,5,6,7].
    assert hqr._pick([2, 3, 4, 5, 6, 7], 2, hw) == [2, 3]
    # Empty 8-die node stays deterministic from 0.
    assert hqr._pick(list(range(8)), 1, hw) == [0]
    assert hqr._pick(list(range(8)), 4, hw) == [0, 1, 2, 3]


@pytest.mark.tier0
def test_status_active_only_filters_released_history_and_reports_count(tmp_path: Path) -> None:
    sdir = tmp_path / "hq"
    db = sdir / "queue.sqlite3"
    base = {"protocol_version": 2, "host_state_dir": str(sdir), "db_path": str(db)}

    a1 = hqr.handle_request(
        {**base, "action": "submit-acquire", "lease_id": "lease-hist-1", "requested_count": 1, "service_port_count": 2},
        now=1000.0,
        npu_smi_text=_SAMPLE_A5_8_DIES,
        listening_ports=[],
    )
    assert a1["ok"] is True and len(a1["lease"]["service_ports"]) == 2
    r1 = hqr.handle_request(
        {
            **base,
            "action": "release",
            "lease_id": "lease-hist-1",
            "expected_epoch": a1["coordination_epoch"],
            "fence_token": a1["lease"]["fence_token"],
        },
        now=1005.0,
        npu_smi_text=_SAMPLE_A5_8_DIES,
        listening_ports=[],
    )
    assert r1["ok"] is True and r1["lease"]["state"] == "released"

    a2 = hqr.handle_request(
        {**base, "action": "submit-acquire", "lease_id": "lease-live-2", "requested_count": 1},
        now=1010.0,
        npu_smi_text=_SAMPLE_A5_8_DIES,
        listening_ports=[],
    )
    assert a2["ok"] is True and a2["lease"]["state"] == "active"

    compact = hqr.handle_request({**base, "action": "status", "active_only": True}, now=1011.0)
    assert compact["ok"] is True
    assert [row["lease_id"] for row in compact["leases"]] == ["lease-live-2"]
    assert compact["history_count"] == 1

    full = hqr.handle_request({**base, "action": "status"}, now=1011.0)
    assert full["ok"] is True
    assert [row["lease_id"] for row in full["leases"]] == ["lease-hist-1", "lease-live-2"]
    assert "history_count" not in full

    # Direct lookup by historical lease_id still works even if active_only is set.
    by_id = hqr.handle_request({**base, "action": "status", "lease_id": "lease-hist-1", "active_only": True}, now=1011.0)
    assert by_id["ok"] is True
    assert [row["lease_id"] for row in by_id["leases"]] == ["lease-hist-1"]


@pytest.mark.tier0
def test_parse_service_port_spec_multi_port_and_cli_flags() -> None:
    assert _parse_service_port_spec(None) == (0, ())
    assert _parse_service_port_spec("auto") == (1, ())
    assert _parse_service_port_spec("auto:8") == (8, ())
    assert _parse_service_port_spec("30100") == (0, (30100,))
    assert _parse_service_port_spec("30100,30101,30102") == (0, (30100, 30101, 30102))

    with pytest.raises(_CliArgumentError):
        _parse_service_port_spec("auto:0")
    with pytest.raises(_CliArgumentError):
        _parse_service_port_spec("auto:99")
    with pytest.raises(_CliArgumentError):
        _parse_service_port_spec("30100,30100")
    with pytest.raises(_CliArgumentError):
        _parse_service_port_spec("80")

    parser = build_coord_parser()
    ns_st = parser.parse_args(["lease", "status", "a5-dev", "--all"])
    assert ns_st.include_history is True
    ns_st_default = parser.parse_args(["lease", "status", "a5-dev"])
    assert ns_st_default.include_history is False
    ns_run = parser.parse_args(["lease", "run", "a5-dev", "--count", "2", "--service-port", "auto:2", "--wait", "30"])
    assert ns_run.service_port == "auto:2"
    assert ns_run.wait == 30.0

    receipt = LeaseReceipt(
        schema_version="mindie-lease-receipt/1",
        lease_id="lease-mp",
        host_alias="a5-dev",
        host="192.0.2.10",
        container=None,
        canonical_host_id="host-abc",
        owner="tester",
        mode="exclusive",
        state="active",
        coordination_epoch="ep1",
        fence_token=7,
        allowed_phy_ids=(0, 1),
        ascend_rt_visible_devices="0,1",
        service_ports=(30000, 30001),
        compile_budget=None,
        master_addr=None,
        master_port=None,
        nnodes=1,
        node_rank=0,
        gang=False,
        nodes=(),
        expires_at=9999.0,
        submission_state="confirmed",
        resources_released=False,
    )
    spec = build_subreaper_start_spec(receipt, job_id="job-1", command="echo hi", cwd="/tmp")
    assert ("MINDIE_SERVICE_PORT", "30000") in spec.extra_env
    assert ("MINDIE_SERVICE_PORTS", "30000,30001") in spec.extra_env
