# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise physical die admission and release with real npu-smi output."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.profiler.capture.lease_receipt import (
    emit_release_receipt,
    evaluate_die_occupancy,
    verify_idle_dies,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError

A5_INFO = """\
| npu-smi 26.2.0 Version: 26.2.0 |
+----------------------------------------------+
| NPU ID | Name        | Health  | Power(W) Temp(C) Hugepages-Usage(page) |
|        |             | Bus-Id  | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
+===============+===========+=================+
| 0      | Ascend950DT | OK       | 112.4 41 0 / 0 |
|        |             | NA       | 0 0 / 0 4812 / 131072 |
+===============+===========+=================+
| 1      | Ascend950DT | {health:<8} | 110.0 43 0 / 0 |
|        |             | NA       | {util} 0 / 0 {used} / 131072 |
+===============+===========+=================+
| NPU PID       | Process name | Process memory(MB) |
+===============+==============+====================+
| No running processes found in NPU 0 |
{process}
+===============+==============+====================+
"""
A5_IDLE_PROCESS = "| No running processes found in NPU 1 |"
A5_BUSY_PROCESS = "| 1 77100       | mindie-llm  | 36000              |"

A3_INFO = """\
| npu-smi 25.5.0 Version: 25.5.0 |
| NPU Name    | Health       | Power(W) Temp(C) |
| Chip        | Bus-Id       | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
+=============+==============+========================+
| 3 910C      | OK           | 82.5 40                |
| 0           | 0000:C1:00.0 | 0 0/0 50/65536         |
| 1           | 0000:C1:00.1 | 0 0/0 20/65536         |
+=============+==============+========================+
| 4 910C      | OK           | 83.2 41                |
| 0           | 0000:C2:00.0 | 0 0/0 80/65536         |
| 1           | 0000:C2:00.1 | 0 0/0 40/65536         |
+=============+==============+========================+
| No running processes found in NPU 3 |
| No running processes found in NPU 4 |
"""
A3_MAPPING = """\
NPU ID   Chip ID   Chip Logic ID   Chip Physic ID
3        0         6               18
3        1         7               19
4        0         8               24
4        1         9               25
"""


def test_a5_all_dies_idle() -> None:
    raw = A5_INFO.format(health="OK", util=0, used=4812, process=A5_IDLE_PROCESS)
    dies, driver = evaluate_die_occupancy(raw, (0, 1), required_hbm_mib=32768)

    assert driver == "26.2.0"
    assert [(die.phy_id, die.npu_id, die.chip_id) for die in dies] == [(0, 0, 0), (1, 1, 0)]
    assert all(die.idle and die.blocking_pids == () for die in dies)


@pytest.mark.parametrize(
    ("health", "util", "used", "process", "blocking_pids"),
    [
        pytest.param("OK", 0, 40812, A5_BUSY_PROCESS, (77100,), id="blocking-pid"),
        pytest.param("Warning", 0, 4812, A5_IDLE_PROCESS, (), id="unhealthy"),
        pytest.param("OK", 0, 120000, A5_IDLE_PROCESS, (), id="insufficient-hbm"),
        pytest.param("OK", 65, 4812, A5_IDLE_PROCESS, (), id="nonzero-utilization"),
    ],
)
def test_a5_rejects_each_occupancy_blocker(
    health: str, util: int, used: int, process: str, blocking_pids: tuple[int, ...],
) -> None:
    raw = A5_INFO.format(health=health, util=util, used=used, process=process)
    (idle_die, blocked_die), _ = evaluate_die_occupancy(raw, (0, 1), required_hbm_mib=32768)

    assert idle_die.idle is True
    assert blocked_die.idle is False
    assert blocked_die.blocking_pids == blocking_pids
    assert (blocked_die.health, blocked_die.aicore_util_pct) == (health, util)
    assert (blocked_die.hbm_used_mb, blocked_die.hbm_total_mb) == (used, 131072)


def test_a3_maps_physical_dies_without_idle_frequency_fields() -> None:
    dies, driver = evaluate_die_occupancy(
        A3_INFO,
        (25, 18, 19, 24),
        raw_mapping=A3_MAPPING,
        required_hbm_mib=32768,
    )

    assert driver == "25.5.0"
    assert [(die.phy_id, die.npu_id, die.chip_id, die.health) for die in dies] == [
        (25, 4, 1, "OK"), (18, 3, 0, "OK"), (19, 3, 1, "OK"), (24, 4, 0, "OK"),
    ]
    assert all(die.idle and die.blocking_pids == () for die in dies)
    assert all("observed_aicore_freq_mhz" not in die.__slots__ for die in dies)


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX shell and executable PATH entry")
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "residual-pid"])
def test_npu_smi_subprocess_admission_and_release_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool,
) -> None:
    raw = A5_INFO.format(
        health="OK", util=0, used=40812 if busy else 4812,
        process=A5_BUSY_PROCESS if busy else A5_IDLE_PROCESS,
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "npu-smi"
    executable.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        f'  info) /bin/cat <<\'SMI\'\n{raw}SMI\n    ;;\n'
        '  *) exit 64 ;;\nesac\n',
        encoding="ascii",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    raw_path = tmp_path / "npu_smi_precheck.txt"
    precheck_path = tmp_path / "npu_smi_precheck_receipt.json"
    release_path = tmp_path / "npu_smi_release_receipt.json"
    artifacts = (raw_path, precheck_path, release_path)
    previous = tmp_path / "previous"
    previous.mkdir()
    for path in artifacts:
        path.write_text("previous contents\n", encoding="ascii")
        # A second link still sees the old contents only if publication replaces the file.
        (previous / path.name).hardlink_to(path)

    deadline = Deadline.from_timeout(10.0)
    if busy:
        with pytest.raises(ProfilerUsageError, match=r"precheck rejected.*77100"):
            verify_idle_dies((1,), deadline, precheck_output=raw_path, receipt_output=precheck_path)
        with pytest.raises(ProfilerUsageError, match=r"release rejected.*77100"):
            emit_release_receipt((1,), deadline, output_path=release_path)
    else:
        precheck = verify_idle_dies(
            (1,), deadline, required_hbm_mib=32768, precheck_output=raw_path,
            receipt_output=precheck_path,
        )
        release = emit_release_receipt((1,), deadline, output_path=release_path)
        for receipt in (precheck, release):
            assert receipt.all_idle is True
            assert receipt.residual_pids == ()

    assert raw_path.read_bytes() == raw.encode("ascii")
    for phase, path in (("precheck", precheck_path), ("release", release_path)):
        receipt_data = json.loads(path.read_bytes())
        assert receipt_data["schema_version"] == "mindie-npu-smi-release-receipt/1"
        assert receipt_data["phase"] == phase
        assert receipt_data["target_phy_ids"] == [1]
        assert receipt_data["all_idle"] is (not busy)
        assert receipt_data["residual_pids"] == ([77100] if busy else [])
        assert receipt_data["driver_version"] == "26.2.0"
        assert receipt_data["raw_npu_smi_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    precheck_data = json.loads(precheck_path.read_bytes())
    assert precheck_data["raw_npu_smi_path"] == raw_path.name
    assert "observed_aicore_freq_mhz" not in precheck_data["dies"][0]
    for path in artifacts:
        assert (previous / path.name).read_bytes() == b"previous contents\n"
    assert set(tmp_path.iterdir()) == {*artifacts, previous, bin_dir}
