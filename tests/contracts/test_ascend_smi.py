# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Regression tests for Ascend npu-smi device table layouts.

[Invariants] Preserve observed device identity and the meaning of declared or absent counters.
[Timeouts & Locks] In-memory parsing with no waits or locks.
[Side-Effect Policy] No I/O or environment access by the test cases.
"""

import pytest
from mindie_agent.contracts import parse_npu_smi_info
from mindie_agent.contracts.ascend_smi import (
    SmiDeviceObservation,
    SmiProcessObservation,
    parse_npu_smi_driver_version,
)
from mindie_agent.coord.npu_smi_parser import parse_npu_smi

pytestmark = pytest.mark.tier0


def test_a5_25_6_rc3_split_columns_with_na_continuation() -> None:
    info = parse_npu_smi_info("""
| npu-smi 25.6.rc3 Version: 25.6.rc3 |
| NPU ID | Name        | Health |
+========+=============+========+
| 0      | Ascend950DT | OK     |
|        |             | NA     |
+========+=============+========+
| 2      | Ascend950DT | Warning |
|        |             | NA      |
+========+=============+========+
| NPU PID | Process name | Process memory(MB) |
+=========+==============+====================+
| No running processes found in NPU 0 |
""")
    first, second = info.devices
    assert first == SmiDeviceObservation(
        npu_id=0,
        chip_id=0,
        phy_id=0,
        soc_name="Ascend950DT",
        health="OK",
        temp_c=None,
        power_w=None,
        aicore_util_pct=None,
        hbm_used_mb=None,
        hbm_total_mb=None,
        has_explicit_phy_id=False,
        memory_counter_error="counter_not_declared",
    )
    assert (second.npu_id, second.chip_id, second.phy_id, second.health) == (2, 0, 2, "Warning")
    assert info.processes == ()


def test_a5_split_columns_preserve_declared_hbm_without_aicore() -> None:
    info = parse_npu_smi_info("""
| NPU ID | Name        | Health | Power(W) | Temp(C) |
|        |             | Bus-Id | HBM-Usage(MB)      |
+========+=============+========+====================+
| 1      | Ascend950DT | OK     | 112.4    | 41      |
|        |             | NA     | 4812 / 98304       |
+========+=============+========+====================+
""")
    (device,) = info.devices
    assert (device.phy_id, device.power_w, device.temp_c) == (1, 112.4, 41)
    assert (device.hbm_used_mb, device.hbm_total_mb) == (4812, 98304)
    assert device.aicore_util_pct is None
    assert device.memory_counter_error is None


def test_a5_26_2_single_column_devices_and_processes() -> None:
    info = parse_npu_smi_info("""
| npu-smi 26.2.0 Version: 26.2.0 |
| NPU Name      | Health    | Power(W) Temp(C) |
| Bus-Id        | AICore(%) | HBM-Usage(MB)    |
+===============+===========+=================+
| 0 Ascend950DT | OK        | 112.4 41        |
| 0000:C1:00.0  | 0         | 4812 / 131072   |
+===============+===========+=================+
| 1 Ascend950DT | OK        | 240.0 82        |
| 0000:C2:00.0  | 65        | 42000 / 131072  |
+===============+===========+=================+
| NPU PID       | Process name | Process memory(MB) |
+===============+==============+====================+
| 1 77100       | mindie-llm    | 36000              |
""")
    first, second = info.devices
    assert (first.soc_name, first.chip_id, first.phy_id) == ("Ascend950DT", 0, 0)
    assert (second.soc_name, second.chip_id, second.phy_id) == ("Ascend950DT", 0, 1)
    assert (first.aicore_util_pct, first.hbm_used_mb, first.hbm_total_mb) == (0, 4812, 131072)
    assert (second.aicore_util_pct, second.hbm_used_mb, second.hbm_total_mb) == (65, 42000, 131072)
    assert first.memory_counter_error is None
    assert second.memory_counter_error is None
    assert info.processes == (SmiProcessObservation(1, 0, None, 77100, "mindie-llm", 36000),)


@pytest.mark.parametrize(
    ("name", "soc_name", "metric_header", "metrics", "memory"),
    [
        (
            "910B3", "Ascend910B3", "Memory-Usage(MB) HBM-Usage(MB)",
            "4100/15143 32000/65536", (32000, 65536),
        ),
        ("310P3", "Ascend310P3", "Memory-Usage(MB)", "1024/21527", (1024, 21527)),
    ],
    ids=["a2-910b", "310p"],
)
def test_classic_device_table(
    name: str, soc_name: str, metric_header: str, metrics: str, memory: tuple[int, int],
) -> None:
    info = parse_npu_smi_info(f"""
| NPU Name | Health       | Power(W) Temp(C) Hugepages-Usage(page) |
| Chip     | Bus-Id       | AICore(%) {metric_header} |
+==========+==============+========================+
| 2 {name} | OK           | 92.5 42 0/0            |
| 0        | 0000:C1:00.0 | 6 {metrics}            |
""")
    (device,) = info.devices
    assert (device.npu_id, device.chip_id, device.phy_id, device.has_explicit_phy_id) == (2, 0, 2, False)
    assert (device.soc_name, device.aicore_util_pct, device.memory_counter_error) == (soc_name, 6, None)
    assert (device.hbm_used_mb, device.hbm_total_mb) == memory


@pytest.mark.parametrize(
    ("id_header", "chip_zero", "chip_one", "expected"),
    [
        ("Chip Phy-ID", "0 18", "1 19", [(0, 18, True), (1, 19, True)]),
        ("Chip", "0", "1", [(0, 6, False), (1, 7, False)]),
    ],
    ids=["explicit-phy-id", "implicit-phy-id"],
)
def test_a3_910c_dual_die(
    id_header: str, chip_zero: str, chip_one: str, expected: list[tuple[int, int, bool]],
) -> None:
    info = parse_npu_smi_info(f"""
| NPU Name    | Health       | Power(W) Temp(C) |
| {id_header} | Bus-Id       | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
+=============+==============+========================+
| 3 910C      | OK           | 82.5 40                |
| {chip_zero} | 0000:C1:00.0 | 6 0/0 50/65536         |
| {chip_one}  | 0000:C1:00.1 | 0/0 20/65536           |
""")
    assert [
        (device.chip_id, device.phy_id, device.has_explicit_phy_id) for device in info.devices
    ] == expected
    assert [
        (device.npu_id, device.soc_name, device.hbm_used_mb, device.aicore_util_pct)
        for device in info.devices
    ] == [(3, "Ascend910C", 50, 6), (3, "Ascend910C", 20, None)]


def test_a5_25_6_rc1_live_npu_util_multiword_header_and_coord_parser() -> None:
    live_raw = """
+---------------------------------------------------------------------------------------------------+
| npu-smi 25.6.rc1               Version: 25.6.rc1                                                  |
+---------------------------+---------------+-------------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)    Temp(C)           Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |
+===========================+===============+=======================================================+
| 0      | Ascend950DT      | OK            | 112.4       41                0     / 0               |
|        |                  | NA            | 0                     0     / 0                4802  / 98304         |
+===========================+===============+=======================================================+
| No running processes found in NPU 0                                                               |
+---------------------------------------------------------------------------------------------------+
"""
    info = parse_npu_smi_info(live_raw)
    (device,) = info.devices
    assert device == SmiDeviceObservation(
        npu_id=0,
        chip_id=0,
        phy_id=0,
        soc_name="Ascend950DT",
        health="OK",
        temp_c=41,
        power_w=112.4,
        aicore_util_pct=0,
        hbm_used_mb=4802,
        hbm_total_mb=98304,
        has_explicit_phy_id=False,
        memory_counter_error=None,
    )
    (coord_dev,) = parse_npu_smi(live_raw)
    assert coord_dev.chip_family == "A5"
    assert coord_dev.soc_name == "Ascend950DT"
    assert (coord_dev.aicore_util_pct, coord_dev.hbm_used_mb, coord_dev.hbm_total_mb) == (
        0, 4802, 98304,
    )
    assert coord_dev.vram_free_observed is True
    assert coord_dev.busy_exclusive is False


def test_runtime_driver_requires_a_single_version_banner() -> None:
    banner = "| npu-smi 26.2.rc1    Version: 26.1.1 |"
    assert parse_npu_smi_driver_version(banner) == "26.1.1"
    assert parse_npu_smi_driver_version("| npu-smi 26.1.1 |") is None
    assert parse_npu_smi_driver_version(banner + "\n" + banner) is None
    assert parse_npu_smi_driver_version("| npu-smi tool Version: unknown |") is None
