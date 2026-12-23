# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-check the leased die's ACL identity and hardware against its sealed Sim binding."""

import os
import sys
from collections.abc import Callable

import pytest
from mindie_agent.contracts.ascend_smi import parse_npu_smi_mapping
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.primitives.loader import load_manifest, load_primitives
from tests.profiler.live_npu_bench_support import visible_live_phy_ids

# Run the CANN query in an isolated process without allocating a stream or
# changing the pytest worker's ACL state. The mask selects the leased die.
_ACL_SOC = """
import ctypes
soc_name = ctypes.CDLL("libascendcl.so").aclrtGetSocName
soc_name.argtypes = []
soc_name.restype = ctypes.c_char_p
print((soc_name() or b"").decode("ascii"))
"""


def _field(text: str, name: str) -> str:
    values = [value.strip() for key, sep, value in (line.partition(":") for line in text.splitlines())
              if sep and key.strip() == name]
    assert len(values) == 1, f"Expected a single {name} field, got {values!r}"
    return values[0]


@pytest.fixture
def leased_9572() -> tuple[int, str, Callable[..., str]]:
    """Check device prerequisites before running any assertions about this SKU."""
    physical = visible_live_phy_ids()[0]
    deadline = Deadline.from_timeout(65, cleanup_grace_s=2)

    def query(*args: str) -> str:
        result = run_owned(ProcessSpec(
            args, deadline, env_overrides=(("ASCEND_RT_VISIBLE_DEVICES", str(physical)),),
        ))
        assert not result.timed_out and result.exit_code == 0, result.stderr.decode(errors="replace")
        return result.stdout.decode().strip()

    sku = query(sys.executable, "-B", "-c", _ACL_SOC)
    assert sku.startswith("Ascend"), f"Unexpected ACL SoC name {sku!r}"
    if sku != "Ascend950DT_9572":
        pytest.skip(f"9572 calibration smoke requires a 9572 lease, got {sku}")
    return physical, sku, query


@pytest.mark.live_npu
@pytest.mark.case_timeout(80)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.skipif(not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(), reason="requires a device mask")
def test_9572_acl_board_and_bundled_table_agree(leased_9572: tuple[int, str, Callable[..., str]]) -> None:
    physical, sku, query = leased_9572
    assert sku == "Ascend950DT_9572"
    mapping = parse_npu_smi_mapping(query("npu-smi", "info", "-m"))
    cards = [row.npu_id for row in mapping if row.phy_id == physical]
    assert len(cards) == 1, f"Cannot identify the leased die {physical} in npu-smi info -m"
    card = str(cards[0])
    board = query("npu-smi", "info", "-t", "board", "-i", card)
    assert int(_field(board, "Chip Count")) == 1
    assert _field(board, "Chip Name") + "_" + _field(board, "NPU Name") == sku
    common = query("npu-smi", "info", "-t", "common", "-i", card)
    memory = query("npu-smi", "info", "-t", "memory", "-i", card)

    hardware = resolve_hardware_env(sku)
    binding = hardware.primitive_binding
    table = load_primitives(sku)
    entry = load_manifest()["tables"][sku]
    assert binding.mode == "bundled"
    assert hardware.canonical_sku == binding.sku_id == table.sku == sku
    assert entry["file"] == "arch35_a5_950dt_9572.json"
    assert dict(binding.verified_member_hashes) == {entry["file"]: entry["sha256"]}
    assert table.envelope_sha256 == entry["envelope_sha256"]
    fingerprint = table.provenance.silicon_fingerprint
    arch = hardware.microarch.value
    assert int(_field(common, "Aicore Count")) == arch.aic_count == fingerprint.aic_count
    configured_mhz = int(_field(common, "Aicore Freq(MHZ)"))
    installed_bytes = int(_field(memory, "HBM Capacity(MB)")) * 2**20
    assert configured_mhz == hardware.observed_clock.value.nominal_clock_mhz == fingerprint.calibration_clock_mhz.value
    assert installed_bytes == hardware.installed_hbm_bytes == fingerprint.hbm_gib * 2**30
    assert arch.aiv_count == fingerprint.aiv_count
    assert arch.l2_bytes == fingerprint.l2_bytes
