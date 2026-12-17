# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 tests for read-only hardware_presets memory queries and --sku-memory-gb overrides."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from mindie_agent.integrations.profiler_adapter import describe_hardware, resolve_hardware_sku
from mindie_agent.profiler.abi import hardware_presets

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESETS_JSON_PATH = (
    REPO_ROOT / "mindie_agent" / "profiler" / "data" / "ascend_hardware_presets.json"
)
PRESETS_PY_PATH = REPO_ROOT / "mindie_agent" / "profiler" / "abi" / "hardware_presets.py"


@pytest.mark.tier0
def test_hardware_presets_readonly_helpers_and_zero_json_fabrication() -> None:
    """Read-only helpers expose calibrated presets cleanly without fabricating JSON memory_bytes."""
    raw_json = json.loads(PRESETS_JSON_PATH.read_text(encoding="utf-8"))
    assert raw_json["schema_version"] == "mindie-profiler-hardware-presets/1"
    for sku, entry in raw_json["skus"].items():
        assert "memory_bytes" not in entry, (
            f"ascend_hardware_presets.json must NOT be edited with fabricated memory_bytes ({sku})"
        )

    assert resolve_hardware_sku("Ascend910B4") == "Ascend910B4"
    assert resolve_hardware_sku("800i-a2-64g") == "Ascend910B4-1"
    assert resolve_hardware_sku("NonExistentNpu999") is None

    topology_aliases = hardware_presets.hardware_topology_aliases()
    assert topology_aliases["800i-a2"] == ("Ascend910B4", "a2_standard")
    assert topology_aliases["800i-a2-64g"] == ("Ascend910B4-1", "a2_standard")
    assert topology_aliases["a3-16p"] == ("Ascend910_9392", "a3_16p")

    a2 = describe_hardware("Ascend910B4-1")
    assert (a2.sku, a2.architecture, a2.dies_per_package) == ("Ascend910B4-1", "A2", 1)
    assert a2.hbm_bytes_per_s == pytest.approx(800e9)
    assert a2.memory_bytes is None
    assert "bf16" in a2.compute_peaks
    assert describe_hardware("Ascend910B4").memory_bytes is None
    a3 = describe_hardware("Ascend910_9392")
    assert a3.dies_per_package == 2
    assert a3.memory_bytes is None


@pytest.mark.tier0
def test_hardware_presets_module_has_only_profiler_and_shared_imports() -> None:
    tree = ast.parse(PRESETS_PY_PATH.read_text(encoding="utf-8"), filename=str(PRESETS_PY_PATH))
    imports = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    for module in imports:
        parts = module.split(".")
        assert parts[0] not in {"mindie_sim", "torch", "torch_npu"}, module
        if parts[0] == "mindie_agent":
            assert parts[1:2] in (["profiler"], ["contracts"], ["core"]), module
