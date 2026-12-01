# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""External product cluster naming & Ascend chip SKU preservation invariants."""

from __future__ import annotations

import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "mindie_agent" / "sim"
ASCEND_PROFILES_PATH = SIM_SRC_ROOT / "_data" / "profiles" / "ascend.json"

# Construct pattern dynamically so this test itself carries zero forbidden tokens.
_FORBIDDEN_CLUSTER_RE = re.compile("ra" + r"ck0[0-9]", re.IGNORECASE)

_EXPECTED_ASCEND_SKUS = frozenset({
    "Ascend910B1",
    "Ascend910B2",
    "Ascend910B2C",
    "Ascend910B3",
    "Ascend910B4",
    "Ascend910B4-1",
    "Ascend910_9362",
    "Ascend910_9372",
    "Ascend910_9381",
    "Ascend910_9382",
    "Ascend910_9391",
    "Ascend910_9392",
    "Ascend950DT_9581",
    "Ascend950DT_9582",
    "Ascend950PR_9579",
    "Ascend950PR_958b",
})



def test_zero_internal_lab_cluster_tokens_in_sim() -> None:
    'No internal lab rack-cluster identifiers remain under mindie_agent/sim.'
    sim_hits: list[str] = []
    for suffix in ("*.py", "*.json", "*.c", "*.h"):
        for path in sorted(SIM_SRC_ROOT.rglob(suffix)):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if _FORBIDDEN_CLUSTER_RE.search(line):
                    sim_hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")
    assert sim_hits == [], 'Legacy cluster tokens found in mindie_agent/sim/: '


def test_all_16_ascend_chip_skus_preserved_intact() -> None:
    """All 16 physical Ascend chip SKUs in ascend.json remain untouched."""
    profiles = json.loads(ASCEND_PROFILES_PATH.read_text(encoding="utf-8"))
    assert len(profiles) == 16
    assert set(profiles) == _EXPECTED_ASCEND_SKUS
    assert profiles["Ascend910B4"]["architecture"] == "A2"
    assert profiles["Ascend910B4"]["device"]["memory_bytes"] == 32 * 1024**3
    assert profiles["Ascend910B4-1"]["architecture"] == "A2"
    assert profiles["Ascend910B4-1"]["device"]["memory_bytes"] == 64 * 1024**3
    assert profiles["Ascend950DT_9582"]["architecture"] == "A5"
    assert profiles["Ascend950DT_9582"]["device"]["memory_bytes"] == 96 * 1024**3
