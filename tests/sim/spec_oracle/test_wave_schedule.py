# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Verify the tracked source partition and directory-boundary behavior."""

import json

import pytest
from scripts.ci.check_sim_total_typing import SIM_PATH, git
from tests.sim.spec_oracle.wave_schedule import MANIFEST, ROOT, WAVES, partition, schedule


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="tracked source ownership requires Git metadata")
def test_current_wave_ownership_is_exhaustive() -> None:
    groups = schedule()
    tracked = git(ROOT, "ls-files", "-z", "--", SIM_PATH).decode().split("\0")
    surviving = {p for p in tracked if p.endswith(".py") and (ROOT / p).is_file()}
    assigned = [path for wave in (*WAVES, "locked") for path in groups[wave]]
    closed = json.loads(MANIFEST.read_text(encoding="utf-8"))["active_closed_waves"]
    assert {wave: groups[wave] for wave in closed if groups[wave]} == {}
    assert groups["5C2"] == []
    assert groups["unmapped"] == []
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == surviving


def test_unknown_and_sibling_directories_do_not_inherit_locks() -> None:
    family = f"{SIM_PATH}/prediction/operators"
    paths = [f"{family}/rotary/leaf.py", f"{family}/rotary_extra/leaf.py", f"{SIM_PATH}/new/structure.py"]
    groups = partition(paths, (f"{family}/rotary",))
    assert groups["locked"] == paths[:1]
    assert groups["5D2"] == paths[1:2]
    assert groups["unmapped"] == paths[2:]
    assert partition(paths, (SIM_PATH,))["locked"] == sorted(paths)
