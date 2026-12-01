# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Absent optional compute columns must not invalidate supported DB queries."""
import sqlite3

import pytest
from mindie_agent.profiler.analyze.analyze import analyze_profile

try:
    from tests.profiler.test_profiler_core import STEP4, build_db, rank0_events
except ModuleNotFoundError:
    from test_profiler_core import STEP4, build_db, rank0_events


@pytest.mark.parametrize("columns", [("blockDim",), ("mixBlockDim",), ("blockDim", "mixBlockDim")])
def test_optional_block_columns_preserve_interval_accounting(tmp_path, columns):
    source = build_db(tmp_path / "rank_0" / "ascend_pytorch_profiler.db", rank0_events())
    with sqlite3.connect(source) as connection:
        for column in columns:
            connection.execute(f"ALTER TABLE COMPUTE_TASK_INFO DROP COLUMN {column}")
    report = analyze_profile(source, windows=[STEP4])
    assert report["window_accounting"][0]["device_busy_union_ms"] == 0.04
    assert report["window_accounting"][0]["device_activity_sum_ms"] == 0.061
