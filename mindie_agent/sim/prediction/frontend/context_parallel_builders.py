# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute uniform peer row counts for context-parallel frontend graphs."""
from __future__ import annotations

from collections.abc import Sequence

from mindie_agent.sim.catalog.context_parallel import pcp_rank_chunk_ranges
from mindie_agent.sim.schema.workload import RequestView


def pcp_uniform_peer_rows(
    views: Sequence[RequestView], pcp: int, *, local_rows: int = 0,
) -> tuple[int, int]:
    """Return common peer rows and global rows matching pcp_manager.py:282."""
    degree = max(1, int(pcp))
    prefill = tuple(view for view in views if view.phase == "prefill")
    if degree <= 1 or not prefill:
        total = sum(view.q_len for view in views)
        return max(0, local_rows), max(total, local_rows)
    prefill_rows = tuple(view.global_q_len or view.q_len for view in prefill)
    decode_rows = sum(view.q_len for view in views if view.phase != "prefill")
    common = max(
        decode_rows + sum(
            hi - lo for rows in prefill_rows
            for lo, hi in pcp_rank_chunk_ranges(rows, degree, rank)
        )
        for rank in range(degree)
    )
    return max(common, local_rows), sum(prefill_rows) + decode_rows
