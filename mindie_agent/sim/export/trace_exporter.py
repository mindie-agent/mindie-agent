# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Atomically publish the trace events sealed by the Sim evaluation origin."""
from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

from mindie_agent.sim.schema.report import TraceExportSummary, TraceProjection


def export_msprof_trace(projection: TraceProjection, output_path: str | Path) -> TraceExportSummary:
    """Stream frozen Insight JSON chunks to a same-directory temporary file."""
    if not str(output_path):
        raise ValueError("export_msprof_trace_requires_output_path")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.writelines(projection.chunks)
            size = handle.tell()
        os.replace(tmp_path, target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return replace(projection.summary, output_path=str(target), bytes_written=size)
