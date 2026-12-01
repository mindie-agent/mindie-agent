# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline HTML projection of a finalized Sim report."""
from __future__ import annotations

from html import escape
from pathlib import Path

from mindie_agent.core.io import atomic_write_text
from mindie_agent.sim.export.public_view import sanitize_public_text
from mindie_agent.sim.schema.report import ExportBundle


def _text(value: object) -> str:
    return escape(sanitize_public_text(str(value)))


def _table(headings: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    header = "".join(f'<th scope="col">{_text(value)}</th>' for value in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def export_html_report(bundle: ExportBundle, output_path: str | Path) -> Path:
    """Write the finalized summary and operator rows as a standalone HTML document."""
    title = f"{bundle.model_name} · {bundle.hardware_sku} · {bundle.phase}"
    summary = _table(("Metric", "Value"), [
        ("Graph ID", bundle.graph_id),
        ("Predicted step (µs)", bundle.step_span_us),
        ("Cube MFU (%)", bundle.network_cube_mfu),
        ("Vector utilization (%)", bundle.network_vec_mfu),
        ("HBM utilization (%)", bundle.network_mbu),
        ("Physical HBM capacity per die (bytes)", bundle.memory_ledger.die_hbm_capacity_bytes),
        ("Peak HBM use (bytes)", bundle.memory_ledger.max_stage_hbm_bytes),
    ])
    operators = _table(("Operator", "Shape", "Duration (µs)", "Exposed (µs)", "FLOPs", "HBM (bytes)", "Link payload (bytes)"), [
        (row.logical_role or row.op_id, row.shape, row.dur_us, row.exposed_dur_us, row.flops,
         row.hbm_total_bytes, row.link_bytes)
        for row in bundle.operators
    ])
    html = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_text(title)}</title>
<style>
body {{font: 16px system-ui, sans-serif; color:#162533; margin:2rem auto; padding:0 1rem; max-width:76rem}}
table {{border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums}}
th,td {{border-bottom:1px solid #d8e0e7; text-align:left; padding:.45rem .6rem}}
thead {{background:#edf4f7}}
</style>
<h1>{_text(title)}</h1>
{summary}
<h2>Layer operator breakdown</h2>
{operators}
</html>
"""
    target = Path(output_path)
    atomic_write_text(target, html)
    return target
