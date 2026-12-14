# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone SVG explorer for an exported operator matrix."""
from __future__ import annotations

import json
from collections.abc import Sequence

from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .matrix_tables import (
    OPERATOR_CATALOG_INDEX_COLUMNS,
    OPERATOR_SCALING_CURVE_COLUMNS,
    _TableCell,
)


def _escape_script_json(obj: Sequence[dict[str, PlainJsonValue]]) -> str:
    return (
        json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_scaling_explorer_html(
    all_curve_rows: Sequence[Sequence[_TableCell]],
    all_operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
    operator_catalog_index: Sequence[Sequence[_TableCell]] = (),
) -> str:
    """[Cohesive-Pipeline] Render standalone zero-dependency pure-English SVG scaling explorer."""
    model_payload: list[dict[str, PlainJsonValue]] = []
    for r in all_curve_rows:
        model_payload.append({
            "model": str(r[0]),
            "sku": str(r[1]),
            "phase": str(r[2]),
            "arm": str(r[3]),
            "op": str(r[4]),
            "seq": int(r[5]),
            "batch": int(r[6]),
            "cliff": str(r[7]),
            "theo": float(r[8]),
            "pred": float(r[9]),
            "p50": float(r[10]) if r[10] != "" else None,
            "p99": float(r[11]) if r[11] != "" else None,
            "mfu": float(r[12]),
            "mbu": float(r[13]),
            "modelMbu": float(r[14]) if r[14] != "" else None,
            "mbuRd": float(r[15]) if r[15] != "" else None,
        })
    op_col = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    op_payload: list[dict[str, PlainJsonValue]] = []
    for r in all_operator_curve_rows:
        op_type = str(r[op_col["OP Type"]])
        kern = str(r[op_col["Kernel Name"]])
        op_payload.append({
            "opType": op_type,
            "kernel": kern,
            "opKey": f"{op_type} | {kern}",
            "core": str(r[op_col["Accelerator Core"]]),
            "sku": str(r[op_col["Ascend SKU"]]),
            "model": str(r[op_col["Model"]]),
            "phase": str(r[op_col["Phase"]]),
            "arm": str(r[op_col["Parallel Config"]]),
            "slice": str(r[op_col["Fixed Slice"]]),
            "xAxis": str(r[op_col["X Axis"]]),
            "xVal": int(r[op_col["X Value"]]),
            "inShapes": str(r[op_col["Input Shapes"]]),
            "outShapes": str(r[op_col["Output Shapes"]]),
            "theo": float(r[op_col["Theoretical Roofline(us)"]]),
            "pred": float(r[op_col["Predicted Task Duration(us)"]]),
            "p50": float(r[op_col["msprof P50(us)"]]) if r[op_col["msprof P50(us)"]] != "" else None,
            "p99": float(r[op_col["msprof P99(us)"]]) if r[op_col["msprof P99(us)"]] != "" else None,
            "bound": str(r[op_col["Roofline Bound"]]),
            "hbmRdMb": float(r[op_col["HBM Read(MB)"]]),
            "hbmWrMb": float(r[op_col["HBM Write(MB)"]]),
            "cubeUtil": float(r[op_col["Cube Utilization(%)"]]) if r[op_col["Cube Utilization(%)"]] != "" else None,
            "vecUtil": float(r[op_col["Vector Utilization(%)"]]) if r[op_col["Vector Utilization(%)"]] != "" else None,
            "bwGbS": float(r[op_col["Achieved Bandwidth(GB/s)"]]) if r[op_col["Achieved Bandwidth(GB/s)"]] != "" else None,
            "bwResource": r[op_col["Bandwidth Resource"]],
            "bwUnavailableReason": r[op_col["Bandwidth Unavailable Reason"]],
            "vecUnavailableReason": r[op_col["Vector Utilization Unavailable Reason"]],
        })
    idx_col = {name: i for i, name in enumerate(OPERATOR_CATALOG_INDEX_COLUMNS)}
    idx_payload: list[dict[str, PlainJsonValue]] = []
    for r in operator_catalog_index:
        op_type = str(r[idx_col["OP Type"]])
        kern = str(r[idx_col["Kernel Name"]])
        idx_payload.append({
            "opType": op_type,
            "kernel": kern,
            "opKey": f"{op_type} | {kern}",
            "core": str(r[idx_col["Accelerator Core"]]),
            "scope": str(r[idx_col["Scope"]]),
            "skuCount": int(r[idx_col["SKU Count"]]),
            "modelCount": int(r[idx_col["Model Count"]]),
            "seriesCount": int(r[idx_col["Curve Series Count"]]),
            "pointCount": int(r[idx_col["Data Points"]]),
            "xAxis": str(r[idx_col["X Axis"]]),
            "minX": int(r[idx_col["Min X"]]),
            "maxX": int(r[idx_col["Max X"]]),
            "minPred": float(r[idx_col["Min Predicted(us)"]]),
            "maxPred": float(r[idx_col["Max Predicted(us)"]]),
            "meanEff": float(r[idx_col["Mean Roofline Efficiency(%)"]]),
            "measCount": int(r[idx_col["Measured Points"]]),
            "meanApe": float(r[idx_col["Mean Prediction APE(%)"]]) if r[idx_col["Mean Prediction APE(%)"]] != "" else None,
            "bound": str(r[idx_col["Primary Roofline Bound"]]),
        })
    rows_json = _escape_script_json(model_payload)
    op_rows_json = _escape_script_json(op_payload)
    op_index_json = _escape_script_json(idx_payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ascend NPU Operator Scaling Explorer</title>
<style>
  :root {{ color-scheme:light; --bg:#f8fafc; --card:#fff; --fg:#0f172a; --muted:#475569; --border:#cbd5e1; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:20px; }}
  .topbar {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:20px; font-weight:600; }}
  .mode-tabs {{ display:inline-flex; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:3px; gap:4px; }}
  .mode-btn {{ background:transparent; color:var(--muted); border:none; border-radius:6px; padding:7px 14px; font-size:13px; font-weight:600; cursor:pointer; }}
  .mode-btn.active {{ background:#0284c7; color:#ffffff; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; background:var(--card); padding:14px; border-radius:8px; border:1px solid var(--border); margin-bottom:16px; }}
  .hidden {{ display:none !important; }}
  .ctrl {{ display:flex; flex-direction:column; gap:4px; min-width:148px; }}
  .ctrl.wide {{ min-width:240px; flex:1 1 240px; }}
  .ctrl label {{ font-size:11px; text-transform:uppercase; color:var(--muted); letter-spacing:0.04em; }}
  .ctrl select, .ctrl input {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr)); gap:16px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px; }}
  .panel h2 {{ margin:0 0 8px 0; font-size:15px; color:var(--fg); }}
  .legend {{ display:flex; flex-wrap:wrap; gap:12px; font-size:11px; color:var(--muted); margin-bottom:8px; min-height:18px; }}
  .swatch {{ display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:5px; }}
  .swatch.dashed {{ border-top:2px dashed; height:0; background:transparent !important; }}
  svg {{ width:100%; height:320px; display:block; }}
  .section-hdr {{ margin:18px 0 8px 0; font-size:14px; color:var(--muted); display:flex; justify-content:space-between; align-items:center; }}
  .table-wrap {{ overflow-x:auto; border-radius:8px; border:1px solid var(--border); background:var(--card); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; background:var(--card); }}
  th, td {{ padding:6px 10px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; background:#f1f5f9; }}
  tr.clickable {{ cursor:pointer; }}
  tr.clickable:hover {{ background:#e0f2fe; }}
  tr.selected-row {{ background:#dbeafe; }}
  .axis-scale {{ display:flex; align-items:center; gap:8px; font-size:13px; }}
  .empty-state {{ border-left:4px solid #b45309; padding:10px 14px; background:#fffbeb; color:#78350f; }}
  .chart-details {{ min-height:1.5em; font-size:12px; color:var(--muted); }}
  @media print {{
    body {{ padding:0; background:#fff; }}
    .controls, .mode-tabs, .axis-scale, .chart-details {{ display:none; }}
    .grid {{ display:block; }}
    .panel {{ break-inside:avoid; margin-bottom:12px; }}
    .table-wrap {{ overflow:visible; }}
  }}
</style>
</head>
<body>
<div class="topbar">
  <h1>Ascend NPU Operator &amp; Step Scaling Explorer</h1>
  <div class="mode-tabs" role="tablist">
    <button id="btnModeModel" type="button" class="mode-btn active" data-mode="model">By Model -&gt; Operator</button>
    <button id="btnModeCatalog" type="button" class="mode-btn" data-mode="catalog">All Operators Catalog</button>
  </div>
  <label class="axis-scale">X scale <select id="xScale"><option value="log2">Log2</option><option value="linear">Linear</option></select></label>
</div>
<p id="emptyState" class="empty-state" role="status" hidden></p>
<div id="modelControls" class="controls">
  <div class="ctrl"><label for="selModel">Model</label><select id="selModel"></select></div>
  <div class="ctrl"><label for="selSku">Hardware SKU</label><select id="selSku"></select></div>
  <div class="ctrl"><label for="selPhase">Phase</label><select id="selPhase"></select></div>
  <div class="ctrl"><label for="selArm">Parallel Config</label><select id="selArm"></select></div>
  <div class="ctrl wide"><label for="selOp">Operator Scope</label><select id="selOp"></select></div>
  <div class="ctrl"><label for="selAxis">X-Axis</label><select id="selAxis"><option value="seq">Sequence Length</option><option value="batch">Concurrency (Batch)</option></select></div>
  <div class="ctrl"><label id="lblFixedSlice" for="selFixedSlice">Batch Size</label><select id="selFixedSlice"></select></div>
</div>
<div id="catalogControls" class="controls hidden">
  <div class="ctrl wide"><label for="opSearch">Search Operators</label><input id="opSearch" type="search" placeholder="Filter OP Type, Kernel Name, Core, Bound..."></div>
  <div class="ctrl wide"><label for="catOp">Operator (OP Type | Kernel Name)</label><select id="catOp"></select></div>
  <div class="ctrl"><label for="catSku">Hardware SKU</label><select id="catSku"></select></div>
  <div class="ctrl"><label for="catPhase">Phase</label><select id="catPhase"></select></div>
  <div class="ctrl wide"><label for="catModelArm">Model / Parallel Config</label><select id="catModelArm"></select></div>
  <div class="ctrl"><label for="catSlice">Fixed Slice</label><select id="catSlice"></select></div>
</div>
<div class="grid">
  <div class="panel">
    <h2 id="latTitle">Latency Scaling (us): Theoretical Roofline vs Predicted vs msprof</h2>
    <div id="latLegend" class="legend"></div>
    <svg id="svgLatency" viewBox="0 0 640 320" role="img" aria-labelledby="latTitle"></svg>
    <div id="svgLatencyDetails" class="chart-details"></div>
  </div>
  <div class="panel">
    <h2 id="utilTitle">Hardware Efficiency Scaling (%): MFU &amp; HBM Bandwidth Utilization</h2>
    <div id="utilLegend" class="legend"></div>
    <svg id="svgUtil" viewBox="0 0 640 320" role="img" aria-labelledby="utilTitle"></svg>
    <div id="svgUtilDetails" class="chart-details"></div>
  </div>
</div>
<div id="catalogSummarySection" class="hidden">
  <div class="section-hdr">
    <span>All Operators Catalog Summary (click any operator to plot its scaling curves)</span>
    <span id="catSummaryCount"></span>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>OP Type</th><th>Kernel Name</th><th>Core</th><th>Scope</th><th>Curves</th>
          <th>Points</th><th>X Axis</th><th>Min Dur(us)</th><th>Max Dur(us)</th>
          <th>Roofline Eff(%)</th><th>Measured Pts</th><th>Mean APE(%)</th><th>Primary Bound</th>
        </tr>
      </thead>
      <tbody id="catSummaryBody"></tbody>
    </table>
  </div>
</div>
<div class="section-hdr">
  <span id="detailTableTitle">Active Scaling Points</span>
  <span id="detailTableCount"></span>
</div>
<div class="table-wrap">
  <table>
    <thead id="tblHead"></thead>
    <tbody id="tblBody"></tbody>
  </table>
</div>
<script>
const ROWS = {rows_json};
const OP_ROWS = {op_rows_json};
const OP_INDEX = {op_index_json};
const ALL_TOKEN = "__ALL__";
const ALL_MODELS_TOKEN = "__ALL_MODELS__";
const PALETTE = ["#b45309", "#0369a1", "#15803d", "#7e22ce", "#b91c1c", "#0f766e", "#be185d", "#854d0e", "#1d4ed8", "#be123c"];
const uniq = (arr) => Array.from(new Set(arr));
const SVG_NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs, text) => {{
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = String(text);
  return el;
}};
const fillSel = (el, items) => {{
  const prev = el.value;
  el.replaceChildren();
  const normalized = items.map(item => typeof item === "object" ? item : {{ value: String(item), label: String(item) }});
  for (const item of normalized) {{
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    el.appendChild(opt);
  }}
  if (normalized.some(it => it.value === prev)) el.value = prev;
}};
const fmtX = (v) => {{
  const n = Number(v);
  if (n >= 1048576 && n % 1048576 === 0) return `${{n / 1048576}}M`;
  if (n >= 1024 && n % 1024 === 0) return `${{n / 1024}}K`;
  return String(n);
}};
const btnModeModel = document.getElementById("btnModeModel");
const btnModeCatalog = document.getElementById("btnModeCatalog");
const modelControls = document.getElementById("modelControls");
const catalogControls = document.getElementById("catalogControls");
const catalogSummarySection = document.getElementById("catalogSummarySection");
const selModel = document.getElementById("selModel");
const selSku = document.getElementById("selSku");
const selPhase = document.getElementById("selPhase");
const selArm = document.getElementById("selArm");
const selOp = document.getElementById("selOp");
const selAxis = document.getElementById("selAxis");
const selFixedSlice = document.getElementById("selFixedSlice");
const lblFixedSlice = document.getElementById("lblFixedSlice");
const opSearch = document.getElementById("opSearch");
const catOp = document.getElementById("catOp");
const catSku = document.getElementById("catSku");
const catPhase = document.getElementById("catPhase");
const catModelArm = document.getElementById("catModelArm");
const catSlice = document.getElementById("catSlice");
const xScale = document.getElementById("xScale");
const displayNumber = (value, digits = 2) => value === null ? "-" : value.toFixed(digits);
function showEmptyState(count, sourceCount) {{
  const banner = document.getElementById("emptyState");
  banner.hidden = count > 0;
  banner.textContent = sourceCount
    ? "No scaling points match the current filters. Change the selected slice or search."
    : "No evaluated scaling points were recorded for this view.";
}}
let activeMode = "model";
function setLegend(el, seriesList) {{
  el.replaceChildren();
  for (const s of seriesList) {{
    if (!s.points?.some(point => Number.isFinite(point.y))) continue;
    const span = document.createElement("span");
    const sw = document.createElement("i");
    sw.className = s.dashed ? "swatch dashed" : "swatch";
    if (s.dashed) sw.style.borderTopColor = s.color;
    else sw.style.background = s.color;
    span.appendChild(sw);
    span.appendChild(document.createTextNode(s.label));
    el.appendChild(span);
  }}
}}
function dedupSortedSeries(rawPts) {{
  const byX = new Map();
  for (const pt of rawPts) {{
    if (pt.y === null || pt.y === undefined || Number.isNaN(pt.y)) continue;
    const prev = byX.get(pt.x);
    if (!prev || pt.y > prev.y) byX.set(pt.x, pt);
  }}
  return Array.from(byX.values()).sort((a, b) => a.x - b.x);
}}
function drawMultiSeriesChart(svg, seriesList, xAxisLabel, yAxisLabel, dualAxis = false) {{
  const W = 640, H = 320, L = 66, R = dualAxis ? 76 : 20, T = 14, B = 48;
  svg.replaceChildren();
  const details = document.getElementById(svg.id + "Details");
  details.textContent = "";
  svg.onpointermove = null;
  svg.onpointerleave = null;
  const series = seriesList.map(s => ({{ ...s, points: dedupSortedSeries(s.points) }})).filter(s => s.points.length);
  const ticks = uniq(series.flatMap(s => s.points.map(p => p.x))).sort((a, b) => a - b);
  if (!ticks.length) {{
    svg.appendChild(svgEl("text", {{ x: W / 2, y: H / 2, fill: "#475569", "text-anchor": "middle" }},
      "No evaluated points for this chart"));
    return;
  }}
  const log = xScale.value === "log2" && ticks[0] > 0;
  const scaleX = log ? Math.log2 : x => x;
  const xMin = scaleX(ticks[0]), xMax = scaleX(ticks[ticks.length - 1]);
  const xPos = x => xMax === xMin ? (L + W - R) / 2 : L + (scaleX(x) - xMin) / (xMax - xMin) * (W - L - R);
  let yMax = dualAxis ? 100 : 0;
  if (!dualAxis) {{
    for (const s of series) for (const point of s.points) yMax = Math.max(yMax, point.y);
    yMax = yMax > 0 ? yMax * 1.12 : 1;
  }}
  const rightMax = 4000;
  const yPos = (y, right = false) => H - B - (y / (right ? rightMax : yMax)) * (H - T - B);
  const text = (x, y, label, attrs = {{}}) => svg.appendChild(svgEl("text",
    {{ x, y, fill: "#475569", "text-anchor": "middle", "font-size": 11, ...attrs }}, label));
  for (let step = 0; step <= 4; step++) {{
    const value = yMax * step / 4, y = yPos(value);
    svg.appendChild(svgEl("line", {{ x1: L, y1: y, x2: W - R, y2: y, stroke: "#cbd5e1", "stroke-dasharray": "3,3" }}));
    text(L - 6, y + 4, value.toFixed(dualAxis ? 0 : 2), {{ "text-anchor": "end" }});
    if (dualAxis) text(W - R + 8, y + 4, rightMax * step / 4, {{ "text-anchor": "start" }});
  }}
  const tickStep = Math.max(1, Math.ceil(ticks.length / 9));
  ticks.forEach((x, i) => {{
    if (i % tickStep === 0 || i === ticks.length - 1) text(xPos(x), H - B + 16, fmtX(x));
  }});
  const axisMid = (T + H - B) / 2;
  text((L + W - R) / 2, H - 8, `${{xAxisLabel}} (${{log ? "Log2" : "Linear"}})`);
  text(14, axisMid, yAxisLabel, {{ transform: `rotate(-90 14 ${{axisMid}})` }});
  if (dualAxis) text(W - 14, axisMid, "Bandwidth (GB/s)", {{ transform: `rotate(90 ${{W - 14}} ${{axisMid}})` }});
  const clipId = svg.id + "Clip";
  const clip = svgEl("clipPath", {{ id: clipId }});
  clip.appendChild(svgEl("rect", {{ x: L - 4, y: T - 4, width: W - L - R + 8, height: H - T - B + 8 }}));
  svg.appendChild(clip);
  const curves = svgEl("g", {{ "clip-path": `url(#${{clipId}})` }});
  svg.appendChild(curves);
  const hoverValues = new Map();
  for (const s of series) {{
    const posY = p => yPos(p.y, s.axis === "right");
    const d = s.points.map((p, k) => `${{k === 0 ? "M" : "L"}}${{xPos(p.x).toFixed(1)}},${{posY(p).toFixed(1)}}`).join(" ");
    const pathAttrs = {{ d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, opacity: s.opacity || 1 }};
    if (s.dashed) pathAttrs["stroke-dasharray"] = "5,4";
    curves.appendChild(svgEl("path", pathAttrs));
    for (const point of s.points) {{
      const circle = svgEl("circle", {{ cx: xPos(point.x), cy: posY(point), r: s.radius || 3.2, fill: s.color }});
      circle.appendChild(svgEl("title", {{}}, `${{s.label}} @ ${{fmtX(point.x)}}: ${{point.y.toFixed(3)}}`));
      curves.appendChild(circle);
      if (!hoverValues.has(point.x)) hoverValues.set(point.x, []);
      hoverValues.get(point.x).push(`${{s.label}} ${{point.y.toFixed(3)}}`);
    }}
  }}
  const crosshair = svgEl("g", {{ visibility: "hidden", "pointer-events": "none", stroke: "#64748b", "stroke-dasharray": "4 3" }});
  const vertical = svgEl("line", {{ y1: T, y2: H - B }});
  const horizontal = svgEl("line", {{ x1: L, x2: W - R }});
  crosshair.append(vertical, horizontal);
  svg.appendChild(crosshair);
  const hideCrosshair = () => {{
    crosshair.setAttribute("visibility", "hidden");
    details.textContent = "";
  }};
  svg.onpointerleave = hideCrosshair;
  svg.onpointermove = event => {{
    const transform = svg.getScreenCTM();
    if (!transform) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    if (point.x < L || point.x > W - R || point.y < T || point.y > H - B) {{
      hideCrosshair();
      return;
    }}
    const x = ticks.reduce((best, tick) => Math.abs(xPos(tick) - point.x) < Math.abs(xPos(best) - point.x) ? tick : best);
    vertical.setAttribute("x1", xPos(x));
    vertical.setAttribute("x2", xPos(x));
    horizontal.setAttribute("y1", point.y);
    horizontal.setAttribute("y2", point.y);
    crosshair.setAttribute("visibility", "visible");
    details.textContent = [fmtX(x), ...hoverValues.get(x)].join(" | ");
  }};
}}
function setTableHeader(cols) {{
  const thead = document.getElementById("tblHead");
  thead.replaceChildren();
  const tr = document.createElement("tr");
  for (const c of cols) {{
    const th = document.createElement("th");
    th.textContent = c;
    tr.appendChild(th);
  }}
  thead.appendChild(tr);
}}
function refreshModelSelectors() {{
  fillSel(selModel, uniq(ROWS.map(r => r.model)));
  const mRows = ROWS.filter(r => r.model === selModel.value);
  fillSel(selSku, uniq(mRows.map(r => r.sku)));
  const sRows = mRows.filter(r => r.sku === selSku.value);
  fillSel(selPhase, uniq(sRows.map(r => r.phase)));
  const pRows = sRows.filter(r => r.phase === selPhase.value);
  fillSel(selArm, uniq(pRows.map(r => r.arm)));
  const aRows = pRows.filter(r => r.arm === selArm.value);
  fillSel(selOp, uniq(aRows.map(r => r.op)));
  refreshModelFixedSlice();
}}
function refreshModelFixedSlice() {{
  const xKey = selAxis.value;
  const sliceKey = xKey === "seq" ? "batch" : "seq";
  lblFixedSlice.textContent = xKey === "seq" ? "Batch Size (Fixed Slice)" : "Sequence Length (Fixed Slice)";
  const base = ROWS.filter(r =>
    r.model === selModel.value &&
    r.sku === selSku.value &&
    r.phase === selPhase.value &&
    r.arm === selArm.value &&
    r.op === selOp.value
  );
  const slices = uniq(base.map(r => r[sliceKey])).sort((a, b) => a - b);
  const allLabel = xKey === "seq" ? "All Batches (Multi-Series)" : "All Seq Lengths (Multi-Series)";
  const prefix = xKey === "seq" ? "Batch" : "Seq";
  const opts = slices.map(v => ({{ value: String(v), label: `${{prefix}} = ${{fmtX(v)}}` }}));
  if (slices.length > 1) opts.unshift({{ value: ALL_TOKEN, label: allLabel }});
  else if (slices.length === 0) opts.push({{ value: ALL_TOKEN, label: allLabel }});
  fillSel(selFixedSlice, opts);
  renderModelMode();
}}
function renderModelMode() {{
  const xKey = selAxis.value;
  const sliceKey = xKey === "seq" ? "batch" : "seq";
  const xLabel = xKey === "seq" ? "Sequence Length (Tokens)" : "Concurrency (Batch Size)";
  const prefix = xKey === "seq" ? "Batch" : "Seq";
  const base = ROWS.filter(r =>
    r.model === selModel.value &&
    r.sku === selSku.value &&
    r.phase === selPhase.value &&
    r.arm === selArm.value &&
    r.op === selOp.value
  );
  const sliceVal = selFixedSlice.value;
  const latSeries = [];
  const utilSeries = [];
  let tableRows = [];
  if (sliceVal === ALL_TOKEN) {{
    const slices = uniq(base.map(r => r[sliceKey])).sort((a, b) => a - b);
    slices.forEach((sv, idx) => {{
      const col = PALETTE[idx % PALETTE.length];
      const sub = base.filter(r => r[sliceKey] === sv).sort((a, b) => a[xKey] - b[xKey]);
      tableRows.push(...sub);
      latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} Predicted(us)`, color: col, points: sub.map(p => ({{ x: p[xKey], y: p.pred }})) }});
      latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} Roofline(us)`, color: col, dashed: true, width: 1.5, opacity: 0.65, radius: 2.2, points: sub.map(p => ({{ x: p[xKey], y: p.theo }})) }});
      const meas = sub.filter(p => p.p50 !== null);
      if (meas.length) latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} msprof P50(us)`, color: "#22c55e", dashed: true, width: 1.8, radius: 4.0, points: meas.map(p => ({{ x: p[xKey], y: p.p50 }})) }});
      utilSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} HBM Util(%)`, color: col, points: sub.map(p => ({{ x: p[xKey], y: p.mbu }})) }});
      utilSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} MFU(%)`, color: col, dashed: true, width: 1.5, opacity: 0.65, radius: 2.2, points: sub.map(p => ({{ x: p[xKey], y: p.mfu }})) }});
    }});
  }} else {{
    const targetSlice = Number(sliceVal);
    const sub = base.filter(r => r[sliceKey] === targetSlice).sort((a, b) => a[xKey] - b[xKey]);
    tableRows = sub;
    latSeries.push(
      {{ label: "Theoretical Roofline(us)", color: "#38bdf8", dashed: true, points: sub.map(p => ({{ x: p[xKey], y: p.theo }})) }},
      {{ label: "Predicted Task Duration(us)", color: "#f59e0b", points: sub.map(p => ({{ x: p[xKey], y: p.pred }})) }},
      {{ label: "msprof P50(us)", color: "#22c55e", points: sub.filter(p => p.p50 !== null).map(p => ({{ x: p[xKey], y: p.p50 }})) }},
      {{ label: "msprof P99(us)", color: "#ef4444", points: sub.filter(p => p.p99 !== null).map(p => ({{ x: p[xKey], y: p.p99 }})) }},
    );
    utilSeries.push(
      {{ label: "MFU(%)", color: "#38bdf8", points: sub.map(p => ({{ x: p[xKey], y: p.mfu }})) }},
      {{ label: "HBM Bandwidth Utilization(%)", color: "#22c55e", points: sub.map(p => ({{ x: p[xKey], y: p.mbu }})) }},
      {{ label: "Step Model MBU(%)", color: "#b45309", points: sub.map(p => ({{ x: p[xKey], y: p.modelMbu }})) }},
      {{ label: "HBM Read MBU(%)", color: "#7e22ce", points: sub.map(p => ({{ x: p[xKey], y: p.mbuRd }})) }},
    );
  }}
  document.getElementById("latTitle").textContent = `Latency Scaling (us): ${{selOp.value || ""}}`;
  document.getElementById("utilTitle").textContent = "Hardware Efficiency Scaling (%): MFU & HBM Bandwidth Utilization";
  setLegend(document.getElementById("latLegend"), latSeries);
  setLegend(document.getElementById("utilLegend"), utilSeries);
  drawMultiSeriesChart(document.getElementById("svgLatency"), latSeries, xLabel, "Duration (us)");
  drawMultiSeriesChart(document.getElementById("svgUtil"), utilSeries, xLabel, "Utilization (%)", true);
  showEmptyState(tableRows.length, ROWS.length);
  setTableHeader(["Parallel Config", "Schedule Cliff", "Seq Len", "Batch", "Theoretical(us)", "Predicted(us)", "msprof P50(us)", "msprof P99(us)", "MFU(%)", "HBM Util(%)", "Step Model MBU(%)", "HBM Read MBU(%)"]);
  document.getElementById("detailTableTitle").textContent = `Model Operator Points: ${{selModel.value}} / ${{selOp.value}}`;
  document.getElementById("detailTableCount").textContent = `${{tableRows.length}} points`;
  const tbody = document.getElementById("tblBody");
  tbody.replaceChildren();
  for (const p of tableRows) {{
    const tr = document.createElement("tr");
    const cells = [
      p.arm, p.cliff, p.seq, p.batch, p.theo.toFixed(3), p.pred.toFixed(3),
      p.p50 === null ? "-" : p.p50.toFixed(3), p.p99 === null ? "-" : p.p99.toFixed(3),
      p.mfu.toFixed(2), p.mbu.toFixed(2), displayNumber(p.modelMbu), displayNumber(p.mbuRd),
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }}
}}
function filteredCatalogIndex() {{
  const q = (opSearch.value || "").trim().toLowerCase();
  if (!q) return OP_INDEX;
  return OP_INDEX.filter(item =>
    item.opType.toLowerCase().includes(q) ||
    item.kernel.toLowerCase().includes(q) ||
    item.core.toLowerCase().includes(q) ||
    item.scope.toLowerCase().includes(q) ||
    item.bound.toLowerCase().includes(q)
  );
}}
function renderCatalogSummaryTable(items) {{
  document.getElementById("catSummaryCount").textContent = `${{items.length}} / ${{OP_INDEX.length}} canonical operators`;
  const tbody = document.getElementById("catSummaryBody");
  tbody.replaceChildren();
  for (const item of items) {{
    const tr = document.createElement("tr");
    tr.className = item.opKey === catOp.value ? "clickable selected-row" : "clickable";
    const cells = [
      item.opType, item.kernel, item.core, item.scope, item.seriesCount,
      item.pointCount, item.xAxis, item.minPred.toFixed(3), item.maxPred.toFixed(3),
      item.meanEff.toFixed(2), item.measCount, item.meanApe === null ? "-" : item.meanApe.toFixed(2), item.bound,
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tr.addEventListener("click", () => {{
      catOp.value = item.opKey;
      refreshCatalogCascades();
    }});
    tbody.appendChild(tr);
  }}
}}
function refreshCatalogOperators() {{
  const items = filteredCatalogIndex();
  fillSel(catOp, items.map(it => ({{ value: it.opKey, label: `${{it.opType}} | ${{it.kernel}} (${{it.pointCount}} pts)` }})));
  refreshCatalogCascades();
}}
function refreshCatalogCascades() {{
  const opRows = OP_ROWS.filter(r => r.opKey === catOp.value);
  fillSel(catSku, uniq(opRows.map(r => r.sku)));
  const sRows = opRows.filter(r => r.sku === catSku.value);
  const phases = uniq(sRows.map(r => r.phase));
  const phaseOpts = phases.map(p => ({{ value: p, label: p }}));
  if (phases.length > 1) phaseOpts.unshift({{ value: ALL_TOKEN, label: "All Phases" }});
  fillSel(catPhase, phaseOpts);
  const pRows = catPhase.value === ALL_TOKEN ? sRows : sRows.filter(r => r.phase === catPhase.value);
  const maKeys = uniq(pRows.map(r => `${{r.model}} | ${{r.arm}}`));
  const maOpts = maKeys.map(k => ({{ value: k, label: k }}));
  if (maKeys.length > 1) maOpts.unshift({{ value: ALL_MODELS_TOKEN, label: "All Models Overlay" }});
  fillSel(catModelArm, maOpts);
  const maRows = catModelArm.value === ALL_MODELS_TOKEN ? pRows : pRows.filter(r => `${{r.model}} | ${{r.arm}}` === catModelArm.value);
  const slices = uniq(maRows.map(r => r.slice));
  const sliceOpts = slices.map(s => ({{ value: s, label: s }}));
  if (slices.length > 1) sliceOpts.unshift({{ value: ALL_TOKEN, label: "All Slices (Multi-Series)" }});
  fillSel(catSlice, sliceOpts);
  renderCatalogMode();
}}
function renderCatalogMode() {{
  renderCatalogSummaryTable(filteredCatalogIndex());
  let pts = OP_ROWS.filter(r => r.opKey === catOp.value && r.sku === catSku.value);
  if (catPhase.value && catPhase.value !== ALL_TOKEN) pts = pts.filter(r => r.phase === catPhase.value);
  if (catModelArm.value && catModelArm.value !== ALL_MODELS_TOKEN) pts = pts.filter(r => `${{r.model}} | ${{r.arm}}` === catModelArm.value);
  if (catSlice.value && catSlice.value !== ALL_TOKEN) pts = pts.filter(r => r.slice === catSlice.value);
  const groups = new Map();
  for (const p of pts) {{
    const gKey = `${{p.model}} | ${{p.arm}} | ${{p.phase}} | ${{p.slice}}`;
    if (!groups.has(gKey)) groups.set(gKey, []);
    groups.get(gKey).push(p);
  }}
  const xAxes = uniq(pts.map(p => p.xAxis));
  const xAxisTitle = xAxes.length ? xAxes.join(" / ") : "Tokens / Message Bytes";
  const latSeries = [];
  const utilSeries = [];
  if (groups.size === 1) {{
    const onlyPts = Array.from(groups.values())[0].sort((a, b) => a.xVal - b.xVal);
    latSeries.push(
      {{ label: "Theoretical Roofline(us)", color: "#38bdf8", dashed: true, points: onlyPts.map(p => ({{ x: p.xVal, y: p.theo }})) }},
      {{ label: "Predicted Task Duration(us)", color: "#f59e0b", points: onlyPts.map(p => ({{ x: p.xVal, y: p.pred }})) }},
      {{ label: "msprof P50(us)", color: "#22c55e", points: onlyPts.filter(p => p.p50 !== null).map(p => ({{ x: p.xVal, y: p.p50 }})) }},
      {{ label: "msprof P99(us)", color: "#ef4444", points: onlyPts.filter(p => p.p99 !== null).map(p => ({{ x: p.xVal, y: p.p99 }})) }},
    );
    utilSeries.push(
      {{ label: "Cube Utilization(%)", color: "#38bdf8", points: onlyPts.map(p => ({{ x: p.xVal, y: p.cubeUtil }})) }},
      {{ label: "Vector Utilization(%)", color: "#a855f7", points: onlyPts.map(p => ({{ x: p.xVal, y: p.vecUtil }})) }},
      {{ label: "Achieved Bandwidth(GB/s)", axis: "right", color: "#22c55e", points: onlyPts.map(p => ({{ x: p.xVal, y: p.bwGbS }})) }},
    );
  }} else {{
    let gIdx = 0;
    for (const [gKey, gPts] of groups.entries()) {{
      const col = PALETTE[gIdx % PALETTE.length];
      gIdx += 1;
      const sorted = [...gPts].sort((a, b) => a.xVal - b.xVal);
      latSeries.push({{ label: `${{gKey}} Pred(us)`, color: col, points: sorted.map(p => ({{ x: p.xVal, y: p.pred }})) }});
      latSeries.push({{ label: `${{gKey}} Roofline(us)`, color: col, dashed: true, width: 1.4, opacity: 0.55, radius: 2.0, points: sorted.map(p => ({{ x: p.xVal, y: p.theo }})) }});
      const meas = sorted.filter(p => p.p50 !== null);
      if (meas.length) latSeries.push({{ label: `${{gKey}} msprof P50(us)`, color: "#22c55e", dashed: true, width: 1.8, radius: 4.0, points: meas.map(p => ({{ x: p.xVal, y: p.p50 }})) }});
      utilSeries.push({{ label: `${{gKey}} Achieved BW(GB/s)`, axis: "right", color: col, points: sorted.map(p => ({{ x: p.xVal, y: p.bwGbS }})) }});
    }}
  }}
  document.getElementById("latTitle").textContent = `Operator Latency Scaling (us): ${{catOp.value || ""}}`;
  document.getElementById("utilTitle").textContent = "Operator Utilization (%) & Achieved Bandwidth (GB/s)";
  setLegend(document.getElementById("latLegend"), latSeries);
  setLegend(document.getElementById("utilLegend"), utilSeries);
  drawMultiSeriesChart(document.getElementById("svgLatency"), latSeries, xAxisTitle, "Duration (us)");
  drawMultiSeriesChart(document.getElementById("svgUtil"), utilSeries, xAxisTitle, "Utilization (%)", true);
  showEmptyState(pts.length, OP_ROWS.length);
  setTableHeader(["Model", "Phase", "Parallel Config", "Fixed Slice", "X Axis", "X Value", "Theoretical(us)", "Predicted(us)", "msprof P50(us)", "msprof P99(us)", "Cube Util(%)", "Vector Util(%)", "Achieved BW(GB/s)", "Roofline Bound"]);
  document.getElementById("detailTableTitle").textContent = `Operator Curve Points: ${{catOp.value || ""}}`;
  const sortedAll = [...pts].sort((a, b) => a.model.localeCompare(b.model) || a.arm.localeCompare(b.arm) || a.slice.localeCompare(b.slice) || a.xVal - b.xVal);
  document.getElementById("detailTableCount").textContent = `${{sortedAll.length}} points`;
  const tbody = document.getElementById("tblBody");
  tbody.replaceChildren();
  for (const p of sortedAll) {{
    const tr = document.createElement("tr");
    const cells = [
      p.model, p.phase, p.arm, p.slice, p.xAxis, fmtX(p.xVal),
      p.theo.toFixed(3), p.pred.toFixed(3),
      p.p50 === null ? "-" : p.p50.toFixed(3), p.p99 === null ? "-" : p.p99.toFixed(3),
      displayNumber(p.cubeUtil), displayNumber(p.vecUtil), displayNumber(p.bwGbS), p.bound,
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }}
}}
function setMode(mode) {{
  activeMode = mode;
  btnModeModel.classList.toggle("active", mode === "model");
  btnModeCatalog.classList.toggle("active", mode === "catalog");
  modelControls.classList.toggle("hidden", mode !== "model");
  catalogControls.classList.toggle("hidden", mode !== "catalog");
  catalogSummarySection.classList.toggle("hidden", mode !== "catalog");
  if (mode === "model") refreshModelSelectors();
  else refreshCatalogOperators();
}}
btnModeModel.addEventListener("click", () => setMode("model"));
btnModeCatalog.addEventListener("click", () => setMode("catalog"));
[selModel, selSku, selPhase, selArm].forEach(el => el.addEventListener("change", refreshModelSelectors));
[selOp, selAxis].forEach(el => el.addEventListener("change", refreshModelFixedSlice));
selFixedSlice.addEventListener("change", renderModelMode);
opSearch.addEventListener("input", refreshCatalogOperators);
[catOp, catSku, catPhase, catModelArm].forEach(el => el.addEventListener("change", refreshCatalogCascades));
catSlice.addEventListener("change", renderCatalogMode);
xScale.addEventListener("change", () => activeMode === "model" ? renderModelMode() : renderCatalogMode());
setMode("model");
</script>
</body>
</html>
"""
