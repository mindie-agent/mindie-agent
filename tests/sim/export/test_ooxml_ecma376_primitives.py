# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check ECMA-376 element order and cache parity on the exported workbook."""

from __future__ import annotations

import ast
import sys
import warnings
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from mindie_agent.sim.export import ooxml
from mindie_agent.sim.export.ooxml import (
    DXF_BOUND_HBM,
    DXF_REGION_ATTENTION,
    DXF_SLA_PASS,
    NS_CHART,
    NS_DRAWING_MAIN,
    NS_DRAWING_XDR,
    NS_MAIN,
    STYLE_ABI_SIGNATURE,
    STYLE_FLOAT2,
    STYLE_FLOAT3,
    STYLE_HEADER,
    STYLE_INT,
    STYLE_PCT,
    STYLE_RATIO,
    AreaChartSpec,
    BarChartSpec,
    CellBadgeRule,
    ChartSeries,
    ColorScaleRule,
    ComboDualAxisChartSpec,
    DataBarRule,
    LineChartSpec,
    ScatterChartSpec,
    Workbook,
    quote_sheet_ref,
)
from openpyxl import load_workbook

NS = {"s": NS_MAIN, "c": NS_CHART, "a": NS_DRAWING_MAIN, "xdr": NS_DRAWING_XDR}


def _children(node: ET.Element) -> list[str]:
    return [child.tag.split("}")[1] for child in node]


def test_engine_imports_only_standard_library():
    tree = ast.parse(Path(ooxml.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module.split(".")[0] in sys.stdlib_module_names


def test_worksheet_and_stylesheet_sequence_and_dual_mode_readback(tmp_path):
    workbook = Workbook()
    sheet = workbook.create_sheet("Summary & Ceiling")
    sheet.set_tab_color("#0F172A")
    sheet.freeze_panes(2, 3)
    sheet.set_cell(1, 1, "Summary")
    sheet.merge_cells("A1:C1")
    sheet.set_auto_filter("$A$2:$D$4")
    sheet.set_cell(2, 1, "Stage", style=STYLE_HEADER)
    sheet.set_cell(2, 2, "Measured (ms)", style=STYLE_HEADER)
    sheet.set_cell(3, 1, "Prefill")
    sheet.set_cell(4, 1, "Decode")
    sheet.set_cell(3, 2, 0, formula="=SUM(B4)-2", style=STYLE_FLOAT3)
    sheet.set_cell(4, 2, 2, formula="=2000/1000", style=STYLE_FLOAT3)
    sheet.set_cell(3, 3, "PASS", formula='=IF(B4>1,"PASS","FAIL")')
    sheet.set_cell(4, 3, False, formula="=B4<1")
    sheet.set_cell(4, 4, "", formula='=IF(B4<1,"PASS","")')
    sheet.add_conditional_formatting("B3:B4", DataBarRule("2563EB"))
    sheet.add_conditional_formatting("B3:B4", ColorScaleRule("22C55E", "FACC15", "DC2626"))
    sheet.add_conditional_formatting("C3:C4", CellBadgeRule("PASS", DXF_SLA_PASS))
    sheet.add_conditional_formatting(
        "A3:A4", CellBadgeRule("fill", DXF_REGION_ATTENTION, "containsText"),
    )
    sheet.add_data_validation("D3", formula1='"PASS,FAIL"')
    sheet.add_line_chart(LineChartSpec(
        "Latency", "Stage", "ms", (5, 1), (12, 14),
        (ChartSeries("Measured", "A3:A4", "B3:B4"),),
    ))

    parts = workbook.project()
    xml = dict(parts.entries)
    worksheet = ET.fromstring(xml["xl/worksheets/sheet1.xml"])
    assert _children(worksheet) == [
        "sheetPr", "dimension", "sheetViews", "sheetFormatPr", "cols", "sheetData",
        "autoFilter", "mergeCells", "conditionalFormatting", "conditionalFormatting",
        "conditionalFormatting", "conditionalFormatting", "dataValidations", "pageMargins",
        "pageSetup", "drawing",
    ]
    assert worksheet.find("s:sheetPr/s:tabColor", NS).get("rgb") == "FF0F172A"
    assert worksheet.find("s:sheetPr/s:pageSetUpPr", NS).get("fitToPage") == "1"
    assert worksheet.find("s:pageSetup", NS).attrib == {
        "orientation": "landscape", "fitToWidth": "1", "fitToHeight": "0",
    }
    assert worksheet.find("s:autoFilter", NS).get("ref") == "A2:D4"
    assert worksheet.find("s:mergeCells/s:mergeCell", NS).get("ref") == "A1:C1"
    rules = worksheet.findall("s:conditionalFormatting/s:cfRule", NS)
    assert [rule.get("priority") for rule in rules] == ["1", "2", "3", "4"]
    assert [rule.get("type") for rule in rules] == ["dataBar", "colorScale", "cellIs", "containsText"]
    assert rules[0].find("s:dataBar", NS).get("showValue") == "1"
    scale = rules[1].find("s:colorScale", NS)
    assert [threshold.get("type") for threshold in scale.findall("s:cfvo", NS)] == ["min", "percentile", "max"]
    assert [color.get("rgb") for color in scale.findall("s:color", NS)] == ["FF22C55E", "FFFACC15", "FFDC2626"]
    assert rules[2].get("dxfId") == str(DXF_SLA_PASS)
    assert rules[3].get("dxfId") == str(DXF_REGION_ATTENTION)
    assert rules[3].findtext("s:formula", namespaces=NS) == 'NOT(ISERROR(SEARCH("fill",A3)))'
    formula_cells = worksheet.findall(".//s:c[s:f]", NS)
    assert [cell.get("r") for cell in formula_cells] == ["B3", "C3", "B4", "C4", "D4"]
    assert [cell.findtext("s:v", namespaces=NS) for cell in formula_cells] == ["0", "PASS", "2", "0", ""]

    styles = ET.fromstring(xml["xl/styles.xml"])
    assert _children(styles) == ["numFmts", "fonts", "fills", "borders", "cellStyleXfs", "cellXfs", "cellStyles", "dxfs"]
    for collection in styles:
        assert int(collection.get("count")) == len(collection)
    assert styles.find("s:dxfs", NS)[DXF_BOUND_HBM].find("s:fill", NS) is not None
    assert styles.find("s:fonts/s:font/s:name", NS).get("val") == "Calibri"

    path = tmp_path / "summary.xlsx"
    parts.save(path)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        live = load_workbook(path, data_only=False)
        cached = load_workbook(path, data_only=True)
        try:
            assert live.sheetnames == cached.sheetnames == ["Summary & Ceiling"]
            assert live.active["B3"].value == "=SUM(B4)-2"
            assert live.active["B4"].value == "=2000/1000"
            assert cached.active["B3"].value == 0
            assert cached.active["B4"].value == 2
            assert cached.active["C3"].value == "PASS"
            assert cached.active["C4"].value is False
            assert live.active.freeze_panes == "D3"
            assert live.active.auto_filter.ref == "A2:D4"
            assert len(live.active._charts) == 1
        finally:
            live.close()
            cached.close()
    assert emitted == []


@pytest.mark.parametrize(
    ("row", "col", "pane", "cell"), [(2, 3, "bottomRight", "D3"), (2, 0, "bottomLeft", "A3"), (0, 3, "topRight", "D1")],
)
def test_frozen_pane_selection_matches_split(row, col, pane, cell):
    workbook = Workbook()
    worksheet = workbook.create_sheet("Data")
    worksheet.freeze_panes(row, col)
    xml = ET.fromstring(dict(workbook.project().entries)["xl/worksheets/sheet1.xml"])
    view = xml.find("s:sheetViews/s:sheetView", NS)
    assert view.find("s:pane", NS).get("activePane") == pane
    assert view.find("s:selection", NS).attrib == {"pane": pane, "activeCell": cell, "sqref": cell}


@pytest.mark.parametrize("merge", ["A1:B2", "B2:C2", "C4:D5", "A1:D5"])
def test_auto_filter_rejects_even_boundary_intersections(merge):
    workbook = Workbook()
    sheet = workbook.create_sheet("Data")
    sheet.set_auto_filter("B2:C4")
    sheet.merge_cells(merge)
    with pytest.raises(AssertionError, match="auto_filter_overlaps_merge"):
        workbook.project()


def test_auto_filter_allows_adjacent_rows_and_columns():
    workbook = Workbook()
    sheet = workbook.create_sheet("Data")
    sheet.merge_cells("A1:C1")
    sheet.merge_cells("D2:D4")
    sheet.set_auto_filter("B2:C4")
    worksheet = ET.fromstring(dict(workbook.project().entries)["xl/worksheets/sheet1.xml"])
    assert [cell.get("ref") for cell in worksheet.findall("s:mergeCells/s:mergeCell", NS)] == ["A1:C1", "D2:D4"]


@pytest.mark.parametrize(
    "title",
    ["", "x" * 32, "'quoted", "quoted'", "A:B", "A\\B", "A/B", "A?B", "A*B", "A[B", "A]B", "A\tB", "A\x7fB"],
)
def test_create_sheet_rejects_invalid_titles(title):
    workbook = Workbook()
    with pytest.raises(ValueError, match="invalid_xlsx_sheet_title"):
        workbook.create_sheet(title)
    assert workbook.worksheets == []


def test_create_sheet_guards_duplicates_and_quotes_references():
    workbook = Workbook()
    workbook.create_sheet("Report")
    workbook.create_sheet("X" * 31)
    for duplicate in ("Report", "REPORT"):
        with pytest.raises(ValueError, match="duplicate_xlsx_sheet_title"):
            workbook.create_sheet(duplicate)
    assert quote_sheet_ref("Report", "$A$1") == "Report!$A$1"
    assert quote_sheet_ref("Ramp Pass", "$A$1") == "'Ramp Pass'!$A$1"
    assert quote_sheet_ref("Ramp-Pass", "$A$1") == "'Ramp-Pass'!$A$1"
    assert quote_sheet_ref("A&B's", "$A$1:$B$1") == "'A&B''s'!$A$1:$B$1"


def test_formula_requires_a_cache_at_insertion():
    sheet = Workbook().create_sheet("Data")
    with pytest.raises(ValueError, match="xlsx_formula_requires_cached_value:A1"):
        sheet.set_cell(1, 1, formula="=2+3")


def test_cjk_width_formatted_numeric_minima_and_wrapped_abi_height():
    workbook = Workbook(lang="zh")
    sheet = workbook.create_sheet("Widths")
    sheet.set_auto_filter("A2:D3")
    sheet.set_cell(2, 1, "并发ＡWM@%#il.,2", style=STYLE_HEADER)
    sheet.set_cell(2, 4, "倍率", style=STYLE_HEADER)
    sheet.set_col_width(2, 8)
    sheet.set_cell(3, 2, -1234567.125, style=STYLE_FLOAT3)
    sheet.set_cell(3, 3, 0.125, style=STYLE_PCT)
    sheet.set_cell(3, 4, 123456789.125, style=STYLE_RATIO)
    sheet.set_cell(4, 3, 12345678, style=STYLE_INT)
    sheet.set_col_width(5, 64)
    sheet.set_cell(4, 5, "aclnnAttn(输入,输出)\n" + "A" * 70, style=STYLE_ABI_SIGNATURE)
    sheet.set_cell(5, 5, "A" * 1100, style=STYLE_ABI_SIGNATURE)
    sheet.set_cell(4, 6, 9999.995, style=STYLE_FLOAT2)
    sheet.set_cell(6, 7, "aclnnAttn(输入,输出)", style=STYLE_ABI_SIGNATURE)
    xml = dict(workbook.project().entries)
    worksheet = ET.fromstring(xml["xl/worksheets/sheet1.xml"])
    widths = {int(col.get("min")): float(col.get("width")) for col in worksheet.findall("s:cols/s:col", NS)}
    assert widths[1] == pytest.approx(3 * 1.90 + 5 * 1.18 + 4 * 0.62 + 1.05 + 8.0, abs=0.01)
    assert widths[2] >= len("-1,234,567.125") + 2.5
    assert widths[3] >= max(len("12.5%"), len("12,345,678")) + 2.5
    assert widths[4] >= len("123456789.12x") + 2.5
    assert widths[5] == 64
    assert widths[6] >= len("10,000.00") + 2.5
    assert widths[7] == 56
    assert worksheet.find(".//s:row[@r='4']", NS).get("ht") == "53.0"
    assert worksheet.find(".//s:row[@r='5']", NS).get("ht") == "240.0"
    assert worksheet.find(".//s:row[@r='6']", NS).get("ht") == "23.0"
    styles = ET.fromstring(xml["xl/styles.xml"])
    fonts = styles.findall("s:fonts/s:font/s:name", NS)
    assert [fonts[0].get("val"), fonts[-1].get("val")] == ["Microsoft YaHei UI", "Consolas"]


def test_native_charts_cache_the_referenced_worksheet_and_place_distinct_anchors(tmp_path):
    workbook = Workbook()
    sheet = workbook.create_sheet("Charts")
    data = workbook.create_sheet("Ramp & O'Brien!")
    for row, (label, x) in enumerate((("Prefill", 2), ("Decode", 4), ("末段", 8)), start=2):
        data.set_cell(row, 1, label)
        data.set_cell(row, 2, x)
    data.set_cell(2, 3, 1.25, formula="=B2/2+0.25")
    data.set_cell(3, 3, "")
    data.set_cell(4, 3, 3.125)
    data.set_cell(2, 4, 2.5)
    data.set_cell(3, 4, 2.5)
    data.set_cell(4, 4, 2.5)
    categories = quote_sheet_ref(data.title, "$A$2:$A$4")
    x_values = quote_sheet_ref(data.title, "$B$2:$B$4")
    y_values = quote_sheet_ref(data.title, "$C$2:$C$4")
    series = (ChartSeries("Measured", categories, y_values, "13579B"),)
    scatter = (ChartSeries("Measured", x_values, y_values),)
    threshold = (ChartSeries("SLA", categories, quote_sheet_ref(data.title, "$D$2:$D$4"), "DC2626", dashed=True),)
    sheet.add_line_chart(LineChartSpec("Line", "Stage", "TPS", (1, 0), (8, 10), series))
    sheet.add_chart(BarChartSpec("Bar", "Stage", "TPS", (1, 0), (8, 10), series))
    sheet.add_chart(AreaChartSpec("Area", "Stage", "TPS", (8, 0), (16, 10), series))
    sheet.add_chart(ScatterChartSpec("Scatter", "Tokens", "TPS", (1, 0), (8, 10), scatter))
    sheet.add_chart(ComboDualAxisChartSpec(
        "Combo", "Stage", "TPS", (1, 0), (8, 10), series, "TPOT", threshold,
    ))
    before = dict(workbook.project().entries)
    data.set_cell(4, 3, 4, formula="=B4/2")
    projected = workbook.project()
    after = dict(projected.entries)
    for idx, kind in enumerate(("line", "bar", "area", "scatter", "line"), start=1):
        path = f"xl/charts/chart{idx}.xml"
        plot = ET.fromstring(after[path]).find("c:chart/c:plotArea", NS)
        node = plot.find(f"c:{kind}Chart/c:ser", NS)
        cat_tag, val_tag = ("xVal", "yVal") if kind == "scatter" else ("cat", "val")
        ref_tag = "num" if kind == "scatter" else "str"
        cat_ref = node.find(f"c:{cat_tag}/c:{ref_tag}Ref", NS)
        assert cat_ref.findtext("c:f", namespaces=NS) == (x_values if kind == "scatter" else categories)
        cat_cache = cat_ref.find(f"c:{ref_tag}Cache", NS)
        assert cat_cache.find("c:ptCount", NS).get("val") == "3"
        assert [p.findtext("c:v", namespaces=NS) for p in cat_cache.findall("c:pt", NS)] == (
            ["2", "4", "8"] if kind == "scatter" else ["Prefill", "Decode", "末段"]
        )
        val_ref = node.find(f"c:{val_tag}/c:numRef", NS)
        assert val_ref.findtext("c:f", namespaces=NS) == y_values
        assert val_ref.find("c:numCache/c:ptCount", NS).get("val") == "3"
        assert [(p.get("idx"), p.findtext("c:v", namespaces=NS)) for p in val_ref.findall("c:numCache/c:pt", NS)] == [
            ("0", "1.25"), ("2", "4"),
        ]
        original = ET.fromstring(before[path])
        assert original.findtext(f".//c:{val_tag}/c:numRef/c:numCache/c:pt[@idx='2']/c:v", namespaces=NS) == "3.125"

    line = ET.fromstring(after["xl/charts/chart1.xml"])
    assert line.find(".//c:marker/c:spPr/a:solidFill/a:srgbClr", NS).get("val") == "13579B"
    assert line.find(".//c:majorGridlines/c:spPr/a:ln/a:solidFill/a:srgbClr", NS).get("val") == "E2E8F0"
    assert line.find(".//c:majorGridlines/c:spPr/a:ln/a:prstDash", NS).get("val") == "dash"
    assert line.find(".//c:title//a:rPr", NS).attrib == {"sz": "1100", "b": "1"}
    assert line.find(".//c:legend//a:defRPr", NS).get("sz") == "900"
    combo = ET.fromstring(after["xl/charts/chart5.xml"])
    right = combo.findall(".//c:valAx", NS)[1]
    assert [right.find(f"c:{tag}", NS).get("val") for tag in ("axId", "axPos", "crosses")] == ["1003", "r", "max"]
    assert combo.find(".//c:ser[c:idx]/c:spPr/a:ln/a:prstDash", NS).get("val") == "dash"
    drawing = ET.fromstring(after["xl/drawings/drawing1.xml"])
    assert [(anchor.findtext("xdr:from/xdr:col", namespaces=NS), anchor.findtext("xdr:from/xdr:row", namespaces=NS))
            for anchor in drawing] == [("1", "0"), ("1", "10"), ("8", "0"), ("1", "20"), ("1", "30")]
    path = tmp_path / "charts.xlsx"
    projected.save(path)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        book = load_workbook(path)
        try:
            assert len(book["Charts"]._charts) == 5
            assert len(book["Charts"]._charts[-1]._charts) == 2
        finally:
            book.close()
    assert emitted == []


def test_chart_source_sheet_must_exist():
    workbook = Workbook()
    sheet = workbook.create_sheet("Charts")
    sheet.add_line_chart(LineChartSpec(
        "Line", "Stage", "TPS", (1, 0), (8, 10), (ChartSeries("Measured", "Missing!A2:A4", "B2:B4"),),
    ))
    with pytest.raises(ValueError, match="unknown_xlsx_chart_source_sheet"):
        workbook.project()
