# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-dependency ECMA-376 OOXML ``.xlsx`` workbook builder and atomic serializer.

[Role] Provide stdlib-only OOXML SpreadsheetML primitives (``Workbook``,
  ``Worksheet``, validated non-overlapping ``merge_cells``, live formulas with
  cached values, frozen panes, data validation dropdowns, shared strings,
  executive style sheet, and same-directory atomic ZIP persistence).
[Invariants] Merged cell ranges are validated non-overlapping and store numeric
  or formula operands exclusively in the top-left anchor cell so Excel ``SUM``
  formulas never double-count. Every ``<worksheet>`` follows strict ECMA-376
  child element order (``dimension``, ``sheetViews``, ``sheetFormatPr``,
  ``cols``, ``sheetData``, ``mergeCells``, ``dataValidations``, ``pageMargins``).
  ``TimeoutError`` is never swallowed by ``except OSError:``.
[Timeouts & Locks] Pure in-memory XML serialization + atomic ``os.replace``;
  no locks or device contexts.
[Side-Effect Policy] Writes only the caller-requested ``.xlsx`` output path and
  cleans up its private same-directory temporary file on error.
"""
from __future__ import annotations

import math
import os
import re
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

#: OOXML SpreadsheetML, DrawingML, Chart, and Relationships XML namespaces.
NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_REL_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_CONTENT_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
NS_CHART = "http://schemas.openxmlformats.org/drawingml/2006/chart"
NS_DRAWING_MAIN = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_DRAWING_XDR = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
DEFAULT_CHART_COLORS: tuple[str, ...] = (
    "1F4E78", "D97706", "059669", "DC2626", "7C3AED", "0284C7",
)
CHART_CAT_AXIS_ID = 1001
CHART_VAL_AXIS_ID = 1002
CHART_LINE_WIDTH_EMU = 25400

#: Excel column alphabet radix, ASCII anchor, and formula limits.
EXCEL_COL_RADIX = 26
ASCII_UPPER_A = 65
EXCEL_MAX_FORMULA_ARGS = 255
EXCEL_MAX_FORMULA_CHARS = 8192
_COL_LETTER_CACHE_LIMIT = 256
_STYLE_ATTR_CACHE_LIMIT = 64
#: Row heights (pt) and Excel calc ID.
DEFAULT_ROW_HEIGHT_PT = 19.0
HEADER_ROW_HEIGHT_PT = 28.0
WRAP_ROW_HEIGHT_PT = 30.0
BACKLOG_ROW_HEIGHT_PT = 34.0
CARD_DESIGN_ROW_HEIGHT_PT = 46.0
CARD_ACCEPT_ROW_HEIGHT_PT = 36.0
EXCEL_CALC_ID = 191029
#: Page margin constants (inches).
PAGE_MARGIN_SIDE = 0.65
PAGE_MARGIN_TOP_BOTTOM = 0.75
PAGE_MARGIN_HEADER_FOOTER = 0.3
#: Column width bounds in character units.
MIN_COL_WIDTH = 8.0
MAX_COL_WIDTH = 56.0
#: Regex matching illegal XML 1.0 control characters and A1 cell refs.
_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")

#: Style indices registered in ``xl/styles.xml`` (must match ``_styles_xml``).
STYLE_DEFAULT = 0
STYLE_TITLE = 1
STYLE_SECTION = 2
STYLE_HEADER = 3
STYLE_TEXT = 4
STYLE_MERGED = 5
STYLE_INT = 6
STYLE_FLOAT2 = 7
STYLE_FLOAT3 = 8
STYLE_PCT = 9
STYLE_RATIO = 10
STYLE_INPUT_NUM = 11
STYLE_INPUT_TEXT = 12
STYLE_TOTAL_TEXT = 13
STYLE_TOTAL_NUM = 14
STYLE_TOTAL_PCT = 15
STYLE_ALERT_HIGH = 16
STYLE_ALERT_MID = 17
STYLE_ALERT_OK = 18
STYLE_TEXT_WRAP = 19
STYLE_INPUT_TEXT_WRAP = 20
STYLE_NEW_KERNEL = 21
STYLE_SUBTOTAL_TEXT = 22
STYLE_SUBTOTAL_NUM = 23
STYLE_SUBTOTAL_RATIO = 24
STYLE_OVERLAP = 25
STYLE_TOTAL_FLOAT3 = 26
STYLE_KPI_HIGHLIGHT = 27
STYLE_OPT_BADGE = 28
STYLE_CARD_HDR = 29
STYLE_MUTED_TEXT = 30
STYLE_PARTIAL_OVERLAP = 31
STYLE_L1_TEXT = 32
STYLE_L1_NUM = 33
STYLE_L1_PCT = 34
STYLE_MASKED_NUM = 35


@dataclass(slots=True)
class _CellRecord:
    value: Any = None
    formula: str | None = None
    style: int = STYLE_DEFAULT


@dataclass(frozen=True, slots=True)
class _DataValidation:
    sqref: str
    val_type: str
    formula1: str
    formula2: str | None = None


@dataclass(frozen=True, slots=True)
class ChartSeries:
    """One plotted series in a native OOXML line chart."""

    name: str
    categories_ref: str
    values_ref: str
    color_hex: str | None = None


@dataclass(frozen=True, slots=True)
class LineChartSpec:
    """Native OOXML line chart specification anchored by 0-based ``(col, row)`` bounds."""

    title: str
    x_title: str
    y_title: str
    anchor_from: tuple[int, int]
    anchor_to: tuple[int, int]
    series: tuple[ChartSeries, ...]


def _compute_column_letter(col_index: int) -> str:
    chars: list[str] = []
    n = int(col_index)
    while n > 0:
        n, rem = divmod(n - 1, EXCEL_COL_RADIX)
        chars.append(chr(ASCII_UPPER_A + rem))
    return "".join(reversed(chars))


_COL_LETTER_CACHE: tuple[str, ...] = (
    "",
    *(_compute_column_letter(idx) for idx in range(1, _COL_LETTER_CACHE_LIMIT + 1)),
)
_STYLE_ATTR_CACHE: tuple[str, ...] = tuple(
    "" if idx == 0 else f' s="{idx}"' for idx in range(_STYLE_ATTR_CACHE_LIMIT)
)


def column_letter(col_index: int) -> str:
    """Convert 1-based Excel column index to letters (``1 -> 'A'``, ``27 -> 'AA'``)."""
    idx = int(col_index)
    if idx < 1:
        raise ValueError(f"invalid_excel_col_index:{col_index}")
    if idx <= _COL_LETTER_CACHE_LIMIT:
        return _COL_LETTER_CACHE[idx]
    return _compute_column_letter(idx)


def cell_ref(row: int, col: int) -> str:
    """Format 1-based ``(row, col)`` as an A1 cell reference."""
    c_idx = int(col)
    if 1 <= c_idx <= _COL_LETTER_CACHE_LIMIT:
        return f"{_COL_LETTER_CACHE[c_idx]}{int(row)}"
    return f"{column_letter(c_idx)}{int(row)}"


def _parse_cell_ref(ref: str) -> tuple[int, int]:
    match = _CELL_REF_RE.match(ref.strip().upper())
    if match is None:
        raise ValueError(f"invalid_cell_ref:{ref!r}")
    col_str, row_str = match.group(1), match.group(2)
    col = 0
    for ch in col_str:
        col = col * EXCEL_COL_RADIX + (ord(ch) - ASCII_UPPER_A + 1)
    return int(row_str), col


def _sanitize_xml_text(text: str) -> str:
    return _ILLEGAL_XML_RE.sub("", text)


class Worksheet:
    """One ECMA-376 OOXML worksheet with ``merge_cells``, formulas, and validations."""

    def __init__(self, title: str) -> None:
        self.title = str(title)
        self._cells: dict[tuple[int, int], _CellRecord] = {}
        self._merges: list[tuple[int, int, int, int, str]] = []
        self._merged_non_anchors: dict[tuple[int, int], str] = {}
        self._validations: list[_DataValidation] = []
        self._col_widths: dict[int, float] = {}
        self._row_heights: dict[int, float] = {}
        self._freeze: tuple[int, int] | None = None
        self._charts: list[LineChartSpec] = []

    @property
    def charts(self) -> tuple[LineChartSpec, ...]:
        return tuple(self._charts)

    def add_line_chart(self, chart: LineChartSpec) -> None:
        """Attach a native OOXML line chart rendered via ``xl/charts/chart*.xml``."""
        if not chart.series:
            raise ValueError("line_chart_requires_at_least_one_series")
        c1, r1 = int(chart.anchor_from[0]), int(chart.anchor_from[1])
        c2, r2 = int(chart.anchor_to[0]), int(chart.anchor_to[1])
        if c1 < 0 or r1 < 0 or c2 <= c1 or r2 <= r1:
            raise ValueError(f"invalid_line_chart_anchor:{chart.anchor_from}->{chart.anchor_to}")
        self._charts.append(chart)

    @property
    def merged_ranges(self) -> tuple[str, ...]:
        return tuple(item[4] for item in self._merges)

    @property
    def max_row(self) -> int:
        cell_max = max((r for r, _ in self._cells), default=0)
        merge_max = max((r2 for _, _, r2, _, _ in self._merges), default=0)
        return max(cell_max, merge_max)

    @property
    def max_column(self) -> int:
        cell_max = max((c for _, c in self._cells), default=0)
        merge_max = max((c2 for _, _, _, c2, _ in self._merges), default=0)
        width_max = max(self._col_widths, default=0)
        return max(cell_max, merge_max, width_max)

    def validate_max_column(self, limit: int) -> None:
        """Raise ``ValueError`` if populated cells, merges, or widths exceed ``limit``."""
        col_lim = int(limit)
        if self.max_column > col_lim:
            raise ValueError(
                f"worksheet_column_limit_exceeded:{self.title}:{self.max_column}>{col_lim}"
            )

    def set_col_width(self, col: int, width: float) -> None:
        self._col_widths[int(col)] = max(MIN_COL_WIDTH, min(MAX_COL_WIDTH, float(width)))

    def set_row_height(self, row: int, height: float) -> None:
        self._row_heights[int(row)] = float(height)

    def freeze_panes(self, row: int, col: int = 0) -> None:
        self._freeze = (max(0, int(row)), max(0, int(col)))

    def set_cell(
        self,
        row: int,
        col: int,
        value: Any = None,
        *,
        formula: str | None = None,
        style: int = STYLE_DEFAULT,
    ) -> None:
        r_idx, c_idx = int(row), int(col)
        if r_idx < 1 or c_idx < 1:
            raise ValueError(f"invalid_xlsx_cell_coord:({r_idx},{c_idx})")
        merge_ref = self._merged_non_anchors.get((r_idx, c_idx))
        if merge_ref is not None and (value is not None or formula is not None):
            raise ValueError(
                f"merged_non_anchor_cell_operand_write:{cell_ref(r_idx, c_idx)}:{merge_ref}"
            )
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise TypeError(
                f"non_primitive_xlsx_cell_value:{r_idx}:{c_idx}:{type(value).__name__}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non_finite_xlsx_cell_value:{r_idx}:{c_idx}:{value!r}")
        clean_formula = None
        if formula is not None:
            if not isinstance(formula, str):
                raise TypeError(
                    f"non_string_xlsx_formula:{r_idx}:{c_idx}:{type(formula).__name__}"
                )
            clean_formula = formula[1:] if formula.startswith("=") else formula
        self._cells[(r_idx, c_idx)] = _CellRecord(
            value=value, formula=clean_formula, style=int(style),
        )

    def merge_cells(self, cell_range: str) -> None:
        """Register a validated non-overlapping OOXML ``<mergeCell ref="..."/>``."""
        parts = cell_range.strip().upper().split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid_merge_range:{cell_range!r}")
        r1, c1 = _parse_cell_ref(parts[0])
        r2, c2 = _parse_cell_ref(parts[1])
        if r1 > r2 or c1 > c2:
            raise ValueError(f"inverted_merge_range:{cell_range!r}")
        if r1 == r2 and c1 == c2:
            return
        for mr1, mc1, mr2, mc2, existing in self._merges:
            if not (r2 < mr1 or r1 > mr2 or c2 < mc1 or c1 > mc2):
                raise ValueError(f"overlapping_merge_range:{cell_range}:{existing}")
        canonical = f"{cell_ref(r1, c1)}:{cell_ref(r2, c2)}"
        self._merges.append((r1, c1, r2, c2, canonical))
        anchor = self._cells.get((r1, c1))
        anchor_style = anchor.style if anchor is not None else STYLE_MERGED
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                if (r, c) == (r1, c1):
                    continue
                self._merged_non_anchors[(r, c)] = canonical
                existing_cell = self._cells.get((r, c))
                cell_style = existing_cell.style if existing_cell is not None else anchor_style
                self._cells[(r, c)] = _CellRecord(value=None, formula=None, style=cell_style)

    def merge_range(self, r1: int, c1: int, r2: int, c2: int) -> None:
        if r1 == r2 and c1 == c2:
            return
        self.merge_cells(f"{cell_ref(r1, c1)}:{cell_ref(r2, c2)}")

    def add_data_validation(
        self,
        sqref: str,
        *,
        val_type: str = "list",
        formula1: str,
        formula2: str | None = None,
    ) -> None:
        self._validations.append(_DataValidation(sqref, val_type, formula1, formula2))

    def _dimension_ref(self) -> str:
        if not self._cells:
            return "A1:A1"
        max_r = max(r for r, _ in self._cells)
        max_c = max(c for _, c in self._cells)
        return f"A1:{cell_ref(max_r, max_c)}"

    def to_xml(
        self,
        shared_strings: _SharedStringTable,
        *,
        tab_selected: bool = False,
        drawing_rel_id: str | None = None,
    ) -> str:
        parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            f'<worksheet xmlns="{NS_MAIN}" xmlns:r="{NS_REL_DOC}">',
            f'<dimension ref="{self._dimension_ref()}"/>',
            self._sheet_views_xml(tab_selected=tab_selected),
            f'<sheetFormatPr defaultRowHeight="{DEFAULT_ROW_HEIGHT_PT:.1f}"/>',
        ]
        cols_xml = self._cols_xml()
        if cols_xml:
            parts.append(cols_xml)
        parts.append(self._sheet_data_xml(shared_strings))
        if self._merges:
            m_tags = "".join(f'<mergeCell ref="{ref}"/>' for *_, ref in self._merges)
            parts.append(f'<mergeCells count="{len(self._merges)}">{m_tags}</mergeCells>')
        if self._validations:
            parts.append(self._validations_xml())
        parts.append(
            f'<pageMargins left="{PAGE_MARGIN_SIDE}" right="{PAGE_MARGIN_SIDE}" '
            f'top="{PAGE_MARGIN_TOP_BOTTOM}" bottom="{PAGE_MARGIN_TOP_BOTTOM}" '
            f'header="{PAGE_MARGIN_HEADER_FOOTER}" footer="{PAGE_MARGIN_HEADER_FOOTER}"/>'
        )
        if drawing_rel_id is not None:
            parts.append(f'<drawing r:id="{drawing_rel_id}"/>')
        parts.append("</worksheet>")
        return "".join(parts)

    def _sheet_views_xml(self, *, tab_selected: bool) -> str:
        sel = ' tabSelected="1"' if tab_selected else ""
        if self._freeze is None or self._freeze == (0, 0):
            return f'<sheetViews><sheetView{sel} showGridLines="1" workbookViewId="0"/></sheetViews>'
        y_split, x_split = self._freeze
        top_left = cell_ref(y_split + 1, x_split + 1)
        pane_attrs = []
        if x_split > 0:
            pane_attrs.append(f'xSplit="{x_split}"')
        if y_split > 0:
            pane_attrs.append(f'ySplit="{y_split}"')
        active = "bottomRight" if (x_split > 0 and y_split > 0) else ("bottomLeft" if y_split > 0 else "topRight")
        pane_attrs.extend([f'topLeftCell="{top_left}"', f'activePane="{active}"', 'state="frozen"'])
        return (
            f'<sheetViews><sheetView{sel} showGridLines="1" workbookViewId="0">'
            f'<pane {" ".join(pane_attrs)}/></sheetView></sheetViews>'
        )

    def _cols_xml(self) -> str:
        if not self._col_widths:
            return ""
        tags = [
            f'<col min="{col}" max="{col}" width="{width:.2f}" customWidth="1"/>'
            for col, width in sorted(self._col_widths.items())
        ]
        return f'<cols>{"".join(tags)}</cols>'

    def _sheet_data_xml(self, shared_strings: _SharedStringTable) -> str:
        rows_map: dict[int, list[tuple[int, _CellRecord]]] = {}
        for (r, c), rec in self._cells.items():
            rows_map.setdefault(r, []).append((c, rec))
        row_chunks = ["<sheetData>"]
        for r in sorted(rows_map):
            ht = self._row_heights.get(r)
            ht_attr = f' ht="{ht:.1f}" customHeight="1"' if ht is not None else ""
            row_chunks.append(f'<row r="{r}"{ht_attr}>')
            for c, rec in sorted(rows_map[r], key=lambda item: item[0]):
                row_chunks.append(_cell_to_xml(r, c, rec, shared_strings))
            row_chunks.append("</row>")
        row_chunks.append("</sheetData>")
        return "".join(row_chunks)

    def _validations_xml(self) -> str:
        tags = [f'<dataValidations count="{len(self._validations)}">']
        for dv in self._validations:
            f1 = xml_escape(_sanitize_xml_text(dv.formula1))
            f2_xml = (
                f"<formula2>{xml_escape(_sanitize_xml_text(dv.formula2))}</formula2>"
                if dv.formula2 is not None else ""
            )
            tags.append(
                f'<dataValidation type="{dv.val_type}" allowBlank="1" showDropDown="0" '
                f'sqref="{dv.sqref}"><formula1>{f1}</formula1>{f2_xml}</dataValidation>'
            )
        tags.append("</dataValidations>")
        return "".join(tags)


class _SharedStringTable:
    def __init__(self) -> None:
        self._index: dict[str, int] = {}
        self._items: list[str] = []

    def add(self, text: str) -> int:
        idx = self._index.get(text)
        if idx is not None:
            return idx
        clean = _ILLEGAL_XML_RE.sub("", text)
        idx = self._index.get(clean)
        if idx is None:
            idx = len(self._items)
            self._index[clean] = idx
            self._items.append(clean)
        return idx

    def to_xml(self) -> str:
        count = len(self._items)
        items_xml = "".join(
            f'<si><t xml:space="preserve">{xml_escape(s)}</t></si>' for s in self._items
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<sst xmlns="{NS_MAIN}" count="{count}" uniqueCount="{count}">{items_xml}</sst>'
        )


def _cell_to_xml(row: int, col: int, rec: _CellRecord, sst: _SharedStringTable) -> str:
    col_let = _COL_LETTER_CACHE[col] if 1 <= col <= _COL_LETTER_CACHE_LIMIT else column_letter(col)
    style = rec.style
    s_attr = (
        _STYLE_ATTR_CACHE[style]
        if 0 <= style < _STYLE_ATTR_CACHE_LIMIT
        else (f' s="{style}"' if style else "")
    )
    formula = rec.formula
    val = rec.value
    if formula is None:
        if val is None:
            return f'<c r="{col_let}{row}"{s_attr}/>'
        val_type = type(val)
        if val_type is str:
            return f'<c r="{col_let}{row}" t="s"{s_attr}><v>{sst.add(val)}</v></c>'
        if val_type is int or val_type is float:
            return f'<c r="{col_let}{row}"{s_attr}><v>{val}</v></c>'
        if val_type is bool:
            return f'<c r="{col_let}{row}" t="b"{s_attr}><v>{1 if val else 0}</v></c>'
        if isinstance(val, bool):
            return f'<c r="{col_let}{row}" t="b"{s_attr}><v>{1 if val else 0}</v></c>'
        if isinstance(val, (int, float)):
            return f'<c r="{col_let}{row}"{s_attr}><v>{val}</v></c>'
        return f'<c r="{col_let}{row}" t="s"{s_attr}><v>{sst.add(str(val))}</v></c>'
    f_xml = f"<f>{xml_escape(_ILLEGAL_XML_RE.sub('', formula))}</f>"
    if val is None:
        return f'<c r="{col_let}{row}"{s_attr}>{f_xml}</c>'
    if isinstance(val, bool):
        return f'<c r="{col_let}{row}" t="b"{s_attr}>{f_xml}<v>{1 if val else 0}</v></c>'
    if isinstance(val, (int, float)):
        return f'<c r="{col_let}{row}"{s_attr}>{f_xml}<v>{val}</v></c>'
    v_str = xml_escape(_ILLEGAL_XML_RE.sub("", str(val)))
    return f'<c r="{col_let}{row}" t="str"{s_attr}>{f_xml}<v>{v_str}</v></c>'


class Workbook:
    """Zero-dependency OOXML ``.xlsx`` workbook builder and atomic ZIP serializer."""

    def __init__(self) -> None:
        self.worksheets: list[Worksheet] = []

    def create_sheet(self, title: str) -> Worksheet:
        sheet = Worksheet(title)
        self.worksheets.append(sheet)
        return sheet

    def project(self) -> WorkbookParts:
        if not self.worksheets:
            raise ValueError("workbook_has_no_worksheets")
        sst = _SharedStringTable()
        drawing_specs: list[tuple[int, int, tuple[tuple[int, LineChartSpec], ...]]] = []
        sheet_xmls: list[str] = []
        next_drawing_idx = 1
        next_chart_idx = 1
        for idx, ws in enumerate(self.worksheets, start=1):
            if ws.charts:
                d_idx = next_drawing_idx
                next_drawing_idx += 1
                chart_pairs: list[tuple[int, LineChartSpec]] = []
                for chart in ws.charts:
                    chart_pairs.append((next_chart_idx, chart))
                    next_chart_idx += 1
                drawing_specs.append((idx, d_idx, tuple(chart_pairs)))
                sheet_xmls.append(ws.to_xml(sst, tab_selected=(idx == 1), drawing_rel_id="rId1"))
            else:
                sheet_xmls.append(ws.to_xml(sst, tab_selected=(idx == 1)))
        drawing_count = next_drawing_idx - 1
        chart_count = next_chart_idx - 1
        sheet_count = len(self.worksheets)
        parts = [
            ("[Content_Types].xml", _content_types_xml(sheet_count, drawing_count=drawing_count, chart_count=chart_count)),
            ("_rels/.rels", _root_rels_xml()),
            ("xl/workbook.xml", _workbook_xml(self.worksheets)),
            ("xl/_rels/workbook.xml.rels", _workbook_rels_xml(sheet_count)),
            ("xl/styles.xml", _styles_xml()),
            ("xl/sharedStrings.xml", sst.to_xml()),
        ]
        parts.extend((f"xl/worksheets/sheet{idx}.xml", xml) for idx, xml in enumerate(sheet_xmls, 1))
        for sheet_idx, draw_idx, chart_pairs in drawing_specs:
            parts.extend((
                (f"xl/worksheets/_rels/sheet{sheet_idx}.xml.rels", _worksheet_rels_xml(draw_idx)),
                (f"xl/drawings/drawing{draw_idx}.xml", _drawing_xml(chart_pairs)),
                (f"xl/drawings/_rels/drawing{draw_idx}.xml.rels", _drawing_rels_xml(chart_pairs)),
            ))
            parts.extend((f"xl/charts/chart{idx}.xml", _line_chart_xml(spec)) for idx, spec in chart_pairs)
        return WorkbookParts(tuple(parts))

    def save(self, output_path: str | Path) -> int:
        return self.project().save(output_path)


@dataclass(frozen=True, slots=True)
class WorkbookParts:
    """Immutable OOXML parts with formula caches already populated."""

    entries: tuple[tuple[str, str], ...]

    def save(self, output_path: str | Path) -> int:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for member, text in self.entries:
                    archive.writestr(member, text)
            size = tmp_path.stat().st_size
            os.replace(tmp_path, target)
            return size
        finally:
            _unlink_quiet(tmp_path)


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except TimeoutError:
        raise
    except OSError:
        pass


def _content_types_xml(
    sheet_count: int, *, drawing_count: int = 0, chart_count: int = 0,
) -> str:
    overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>',
    ]
    for idx in range(1, sheet_count + 1):
        overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    for idx in range(1, drawing_count + 1):
        overrides.append(
            f'<Override PartName="/xl/drawings/drawing{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>'
        )
    for idx in range(1, chart_count + 1):
        overrides.append(
            f'<Override PartName="/xl/charts/chart{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Types xmlns="{NS_CONTENT_TYPES}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'{"".join(overrides)}</Types>'
    )


def _worksheet_rels_xml(drawing_idx: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{NS_REL_PKG}">'
        f'<Relationship Id="rId1" Type="{NS_REL_DOC}/drawing" Target="../drawings/drawing{drawing_idx}.xml"/>'
        "</Relationships>"
    )


def _drawing_rels_xml(chart_pairs: Sequence[tuple[int, LineChartSpec]]) -> str:
    rels = "".join(
        f'<Relationship Id="rId{rel_idx}" Type="{NS_REL_DOC}/chart" Target="../charts/chart{chart_idx}.xml"/>'
        for rel_idx, (chart_idx, _spec) in enumerate(chart_pairs, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{NS_REL_PKG}">{rels}</Relationships>'
    )


def _drawing_xml(chart_pairs: Sequence[tuple[int, LineChartSpec]]) -> str:
    anchors: list[str] = []
    for rel_idx, (_chart_idx, spec) in enumerate(chart_pairs, start=1):
        c1, r1 = int(spec.anchor_from[0]), int(spec.anchor_from[1])
        c2, r2 = int(spec.anchor_to[0]), int(spec.anchor_to[1])
        raw_name = f"Chart {rel_idx}: {spec.title}" if spec.title else f"Chart {rel_idx}"
        name = xml_escape(_sanitize_xml_text(raw_name), {'"': "&quot;", "'": "&apos;"})
        anchors.append(
            "<xdr:twoCellAnchor>"
            f"<xdr:from><xdr:col>{c1}</xdr:col><xdr:colOff>0</xdr:colOff>"
            f"<xdr:row>{r1}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>"
            f"<xdr:to><xdr:col>{c2}</xdr:col><xdr:colOff>0</xdr:colOff>"
            f"<xdr:row>{r2}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>"
            "<xdr:graphicFrame macro=\"\">"
            f'<xdr:nvGraphicFramePr><xdr:cNvPr id="{rel_idx + 1}" name="{name}"/>'
            "<xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr>"
            "<xdr:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/></xdr:xfrm>"
            "<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\">"
            f'<c:chart xmlns:c="{NS_CHART}" xmlns:r="{NS_REL_DOC}" r:id="rId{rel_idx}"/>'
            "</a:graphicData></a:graphic>"
            "</xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<xdr:wsDr xmlns:xdr="{NS_DRAWING_XDR}" xmlns:a="{NS_DRAWING_MAIN}">'
        f'{"".join(anchors)}</xdr:wsDr>'
    )


def _chart_title_xml(text: str) -> str:
    clean = xml_escape(_sanitize_xml_text(text))
    return (
        "<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/>"
        f"<a:p><a:r><a:t>{clean}</a:t></a:r></a:p>"
        "</c:rich></c:tx><c:overlay val=\"0\"/></c:title>"
    )


def _line_chart_xml(spec: LineChartSpec) -> str:
    series_chunks: list[str] = []
    for idx, ser in enumerate(spec.series):
        color = (ser.color_hex or DEFAULT_CHART_COLORS[idx % len(DEFAULT_CHART_COLORS)]).lstrip("#").upper()
        name = xml_escape(_sanitize_xml_text(ser.name))
        cat_f = xml_escape(_sanitize_xml_text(ser.categories_ref))
        val_f = xml_escape(_sanitize_xml_text(ser.values_ref))
        series_chunks.append(
            f"<c:ser><c:idx val=\"{idx}\"/><c:order val=\"{idx}\"/>"
            f"<c:tx><c:v>{name}</c:v></c:tx>"
            f"<c:spPr><a:ln w=\"{CHART_LINE_WIDTH_EMU}\"><a:solidFill><a:srgbClr val=\"{color}\"/></a:solidFill></a:ln></c:spPr>"
            "<c:marker><c:symbol val=\"circle\"/><c:size val=\"5\"/></c:marker>"
            f"<c:cat><c:numRef><c:f>{cat_f}</c:f></c:numRef></c:cat>"
            f"<c:val><c:numRef><c:f>{val_f}</c:f></c:numRef></c:val>"
            "<c:smooth val=\"0\"/></c:ser>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<c:chartSpace xmlns:c="{NS_CHART}" xmlns:a="{NS_DRAWING_MAIN}" xmlns:r="{NS_REL_DOC}">'
        '<c:lang val="en-US"/><c:roundedCorners val="0"/>'
        "<c:chart>"
        f"{_chart_title_xml(spec.title)}"
        '<c:autoTitleDeleted val="0"/>'
        "<c:plotArea><c:layout/>"
        "<c:lineChart>"
        '<c:grouping val="standard"/><c:varyColors val="0"/>'
        f'{"".join(series_chunks)}'
        f'<c:axId val="{CHART_CAT_AXIS_ID}"/><c:axId val="{CHART_VAL_AXIS_ID}"/>'
        "</c:lineChart>"
        "<c:catAx>"
        f'<c:axId val="{CHART_CAT_AXIS_ID}"/>'
        '<c:scaling><c:orientation val="minMax"/></c:scaling>'
        '<c:delete val="0"/><c:axPos val="b"/>'
        f"{_chart_title_xml(spec.x_title)}"
        '<c:tickLblPos val="nextTo"/>'
        f'<c:crossAx val="{CHART_VAL_AXIS_ID}"/><c:crosses val="autoZero"/>'
        '<c:auto val="1"/><c:lblAlgn val="ctr"/>'
        "</c:catAx>"
        "<c:valAx>"
        f'<c:axId val="{CHART_VAL_AXIS_ID}"/>'
        '<c:scaling><c:orientation val="minMax"/></c:scaling>'
        '<c:delete val="0"/><c:axPos val="l"/>'
        "<c:majorGridlines/>"
        f"{_chart_title_xml(spec.y_title)}"
        '<c:tickLblPos val="nextTo"/>'
        f'<c:crossAx val="{CHART_CAT_AXIS_ID}"/><c:crosses val="autoZero"/>'
        '<c:crossBetween val="between"/>'
        "</c:valAx>"
        "</c:plotArea>"
        '<c:legend><c:legendPos val="b"/><c:overlay val="0"/></c:legend>'
        '<c:plotVisOnly val="1"/>'
        '<c:dispBlanksAs val="gap"/>'
        "</c:chart></c:chartSpace>"
    )


def _root_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{NS_REL_PKG}">'
        f'<Relationship Id="rId1" Type="{NS_REL_DOC}/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )


def _workbook_xml(sheets: Sequence[Worksheet]) -> str:
    entries = "".join(
        f'<sheet name="{xml_escape(ws.title, {chr(34): "&quot;", chr(39): "&apos;"})}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, ws in enumerate(sheets, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL_DOC}">'
        f"<sheets>{entries}</sheets>"
        f'<calcPr calcId="{EXCEL_CALC_ID}" fullCalcOnLoad="1"/>'
        "</workbook>"
    )


def _workbook_rels_xml(sheet_count: int) -> str:
    rels = [
        f'<Relationship Id="rId{idx}" Type="{NS_REL_DOC}/worksheet" Target="worksheets/sheet{idx}.xml"/>'
        for idx in range(1, sheet_count + 1)
    ]
    rels.append(f'<Relationship Id="rId{sheet_count + 1}" Type="{NS_REL_DOC}/styles" Target="styles.xml"/>')
    rels.append(f'<Relationship Id="rId{sheet_count + 2}" Type="{NS_REL_DOC}/sharedStrings" Target="sharedStrings.xml"/>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{NS_REL_PKG}">{"".join(rels)}</Relationships>'
    )


def _styles_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<styleSheet xmlns="{NS_MAIN}">'
        '<numFmts count="5">'
        '<numFmt numFmtId="164" formatCode="#,##0"/>'
        '<numFmt numFmtId="165" formatCode="#,##0.00"/>'
        '<numFmt numFmtId="166" formatCode="#,##0.000"/>'
        '<numFmt numFmtId="167" formatCode="0.0%"/>'
        '<numFmt numFmtId="168" formatCode="0.00&quot;x&quot;"/>'
        "</numFmts>"
        '<fonts count="9">'
        '<font><sz val="10"/><name val="Arial"/></font>'
        '<font><b/><sz val="12"/><color rgb="FFFFFFFF"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF1F4E78"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF1F2937"/><name val="Arial"/></font>'
        '<font><sz val="10"/><color rgb="FF1F4E78"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF9C3412"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF1E40AF"/><name val="Arial"/></font>'
        '<font><sz val="9"/><color rgb="FF6B7280"/><name val="Arial"/></font>'
        "</fonts>"
        '<fills count="15">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF2F5597"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF2F5FA"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE9EDF4"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFCE4D6"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE2EFDA"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE8EEF5"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDBEAFE"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF334155"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFCCFBF1"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE0E7FF"/></patternFill></fill>'
        "</fills>"
        '<borders count="3">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border>'
        '<left style="thin"><color rgb="FFD9D9D9"/></left>'
        '<right style="thin"><color rgb="FFD9D9D9"/></right>'
        '<top style="thin"><color rgb="FFD9D9D9"/></top>'
        '<bottom style="thin"><color rgb="FFD9D9D9"/></bottom>'
        "<diagonal/></border>"
        '<border>'
        '<left style="thin"><color rgb="FFA6A6A6"/></left>'
        '<right style="thin"><color rgb="FFA6A6A6"/></right>'
        '<top style="thin"><color rgb="FF44546A"/></top>'
        '<bottom style="double"><color rgb="FF44546A"/></bottom>'
        "<diagonal/></border>"
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="36">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="2" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="3" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="4" fillId="5" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="166" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="167" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="168" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="164" fontId="5" fillId="6" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="5" fillId="6" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="4" fillId="7" borderId="2" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="4" fillId="7" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="167" fontId="4" fillId="7" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="168" fontId="4" fillId="8" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="168" fontId="4" fillId="6" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="168" fontId="4" fillId="9" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="5" fillId="6" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="6" fillId="8" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="4" fillId="10" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>'
        '<xf numFmtId="166" fontId="4" fillId="10" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="168" fontId="4" fillId="10" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="9" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="166" fontId="4" fillId="7" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="4" fillId="11" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="7" fillId="11" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="3" fillId="12" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="8" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="13" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="2" fillId="14" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="166" fontId="2" fillId="14" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="167" fontId="2" fillId="14" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        '<xf numFmtId="166" fontId="0" fillId="9" borderId="1" xfId="0" applyNumberFormat="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        "</cellXfs>"
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )
