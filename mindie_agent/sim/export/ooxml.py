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
  cached values, frozen panes, filters, conditional formatting, cached native
  charts, and same-directory atomic ZIP persistence).
[Invariants] Merged cell ranges are validated non-overlapping and store numeric
  or formula operands exclusively in the top-left anchor cell so Excel ``SUM``
  formulas never double-count. Every ``<worksheet>`` follows strict ECMA-376
  child element order and keeps merged rectangles outside the filter.
  ``TimeoutError`` is never swallowed by ``except OSError:``.
[Timeouts & Locks] Pure in-memory XML serialization + atomic ``os.replace``;
  no locks or device contexts.
[Side-Effect Policy] Writes only the caller-requested ``.xlsx`` output path and
  cleans up its private same-directory temporary file on error.
"""
from __future__ import annotations

import logging
import math
import os
import re
import tempfile
import unicodedata
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, localcontext
from operator import itemgetter
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

_LOG = logging.getLogger(__name__)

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
CHART_SECONDARY_VAL_AXIS_ID = 1003
CHART_LINE_WIDTH_EMU = 25400

#: Excel column alphabet radix, ASCII anchor, and formula limits.
EXCEL_COL_RADIX = 26
ASCII_UPPER_A = 65
EXCEL_MAX_FORMULA_ARGS = 255
EXCEL_MAX_FORMULA_CHARS = 8192
_COL_LETTER_CACHE_LIMIT = 256
_STYLE_ATTR_CACHE_LIMIT = 64
#: Row heights (pt) and Excel calc ID.
DEFAULT_ROW_HEIGHT_PT = 19.5
HEADER_ROW_HEIGHT_PT = 28.0
WRAP_ROW_HEIGHT_PT = 30.0
BACKLOG_ROW_HEIGHT_PT = 34.0
CARD_DESIGN_ROW_HEIGHT_PT = 46.0
CARD_ACCEPT_ROW_HEIGHT_PT = 36.0
EXCEL_CALC_ID = 191029
#: Page margin constants (inches).
PAGE_MARGIN_SIDE = 0.5
PAGE_MARGIN_TOP_BOTTOM = 0.6
PAGE_MARGIN_HEADER_FOOTER = 0.3
#: Column width bounds in character units.
MIN_COL_WIDTH = 8.0
MAX_COL_WIDTH = 56.0
MIN_ABI_COL_WIDTH = 56.0
MAX_ABI_COL_WIDTH = 78.0
EXCEL_MAX_COL_WIDTH = 255.0
#: Regex matching illegal XML 1.0 control characters and A1 cell refs.
_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CELL_REF_RE = re.compile(r"\$?([A-Z]{1,3})\$?([1-9][0-9]{0,6})")
_UNQUOTED_SHEET_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_INVALID_SHEET_RE = re.compile(r"[:\\/?*\[\]\x00-\x1f\x7f-\x9f\ufffe\uffff]")
_RGB_RE = re.compile(r"(?:[0-9A-F]{2})?[0-9A-F]{6}")
_XML_ATTR_ESCAPES = {'"': "&quot;", "'": "&apos;"}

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
STYLE_ABI_SIGNATURE = 36

_NUM_FORMATS = {
    164: ("#,##0", ",.0f"),
    165: ("#,##0.00", ",.2f"),
    166: ("#,##0.000", ",.3f"),
    167: ("0.0%", ".1%"),
    168: ('0.00"x"', ".2f"),
}
_STYLE_NUM_FORMATS = {
    **dict.fromkeys((STYLE_INT, STYLE_INPUT_NUM), 164),
    **dict.fromkeys((STYLE_FLOAT2, STYLE_TOTAL_NUM, STYLE_KPI_HIGHLIGHT), 165),
    **dict.fromkeys((STYLE_FLOAT3, STYLE_SUBTOTAL_NUM, STYLE_TOTAL_FLOAT3, STYLE_L1_NUM, STYLE_MASKED_NUM), 166),
    **dict.fromkeys((STYLE_PCT, STYLE_TOTAL_PCT, STYLE_L1_PCT), 167),
    **dict.fromkeys((STYLE_RATIO, STYLE_ALERT_HIGH, STYLE_ALERT_MID, STYLE_ALERT_OK, STYLE_SUBTOTAL_RATIO), 168),
}
_WRAPPED_STYLES = frozenset({
    STYLE_HEADER, STYLE_MERGED, STYLE_TEXT_WRAP, STYLE_INPUT_TEXT_WRAP, STYLE_OVERLAP,
    STYLE_OPT_BADGE, STYLE_CARD_HDR, STYLE_MUTED_TEXT, STYLE_PARTIAL_OVERLAP, STYLE_L1_TEXT,
    STYLE_ABI_SIGNATURE,
})

(
    DXF_BOUND_CUBE, DXF_BOUND_VECTOR, DXF_BOUND_HBM, DXF_BOUND_HCCL, DXF_BOUND_AICPU,
    DXF_BOUND_LAUNCH, DXF_BOUND_MASKED, DXF_SLA_PASS, DXF_SLA_FAIL, DXF_SLA_UNRESOLVED,
    DXF_REGION_ATTENTION, DXF_REGION_MLP, DXF_REGION_MOE, DXF_REGION_OTHER,
) = range(14)
_DXF_COLORS = (
    ("1D4ED8", "DBEAFE"), ("6D28D9", "EDE9FE"), ("0F766E", "CCFBF1"),
    ("9A3412", "FFEDD5"), ("854D0E", "FEF9C3"), ("475569", "E2E8F0"),
    ("475569", "F1F5F9"), ("166534", "DCFCE7"), ("991B1B", "FEE2E2"),
    ("854D0E", "FEF9C3"), ("1E40AF", "DBEAFE"), ("5B21B6", "EDE9FE"),
    ("115E59", "CCFBF1"), ("334155", "E2E8F0"),
)

_CellValue = bool | int | float | str | None
_Rect = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class _CellRecord:
    value: _CellValue = None
    formula: str | None = None
    style: int = STYLE_DEFAULT


@dataclass(frozen=True, slots=True)
class _DataValidation:
    sqref: str
    val_type: str
    formula1: str
    formula2: str | None = None


@dataclass(frozen=True, slots=True)
class DataBarRule:
    """Shade a numeric range with visible values."""

    color: str


@dataclass(frozen=True, slots=True)
class ColorScaleRule:
    """Color the minimum, median, and maximum of a numeric range."""

    min_color: str
    mid_color: str
    max_color: str


@dataclass(frozen=True, slots=True)
class CellBadgeRule:
    """Apply a semantic differential style to a matching cell."""

    text: str
    dxf_id: int
    operator: Literal["equal", "containsText"] = "equal"


ConditionalFormatRule = DataBarRule | ColorScaleRule | CellBadgeRule


@dataclass(frozen=True, slots=True)
class ChartSeries:
    """One plotted series with worksheet references for both coordinates."""

    name: str
    categories_ref: str
    values_ref: str
    color_hex: str | None = None
    dashed: bool = False


@dataclass(frozen=True, slots=True)
class _ChartLayout:
    title: str
    x_title: str
    y_title: str
    anchor_from: tuple[int, int]
    anchor_to: tuple[int, int]
    series: tuple[ChartSeries, ...]


@dataclass(frozen=True, slots=True)
class LineChartSpec(_ChartLayout):
    """Native line chart anchored by 0-based ``(col, row)`` bounds."""


@dataclass(frozen=True, slots=True)
class ComboDualAxisChartSpec(_ChartLayout):
    """Overlay line series using separate left and right value axes."""

    secondary_y_title: str
    secondary_series: tuple[ChartSeries, ...]


@dataclass(frozen=True, slots=True)
class BarChartSpec(_ChartLayout):
    """Native horizontal bar chart."""


@dataclass(frozen=True, slots=True)
class AreaChartSpec(_ChartLayout):
    """Native stacked area chart."""


@dataclass(frozen=True, slots=True)
class ScatterChartSpec(_ChartLayout):
    """Native scatter chart with two numeric axes."""


ChartSpec = LineChartSpec | ComboDualAxisChartSpec | BarChartSpec | AreaChartSpec | ScatterChartSpec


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
    match = _CELL_REF_RE.fullmatch(ref.strip().upper())
    if match is None:
        raise ValueError(f"invalid_cell_ref:{ref!r}")
    col_str, row_str = match.groups("")
    col = 0
    for ch in col_str:
        col = col * EXCEL_COL_RADIX + (ord(ch) - ASCII_UPPER_A + 1)
    row = int(row_str)
    if row > 1048576 or col > 16384:
        raise ValueError(f"invalid_cell_ref:{ref!r}")
    return row, col


def _parse_range_ref(ref: str) -> _Rect:
    start, sep, end = ref.partition(":")
    r1, c1 = _parse_cell_ref(start)
    r2, c2 = _parse_cell_ref(end) if sep else (r1, c1)
    if r1 > r2 or c1 > c2:
        raise ValueError(f"inverted_cell_range:{ref!r}")
    return r1, c1, r2, c2


def _range_ref(rect: _Rect) -> str:
    r1, c1, r2, c2 = rect
    start = cell_ref(r1, c1)
    return start if (r1, c1) == (r2, c2) else f"{start}:{cell_ref(r2, c2)}"


def _intersects(first: _Rect, second: _Rect) -> bool:
    r1, c1, r2, c2 = first
    sr1, sc1, sr2, sc2 = second
    return r1 <= sr2 and sr1 <= r2 and c1 <= sc2 and sc1 <= c2


def quote_sheet_ref(title: str, ref: str) -> str:
    """Qualify an A1 reference with an Excel-escaped worksheet title."""
    if _UNQUOTED_SHEET_RE.fullmatch(title):
        return f"{title}!{ref}"
    escaped = title.replace("'", "''")
    return f"'{escaped}'!{ref}"


def _sanitize_xml_text(text: str) -> str:
    return _ILLEGAL_XML_RE.sub("", text)


def _xml_attr(text: str) -> str:
    return xml_escape(_sanitize_xml_text(text), _XML_ATTR_ESCAPES)


def _argb(color: str) -> str:
    rgb = color.removeprefix("#").upper()
    if not _RGB_RE.fullmatch(rgb):
        raise ValueError(f"invalid_xlsx_color:{color!r}")
    return rgb if len(rgb) == 8 else f"FF{rgb}"


def _visual_width(text: str) -> float:
    return sum(
        1.90 if unicodedata.east_asian_width(ch) in ("W", "F")
        else 1.18 if ch in "WM@%#"
        else 0.62 if ch in "il.,"
        else 1.05
        for ch in text
    )


def _formatted_number(value: int | float, style: int) -> str:
    fmt_id = _STYLE_NUM_FORMATS.get(style)
    if fmt_id is None:
        return str(value)
    if fmt_id == 164 and isinstance(value, int):
        return f"{value:,d}"
    with localcontext() as context:
        context.rounding = ROUND_HALF_UP
        text = format(Decimal(str(value)), _NUM_FORMATS[fmt_id][1])
    return f"{text}x" if fmt_id == 168 else text


class Worksheet:
    """One ECMA-376 OOXML worksheet."""

    def __init__(self, title: str) -> None:
        self.title = str(title)
        self._cells: dict[tuple[int, int], _CellRecord] = {}
        self._merges: list[tuple[int, int, int, int, str]] = []
        self._merged_non_anchors: dict[tuple[int, int], str] = {}
        self._auto_filter: _Rect | None = None
        self._conditional_formats: list[tuple[str, ConditionalFormatRule]] = []
        self._validations: list[_DataValidation] = []
        self._col_widths: dict[int, float] = {}
        self._row_heights: dict[int, float] = {}
        self._freeze: tuple[int, int] | None = None
        self._tab_color: str | None = None
        self._charts: list[ChartSpec] = []

    @property
    def charts(self) -> tuple[ChartSpec, ...]:
        return tuple(self._charts)

    def add_line_chart(self, chart: LineChartSpec) -> None:
        """Attach a native OOXML line chart rendered via ``xl/charts/chart*.xml``."""
        self.add_chart(chart)

    def add_chart(self, chart: ChartSpec) -> None:
        """Attach a chart, moving it below earlier intersecting anchors."""
        if not chart.series:
            raise ValueError("chart_requires_at_least_one_series")
        if isinstance(chart, ComboDualAxisChartSpec) and not chart.secondary_series:
            raise ValueError("dual_axis_chart_requires_secondary_series")
        c1, r1 = chart.anchor_from
        c2, r2 = chart.anchor_to
        if c1 < 0 or r1 < 0 or c2 <= c1 or r2 <= r1:
            raise ValueError(f"invalid_chart_anchor:{chart.anchor_from}->{chart.anchor_to}")
        height = r2 - r1
        def anchor_row(spec: ChartSpec) -> int:
            return spec.anchor_from[1]

        for earlier in sorted(self._charts, key=anchor_row):
            left, top = earlier.anchor_from
            right, bottom = earlier.anchor_to
            if c1 < right and c2 > left and r1 < bottom and r1 + height > top:
                r1 = bottom
        if r1 != chart.anchor_from[1]:
            chart = replace(chart, anchor_from=(c1, r1), anchor_to=(c2, r1 + height))
        self._charts.append(chart)

    def set_tab_color(self, color: str) -> None:
        self._tab_color = _argb(color)

    def set_auto_filter(self, ref: str) -> None:
        """Set the filter rectangle, including its header row."""
        self._auto_filter = _parse_range_ref(ref)

    def add_conditional_formatting(self, sqref: str, rule: ConditionalFormatRule) -> None:
        """Append a conditional rule in worksheet priority order."""
        ranges = [_parse_range_ref(ref) for ref in sqref.split()]
        if not ranges:
            raise ValueError("conditional_format_requires_cell_range")
        self._conditional_formats.append((" ".join(map(_range_ref, ranges)), rule))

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
        self._col_widths[int(col)] = max(MIN_COL_WIDTH, min(EXCEL_MAX_COL_WIDTH, float(width)))

    def set_row_height(self, row: int, height: float) -> None:
        self._row_heights[int(row)] = float(height)

    def freeze_panes(self, row: int, col: int = 0) -> None:
        self._freeze = (max(0, int(row)), max(0, int(col)))

    def set_cell(
        self,
        row: int,
        col: int,
        value: _CellValue = None,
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
            if value is None:
                raise ValueError(f"xlsx_formula_requires_cached_value:{cell_ref(r_idx, c_idx)}")
            clean_formula = _sanitize_xml_text(formula.removeprefix("="))
            if not clean_formula.strip():
                raise ValueError(f"empty_xlsx_formula:{cell_ref(r_idx, c_idx)}")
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
            if _intersects((r1, c1, r2, c2), (mr1, mc1, mr2, mc2)):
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
        auto_filter_xml = ""
        if self._auto_filter is not None:
            auto_filter_ref = _range_ref(self._auto_filter)
            for r1, c1, r2, c2, merge_ref in self._merges:
                if _intersects(self._auto_filter, (r1, c1, r2, c2)):
                    raise AssertionError(f"auto_filter_overlaps_merge:{self.title}:{auto_filter_ref}:{merge_ref}")
            auto_filter_xml = f'<autoFilter ref="{auto_filter_ref}"/>'
        tab_color_xml = f'<tabColor rgb="{self._tab_color}"/>' if self._tab_color is not None else ""
        merge_anchors = {(r1, c1): c2 for r1, c1, _, c2, _ in self._merges}
        widths = self._fit_columns(merge_anchors)
        parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            f'<worksheet xmlns="{NS_MAIN}" xmlns:r="{NS_REL_DOC}">',
            f'<sheetPr>{tab_color_xml}<pageSetUpPr fitToPage="1"/></sheetPr>',
            f'<dimension ref="{self._dimension_ref()}"/>',
            self._sheet_views_xml(tab_selected=tab_selected),
            f'<sheetFormatPr defaultRowHeight="{DEFAULT_ROW_HEIGHT_PT:.1f}"/>',
            self._cols_xml(widths),
            self._sheet_data_xml(shared_strings, widths, merge_anchors),
            auto_filter_xml,
        ]
        if self._merges:
            m_tags = "".join(f'<mergeCell ref="{ref}"/>' for _, _, _, _, ref in self._merges)
            parts.append(f'<mergeCells count="{len(self._merges)}">{m_tags}</mergeCells>')
        for priority, (sqref, rule) in enumerate(self._conditional_formats, start=1):
            parts.append(_conditional_format_xml(sqref, rule, priority))
        if self._validations:
            parts.append(self._validations_xml())
        parts.append(
            f'<pageMargins left="{PAGE_MARGIN_SIDE}" right="{PAGE_MARGIN_SIDE}" '
            f'top="{PAGE_MARGIN_TOP_BOTTOM}" bottom="{PAGE_MARGIN_TOP_BOTTOM}" '
            f'header="{PAGE_MARGIN_HEADER_FOOTER}" footer="{PAGE_MARGIN_HEADER_FOOTER}"/>'
            '<pageSetup orientation="landscape" fitToWidth="1" fitToHeight="0"/>'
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
            f'<pane {" ".join(pane_attrs)}/>'
            f'<selection pane="{active}" activeCell="{top_left}" sqref="{top_left}"/>'
            '</sheetView></sheetViews>'
        )

    def _fit_columns(self, merge_anchors: Mapping[tuple[int, int], int]) -> dict[int, float]:
        widths = self._col_widths.copy()
        filter_rect = self._auto_filter
        for (row, col), rec in self._cells.items():
            val = rec.value
            if val is None:
                continue
            filtered_header = filter_rect is not None and row == filter_rect[0] and filter_rect[1] <= col <= filter_rect[3]
            padding = 8.0 if filtered_header else 2.5
            if isinstance(val, str):
                if not filtered_header and (col in self._col_widths or (row, col) in merge_anchors):
                    continue
                width = max(map(_visual_width, val.split("\n"))) + padding
                if rec.style == STYLE_ABI_SIGNATURE and not filtered_header:
                    width = max(MIN_ABI_COL_WIDTH, min(MAX_ABI_COL_WIDTH, width))
                elif rec.style in _WRAPPED_STYLES and not filtered_header:
                    width = min(width, MAX_COL_WIDTH)
            else:
                formatted = str(val).upper() if isinstance(val, bool) else _formatted_number(val, rec.style)
                width = max(len(formatted), _visual_width(formatted)) + padding
                if width > EXCEL_MAX_COL_WIDTH:
                    raise ValueError(f"xlsx_numeric_column_width_exceeded:{self.title}:{cell_ref(row, col)}")
            widths[col] = min(EXCEL_MAX_COL_WIDTH, max(widths.get(col, MIN_COL_WIDTH), width))
        return widths

    @staticmethod
    def _cols_xml(widths: Mapping[int, float]) -> str:
        if not widths:
            return ""
        tags = [
            f'<col min="{col}" max="{col}" width="{math.ceil(width * 100) / 100:.2f}" customWidth="1"/>'
            for col, width in sorted(widths.items())
        ]
        return f'<cols>{"".join(tags)}</cols>'

    def _wrapped_row_height(
        self, row: int, cells: Sequence[tuple[int, _CellRecord]], widths: Mapping[int, float],
        merge_anchors: Mapping[tuple[int, int], int],
    ) -> float | None:
        max_lines = 0
        for col, rec in cells:
            if rec.style not in _WRAPPED_STYLES or not isinstance(rec.value, str):
                continue
            last_col = merge_anchors.get((row, col), col)
            available = sum(widths.get(c, MIN_COL_WIDTH) for c in range(col, last_col + 1)) - 2.5
            lines = sum(max(1, math.ceil(_visual_width(line) / available)) for line in rec.value.split("\n"))
            max_lines = max(max_lines, lines)
        return min(240.0, max_lines * 15.0 + 8.0) if max_lines else None

    def _sheet_data_xml(
        self, shared_strings: _SharedStringTable, widths: Mapping[int, float],
        merge_anchors: Mapping[tuple[int, int], int],
    ) -> str:
        rows_map: dict[int, list[tuple[int, _CellRecord]]] = {}
        for (r, c), rec in self._cells.items():
            rows_map.setdefault(r, []).append((c, rec))
        row_chunks = ["<sheetData>"]
        for r in sorted(rows_map):
            ht = self._row_heights.get(r)
            if ht is None:
                ht = self._wrapped_row_height(r, rows_map[r], widths, merge_anchors)
            ht_attr = f' ht="{ht:.1f}" customHeight="1"' if ht is not None else ""
            row_chunks.append(f'<row r="{r}"{ht_attr}>')
            for c, rec in sorted(rows_map[r], key=itemgetter(0)):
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


def _conditional_format_xml(sqref: str, rule: ConditionalFormatRule, priority: int) -> str:
    if isinstance(rule, DataBarRule):
        attrs = 'type="dataBar"'
        body = (
            '<dataBar showValue="1"><cfvo type="min"/><cfvo type="max"/>'
            f'<color rgb="{_argb(rule.color)}"/></dataBar>'
        )
    elif isinstance(rule, ColorScaleRule):
        attrs = 'type="colorScale"'
        colors = "".join(
            f'<color rgb="{_argb(color)}"/>'
            for color in (rule.min_color, rule.mid_color, rule.max_color)
        )
        body = (
            '<colorScale><cfvo type="min"/><cfvo type="percentile" val="50"/>'
            f'<cfvo type="max"/>{colors}</colorScale>'
        )
    else:
        if not 0 <= rule.dxf_id < len(_DXF_COLORS):
            raise ValueError(f"invalid_conditional_dxf_id:{rule.dxf_id}")
        text = rule.text.replace('"', '""')
        formula = f'"{text}"'
        if rule.operator == "containsText":
            anchor = sqref.split()[0].partition(":")[0]
            attrs = f'type="containsText" operator="containsText" text="{_xml_attr(rule.text)}"'
            formula = f"NOT(ISERROR(SEARCH({formula},{anchor})))"
        else:
            attrs = 'type="cellIs" operator="equal"'
        attrs += f' dxfId="{rule.dxf_id}"'
        body = f"<formula>{xml_escape(_sanitize_xml_text(formula))}</formula>"
    return (
        f'<conditionalFormatting sqref="{sqref}">'
        f'<cfRule {attrs} priority="{priority}">{body}</cfRule></conditionalFormatting>'
    )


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
    f_xml = f"<f>{xml_escape(formula)}</f>" if formula is not None else ""
    if val is None:
        return f'<c r="{col_let}{row}"{s_attr}/>'
    if isinstance(val, bool):
        return f'<c r="{col_let}{row}" t="b"{s_attr}>{f_xml}<v>{1 if val else 0}</v></c>'
    if isinstance(val, str):
        if formula is None:
            return f'<c r="{col_let}{row}" t="s"{s_attr}><v>{sst.add(val)}</v></c>'
        return f'<c r="{col_let}{row}" t="str"{s_attr}>{f_xml}<v>{xml_escape(_sanitize_xml_text(val))}</v></c>'
    return f'<c r="{col_let}{row}"{s_attr}>{f_xml}<v>{val}</v></c>'


class Workbook:
    """Zero-dependency OOXML ``.xlsx`` workbook builder and atomic ZIP serializer."""

    def __init__(self, *, lang: Literal["en", "zh"] = "en") -> None:
        self.worksheets: list[Worksheet] = []
        self._lang = lang

    def create_sheet(self, title: str) -> Worksheet:
        if not title or len(title) > 31 or title.startswith("'") or title.endswith("'") or _INVALID_SHEET_RE.search(title):
            raise ValueError(f"invalid_xlsx_sheet_title:{title!r}")
        if any(sheet.title.casefold() == title.casefold() for sheet in self.worksheets):
            raise ValueError(f"duplicate_xlsx_sheet_title:{title!r}")
        sheet = Worksheet(title)
        self.worksheets.append(sheet)
        return sheet

    def project(self) -> WorkbookParts:
        if not self.worksheets:
            raise ValueError("workbook_has_no_worksheets")
        sst = _SharedStringTable()
        worksheets = {ws.title.casefold(): ws for ws in self.worksheets}
        drawing_specs: list[tuple[int, int, tuple[tuple[int, ChartSpec], ...]]] = []
        sheet_xmls: list[str] = []
        next_drawing_idx = 1
        next_chart_idx = 1
        for idx, ws in enumerate(self.worksheets, start=1):
            if ws.charts:
                d_idx = next_drawing_idx
                next_drawing_idx += 1
                chart_pairs: list[tuple[int, ChartSpec]] = []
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
            ("xl/styles.xml", _styles_xml(self._lang)),
            ("xl/sharedStrings.xml", sst.to_xml()),
        ]
        parts.extend((f"xl/worksheets/sheet{idx}.xml", xml) for idx, xml in enumerate(sheet_xmls, 1))
        for sheet_idx, draw_idx, sealed_chart_pairs in drawing_specs:
            parts.extend((
                (f"xl/worksheets/_rels/sheet{sheet_idx}.xml.rels", _worksheet_rels_xml(draw_idx)),
                (f"xl/drawings/drawing{draw_idx}.xml", _drawing_xml(sealed_chart_pairs)),
                (f"xl/drawings/_rels/drawing{draw_idx}.xml.rels", _drawing_rels_xml(sealed_chart_pairs)),
            ))
            parts.extend(
                (f"xl/charts/chart{idx}.xml", _chart_xml(spec, self.worksheets[sheet_idx - 1], worksheets))
                for idx, spec in sealed_chart_pairs
            )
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
            try:
                tmp_path.unlink(missing_ok=True)
            except TimeoutError:
                raise
            except OSError as exc:
                _LOG.warning("workbook_temporary_cleanup_failed: %s: %s", tmp_path, exc)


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


def _drawing_rels_xml(chart_pairs: Sequence[tuple[int, ChartSpec]]) -> str:
    rels = "".join(
        f'<Relationship Id="rId{rel_idx}" Type="{NS_REL_DOC}/chart" Target="../charts/chart{chart_idx}.xml"/>'
        for rel_idx, (chart_idx, _spec) in enumerate(chart_pairs, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{NS_REL_PKG}">{rels}</Relationships>'
    )


def _drawing_xml(chart_pairs: Sequence[tuple[int, ChartSpec]]) -> str:
    anchors: list[str] = []
    for rel_idx, (_chart_idx, spec) in enumerate(chart_pairs, start=1):
        c1, r1 = spec.anchor_from
        c2, r2 = spec.anchor_to
        raw_name = f"Chart {rel_idx}: {spec.title}" if spec.title else f"Chart {rel_idx}"
        name = _xml_attr(raw_name)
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
        f'<a:p><a:r><a:rPr sz="1100" b="1"/><a:t>{clean}</a:t></a:r></a:p>'
        '</c:rich></c:tx><c:overlay val="0"/></c:title>'
    )


_CHART_LABEL_FONT = (
    '<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="900"/>'
    '</a:pPr><a:endParaRPr sz="900"/></a:p></c:txPr>'
)
_CHART_GRIDLINES = (
    '<c:majorGridlines><c:spPr><a:ln><a:solidFill><a:srgbClr val="E2E8F0"/>'
    '</a:solidFill><a:prstDash val="dash"/></a:ln></c:spPr></c:majorGridlines>'
)
_ChartKind = Literal["line", "bar", "area", "scatter"]


def _chart_ref_xml(
    ref: str, worksheet: Worksheet, worksheets: Mapping[str, Worksheet], *, categories: bool = False,
) -> str:
    sheet_ref, separator, address = ref.rpartition("!")
    if separator:
        if sheet_ref.startswith("'") and sheet_ref.endswith("'"):
            sheet_ref = sheet_ref[1:-1].replace("''", "'")
        source = worksheets.get(sheet_ref.casefold())
        if source is None:
            raise ValueError(f"unknown_xlsx_chart_source_sheet:{sheet_ref!r}")
    else:
        source = worksheet
    r1, c1, r2, c2 = _parse_range_ref(address)
    if r1 != r2 and c1 != c2:
        raise ValueError(f"xlsx_chart_source_must_be_one_dimensional:{ref!r}")
    records = (source._cells.get((row, col)) for row in range(r1, r2 + 1) for col in range(c1, c2 + 1))
    values = tuple(rec.value if rec is not None else None for rec in records)
    start = f"${column_letter(c1)}${r1}"
    end = f"${column_letter(c2)}${r2}"
    formula_ref = quote_sheet_ref(source.title, start if start == end else f"{start}:{end}")
    formula = xml_escape(formula_ref)
    text_categories = categories and any(
        isinstance(value, (str, bool)) and value != "" for value in values
    )
    kind = "str" if text_categories else "num"
    cache = [] if text_categories else ["<c:formatCode>General</c:formatCode>"]
    cache.append(f'<c:ptCount val="{len(values)}"/>')
    for idx, value in enumerate(values):
        if value is None or value == "":
            continue
        if text_categories:
            text = str(value).upper() if isinstance(value, bool) else str(value)
            point = xml_escape(_sanitize_xml_text(text))
        else:
            if isinstance(value, (str, bool)):
                raise ValueError(f"non_numeric_xlsx_chart_source:{formula_ref}:{idx}")
            point = str(value)
        cache.append(f'<c:pt idx="{idx}"><c:v>{point}</c:v></c:pt>')
    return f'<c:{kind}Ref><c:f>{formula}</c:f><c:{kind}Cache>{"".join(cache)}</c:{kind}Cache></c:{kind}Ref>'


def _chart_series_xml(
    series: ChartSeries, idx: int, kind: _ChartKind, worksheet: Worksheet,
    worksheets: Mapping[str, Worksheet],
) -> str:
    color = _argb(series.color_hex or DEFAULT_CHART_COLORS[idx % len(DEFAULT_CHART_COLORS)])[2:]
    name = xml_escape(_sanitize_xml_text(series.name))
    scatter = kind == "scatter"
    cats = _chart_ref_xml(series.categories_ref, worksheet, worksheets, categories=not scatter)
    vals = _chart_ref_xml(series.values_ref, worksheet, worksheets)
    fill = f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
    dash = '<a:prstDash val="dash"/>' if series.dashed else ""
    parts = [
        f'<c:ser><c:idx val="{idx}"/><c:order val="{idx}"/><c:tx><c:v>{name}</c:v></c:tx>',
        f'<c:spPr>{fill if kind in ("area", "bar") else ""}'
        f'<a:ln w="{CHART_LINE_WIDTH_EMU}">{fill}{dash}</a:ln></c:spPr>',
    ]
    if kind in ("line", "scatter"):
        parts.append(
            '<c:marker><c:symbol val="circle"/><c:size val="5"/>'
            f'<c:spPr>{fill}</c:spPr></c:marker>'
        )
    if scatter:
        parts.append(f'<c:xVal>{cats}</c:xVal><c:yVal>{vals}</c:yVal>')
    else:
        parts.append(f'<c:cat>{cats}</c:cat><c:val>{vals}</c:val>')
    if kind in ("line", "scatter"):
        parts.append('<c:smooth val="0"/>')
    parts.append("</c:ser>")
    return "".join(parts)


def _chart_group_xml(
    kind: _ChartKind, series: Sequence[ChartSeries], worksheet: Worksheet,
    worksheets: Mapping[str, Worksheet], *, value_axis: int = CHART_VAL_AXIS_ID, start: int = 0,
) -> str:
    settings = {
        "line": '<c:grouping val="standard"/>',
        "bar": '<c:barDir val="bar"/><c:grouping val="clustered"/>',
        "area": '<c:grouping val="stacked"/>',
        "scatter": '<c:scatterStyle val="lineMarker"/>',
    }
    items = "".join(
        _chart_series_xml(ser, idx, kind, worksheet, worksheets) for idx, ser in enumerate(series, start)
    )
    return (
        f'<c:{kind}Chart>{settings[kind]}<c:varyColors val="0"/>{items}'
        f'<c:axId val="{CHART_CAT_AXIS_ID}"/><c:axId val="{value_axis}"/></c:{kind}Chart>'
    )


def _chart_axis_xml(
    kind: Literal["catAx", "valAx"], axis_id: int, cross_id: int, position: str,
    title: str, *, gridlines: bool = False, between: bool = False,
) -> str:
    tail = ""
    if kind == "catAx":
        tail = '<c:auto val="1"/><c:lblAlgn val="ctr"/>'
    elif between:
        tail = '<c:crossBetween val="between"/>'
    crosses = "max" if position == "r" else "autoZero"
    return (
        f'<c:{kind}><c:axId val="{axis_id}"/>'
        '<c:scaling><c:orientation val="minMax"/></c:scaling>'
        f'<c:delete val="0"/><c:axPos val="{position}"/>'
        f'{_CHART_GRIDLINES if gridlines else ""}{_chart_title_xml(title)}'
        f'<c:tickLblPos val="nextTo"/>{_CHART_LABEL_FONT}'
        f'<c:crossAx val="{cross_id}"/><c:crosses val="{crosses}"/>{tail}</c:{kind}>'
    )


def _chart_xml(spec: ChartSpec, worksheet: Worksheet, worksheets: Mapping[str, Worksheet]) -> str:
    kind: _ChartKind = "line"
    if isinstance(spec, BarChartSpec):
        kind = "bar"
    elif isinstance(spec, AreaChartSpec):
        kind = "area"
    elif isinstance(spec, ScatterChartSpec):
        kind = "scatter"
    series = _chart_group_xml(kind, spec.series, worksheet, worksheets)
    axes = _chart_axis_xml(
        "valAx" if kind == "scatter" else "catAx", CHART_CAT_AXIS_ID, CHART_VAL_AXIS_ID,
        "l" if kind == "bar" else "b", spec.x_title,
    ) + _chart_axis_xml(
        "valAx", CHART_VAL_AXIS_ID, CHART_CAT_AXIS_ID, "b" if kind == "bar" else "l",
        spec.y_title, gridlines=True, between=kind != "scatter",
    )
    if isinstance(spec, ComboDualAxisChartSpec):
        series += _chart_group_xml(
            "line", spec.secondary_series, worksheet, worksheets,
            value_axis=CHART_SECONDARY_VAL_AXIS_ID, start=len(spec.series),
        )
        axes += _chart_axis_xml(
            "valAx", CHART_SECONDARY_VAL_AXIS_ID, CHART_CAT_AXIS_ID, "r", spec.secondary_y_title,
            between=True,
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<c:chartSpace xmlns:c="{NS_CHART}" xmlns:a="{NS_DRAWING_MAIN}">'
        '<c:lang val="en-US"/><c:roundedCorners val="0"/>'
        f'<c:chart>{_chart_title_xml(spec.title)}<c:autoTitleDeleted val="0"/>'
        f'<c:plotArea><c:layout/>{series}{axes}</c:plotArea>'
        f'<c:legend><c:legendPos val="b"/><c:overlay val="0"/>{_CHART_LABEL_FONT}</c:legend>'
        '<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart></c:chartSpace>'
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
        f'<sheet name="{_xml_attr(ws.title)}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, ws in enumerate(sheets, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL_DOC}">'
        '<bookViews><workbookView/></bookViews>'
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


def _styles_xml(lang: Literal["en", "zh"]) -> str:
    num_fmts = "".join(
        f'<numFmt numFmtId="{idx}" formatCode="{_xml_attr(code)}"/>'
        for idx, (code, _) in _NUM_FORMATS.items()
    )
    font_name = "Microsoft YaHei UI" if lang == "zh" else "Calibri"
    dxfs = "".join(
        f'<dxf><font><b/><color rgb="FF{fg}"/></font>'
        f'<fill><patternFill patternType="solid"><fgColor rgb="FF{bg}"/></patternFill></fill></dxf>'
        for fg, bg in _DXF_COLORS
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<styleSheet xmlns="{NS_MAIN}">'
        f'<numFmts count="{len(_NUM_FORMATS)}">{num_fmts}</numFmts>'
        '<fonts count="10">'
        f'<font><sz val="10"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="12"/><color rgb="FFFFFFFF"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="10"/><color rgb="FF1F4E78"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="10"/><color rgb="FF1F2937"/><name val="{font_name}"/></font>'
        f'<font><sz val="10"/><color rgb="FF1F4E78"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="10"/><color rgb="FF9C3412"/><name val="{font_name}"/></font>'
        f'<font><b/><sz val="10"/><color rgb="FF1E40AF"/><name val="{font_name}"/></font>'
        f'<font><sz val="9"/><color rgb="FF6B7280"/><name val="{font_name}"/></font>'
        '<font><sz val="10"/><name val="Consolas"/></font>'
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
        '<cellXfs count="37">'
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
        '<xf numFmtId="0" fontId="9" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
        "</cellXfs>"
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        f'<dxfs count="{len(_DXF_COLORS)}">{dxfs}</dxfs>'
        "</styleSheet>"
    )
