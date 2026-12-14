# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lexical codecs for Ascend npu-smi tables and key/value reports."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Literal

from .ascend_identity import ChipFamily, detect_chip_family, normalize_soc_name
from .ascend_topology import card_chip_to_phy_id
from .errors import CodecError

_BUS_ID_RE = re.compile(r"^[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]$")
_USAGE_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_METRIC_TOKEN_RE = re.compile(r"[^\s/]+\s*/\s*[^\s/]+|\S+")
_METRIC_HDR_RE = re.compile(r"(?<=\))\s+|\s{2,}")
_FLOAT_RE = re.compile(r"^\d+(?:\.\d+)?$")
_INT_RE = re.compile(r"^\d+$")


def parse_npu_smi_driver_version(text: str) -> str | None:
    """Return the running driver from a single banner, independently of the utility version."""
    lines = (line.strip(" |\t") for line in text.splitlines())
    banners = [line for line in lines if re.match(r"npu-smi\s", line, re.I)]
    if len(banners) != 1:
        return None
    if re.fullmatch(r"npu-smi\s+[^\s|]+\s+Version:\s*[^\s|]+", banners[0], re.I) is None:
        return None
    release = banners[0].rsplit(maxsplit=1)[-1]
    return None if release.casefold() in {"unknown", "n/a", "-"} else release


def _split_metric_header(c: str) -> list[str]:
    s = c.strip().lower()
    return [t for t in _METRIC_HDR_RE.split(s) if t] if s else []


@dataclass(frozen=True, slots=True)
class _CardHeader:
    npu_id: int
    soc_name: str
    health: str
    power_w: float | None
    temp_c: int | None


@dataclass(frozen=True, slots=True)
class SmiDeviceObservation:
    npu_id: int
    chip_id: int
    phy_id: int
    soc_name: str
    health: str
    temp_c: int | None
    power_w: float | None
    aicore_util_pct: int | None
    hbm_used_mb: int | None
    hbm_total_mb: int | None
    has_explicit_phy_id: bool
    memory_counter_error: Literal["counter_not_declared", "counter_unavailable"] | None = None


@dataclass(frozen=True, slots=True)
class SmiProcessObservation:
    npu_id: int
    chip_id: int
    phy_id: int | None
    pid: int
    process_name: str
    memory_mb: int
    container_pid: int | None = None


@dataclass(frozen=True, slots=True)
class SmiInfo:
    devices: tuple[SmiDeviceObservation, ...]
    processes: tuple[SmiProcessObservation, ...]


def _parse_optional_float(token: str) -> float | None:
    cleaned = token.strip()
    if _FLOAT_RE.fullmatch(cleaned):
        value = float(cleaned)
        if math.isfinite(value):
            return value
    return None


def _parse_optional_int(token: str) -> int | None:
    cleaned = token.strip()
    if _INT_RE.match(cleaned):
        return int(cleaned)
    return None


def _split_pipe_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return []
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_bus_id_or_na(cell: str) -> bool:
    token = cell.strip().split()[0] if cell.strip() else ""
    return bool(_BUS_ID_RE.match(token)) or token.upper() in ("NA", "N/A")


def _try_parse_card_row1(cells: list[str], *, split_cols: bool) -> _CardHeader | None:
    if len(cells) < 3:
        return None
    if split_cols:
        if not _INT_RE.fullmatch(cells[0]) or not cells[1]:
            return None
        cells = [" ".join(cells[:2]), cells[2], " ".join(cells[3:])]
    col0_tokens = cells[0].split()
    if len(col0_tokens) < 2 or not _INT_RE.match(col0_tokens[0]):
        return None
    # Distinguish Row1 from Row2
    if _BUS_ID_RE.match(cells[1].strip()):
        return None
    if _INT_RE.match(col0_tokens[1]):
        return None
    npu_id = int(col0_tokens[0])
    soc_name = normalize_soc_name(" ".join(col0_tokens[1:]))
    health = cells[1].strip() or "Unknown"
    col2_tokens = cells[2].split()
    power_w = _parse_optional_float(col2_tokens[0]) if len(col2_tokens) >= 1 else None
    temp_c = _parse_optional_int(col2_tokens[1]) if len(col2_tokens) >= 2 else None
    return _CardHeader(
        npu_id=npu_id,
        soc_name=soc_name,
        health=health,
        power_w=power_w,
        temp_c=temp_c,
    )


def _device_metrics(
    cells: list[str], header: list[list[str]], *, npu_id: int, chip_id: int,
) -> dict[str, str]:
    path = f"$.devices[{npu_id}].chips[{chip_id}].metrics"
    if len(cells) != len(header):
        raise CodecError(path, "smi_metric_columns_unmapped")
    metrics = {}
    for col_idx, columns in enumerate(header):
        cell = cells[col_idx]
        values: list[str] = _METRIC_TOKEN_RE.findall(cell)
        if not values and len(columns) == 1:
            values = [""]
        elif (columns and columns[0].startswith(("aicore", "npu util"))
              and len(values) == len(columns) - 1
              and values and _USAGE_PAIR_RE.fullmatch(values[0])):
            values.insert(0, "")
        if len(columns) != len(values):
            raise CodecError(path, "smi_metric_columns_unmapped")
        for val_idx, name in enumerate(columns):
            value = values[val_idx]
            if name in metrics:
                raise CodecError(path, "smi_duplicate_metric_column")
            metrics[name] = value
    return metrics


def _try_parse_device_row2(
    cells: list[str],
    card: _CardHeader,
    *,
    split_cols: bool,
    single_col_a5: bool,
    metric_header: list[list[str]],
) -> SmiDeviceObservation | None:
    chip_id, phy_id = 0, card.npu_id
    explicit_phy = False
    if split_cols:
        if len(cells) < 3 or any(cells[:2]) or not _is_bus_id_or_na(cells[2]):
            return None
        metric_cells = cells[3:] if metric_header else []
    elif _BUS_ID_RE.fullmatch(cells[0]) or (single_col_a5 and _is_bus_id_or_na(cells[0])):
        metric_cells = cells[1:]
    elif len(cells) >= 2 and _is_bus_id_or_na(cells[1]):
        ids = cells[0].split()
        if ids:
            if len(ids) > 2 or not all(_INT_RE.fullmatch(token) for token in ids):
                return None
            chip_id = int(ids[0])
            if len(ids) == 2:
                phy_id = int(ids[1])
                explicit_phy = True
        metric_cells = cells[2:]
    else:
        return None

    metrics = _device_metrics(metric_cells, metric_header, npu_id=card.npu_id, chip_id=chip_id)
    aicore = _parse_optional_int(metrics.get("aicore(%)", metrics.get("npu util(%)", "")))
    counter = "memory-usage(mb)" if detect_chip_family(card.soc_name) == "310P" else "hbm-usage(mb)"
    hbm_used, hbm_total = None, None
    error: Literal["counter_not_declared", "counter_unavailable"] | None = "counter_not_declared"
    if counter in metrics:
        error = "counter_unavailable"
        if match := _USAGE_PAIR_RE.fullmatch(metrics[counter]):
            used, total = int(match[1]), int(match[2])
            if 0 <= used <= total and total > 0:
                hbm_used, hbm_total, error = used, total, None
    return SmiDeviceObservation(
        card.npu_id, chip_id, phy_id, card.soc_name, card.health, card.temp_c,
        card.power_w, aicore, hbm_used, hbm_total, explicit_phy, error,
    )


def _try_parse_process_row(
    cells: list[str],
    *,
    has_chip_col: bool,
    has_phy_col: bool,
) -> SmiProcessObservation | None:
    if not cells:
        return None
    joined_lower = " ".join(cells).lower()
    if "no running processes" in joined_lower:
        return None

    if len(cells) >= 4:
        col0 = cells[0].split()
        if not col0 or not _INT_RE.match(col0[0]):
            return None
        npu_id, chip_id, phy_id = int(col0[0]), 0, None
        if has_phy_col and len(col0) >= 3 and _INT_RE.match(col0[1]) and _INT_RE.match(col0[2]):
            chip_id, phy_id = int(col0[1]), int(col0[2])
        elif has_chip_col and len(col0) >= 2 and _INT_RE.match(col0[1]):
            chip_id = int(col0[1])
        pid = _parse_optional_int(cells[1])
        name_idx, mem_idx = 2, 3
    elif len(cells) == 3:
        col0 = cells[0].split()
        if len(col0) < 2 or not (_INT_RE.match(col0[0]) and _INT_RE.match(col0[1])):
            return None
        npu_id, chip_id, phy_id, pid = int(col0[0]), 0, None, int(col0[1])
        name_idx, mem_idx = 1, 2
    else:
        return None
    if pid is None:
        return None
    mem_tok = cells[mem_idx].split()
    container_pid = _parse_optional_int(cells[4]) if len(cells) >= 5 else None
    return SmiProcessObservation(
        npu_id, chip_id, phy_id, pid, cells[name_idx].strip() or "unknown",
        (_parse_optional_int(mem_tok[0]) if mem_tok else 0) or 0,
        container_pid,
    )


def parse_npu_smi_info(text: str) -> SmiInfo:
    """Decode npu-smi info device and process tables."""
    state = "scan_header"
    split_cols = False
    single_col_a5 = False
    metric_header: list[list[str]] = []
    proc_has_chip = False
    proc_has_phy = False
    current_card: _CardHeader | None = None

    raw_devices: list[SmiDeviceObservation] = []
    raw_procs: list[SmiProcessObservation] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            lower = stripped.lower()
            if "process id" in lower or ("pid" in lower and "process name" in lower):
                state = "scan_proc_header"
                proc_has_chip = "chip" in lower
                proc_has_phy = "phy-id" in lower
                current_card = None
                continue

            cells = _split_pipe_cells(stripped)
            if state == "scan_header":
                if split_cols:
                    if len(cells) >= 3 and cells[:2] == ["", ""] and cells[2].lower() in ("", "bus-id"):
                        metric_header = [_split_metric_header(cell) for cell in cells[3:]]
                elif [cell.lower().strip() for cell in cells[:3]] == ["npu id", "name", "health"]:
                    split_cols = True
                elif "bus-id" in lower and ("aicore" in lower or "npu util" in lower or "hbm-usage" in lower or "memory-usage" in lower):
                    single_col_a5 = bool(cells and "bus-id" in cells[0].lower())
                    metric_header = [_split_metric_header(cell) for cell in cells[1 if single_col_a5 else 2:]]
                continue

            if state == "parse_devices":
                row1 = _try_parse_card_row1(cells, split_cols=split_cols)
                if row1 is not None:
                    current_card = row1
                    continue
                if current_card is not None:
                    row2 = _try_parse_device_row2(
                        cells,
                        current_card,
                        split_cols=split_cols,
                        single_col_a5=single_col_a5,
                        metric_header=metric_header,
                    )
                    if row2 is not None:
                        raw_devices.append(row2)
                        continue
            elif state == "parse_procs":
                proc = _try_parse_process_row(
                    cells,
                    has_chip_col=proc_has_chip,
                    has_phy_col=proc_has_phy,
                )
                if proc is not None:
                    raw_procs.append(proc)
                continue

        elif stripped.startswith("+==="):
            if state == "scan_header":
                state = "parse_devices"
            elif state == "scan_proc_header":
                state = "parse_procs"

    chips = Counter(device.npu_id for device in raw_devices)
    devices = []
    for device in raw_devices:
        family = detect_chip_family(
            device.soc_name,
            has_dual_die=chips[device.npu_id] > 1 or device.has_explicit_phy_id,
        )
        phy_id = device.phy_id
        if not device.has_explicit_phy_id and family == "A3" and device.chip_id < 2:
            phy_id = card_chip_to_phy_id(device.npu_id, device.chip_id)
        devices.append(
            replace(
                device,
                phy_id=phy_id,
                soc_name=normalize_soc_name(device.soc_name, hbm_mb=device.hbm_total_mb),
            )
        )
    return SmiInfo(tuple(devices), tuple(raw_procs))


@dataclass(frozen=True, slots=True)
class SmiUsageObservation:
    chip_id: int | None
    hbm_capacity_mb: int | None
    hbm_used_mb: int | None
    hbm_usage_pct: int | None
    memory_capacity_mb: int | None
    memory_used_mb: int | None
    memory_usage_pct: int | None


@dataclass(frozen=True, slots=True)
class SmiMappingObservation:
    npu_id: int
    chip_id: int
    phy_id: int


_TOPOLOGY_LINKS = frozenset(
    {"X", "SYS", "PHB", "PIX", "PXB", "HCCS", "HCCS_SW", "SIO", "NA", "UB", "NODE", "PCI"}
)
_TOPOLOGY_ROW = re.compile(r"(NPU|Phy-ID)([0-9]+)", re.I)


@dataclass(frozen=True, slots=True)
class SmiTopologyRow:
    id_kind: Literal["NPU", "Phy-ID"]
    device_id: int
    links: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SmiCommonObservation:
    chip_id: int | None
    current_freq_mhz: float | None
    configured_freq_mhz: float | None
    aicore_usage_pct: float | None
    power_w: float | None
    hbm_capacity_mb: int | None


def _chip_fields(text: str) -> list[tuple[int | None, list[tuple[str, str]]]]:
    fields: list[tuple[str, str]] = []
    sections: list[tuple[int | None, list[tuple[str, str]]]] = []
    chip_id = None
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            key, sep, val = line.partition("=")
        if not sep:
            continue
        key = " ".join(key.casefold().split())
        val = val.strip()
        if key == "chip id":
            if fields or chip_id is not None:
                sections.append((chip_id, fields))
            chip_id = _parse_optional_int(val)
            if chip_id is None:
                raise CodecError("$.chip_id", "smi_invalid_chip_id")
            fields = []
        else:
            fields.append((key, val))
    if fields or chip_id is not None:
        sections.append((chip_id, fields))
    return sections


def parse_npu_smi_usages(text: str) -> tuple[SmiUsageObservation, ...]:
    """Decode npu-smi -t usages counters."""
    keys = (
        "hbm capacity",
        "hbm used",
        "hbm usage rate",
        "memory capacity",
        "memory used",
        "memory usage rate",
    )
    observations = []
    for chip_id, fields in _chip_fields(text):
        metrics: dict[str, int | None] = {}
        for key, value in fields:
            name = key.partition("(")[0].strip()
            if name not in keys:
                continue
            if name in metrics:
                raise CodecError(f"$.usages.{name}", "smi_duplicate_usage_counter")
            tokens = value.split()
            metrics[name] = _parse_optional_int(tokens[0]) if tokens else None
        if metrics or chip_id is not None:
            observations.append(SmiUsageObservation(chip_id, *(metrics.get(key) for key in keys)))
    return tuple(observations)


def parse_hbm_usages_output(
    text: str, *, chip_family: ChipFamily = "unknown"
) -> dict[int, tuple[int, int] | None]:
    """Project per-chip memory pairs (None for incomplete counters)."""
    observations = parse_npu_smi_usages(text)
    scoped = any(row.chip_id is not None for row in observations)
    result: dict[int, tuple[int, int] | None] = {}
    for row in observations:
        if row.chip_id is None and (scoped or chip_family == "A3"):
            continue
        chip_id = 0 if row.chip_id is None else row.chip_id
        if chip_id in result:
            raise CodecError(f"$.usages[{chip_id}]", "smi_duplicate_chip_id")
        total, used, pct = row.hbm_capacity_mb, row.hbm_used_mb, row.hbm_usage_pct
        if chip_family == "310P":
            total, used, pct = row.memory_capacity_mb, row.memory_used_mb, row.memory_usage_pct
        result[chip_id] = None
        if total is None or total <= 0:
            continue
        if used is not None and 0 <= used <= total:
            result[chip_id] = used, total
        elif pct is not None and 0 <= pct <= 100:
            result[chip_id] = round(total * (pct / 100)), total
    return result


def parse_npu_smi_topology(text: str) -> tuple[SmiTopologyRow, ...]:
    """Decode npu-smi topo matrix rows."""
    rows = []
    for line in text.splitlines():
        cells = line.strip().strip("|").replace("|", " ").split()
        if len(cells) < 2 or (match := _TOPOLOGY_ROW.fullmatch(cells[0])) is None:
            continue
        links = tuple(cell.upper() for cell in cells[1:])
        if links[0] in _TOPOLOGY_LINKS:
            label: str = match.group(1)
            identifier: str = match.group(2)
            rows.append(
                SmiTopologyRow(
                    "NPU" if label.upper() == "NPU" else "Phy-ID", int(identifier), links
                )
            )
    return tuple(rows)


def parse_npu_smi_mapping(text: str) -> tuple[SmiMappingObservation, ...]:
    """Decode npu-smi info -m mapping rows across A2/A3/310P and A5 (with Slot ID)."""
    chip_col = 1
    phy_col = 3
    rows = []
    for line in text.splitlines():
        norm = " ".join(line.strip().strip("|").replace("|", " ").lower().split())
        if norm.startswith("npu id "):
            has_slot = " slot id " in f" {norm} "
            has_logic = " chip logic id " in f" {norm} "
            if has_slot and not has_logic:
                chip_col, phy_col = 2, 3
            elif has_slot and has_logic:
                chip_col, phy_col = 2, 4
            else:
                chip_col, phy_col = 1, 3
            continue
        cols = line.strip().strip("|").replace("|", " ").split()
        if len(cols) > phy_col and all(_INT_RE.fullmatch(cols[i]) for i in (0, chip_col, phy_col)):
            rows.append(SmiMappingObservation(int(cols[0]), int(cols[chip_col]), int(cols[phy_col])))
    return tuple(rows)


def parse_npu_smi_common(text: str) -> tuple[SmiCommonObservation, ...]:
    """Decode npu-smi -t common telemetry."""
    observations = []
    for chip_id, fields in _chip_fields(text):
        metrics: dict[str, float] = {}
        repeated: set[str] = set()
        for key, value in fields:
            if (
                not (tokens := value.split())
                or (number := _parse_optional_float(tokens[0])) is None
            ):
                continue
            name = key.partition("(")[0].strip().replace("_", " ")
            if name in metrics:
                repeated.add(name)
            metrics[name] = number
        for name in repeated:
            del metrics[name]
        current = next(
            (
                metrics[k]
                for k in ("aicore cur freq", "aicore curfreq", "aicore current freq")
                if k in metrics
            ),
            None,
        )
        configured = metrics.get("aicore freq")
        usage = metrics.get("aicore usage rate")
        power = metrics.get("power", metrics.get("power draw"))
        hbm = metrics.get("hbm capacity")
        if any(value is not None for value in (current, configured, usage, power, hbm)):
            observations.append(
                SmiCommonObservation(
                    chip_id,
                    current,
                    configured,
                    usage,
                    power,
                    int(hbm) if hbm is not None else None,
                )
            )
    return tuple(observations)
