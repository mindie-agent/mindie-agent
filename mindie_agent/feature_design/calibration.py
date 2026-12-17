# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict, immutable empirical overlays. The certified table owns every physical bound."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from .hardware import PrimitiveMetric

SCHEMA = "mindie-calibration-overlay/1"
GATHER = "P21_strided_sparse_gather_hbm"
CONTENTION = "P22_multistream_pipe_contention"
SEGMENTS = "P23_hccl_message_size_regime"
RAGGED = "P24_grouped_matmul_ragged_dispatch"
_UNITS = {
    GATHER: "bytes_per_s",
    CONTENTION: "slowdown_per_mille",
    SEGMENTS: "ns_and_bytes_per_s",
    RAGGED: "ns",
}
_DIRECTORY = Path(__file__).parent / "_data" / "calibration_overlays"
Record = dict[str, object]
Pair = tuple[int, int]


def _object(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate overlay key: {k}")
        result[k] = v
    return result


def _constant(name: str) -> object:
    raise ValueError(f"non-finite calibration number: {name}")


def _record(x: object, label: str) -> Record:
    if not isinstance(x, dict):
        raise ValueError(f"expected {label} object")
    return cast(Record, x)


def _fields(x: Record, required: str, optional: str = "") -> None:
    keys = set(required.split())
    if missing := keys - x.keys():
        raise ValueError(f"missing calibration fields: {sorted(missing)}")
    if extra := x.keys() - keys - set(optional.split()):
        raise ValueError(f"unknown calibration fields: {sorted(extra)}")


def _text(x: Record, key: str) -> str:
    v = x[key]
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"expected nonempty {key}")
    return v


def _count(x: Record, key: str) -> int:
    v = x[key]
    if type(v) is not int or v < 1:
        raise ValueError(f"expected positive integer {key}")
    return v


def _number(x: Record, key: str, *, positive: bool = False) -> Fraction:
    v = x[key]
    if type(v) is not int and not isinstance(v, Decimal):
        raise ValueError(f"expected numeric {key}")
    if isinstance(v, Decimal) and (not v.is_finite() or abs(v.adjusted()) > 308):
        raise ValueError(f"invalid decimal {key}")
    if v < 0 or (positive and v == 0):
        raise ValueError(f"invalid {key}")
    return Fraction(v)


def _ordered(x: Record, keys: str, *, positive: bool = False) -> tuple[Fraction, ...]:
    values = tuple(_number(x, k, positive=positive) for k in keys.split())
    if values != tuple(sorted(values)):
        raise ValueError(f"unordered calibration quantiles: {keys}")
    return values


def _provenance(x: Record) -> None:
    stamp = _text(x, "captured_utc")
    if "T" not in stamp or datetime.fromisoformat(stamp).utcoffset() != timedelta(0):
        raise ValueError("captured_utc must be a UTC timestamp")
    p = _record(x["provenance"], "provenance")
    _fields(
        p,
        "host_alias container cann_version torch_npu_version device_count_leased "
        "lease_receipt_sha256 raw_samples_sha256",
    )
    for key in ("host_alias", "container", "cann_version", "torch_npu_version"):
        _text(p, key)
    for key in ("lease_receipt_sha256", "raw_samples_sha256"):
        if not re.fullmatch(r"[0-9a-fA-F]{64}", _text(p, key)):
            raise ValueError(f"invalid {key}")
    _count(p, "device_count_leased")


def _unit(m: PrimitiveMetric) -> str:
    name = m.metric
    if name.endswith("_cycles"):
        return "cycles"
    if name in ("l2_effective_fraction", "hbm_rw_alpha"):
        return "dimensionless"
    if name.endswith("_ns"):
        return "ns"
    for unit in ("bytes_per_s", "instructions_per_s", "elems_per_s"):
        if unit in name:
            return unit
    return "ops_per_s"


def _supplement(m: PrimitiveMetric, x: Record) -> PrimitiveMetric:
    from .hardware import QUANTILES

    _fields(x, "bound_kind unit n_samples p05 p50 p95 p99 trimmed_mean cv_pct", "notes")
    if (
        m.status == "unsupported"
        or x["bound_kind"] != ("latency_lower" if m.latency else "rate_upper")
        or x["unit"] != _unit(m)
    ):
        raise ValueError(f"invalid service kind or unit for {m.key}")
    if "notes" in x and not isinstance(x["notes"], str):
        raise ValueError("invalid calibration notes")
    _number(x, "trimmed_mean")
    points = _ordered(x, "p05 p50 p95 p99", positive=not m.latency)
    if (m.latency and points[0] < m.capacity) or (
        not m.latency and (points[0] < 1 or points[1] > m.capacity)
    ):
        raise ValueError(f"quantiles violate physical capacity: {m.key}")
    return replace(
        m,
        status="calibrated",
        quantiles=tuple(zip(QUANTILES, points, strict=True)),
        cv_pct=_number(x, "cv_pct"),
        n_samples=_count(x, "n_samples"),
    )


@dataclass(frozen=True, slots=True)
class Gather:
    row_bytes: int
    selected_rows: int
    pool_rows: int
    retention: Pair
    stride_bytes: int


@dataclass(frozen=True, slots=True)
class Contention:
    pipes: tuple[str, ...]
    shape_tag: str
    solo_ns: int
    slowdown: Pair


@dataclass(frozen=True, slots=True)
class Segment:
    collective: str
    ranks: int
    message_bytes: int
    rates: Pair
    startup: Pair
    scope: str
    peers: str
    # Whole-call times already include the launch. Keep them separate
    # from a producer that provides an independent startup and payload rate.
    inclusive_ns: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Dispatch:
    groups: int
    tokens: int
    extra: Pair
    dtype: str
    rows: tuple[int, ...]
    shape: tuple[int, ...]


def _gather(x: Record, baseline: Fraction) -> Gather:
    _fields(
        x,
        "row_bytes selected_rows pool_rows n_samples p05 p50 p95 p99 "
        "retention_per_mille_p05 retention_per_mille_p50 cv_pct",
        "stride_bytes",
    )
    low, mid, _, _ = _ordered(x, "p05 p50 p95 p99", positive=True)
    a, b = (_count(x, "retention_per_mille_" + q) for q in ("p05", "p50"))
    selected, pool = _count(x, "selected_rows"), _count(x, "pool_rows")
    width = _count(x, "row_bytes")
    stride = _count(x, "stride_bytes") if "stride_bytes" in x else 0
    if stride:
        # A paired stride run reports percentiles of sample-wise ratios.
        # The ratio of the two marginal percentiles need not equal either.
        if stride % width or (selected - 1) * stride + width > pool * width:
            raise ValueError("invalid P21 stride")
    elif any(abs(r - v * 1000 / baseline) >= 1 for r, v in ((a, low), (b, mid))):
        raise ValueError("inconsistent P21 retention")
    if not a <= b <= 1000 or selected > pool:
        raise ValueError("invalid P21 row geometry or retention")
    return Gather(width, selected, pool, (b, a), stride)


def _contention(x: Record) -> Contention:
    _fields(
        x,
        "concurrent_pipes shape_tag n_samples solo_max_ns_p50 solo_sum_ns_p50 "
        "concurrent_wall_ns_p05 concurrent_wall_ns_p50 concurrent_wall_ns_p95 "
        "slowdown_vs_max_per_mille_p50 slowdown_vs_max_per_mille_p95 cv_pct",
    )
    pipes = x["concurrent_pipes"]
    if (
        not isinstance(pipes, list)
        or len(pipes) < 2
        or any(not isinstance(v, str) or v not in ("cube", "vector", "copy", "hccl") for v in pipes)
    ):
        raise ValueError("invalid P22 concurrent pipes")
    solo, _ = _ordered(x, "solo_max_ns_p50 solo_sum_ns_p50", positive=True)
    _ordered(
        x, "concurrent_wall_ns_p05 concurrent_wall_ns_p50 concurrent_wall_ns_p95", positive=True
    )
    a, b = (_count(x, "slowdown_vs_max_per_mille_" + k) for k in ("p50", "p95"))
    if not 1000 <= a <= b:
        raise ValueError("invalid P22 slowdown")
    return Contention(tuple(sorted(pipes)), _text(x, "shape_tag"), ceil(solo), (a, b))


_PROFILE = "n_samples p05 p50 p95 p99 cv_pct"
_LINKS = {"SIO": "d2d_intra_package", "HCCS_SW": "d2d_intra_node", "SIO+HCCS_SW": "d2d_intra_node"}


def _segment(x: Record, leased: int) -> Segment:
    scope, peers = "table", ""
    if "collective" in x:
        _fields(
            x,
            "collective ranks message_bytes n_samples bytes_per_s_p05 bytes_per_s_p50 "
            "startup_ns_p50 startup_ns_p95 cv_pct",
        )
        kind, ranks = _text(x, "collective"), _count(x, "ranks")
        a, b = _ordered(x, "bytes_per_s_p05 bytes_per_s_p50", positive=True)
        c, d = _ordered(x, "startup_ns_p50 startup_ns_p95")
        rates, startup = (floor(b), floor(a)), (ceil(c), ceil(d))
        inclusive = (0, 0, 0)
    else:
        # The compact two-rank AllReduce export and the multi-link
        # export both report ns for one whole collective.
        labels = " op ranks" if "op" in x else ""
        links = " peers link" if "link" in x else ""
        _fields(x, _PROFILE + " message_bytes bytes_per_s_p50" + labels + links)
        if not labels and (leased != 2 or links):
            raise ValueError("compact P23 requires two leased ranks")
        kind, ranks = (_text(x, "op"), _count(x, "ranks")) if labels else ("all_reduce", 2)
        if links:
            peers, link = _text(x, "peers"), _text(x, "link")
            if (
                link not in _LINKS
                or not peers.isascii()
                or not peers.isdigit()
                or len(set(peers)) != len(peers)
                or len(peers) != ranks
            ):
                raise ValueError("invalid P23 link or peers")
            scope = _LINKS[link]
        _, mid, high, last = _ordered(x, "p05 p50 p95 p99", positive=True)
        size = _count(x, "message_bytes")
        median = floor(_number(x, "bytes_per_s_p50", positive=True))
        rates = median, min(median, floor(size * 10**9 / high))
        startup = (0, 0)
        inclusive = ceil(mid), ceil(high), ceil(last)
    if kind not in ("all_reduce", "all_to_all", "reduce_scatter", "all_gather"):
        raise ValueError("unknown P23 collective")
    if not 2 <= ranks <= leased or rates[1] < 1:
        raise ValueError("invalid P23 group or rate")
    return Segment(kind, ranks, _count(x, "message_bytes"), rates, startup, scope, peers, inclusive)


def _dims(x: Record, key: str) -> tuple[int, ...]:
    values = x[key]
    if (
        not isinstance(values, list)
        or not values
        or any(type(n) is not int or n <= 0 for n in values)
    ):
        raise ValueError(f"invalid dimensions for {key}")
    return tuple(values)


def _dispatch(x: Record) -> Dispatch:
    from .hardware import MODES

    if "total_tokens" in x:
        _fields(x, "groups total_tokens n_samples extra_ns_p50 extra_ns_p95 cv_pct")
        a, b = _ordered(x, "extra_ns_p50 extra_ns_p95")
        groups = _count(x, "groups")
        if groups < 2:
            raise ValueError("P24 requires at least two groups")
        return Dispatch(groups, _count(x, "total_tokens"), (ceil(a), ceil(b)), "", (), ())
    labels = " dtype mnk group_rows" if "dtype" in x else " groups rows"
    _fields(x, _PROFILE + " uniform_ns_p50 slowdown_per_mille_p50 slowdown_per_mille_p95" + labels)
    if "dtype" in x:
        dtype = _text(x, "dtype")
        shape = _dims(x, "mnk")
        rows = _dims(x, "group_rows")
        if dtype not in MODES or len(shape) != 3 or shape[0] != sum(rows):
            raise ValueError("inconsistent P24 shape or dtype")
    else:
        # A repeating pair describes alternating large and small groups.
        groups, pair = _count(x, "groups"), _dims(x, "rows")
        if len(pair) != 2 or groups % 2 or groups > 65536:
            raise ValueError("invalid P24 alternating rows")
        rows = pair * (groups // 2)
        dtype, shape = "", ()
    _, mid, high, _ = _ordered(x, "p05 p50 p95 p99", positive=True)
    uniform = _number(x, "uniform_ns_p50", positive=True)
    m, t = (_count(x, "slowdown_per_mille_" + q) for q in ("p50", "p95"))
    if len(set(rows)) < 2 or not 1000 <= m <= t:
        raise ValueError("invalid P24 dispatch geometry or slowdown")
    # Charge only excess above the matched uniform run. The base ledger
    # already accounts for the multiplications, traffic and tile counts.
    extra = max(0, ceil(mid - uniform)), max(0, ceil(high - uniform))
    return Dispatch(len(rows), sum(rows), extra, dtype, rows, shape)


@dataclass(frozen=True, slots=True)
class CalibrationOverlay:
    """The original bytes preserve provenance and every decimal, including unused measurements."""

    sku: str
    raw: bytes
    supplements: tuple[PrimitiveMetric, ...]
    scoped_startups: tuple[PrimitiveMetric, ...]
    gathers: tuple[Gather, ...]
    contentions: tuple[Contention, ...]
    segments: tuple[Segment, ...]
    dispatches: tuple[Dispatch, ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    def report(self) -> Record:
        return {
            "schema": SCHEMA,
            "sha256": self.sha256,
            "source_json": self.raw.decode("utf-8"),
            "supplemented": [m.key for m in self.supplements],
        }


OverlaySource = Path | CalibrationOverlay | Literal["auto", "base"]


@lru_cache(maxsize=32)
def parse_calibration_overlay(raw: bytes) -> CalibrationOverlay:
    from .hardware import _base_metrics, envelope

    x = _record(
        json.loads(
            raw.decode("utf-8"),
            parse_float=Decimal,
            parse_constant=_constant,
            object_pairs_hook=_object,
        ),
        "overlay",
    )
    _fields(x, "schema sku captured_utc provenance", "supplemental_metrics coupled_primitives")
    sku = _text(x, "sku")
    if x["schema"] != SCHEMA or envelope(sku).sku != sku:
        raise ValueError("invalid calibration schema or noncanonical SKU")
    _provenance(x)
    metrics = {(m.primitive, m.metric): m for m in _base_metrics(sku)}
    leased = _count(_record(x["provenance"], "provenance"), "device_count_leased")
    supplements = []
    scoped_startups = []
    for primitive, block in _record(x.get("supplemental_metrics", {}), "supplements").items():
        if not any(p == primitive for p, _ in metrics):
            raise ValueError(f"unknown supplemental primitive: {primitive}")
        for name, data in _record(block, primitive).items():
            scoped = re.fullmatch(
                r"(d2d_intra_node|d2d_intra_package)\.ranks([1-9][0-9]*)\.startup_ns", name
            )
            if scoped and primitive == "P18_hccl_collective_band":
                base_name = scoped[1] + ".startup_ns"
                if (primitive, base_name) not in metrics or not 2 <= int(scoped[2]) <= leased:
                    raise ValueError("invalid scoped P18 startup")
                # This observation has a narrower scope than the base lane.
                # It cannot close or overwrite that lane for other group sizes.
                scoped_startups.append(
                    _supplement(
                        replace(metrics[primitive, base_name], metric=name), _record(data, name)
                    )
                )
                continue
            if (primitive, name) not in metrics:
                raise ValueError(f"unknown supplemental metric: {primitive}.{name}")
            base = metrics[primitive, name]
            result = _supplement(base, _record(data, name))
            if not base.complete:
                supplements.append(result)
    gathers, contentions, segments, dispatches = [], [], [], []
    for key, block in _record(x.get("coupled_primitives", {}), "coupled primitives").items():
        item = _record(block, key)
        _fields(item, "unit regimes", "baseline_contiguous_p50" if key == GATHER else "")
        rows = item["regimes"]
        if key not in _UNITS or item["unit"] != _UNITS[key] or not isinstance(rows, list):
            raise ValueError(f"invalid coupled primitive or unit: {key}")
        if key == GATHER and (rows or "baseline_contiguous_p50" in item):
            if "baseline_contiguous_p50" not in item:
                raise ValueError("missing contiguous baseline")
            baseline = _number(item, "baseline_contiguous_p50", positive=True)
        seen: set[tuple[object, ...]] = set()
        for row in rows:
            r = _record(row, key)
            if not {"cv_pct", "n_samples"} <= r.keys():
                raise ValueError(f"missing distribution evidence for {key}")
            _number(r, "cv_pct")
            _count(r, "n_samples")
            identity: tuple[object, ...]
            if key == GATHER:
                g = _gather(r, baseline)
                identity = g.row_bytes, g.selected_rows, g.pool_rows, g.stride_bytes
                gathers.append(g)
            elif key == CONTENTION:
                c = _contention(r)
                identity = c.pipes, c.shape_tag
                contentions.append(c)
            elif key == SEGMENTS:
                s = _segment(r, leased)
                identity = s.collective, s.ranks, s.message_bytes, s.scope, s.peers
                segments.append(s)
            else:
                d = _dispatch(r)
                identity = d.groups, d.tokens, d.dtype, d.rows, d.shape
                dispatches.append(d)
            if identity in seen:
                raise ValueError(f"duplicate regime for {key}")
            seen.add(identity)
    return CalibrationOverlay(
        sku,
        raw,
        tuple(supplements),
        tuple(scoped_startups),
        tuple(gathers),
        tuple(contentions),
        tuple(segments),
        tuple(dispatches),
    )


def load_calibration_overlay(path: Path) -> CalibrationOverlay:
    return parse_calibration_overlay(path.read_bytes())


def discover_calibration_overlays(directory: Path = _DIRECTORY) -> dict[str, CalibrationOverlay]:
    result: dict[str, CalibrationOverlay] = {}
    for path in sorted(directory.glob("*.json")):
        overlay = load_calibration_overlay(path)
        if overlay.sku in result:
            raise ValueError(f"duplicate calibration SKU: {overlay.sku}")
        result[overlay.sku] = overlay
    return result


def resolve_overlay(sku: str, source: OverlaySource) -> CalibrationOverlay | None:
    if source == "base":
        return None
    if source == "auto":
        return discover_calibration_overlays().get(sku)
    overlay = load_calibration_overlay(source) if isinstance(source, Path) else source
    if not isinstance(overlay, CalibrationOverlay) or overlay.sku != sku:
        raise ValueError(f"calibration SKU mismatch for {sku}")
    if isinstance(source, CalibrationOverlay) and overlay != parse_calibration_overlay(overlay.raw):
        raise ValueError("inconsistent parsed calibration evidence")
    return overlay


def replay_overlay(hardware: Record) -> CalibrationOverlay | None:
    if "calibration" not in hardware:
        return None
    evidence = _record(hardware["calibration"], "calibration")
    overlay = parse_calibration_overlay(_text(evidence, "source_json").encode())
    if overlay.sku != hardware["sku"] or overlay.report() != evidence:
        raise ValueError("calibration evidence mismatch")
    return overlay
