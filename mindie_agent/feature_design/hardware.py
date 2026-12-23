# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Certified per-die service envelopes. FLOP and MAC are distinct units."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import cache, lru_cache
from math import ceil, floor, lcm
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast, get_args

from mindie_agent.contracts.ascend_identity import resolve_ascend_sku

from .calibration import CalibrationOverlay, OverlaySource, resolve_overlay

Compute = Literal[
    "bf16",
    "fp16",
    "fp32",
    "hf32",
    "int8",
    "int4",
    "fp8_e4m3",
    "fp8_e5m2",
    "hifloat8",
    "mxfp8",
    "mxfp4",
]
MODES: tuple[Compute, ...] = get_args(Compute)
WIDTH = (16, 16, 32, 32, 8, 4, 8, 8, 8, 8, 4)
_DATA = Path(__file__).resolve().parents[1] / "sim" / "_data"
Rates = tuple[int, ...]


class _Table(TypedDict):
    file: str
    sku: str
    compatible_skus: list[str]
    sha256: str
    calibrated: bool


class _Device(TypedDict):
    memory_bytes: int
    compute_units: int
    resource_units: dict[str, int]
    compute_peaks: dict[str, float]


class _Metric(TypedDict):
    bound_kind: str
    certified_upper_capacity: Decimal
    p05: NotRequired[Decimal]
    p50: NotRequired[Decimal]
    p95: NotRequired[Decimal]
    p99: NotRequired[Decimal]
    cv_pct: NotRequired[Decimal]
    n_samples: NotRequired[int]


class _Mode(TypedDict):
    cube_k: int
    tile_m: int
    tile_n: int
    status: str
    cube_only_rate: _Metric


class _Diagnostic(TypedDict):
    status: str


class _ModeCoverage(TypedDict):
    unsupported_modes: list[Compute]


class _MeasuredMode(TypedDict):
    metrics: dict[str, _Metric]
    status: NotRequired[str]


class _SortMode(TypedDict):
    status: str
    sort_elems_per_s_per_aiv: _Metric


class _DiagnosticBand(TypedDict):
    band: _Metric
    diagnostic: _Diagnostic


class _Parameters(TypedDict):
    indexed_update_diagnostic: NotRequired[_DiagnosticBand]
    hccl_duplex_diagnostics: NotRequired[dict[str, _DiagnosticBand]]
    legacy_pinned_startup_wall_ns: NotRequired[dict[str, _Metric]]
    metric_diagnostics: dict[str, _Diagnostic]
    mode_coverage: _ModeCoverage


class _Primitive(TypedDict):
    status: str
    metrics: dict[str, _Metric]
    modes: NotRequired[dict[str, _Mode | _MeasuredMode | _SortMode]]
    parameters: _Parameters


class _Manifest(TypedDict):
    schema_version: str
    tables: dict[str, _Table]


class _Primitives(TypedDict):
    sku: str
    primitives: dict[str, _Primitive]


@dataclass(frozen=True, slots=True)
class Lane:
    mode: Compute
    cube_k: int
    ops_per_s: int
    status: str

    @property
    def code(self) -> int:
        return MODES.index(self.mode)


@dataclass(frozen=True, slots=True)
class Envelope:
    sku: str
    family: str
    sha256: str
    calibrated: bool
    hbm_bytes: int
    aic: int
    aiv: int
    lanes: tuple[Lane, ...]
    unsupported_modes: tuple[Compute, ...]
    hbm_bytes_per_s: int
    fabric_bytes_per_s: int
    ingress_bytes_per_s: int
    egress_bytes_per_s: int
    collective_round_ns: int
    vector_alu_per_s: int
    vector_sfu_per_s: int
    vector_reduce_per_s: int
    vector_cast_bytes_per_s: int
    mte1_a: int
    mte1_b: int
    mte2_aic: int
    mte2_aiv: int
    mte3: int
    fixpipe: int
    fixpipe_in: int


def _upper(metric: _Metric, count: int) -> int:
    if metric["bound_kind"] != "rate_upper" or metric["certified_upper_capacity"] <= 0:
        raise ValueError("missing positive certified rate upper bound")
    # The published profile represents integer ops/s. Preserve decimal evidence separately.
    return round(Fraction(metric["certified_upper_capacity"]) * count)


@cache
def _manifest() -> _Manifest:
    data: _Manifest = json.loads((_DATA / "primitives/manifest.json").read_bytes())
    if data["schema_version"] != "mindie-l0-primitives/1":
        raise ValueError("unknown primitive manifest")
    return data


@cache
def _verified(sku: str) -> tuple[str, _Table, _Primitives]:
    tables = _manifest()["tables"]
    names = [s for s in tables if s.partition("_")[0] == sku]
    if len(names) == 1:
        sku = names[0]
    elif len(names) > 1:
        # A family name may select only the default declared by the shared SKU registry.
        resolved = resolve_ascend_sku(sku)
        if resolved is not None and resolved[0] in names:
            sku = resolved[0]
    matches = [t for t in tables.values() if sku in t["compatible_skus"]]
    if len(matches) != 1:
        raise ValueError(f"expected an unambiguous primitive SKU, got {sku!r}")
    table = matches[0]
    path = _DATA / "primitives" / table["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != table["sha256"]:
        raise ValueError(f"primitive digest mismatch for {sku}")
    data: _Primitives = json.loads(raw, parse_float=Decimal)
    if data["sku"] != table["sku"]:
        raise ValueError("manifest and primitive SKU disagree")
    return sku, table, data


@cache
def envelope(sku: str) -> Envelope:
    """Use a compatible table only with its own device profile and core counts."""
    sku, table, data = _verified(sku)
    profiles: dict[str, dict[str, _Device]] = json.loads(
        (_DATA / "profiles/ascend.json").read_bytes()
    )
    d = profiles[sku]["device"]
    aic, aiv = d["compute_units"], d["resource_units"]["vector"]
    p = data["primitives"]
    cube = p["P06_mmad"]
    lanes = []
    cube_modes = cast(dict[Compute, _Mode], cube["modes"])
    for key, row in cube_modes.items():
        rate = _upper(row["cube_only_rate"], aic)
        if (
            key not in MODES
            or (row["tile_m"], row["tile_n"]) != (16, 16)
            or row["cube_k"] < 1
            or round(d["compute_peaks"][key]) != rate
        ):
            raise ValueError(f"contradictory Cube geometry or rate for {sku} {key}")
        lanes.append(Lane(key, row["cube_k"], rate, row["status"]))
    reject = tuple(cube["parameters"]["mode_coverage"]["unsupported_modes"])
    if set(cube_modes).intersection(reject) or set(cube_modes).union(reject) != set(MODES):
        raise ValueError(f"incomplete or inconsistent mode coverage for {sku}")

    def rate_of(primitive: str, metric: str, n: int = 1) -> int:
        return _upper(p[primitive]["metrics"][metric], n)

    startup = p["P18_hccl_collective_band"]["metrics"]["startup_ns"]
    if startup["bound_kind"] != "latency_lower":
        raise ValueError("P18 needs a latency floor")
    return Envelope(
        sku,
        table["file"].split("_")[1],
        table["sha256"],
        table["calibrated"],
        d["memory_bytes"],
        aic,
        aiv,
        tuple(lanes),
        reject,
        rate_of("P01_datacopy", "hbm_read_bytes_per_s"),
        rate_of("P18_hccl_collective_band", "link_bytes_per_s"),
        rate_of("P20_host_dma_sync", "host_h2d_bytes_per_s"),
        rate_of("P20_host_dma_sync", "host_d2h_bytes_per_s"),
        int(startup["certified_upper_capacity"]),
        rate_of("P07_vec_alu", "vec_alu_ops_per_s_per_aiv", aiv),
        rate_of("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", aiv),
        rate_of("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", aiv),
        rate_of("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv", aiv),
        rate_of("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic", aic),
        rate_of("P02_load_data", "l1_to_l0b_bytes_per_s_per_aic", aic),
        rate_of("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", aic),
        rate_of("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", aiv),
        rate_of("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", aiv),
        rate_of("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", aic),
        rate_of("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic", aic),
    )


@dataclass(frozen=True, slots=True)
class Hardware:
    devices: int
    hbm_bytes: int = 0
    mac_per_s: int = 0
    hbm_bytes_per_s: int = 0
    fabric_bytes_per_s: int | None = None
    ingress_bytes_per_s: int | None = None
    host_bytes: int | None = None
    collective_round_ns: int | None = None
    sku: str = ""
    vector_cast_bytes_per_s: int = 0
    egress_bytes_per_s: int = 0
    mte1_bytes_per_s: int = 0
    mte2_bytes_per_s: int = 0
    mte3_bytes_per_s: int = 0
    fixpipe_bytes_per_s: int = 0
    cube_ops_per_s: dict[str, int] = field(default_factory=dict, hash=False)
    lanes: tuple[Lane, ...] = field(init=False, default=())
    unsupported_modes: tuple[Compute, ...] = field(init=False, default=())
    tick_rate: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        ports = (
            self.egress_bytes_per_s,
            self.mte1_bytes_per_s,
            self.mte2_bytes_per_s,
            self.mte3_bytes_per_s,
            self.fixpipe_bytes_per_s,
        )
        if min(ports) < 0:
            raise ValueError("negative transport rate")
        if self.sku:
            e = envelope(self.sku)
            object.__setattr__(
                self, "egress_bytes_per_s", self.egress_bytes_per_s or e.egress_bytes_per_s
            )
            object.__setattr__(self, "mte1_bytes_per_s", self.mte1_bytes_per_s or e.mte1_b)
            object.__setattr__(self, "mte2_bytes_per_s", self.mte2_bytes_per_s or e.mte2_aic)
            object.__setattr__(self, "mte3_bytes_per_s", self.mte3_bytes_per_s or e.mte3)
            object.__setattr__(self, "fixpipe_bytes_per_s", self.fixpipe_bytes_per_s or e.fixpipe)
            object.__setattr__(self, "sku", e.sku)
            object.__setattr__(self, "hbm_bytes", self.hbm_bytes or e.hbm_bytes)
            object.__setattr__(self, "hbm_bytes_per_s", self.hbm_bytes_per_s or e.hbm_bytes_per_s)
            object.__setattr__(
                self,
                "vector_cast_bytes_per_s",
                self.vector_cast_bytes_per_s or e.vector_cast_bytes_per_s,
            )
            if self.fabric_bytes_per_s is None:
                object.__setattr__(self, "fabric_bytes_per_s", e.fabric_bytes_per_s)
            if self.ingress_bytes_per_s is None:
                object.__setattr__(self, "ingress_bytes_per_s", e.ingress_bytes_per_s)
            if self.collective_round_ns is None:
                object.__setattr__(self, "collective_round_ns", e.collective_round_ns)
            overrides = {
                ("fp8_e4m3" if k == "fp8" else k): v for k, v in self.cube_ops_per_s.items()
            }
            if len(overrides) != len(self.cube_ops_per_s):
                raise ValueError("duplicate alias for Cube rate")
            if self.mac_per_s:
                if "bf16" in overrides and overrides["bf16"] != self.mac_per_s * 2:
                    raise ValueError("contradictory BF16 FLOP/s and MAC/s")
                overrides["bf16"] = self.mac_per_s * 2
            if set(overrides) - {x.mode for x in e.lanes} or any(
                type(v) is not int or v <= 0 for v in overrides.values()
            ):
                raise ValueError("invalid or unsupported Cube rate override")
            lanes = tuple(
                Lane(x.mode, x.cube_k, overrides.get(x.mode, x.ops_per_s), x.status)
                for x in e.lanes
            )
            object.__setattr__(self, "lanes", lanes)
            object.__setattr__(self, "unsupported_modes", e.unsupported_modes)
            object.__setattr__(self, "cube_ops_per_s", {x.mode: x.ops_per_s for x in lanes})
            object.__setattr__(self, "mac_per_s", self.cube_ops_per_s["bf16"] // 2)
            object.__setattr__(self, "tick_rate", lcm(*self.cube_ops_per_s.values()))
        elif self.cube_ops_per_s or self.vector_cast_bytes_per_s or any(ports):
            raise ValueError("per-mode overrides require an SKU")
        if min(self.devices, self.hbm_bytes, self.mac_per_s, self.hbm_bytes_per_s) < 1:
            raise ValueError("devices, HBM, compute and memory bandwidth must be positive")
        if (
            any(
                x is not None and x <= 0
                for x in (self.fabric_bytes_per_s, self.ingress_bytes_per_s)
            )
            or self.vector_cast_bytes_per_s < 0
        ):
            raise ValueError("omit unknown bandwidth, otherwise supply a positive rate")
        if any(x is not None and x < 0 for x in (self.host_bytes, self.collective_round_ns)):
            raise ValueError("host capacity and round latency must be nonnegative")

    @property
    def supported_modes(self) -> tuple[Compute, ...]:
        return tuple(x.mode for x in self.lanes)

    @property
    def rates(self) -> Rates:
        """P06 modes time-share one Cube. A common denominator avoids per-term rounding."""
        r = (
            max(self.cube_ops_per_s.values(), default=2 * self.mac_per_s) // 2,
            self.hbm_bytes_per_s,
            self.fabric_bytes_per_s or 0,
            self.ingress_bytes_per_s or 0,
            self.collective_round_ns or 0,
        )
        if not self.sku:
            return (*r, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        e = envelope(self.sku)
        return (
            *r,
            self.tick_rate,
            self.vector_cast_bytes_per_s,
            self.mte1_bytes_per_s,
            self.mte2_bytes_per_s,
            self.mte3_bytes_per_s,
            self.fixpipe_bytes_per_s,
            self.egress_bytes_per_s,
            e.mte1_a,
            e.mte2_aiv,
            e.fixpipe_in,
        )

    def report(self) -> dict[str, object]:
        out = asdict(self)
        out["lanes"] = [asdict(x) for x in self.lanes]
        out["supported_modes"] = list(self.supported_modes)
        out["unsupported_modes"] = list(self.unsupported_modes)
        if self.sku:
            e = envelope(self.sku)
            out["certified"] = asdict(e) | {
                "lanes": [asdict(x) for x in e.lanes],
                "unsupported_modes": list(e.unsupported_modes),
            }
            defaults = {
                "hbm_bytes": e.hbm_bytes,
                "hbm_bytes_per_s": e.hbm_bytes_per_s,
                "fabric_bytes_per_s": e.fabric_bytes_per_s,
                "collective_round_ns": e.collective_round_ns,
                "ingress_bytes_per_s": e.ingress_bytes_per_s,
                "egress_bytes_per_s": e.egress_bytes_per_s,
                "vector_cast_bytes_per_s": e.vector_cast_bytes_per_s,
                "mte1_bytes_per_s": e.mte1_b,
                "mte2_bytes_per_s": e.mte2_aic,
                "mte3_bytes_per_s": e.mte3,
                "fixpipe_bytes_per_s": e.fixpipe,
            }
            out["counterfactual"] = {k: out[k] for k, v in defaults.items() if out[k] != v}
            out["overrides"] = {
                x.mode: self.cube_ops_per_s[x.mode]
                for x in e.lanes
                if x.ops_per_s != self.cube_ops_per_s[x.mode]
            }
        return out


Quantile = Literal["p05", "p50", "p95", "p99"]
FabricScope = Literal["table", "d2d_intra_node", "d2d_intra_package"]
RateQuantile = Literal["p05", "p50"]
LatencyQuantile = Literal["p50", "p95", "p99"]
QUANTILES: tuple[Quantile, ...] = get_args(Quantile)


def _ratio(x: Fraction) -> list[int]:
    return [x.numerator, x.denominator]


@dataclass(frozen=True, slots=True)
class PrimitiveMetric:
    """A sealed scalar or an explicitly incomplete observation, before die scaling."""

    primitive: str
    metric: str
    status: str
    latency: bool
    capacity: Fraction
    quantiles: tuple[tuple[Quantile, Fraction], ...]
    cv_pct: Fraction | None
    n_samples: int

    @property
    def key(self) -> str:
        return self.primitive[:3] + "." + self.metric

    @property
    def complete(self) -> bool:
        return (
            self.status == "calibrated"
            and len(self.quantiles) == 4
            and self.cv_pct is not None
            and self.n_samples > 0
        )

    def report(self) -> dict[str, object]:
        return {
            "primitive": self.primitive,
            "metric": self.metric,
            "status": self.status,
            "bound_kind": "latency_lower" if self.latency else "rate_upper",
            "certified_upper_capacity": _ratio(self.capacity),
            **{name: _ratio(value) for name, value in self.quantiles},
            "n_samples": self.n_samples,
            "cv_pct": _ratio(self.cv_pct) if self.cv_pct is not None else None,
            "complete": self.complete,
        }


def _observation(primitive: str, name: str, metric: _Metric, status: str) -> PrimitiveMetric:
    if metric["bound_kind"] not in ("latency_lower", "rate_upper"):
        raise ValueError(f"invalid bound kind for {primitive}.{name}")
    points = tuple((k, Fraction(metric[k])) for k in QUANTILES if k in metric)
    values = [v for _, v in points]
    cv = Fraction(metric["cv_pct"]) if "cv_pct" in metric else None
    n = metric.get("n_samples", 0)
    if (
        values != sorted(values)
        or any(x < 0 for x in values)
        or (cv is not None and cv < 0)
        or type(n) is not int
        or n < 0
    ):
        raise ValueError(f"invalid distribution for {primitive}.{name}")
    return PrimitiveMetric(
        primitive,
        name,
        status,
        metric["bound_kind"] == "latency_lower",
        Fraction(metric["certified_upper_capacity"]),
        points,
        cv,
        n,
    )


@cache
def _base_metrics(sku: str) -> tuple[PrimitiveMetric, ...]:
    """All scalar bands, including mode-specific data, diagnostics and p50-only rows."""
    _, _, data = _verified(sku)
    metrics = []
    for primitive, item in data["primitives"].items():
        for name, raw in item["metrics"].items():
            status = item["parameters"]["metric_diagnostics"][name]["status"]
            if item["status"] == "unsupported":
                status = "unsupported"
            metrics.append(_observation(primitive, name, raw, status))
        params = item["parameters"]
        if "indexed_update_diagnostic" in params:
            update = params["indexed_update_diagnostic"]
            metrics.append(
                _observation(
                    primitive,
                    "indexed_update_bytes_per_s",
                    update["band"],
                    update["diagnostic"]["status"],
                )
            )
        for key, diagnostic in params.get("hccl_duplex_diagnostics", {}).items():
            metrics.append(
                _observation(primitive, key, diagnostic["band"], diagnostic["diagnostic"]["status"])
            )
        for direction, band in params.get("legacy_pinned_startup_wall_ns", {}).items():
            metrics.append(
                _observation(
                    primitive, "legacy_pinned_" + direction + "_startup_wall_ns", band, "calibrated"
                )
            )
        for mode, payload in item.get("modes", {}).items():
            if primitive == "P06_mmad":
                lane = cast(_Mode, payload)
                metrics.append(
                    _observation(primitive, mode, lane["cube_only_rate"], lane["status"])
                )
            elif primitive.startswith("P10_"):
                sort = cast(_SortMode, payload)
                name = "sort_elems_per_s_per_aiv"
                metrics.append(
                    _observation(
                        primitive,
                        mode + "." + name,
                        sort["sort_elems_per_s_per_aiv"],
                        sort["status"],
                    )
                )
            else:
                measured = cast(_MeasuredMode, payload)
                for name, raw in measured["metrics"].items():
                    state = measured.get("status", "observation_only")
                    if "p05" not in raw and state == "calibrated":
                        state = "unsealed"
                    metrics.append(_observation(primitive, mode + "." + name, raw, state))
                # An explicit intra-node link measurement does not imply an intra-node
                # startup distribution. Only the certified zero floor can be reused.
                if primitive.startswith("P18_") and "startup_ns" not in measured["metrics"]:
                    timing = item["metrics"]["startup_ns"]
                    floor_only: _Metric = {
                        "certified_upper_capacity": timing["certified_upper_capacity"],
                        "bound_kind": timing["bound_kind"],
                    }
                    metrics.append(
                        _observation(primitive, mode + ".startup_ns", floor_only, "unmeasured")
                    )
    if len({x.key for x in metrics}) != len(metrics):
        raise ValueError("duplicate primitive metric")
    return tuple(metrics)


def _filled(sku: str, overlay: CalibrationOverlay | None) -> tuple[PrimitiveMetric, ...]:
    original = _base_metrics(sku)
    if not overlay:
        return original
    by_key = {m.key: m for m in overlay.supplements}
    return tuple(by_key.get(m.key, m) for m in original)


def primitive_metrics(sku: str, *, overlay: OverlaySource = "auto") -> tuple[PrimitiveMetric, ...]:
    """Resolve discovery outside the table cache so new captures are immediately visible."""
    canonical = envelope(sku).sku
    return _filled(canonical, resolve_overlay(canonical, overlay))


@dataclass(frozen=True, slots=True)
class ServiceBand:
    name: str
    source: PrimitiveMetric
    scale: int
    optimistic: int
    median: int | None
    conservative: int | None

    def report(self) -> dict[str, object]:
        return {
            "name": self.name,
            "scale": self.scale,
            "source": self.source.report(),
            "optimistic": self.optimistic,
            "median": self.median,
            "conservative": self.conservative,
        }


@dataclass(frozen=True, slots=True)
class QuantileEnvelope:
    sku: str
    sha256: str
    rate_quantile: RateQuantile
    latency_quantile: LatencyQuantile
    fabric_scope: FabricScope
    lanes: tuple[ServiceBand, ...]
    calibration: CalibrationOverlay | None = None

    @property
    def uncalibrated_lanes(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.lanes if b.conservative is None)

    def report(self) -> dict[str, object]:
        return {
            "sku": self.sku,
            "sha256": self.sha256,
            "rate_quantile": self.rate_quantile,
            "latency_quantile": self.latency_quantile,
            "fabric_scope": self.fabric_scope,
            "lanes": [b.report() for b in self.lanes],
            "active_cast_aivs": next(b.scale for b in self.lanes if b.name == "cast"),
            "uncalibrated_lanes": list(self.uncalibrated_lanes),
            **({"calibration": self.calibration.report()} if self.calibration else {}),
        }


def quantile_envelope(
    sku: str,
    rate_quantile: RateQuantile = "p05",
    latency_quantile: LatencyQuantile = "p95",
    *,
    active_cast_aivs: int | None = None,
    fabric_scope: FabricScope = "table",
    overlay: OverlaySource = "auto",
) -> QuantileEnvelope:
    canonical = envelope(sku).sku
    return _quantiles(
        canonical,
        rate_quantile,
        latency_quantile,
        active_cast_aivs,
        fabric_scope,
        resolve_overlay(canonical, overlay),
    )


@lru_cache(maxsize=64)
def _quantiles(
    sku: str,
    rate_quantile: RateQuantile,
    latency_quantile: LatencyQuantile,
    active_cast_aivs: int | None,
    fabric_scope: FabricScope,
    calibration: CalibrationOverlay | None,
) -> QuantileEnvelope:
    if rate_quantile not in get_args(RateQuantile) or latency_quantile not in get_args(
        LatencyQuantile
    ):
        raise ValueError("choose a lower rate quantile and an upper latency quantile")
    e = envelope(sku)
    entries = {x.key: x for x in _filled(e.sku, calibration)}
    if fabric_scope not in get_args(FabricScope):
        raise ValueError("unknown fabric_scope")
    fabric_key = "P18." if fabric_scope == "table" else "P18." + fabric_scope + "."
    if not all(fabric_key + k in entries for k in ("link_bytes_per_s", "startup_ns")):
        raise ValueError(f"no {fabric_scope} P18 mode on {e.sku}")
    count = e.aiv if active_cast_aivs is None else active_cast_aivs
    if type(count) is not int or not 1 <= count <= e.aiv:
        raise ValueError("active_cast_aivs must lie within the physical AIV count")

    def band(name: str, key: str, scale: int = 1) -> ServiceBand:
        m = entries[key]
        peak = floor(m.capacity) if m.latency else round(m.capacity * scale)
        if not m.latency and peak <= 0:
            raise ValueError(f"nonpositive throughput for {key}")
        if not m.complete:
            return ServiceBand(name, m, scale, peak, None, None)
        points = dict(m.quantiles)
        if m.latency:
            mid, tail = ceil(points["p50"]), ceil(points[latency_quantile])
            ordered = peak <= mid <= tail
        else:
            mid, tail = floor(points["p50"] * scale), floor(points[rate_quantile] * scale)
            ordered = 0 < tail <= mid <= peak
        if not ordered:
            raise ValueError(f"inconsistent service quantiles for {key}")
        return ServiceBand(name, m, scale, peak, mid, tail)

    lanes = (
        band("hbm", "P01.hbm_read_bytes_per_s"),
        band("fabric", fabric_key + "link_bytes_per_s"),
        band("ingress", "P20.host_h2d_bytes_per_s"),
        band("egress", "P20.host_d2h_bytes_per_s"),
        band("cast", "P09.cast_bytes_per_s_per_aiv", count),
        band("mte1_b", "P02.l1_to_l0b_bytes_per_s_per_aic", e.aic),
        band("mte2_aic", "P01.mte2_aic_hit_bytes_per_s_per_core", e.aic),
        band("mte3", "P04.mte3_store_bytes_per_s_per_aiv", e.aiv),
        band("fixpipe", "P03.fixpipe_out_bytes_per_s_per_aic", e.aic),
        band("mte1_a", "P02.l1_to_l0a_bytes_per_s_per_aic", e.aic),
        band("mte2_aiv", "P01.mte2_aiv_hit_bytes_per_s_per_core", e.aiv),
        band("fixpipe_in", "P03.fixpipe_in_bytes_per_s_per_aic", e.aic),
        band("startup_ns", fabric_key + "startup_ns"),
        band("pipe_m_barrier_ns", "P06.pipe_m_barrier_ns"),
        band("eager_d2h_sync_ns", "P20.eager_d2h_sync_ns"),
        *(band("cube." + lane.mode, "P06." + lane.mode, e.aic) for lane in e.lanes),
        band("vector_alu", "P07.vec_alu_ops_per_s_per_aiv", e.aiv),
        band("vector_sfu", "P08.vec_sfu_ops_per_s_per_aiv", e.aiv),
        band("vector_reduce", "P09.vec_reduce_ops_per_s_per_aiv", e.aiv),
    )
    return QuantileEnvelope(
        e.sku, e.sha256, rate_quantile, latency_quantile, fabric_scope, lanes, calibration
    )


def baseline(table: QuantileEnvelope) -> QuantileEnvelope:
    if table.calibration is None:
        return table
    cast_count = next(lane.scale for lane in table.lanes if lane.name == "cast")
    return _quantiles(
        table.sku, table.rate_quantile, table.latency_quantile, cast_count, table.fabric_scope, None
    )
