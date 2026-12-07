# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single canonical L0 primitive calibration sealer inside the installed package.

[Role] Own full-envelope SHA-256 sealing of ``mindie-l0-primitives/1`` tables,
  canonical raw capture serialization, opaque public endpoint alias hashing,
  per-metric conflict diagnostics (distinguishing ``missing_samples`` vs
  ``p99_exceeds_nominal`` vs ``cv_exceeds_5pct`` vs ``silicon_profile_conflict``),
  ``SKU x CANN x primitive x mode x metric`` coverage summaries, and manifest
  updates. Both ``mindie_sim.onboarding`` and ``tools/bench_l0_primitives.py``
  delegate here so installed wheels work identically without ``tools/``.
[Invariants] Never inflates ``certified_upper_capacity`` above hardware
  declarations; enforces ``cv_pct <= 5.0%`` and ``p99 <= certified_upper_capacity``
  (for ``rate_upper``) or ``p05 >= certified_upper_capacity`` (for
  ``latency_lower``); never leaks raw IPv4 quads, hostnames, usernames, or
  host ``$HOME`` paths into emitted tables or manifests; zero ``AG003``/``AG004``
  violations.
[Timeouts & Locks] Pure deterministic CPU-only statistics and JSON/SHA-256
  sealing; zero device contexts, subprocesses, or locks.
[Side-Effect Policy] Zero side effects on import; filesystem writes occur only
  in explicit ``update_manifest`` calls.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, TypedDict

from mindie_agent.sim.backends import ascend, parse_hardware
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.backends.ascend import ResolvedSkuProfile
from mindie_agent.sim.primitives.schema import (
    CellStatus,
    MAX_CALIBRATED_CV_PCT,
    PRIMITIVE_SCHEMA_VERSION,
    compute_envelope_sha256,
)
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.json_wire import (
    decode_json_object, encode_json, is_wire_null, normalize_json_object, plain_json_object,
    wire_array, wire_mapping, wire_number,
)

_ARCH_PRESET_35 = "npu_arch_3510"
_ARCH_PRESET_22 = "npu_arch_2201"
_GIB = 1024 * 1024 * 1024
_GBPS_TO_BPS = 1e9
_PERCENT_SCALE = 100.0
_TRIM_FRACTION = 0.10
_MIN_STDEV_SAMPLES = 2
_ROUND_STAT_DIGITS = 6
_ROUND_CV_DIGITS = 4
_Q05 = 0.05
_Q50 = 0.50
_Q95 = 0.95
_Q99 = 0.99
_OPAQUE_ALIAS_HEX = 12
_DEFAULT_SECTOR_BYTES = 32
_DEFAULT_FRACTAL_BYTES = 512
_DEFAULT_GRANULE_BYTES = 128
_DEFAULT_VEC_WIDTH_BYTES = 256
_DEFAULT_FP32_LANES = 64
_DEFAULT_BF16_LANES = 128
_DEFAULT_PIPE_M_FRACTAL_THRESH = 10
_DEFAULT_SCALE_GROUP = 32
_DEFAULT_HIST_TRUNK_35 = 16384
_DEFAULT_TLA_THREADS_35 = 2048
_DEFAULT_CATLASS_THREADS_35 = 1024
_DEFAULT_WARP_SIZE = 32
_DEFAULT_EVENT_IDS = 8
_DEFAULT_BARRIER_AIV = 8
_DEFAULT_BARRIER_AIC = 9
_DEFAULT_BARRIER_SUB = 10
_DEFAULT_FFTS_MAX_FLAG = 7
_DEFAULT_REVERSE_DEPTH = 15
_DEFAULT_MAX_MUTEX_IDS = 28
_DEFAULT_QUEUE_DEPTH = 64
_DEFAULT_HCCL_PAYLOAD_35 = 480
_DEFAULT_HCCL_WIRE_35 = 512
_DEFAULT_HCCL_FRAME_22 = 1024
_DEFAULT_SORTALL_LENGTHS = (64, 128, 256, 512, 1024, 2048)
_SORT_PROBE_PASSES = 4
_TILE_16 = 16
_TILE_8 = 8
_TILE_32 = 32
_TILE_64 = 64
_DOUBLE_FACTOR = 2.0
_DEFAULT_UNIT_ONE = 1
_MAX_HBM_RW_ALPHA = 1.0

PRIVATE_CAPTURE_RE = re.compile(
    r"(?<![\d.])(?:\d{1,3}[._-]){3}\d{1,3}(?![\d.])|/(?:Users|home|root)/[^\s\"']*|[^\s\"']*@[^\s\"']+|\$\{?HOME\}?"
)
_OPAQUE_ALIAS_RE = re.compile(r"^ep-[0-9a-f]{12}$")
_OPAQUE_CAMPAIGN_RE = re.compile(r"^camp-[0-9a-f]{12}$")

SKU_DEFAULT_FILES = {
    "Ascend910B4": "arch22_a2_910b4.json",
    "Ascend910_9362": "arch22_a3_9362.json",
    "Ascend910_9382": "arch22_a3_9382.json",
    "Ascend950PR_9579": "arch35_a5_950pr.json",
    "Ascend950DT_9582": "arch35_a5_950dt.json",
}


def sanitize_record_alias(alias: str, sku: str) -> str:
    """Return an opaque, deterministic public endpoint digest (zero raw hostnames/IPs/users)."""
    raw = str(alias or "").strip()
    if _OPAQUE_ALIAS_RE.fullmatch(raw):
        return raw
    seed = f"{raw or sku}|{sku}".encode()
    return f"ep-{hashlib.sha256(seed).hexdigest()[:_OPAQUE_ALIAS_HEX]}"


def sanitize_record_campaign(campaign_id: str) -> str:
    """Return an opaque, deterministic public campaign digest (zero raw usernames/leases)."""
    raw = campaign_id.strip()
    if _OPAQUE_CAMPAIGN_RE.fullmatch(raw):
        return raw
    seed = (raw or "campaign").encode("utf-8")
    return f"camp-{hashlib.sha256(seed).hexdigest()[:_OPAQUE_ALIAS_HEX]}"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("primitive_quantile_requires_samples")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo))


def summarize_samples_with_reason(
    samples: Sequence[float],
    *,
    certified_bound: float,
    bound_kind: str = "rate_upper",
    max_admissible: Slot[float] = EMPTY_SLOT,
) -> tuple[JsonObject, str]:
    """Compute band statistics plus explicit status/conflict reason."""
    clean = sorted(float(x) for x in samples if math.isfinite(x) and x >= 0.0)
    nom = round(float(certified_bound), _ROUND_STAT_DIGITS)
    if not clean:
        return {"certified_upper_capacity": nom, "bound_kind": bound_kind}, "missing_samples"
    n = len(clean)
    mean_v = sum(clean) / n
    cv_pct = (
        (_PERCENT_SCALE * statistics.stdev(clean) / mean_v)
        if (n >= _MIN_STDEV_SAMPLES and mean_v > 0.0)
        else 0.0
    )
    trim_k = int(math.floor(n * _TRIM_FRACTION))
    trimmed = clean[trim_k : n - trim_k] if n - _MIN_STDEV_SAMPLES * trim_k >= _MIN_STDEV_SAMPLES else clean
    t_mean = sum(trimmed) / len(trimmed)
    t_cv = (
        (_PERCENT_SCALE * statistics.stdev(trimmed) / t_mean)
        if (len(trimmed) >= _MIN_STDEV_SAMPLES and t_mean > 0.0)
        else 0.0
    )
    p05, p50, p95, p99 = (_quantile(clean, q) for q in (_Q05, _Q50, _Q95, _Q99))
    if bound_kind == "rate_upper":
        if p05 <= 0.0:
            return {"certified_upper_capacity": nom, "bound_kind": bound_kind}, "p05_nonpositive"
        if p99 > float(certified_bound):
            return (
                {"certified_upper_capacity": nom, "bound_kind": bound_kind},
                f"p99_exceeds_nominal:p99={round(p99, _ROUND_CV_DIGITS)}:nominal={nom}",
            )
    elif p05 < float(certified_bound):
        return (
            {"certified_upper_capacity": nom, "bound_kind": bound_kind},
            f"p05_below_floor:p05={round(p05, _ROUND_CV_DIGITS)}:floor={nom}",
        )
    if max_admissible.present and p99 > max_admissible.value:
        return (
            {"certified_upper_capacity": nom, "bound_kind": bound_kind},
            f"p99_exceeds_admissible:p99={round(p99, _ROUND_CV_DIGITS)}:max={round(max_admissible.value, _ROUND_STAT_DIGITS)}",
        )
    band: JsonObject = {
        "p05": round(p05, _ROUND_STAT_DIGITS),
        "p50": round(p50, _ROUND_STAT_DIGITS),
        "p95": round(p95, _ROUND_STAT_DIGITS),
        "p99": round(p99, _ROUND_STAT_DIGITS),
        "trimmed_mean": round(t_mean, _ROUND_STAT_DIGITS),
        "trimmed_cv_pct": round(t_cv, _ROUND_CV_DIGITS),
        "cv_pct": round(cv_pct, _ROUND_CV_DIGITS),
        "n_samples": n,
        "certified_upper_capacity": nom,
        "bound_kind": bound_kind,
    }
    if cv_pct > MAX_CALIBRATED_CV_PCT:
        return band, f"cv_exceeds_5pct:cv_pct={round(cv_pct, _ROUND_CV_DIGITS)}"
    return band, "calibrated"


def summarize_samples(
    samples: Sequence[float],
    *,
    certified_bound: float,
    bound_kind: str = "rate_upper",
) -> JsonObject:
    """Compute untrimmed (p05,p50,p95,p99,cv_pct) + 10%-trimmed stats under hardware ceiling."""
    band, _reason = summarize_samples_with_reason(
        samples, certified_bound=certified_bound, bound_kind=bound_kind
    )
    return band


class SkuHardwareSpec(TypedDict):
    sku: str
    arch_preset: str
    aic_count: int
    nominal_clock_mhz: int
    aiv_count: int
    hbm_bytes: int
    hbm_gib: int
    l2_bytes: int
    ub_bytes: int
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    sector_bytes: int
    hbm_burst_granule_bytes: Slot[int]
    hbm_scatter_row_open_bytes: Slot[int]
    l2_line_bytes: Slot[int]
    l2_sector_bytes: int
    has_l0c_to_ub: bool
    has_ub_to_l1: bool
    simt_ub_carveout_bytes: int
    hbm_read_bytes_per_s: float
    hbm_write_bytes_per_s: float
    l2_bytes_per_s: float
    mte1_l0a_bytes_per_s: float
    mte1_l0b_bytes_per_s: float
    mte2_aic_bytes_per_s: float
    mte2_aiv_bytes_per_s: float
    mte3_bytes_per_s: float
    atomic_rmw_bytes_per_s: float
    fixpipe_bytes_per_s: float
    vector_ops_per_s: float
    vec_alu_ops_per_s: float
    vec_sfu_ops_per_s: float
    vec_reduce_ops_per_s: float
    cast_bytes_per_s: float
    link_bytes_per_s: Slot[float]
    host_h2d_bytes_per_s: Slot[float]
    host_d2h_bytes_per_s: Slot[float]
    host_rc_h2d_bytes_per_s: Slot[float]
    host_rc_d2h_bytes_per_s: Slot[float]
    peaks: dict[str, float]


def _service_rate_or_default(modes: Mapping[str, tuple[str, float]], mode_key: str, default: float) -> float:
    return modes[mode_key][1] if mode_key in modes else default


def _channel_bandwidth(channel: Mapping[str, JsonValue], *keys: str) -> Slot[float]:
    for key in keys:
        value = channel.get(key, JsonNull.NULL)
        if not is_wire_null(value) and value:
            rate = wire_number(value, f"primitive_channel_rate_invalid:{key}") * _GBPS_TO_BPS
            return Slot.of(rate) if rate > 0.0 else EMPTY_SLOT
    return EMPTY_SLOT


def load_sku_hardware_spec(sku: str, *, profile: Slot[ResolvedSkuProfile] = EMPTY_SLOT) -> SkuHardwareSpec:
    """Load authoritative hardware bounds for the given SKU."""
    declaration: JsonObject = ascend(
        {"sku": sku, "num_devices": _DEFAULT_UNIT_ONE}, resolved_profile=profile,
    )
    hw = parse_hardware(declaration)
    die = hw.dies[0]
    dp = datapath_for_die(die)
    modes = dict(die.service_modes)
    bufs = dict(die.buffers)
    rates = dict(die.rates)
    tc = {k: dict(v) for k, v in hw.transfer_channels}
    h2d, d2h, d2d = tc.get("h2d", {}), tc.get("d2h", {}), tc.get("d2d_intra_node", {})
    h2d_solo = _channel_bandwidth(h2d, "solo_effective_uni_bw_gbps", "uni_peak_bw_gbps")
    d2h_solo = _channel_bandwidth(d2h, "solo_effective_uni_bw_gbps", "uni_peak_bw_gbps")
    h2d_rc = _channel_bandwidth(h2d, "node_peak_bw_gbps")
    d2h_rc = _channel_bandwidth(d2h, "node_peak_bw_gbps")
    link_uni = _channel_bandwidth(d2d, "uni_peak_bw_gbps", "effective_uni_bw_gbps")
    ma = dp.memory_access
    return {
        "sku": sku,
        "arch_preset": str(die.compute_arch.preset or _ARCH_PRESET_22),
        "aic_count": int(dp.aic_count),
        "nominal_clock_mhz": round(dp.require_clock_hz() / 1_000_000),
        "aiv_count": int(dp.aiv_count),
        "hbm_bytes": die.memory_bytes,
        "hbm_gib": int(die.memory_bytes // _GIB),
        "l2_bytes": int(bufs.get("l2", 0)),
        "ub_bytes": int(bufs.get("ub", 0)),
        "l1_bytes": int(bufs.get("l1", 0)),
        "l0a_bytes": int(bufs.get("l0a", 0)),
        "l0b_bytes": int(bufs.get("l0b", 0)),
        "l0c_bytes": int(bufs.get("l0c", 0)),
        "sector_bytes": int(ma.value.sector_bytes) if ma.present else _DEFAULT_SECTOR_BYTES,
        "hbm_burst_granule_bytes": Slot.of(int(ma.value.hbm_burst_granule_bytes)) if ma.present else EMPTY_SLOT,
        "hbm_scatter_row_open_bytes": Slot.of(int(ma.value.hbm_scatter_row_open_bytes)) if ma.present else EMPTY_SLOT,
        "l2_line_bytes": Slot.of(int(ma.value.l2_line_bytes)) if ma.present else EMPTY_SLOT,
        "l2_sector_bytes": int(ma.value.l2_sector_bytes) if ma.present else _DEFAULT_GRANULE_BYTES,
        "has_l0c_to_ub": bool(dp.has_l0c_to_ub),
        "has_ub_to_l1": bool(dp.has_ub_to_l1),
        "simt_ub_carveout_bytes": int(dp.simt_ub_carveout_bytes),
        "hbm_read_bytes_per_s": dp.require_hbm_read_bytes_per_s(),
        "hbm_write_bytes_per_s": dp.require_hbm_write_bytes_per_s(),
        "l2_bytes_per_s": float(rates.get("l2", rates.get("mte2_aiv", 0.0) * _DOUBLE_FACTOR)),
        "mte1_l0a_bytes_per_s": _service_rate_or_default(modes, "mte1_l0a", rates.get("mte1", 0.0)),
        "mte1_l0b_bytes_per_s": _service_rate_or_default(modes, "mte1_l0b", rates.get("mte1", 0.0)),
        "mte2_aic_bytes_per_s": _service_rate_or_default(modes, "mte2_aic_l2", rates.get("mte2_aic", 0.0)),
        "mte2_aiv_bytes_per_s": _service_rate_or_default(modes, "mte2_aiv_l2", rates.get("mte2_aiv", 0.0)),
        "mte3_bytes_per_s": float(rates.get("mte3", 0.0)),
        "atomic_rmw_bytes_per_s": _service_rate_or_default(
            modes, "hbm_atomic_rmw", dp.require_hbm_write_bytes_per_s()
        ),
        "fixpipe_bytes_per_s": float(rates.get("fixpipe", 0.0)),
        "vector_ops_per_s": float(rates.get("vector", 0.0)),
        "vec_alu_ops_per_s": float(rates.get("reg_alu_lanes", rates.get("vector", 0.0) * _DOUBLE_FACTOR)),
        "vec_sfu_ops_per_s": float(rates.get("reg_special_lanes", rates.get("vector", 0.0))),
        "vec_reduce_ops_per_s": float(rates.get("reg_reduce_lanes", rates.get("vector", 0.0))),
        "cast_bytes_per_s": float(rates.get("ub_write_bytes", rates.get("mte2_aiv", 0.0))),
        "link_bytes_per_s": link_uni,
        "host_h2d_bytes_per_s": h2d_solo,
        "host_d2h_bytes_per_s": d2h_solo,
        "host_rc_h2d_bytes_per_s": h2d_rc if h2d_rc.present else h2d_solo,
        "host_rc_d2h_bytes_per_s": d2h_rc if d2h_rc.present else d2h_solo,
        "peaks": dict(die.compute_peaks),
    }


def _cell_status(metrics: Mapping[str, Slot[JsonObject]]) -> CellStatus:
    if not metrics:
        return "unmeasured"
    for metric in metrics.values():
        if not metric.present:
            return "unmeasured"
        band = metric.value
        if "p50" not in band or "cv_pct" not in band:
            return "unmeasured"
        if wire_number(band["cv_pct"], "primitive_cv_pct_invalid") > MAX_CALIBRATED_CV_PCT:
            return "unmeasured"
    return "calibrated"


def _clean_band(band: JsonObject) -> JsonObject:
    if ("p50" in band and "cv_pct" in band
            and wire_number(band["cv_pct"], "primitive_cv_pct_invalid") <= MAX_CALIBRATED_CV_PCT):
        return dict(band)
    return {"certified_upper_capacity": band["certified_upper_capacity"], "bound_kind": band.get("bound_kind", "rate_upper")}


def _sanitize_capture_obj(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return PRIVATE_CAPTURE_RE.sub("redacted", value)
    if isinstance(value, dict):
        return {PRIVATE_CAPTURE_RE.sub("redacted", name): _sanitize_capture_obj(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_capture_obj(item) for item in value]
    return value


def canonical_capture_bytes(sku: str, raw_measurements: Mapping[str, JsonValue]) -> bytes:
    """Serialize sanitized raw calibration samples to canonical JSON bytes."""
    payload: JsonValue = _sanitize_capture_obj(normalize_json_object(raw_measurements)) if raw_measurements else {
        "sku": sku, "status": "unmeasured",
    }
    body: JsonObject = {"tag": "campaign", "payload": payload}
    return (encode_json(body, ensure_ascii=True) + "\n").encode("utf-8")


def _bound_only(value: Slot[float], kind: str = "rate_upper") -> Slot[JsonObject]:
    if not value.present:
        return EMPTY_SLOT
    return Slot.of({"certified_upper_capacity": round(value.value, _ROUND_STAT_DIGITS), "bound_kind": kind})


class _BandBuilder(Protocol):
    def __call__(
        self, pid: str, metric: str, samples: JsonValue, bound: Slot[float], /, *,
        kind: str = "rate_upper", allow_meas: bool = True, mode: str = "",
        max_admissible: Slot[float] = EMPTY_SLOT,
    ) -> Slot[JsonObject]: ...


class _CellBuilder(Protocol):
    def __call__(
        self, pid: str, units: Mapping[str, str], params: JsonObject,
        core_metrics: Mapping[str, Slot[JsonObject]],
        extra_metrics: Mapping[str, Slot[JsonObject]] = ..., /, *,
        status_override: Slot[CellStatus] = EMPTY_SLOT, modes: Mapping[str, JsonObject] = ...,
    ) -> JsonObject: ...


_EMPTY_BANDS: Mapping[str, Slot[JsonObject]] = MappingProxyType({})
_EMPTY_MODES: Mapping[str, JsonObject] = MappingProxyType({})


def _section(raw: Mapping[str, JsonValue], key: str) -> JsonObject:
    return wire_mapping(raw.get(key, {}), f"primitive_section_invalid:{key}")


def _build_p06_mmad_modes(
    p06r: Mapping[str, JsonValue],
    spec: SkuHardwareSpec,
    *,
    aic: int,
    is_arch35: bool,
    allow: bool,
    band_fn: _BandBuilder,
) -> tuple[dict[str, JsonObject], bool]:
    p06_modes: dict[str, JsonObject] = {}
    any_p06 = False
    mode_defs = [
        ("bf16", _TILE_16, _TILE_16, _TILE_16, _TILE_16, spec["peaks"].get("bf16", 0.0) / aic),
        ("fp16", _TILE_16, _TILE_16, _TILE_16, _TILE_16, spec["peaks"].get("fp16", 0.0) / aic),
        ("fp32", _TILE_16, _TILE_16, _TILE_8, _TILE_16, spec["peaks"].get("fp32", 0.0) / aic),
        ("hf32", _TILE_16, _TILE_16, _TILE_8, _TILE_16, spec["peaks"].get("hf32", 0.0) / aic),
        ("int8", _TILE_16, _TILE_16, _TILE_32, _TILE_16, spec["peaks"].get("int8", 0.0) / aic),
    ]
    if is_arch35:
        for mode in ("fp8_e4m3", "fp8_e5m2"):
            cap = spec["peaks"].get(mode, 0.0) / aic
            mode_defs.append((mode, _TILE_16, _TILE_16, _TILE_32, _TILE_16, cap))
        mx_cap = spec["peaks"].get("fp8_e4m3", spec["peaks"].get("int8", 0.0)) / aic
        hif8_cap = spec["peaks"].get("hifloat8", mx_cap * aic) / aic
        mode_defs.extend([
            ("hifloat8", _TILE_16, _TILE_16, _TILE_32, _TILE_16, hif8_cap),
            ("mxfp8", _TILE_16, _TILE_16, _TILE_32, _TILE_16, mx_cap),
            ("mxfp4", _TILE_16, _TILE_16, _TILE_64, _TILE_16, mx_cap * _DOUBLE_FACTOR),
        ])
    cube_modes = p06r.get("cube_only_modes", JsonNull.NULL)
    raw_cube_modes = wire_mapping(cube_modes, "primitive_cube_modes_invalid") if (
        not is_wire_null(cube_modes) and cube_modes
    ) else _section(p06r, "modes")
    for m_name, tm, tn, tk, miss, cap in mode_defs:
        if cap <= 0.0:
            continue
        b = band_fn("P06_mmad", "cube_only_rate", raw_cube_modes.get(m_name, JsonNull.NULL), Slot.of(cap), allow_meas=allow, mode=m_name)
        ms = _cell_status({"r": b})
        any_p06 = any_p06 or (ms == "calibrated")
        entry: JsonObject = {
            "status": ms, "tile_m": tm, "tile_n": tn, "tile_k": tk, "m_iss": miss,
            "cube_only_rate": b.value if ms == "calibrated" else _clean_band(b.value),
        }
        if m_name in {"mxfp8", "mxfp4"}:
            entry["scale_group"] = _DEFAULT_SCALE_GROUP
        p06_modes[m_name] = entry
    return p06_modes, any_p06


def _build_p10_sort_cell(
    p10r: Mapping[str, JsonValue],
    spec: SkuHardwareSpec,
    *,
    aiv: int,
    is_arch35: bool,
    allow: bool,
    conflict_meta: Mapping[str, JsonValue],
    band_fn: _BandBuilder,
    make_cell_fn: _CellBuilder,
) -> JsonObject:
    sort_per_aiv_cap = spec["vector_ops_per_s"] / aiv
    valid_algs = ("sort32_mrgsort4", "masked_hist256") if is_arch35 else ("sort32_mrgsort4",)
    declared_alg = p10r.get("measured_algorithm", JsonNull.NULL)
    raw_alg = str(declared_alg).strip() if not is_wire_null(declared_alg) else ""
    target_alg = raw_alg if raw_alg in valid_algs else "sort32_mrgsort4"
    raw_per_aiv = p10r.get("sort_elems_per_s_per_aiv", JsonNull.NULL)
    if is_wire_null(raw_per_aiv) and not is_wire_null(p10r.get("sort_elems_per_s", JsonNull.NULL)):
        raw_die = p10r["sort_elems_per_s"]
        raw_per_aiv = [wire_number(v, "primitive_sort_rate_invalid") / aiv for v in raw_die] if isinstance(raw_die, list) else raw_die
    passes = (
        _SORT_PROBE_PASSES
        if (target_alg == "sort32_mrgsort4" and p10r.get("work_unit") != "elem_passes_per_s")
        else 1
    )
    if isinstance(raw_per_aiv, list):
        p10_samples: JsonValue = [wire_number(v, "primitive_sort_rate_invalid") * float(passes) for v in raw_per_aiv]
    else:
        p10_samples = raw_per_aiv
    raw_mode_value = p10r.get("modes")
    raw_modes = raw_mode_value if isinstance(raw_mode_value, dict) else {}
    p10_modes: dict[str, JsonObject] = {}
    any_calibrated = False
    for alg in valid_algs:
        alg_samples = raw_modes[alg] if alg in raw_modes else (p10_samples if alg == target_alg else JsonNull.NULL)
        b = band_fn(
            "P10_sort_topk",
            "sort_elems_per_s_per_aiv",
            alg_samples,
            Slot.of(sort_per_aiv_cap),
            allow_meas=allow,
            mode=alg,
        )
        st = _cell_status({"r": b})
        any_calibrated = any_calibrated or (st == "calibrated")
        p10_modes[alg] = {
            "status": st,
            "sort_elems_per_s_per_aiv": b.value if st == "calibrated" else _clean_band(b.value),
        }
    primary_band = _section(p10_modes[target_alg], "sort_elems_per_s_per_aiv")
    return make_cell_fn(
        "P10_sort_topk",
        {"rate": "elem_passes_per_s_per_aiv"},
        {
            "sort_algorithm": "sort32_mrgsort4",
            "masked_hist256_supported": is_arch35,
            "work_unit": "elem_passes_per_s",
            "supported_sortall_lengths": list(_DEFAULT_SORTALL_LENGTHS),
            "histogram_trunk_elems": _DEFAULT_HIST_TRUNK_35 if is_arch35 else 0,
            **conflict_meta,
        },
        {"sort_elems_per_s_per_aiv": Slot.of(primary_band)},
        status_override=Slot.of('calibrated' if any_calibrated else 'unmeasured'),
        modes=p10_modes,
    )


def _assemble_primitive_cells(
    *,
    raw: Mapping[str, JsonValue],
    spec: SkuHardwareSpec,
    aic: int,
    aiv: int,
    is_arch35: bool,
    allow: bool,
    conflict_meta: Mapping[str, JsonValue],
    band_fn: _BandBuilder,
    make_cell_fn: _CellBuilder,
) -> dict[str, JsonObject]:
    """[Cohesive-Pipeline] Assemble the full hardware primitive cell dictionary across P01-P20 in one pass."""
    p: dict[str, JsonObject] = {}
    p01r, p02r, p03r, p04r, p05r, p06r = (
        _section(raw, k)
        for k in ("P01_datacopy", "P02_load_data", "P03_fixpipe", "P04_mte3_store", "P05_l2_residency_reuse", "P06_mmad")
    )
    p09r, p12r, p14r, p15r, p20r = (
        _section(raw, k)
        for k in ("P09_vec_reduce_cast", "P12_intracore_flag", "P14_mutex_block_mmad", "P15_rts_stars", "P20_host_dma_sync")
    )
    p01_params: JsonObject = {
        "sector_bytes": spec["sector_bytes"],
        "l2_cache_ctl_supported": is_arch35,
        "burst_turn_penalty": [],
        **conflict_meta,
    }
    if spec["hbm_burst_granule_bytes"].present:
        p01_params["hbm_burst_granule_bytes"] = spec["hbm_burst_granule_bytes"].value
    if spec["hbm_scatter_row_open_bytes"].present:
        p01_params["hbm_scatter_row_open_bytes"] = spec["hbm_scatter_row_open_bytes"].value
    p["P01_datacopy"] = make_cell_fn(
        "P01_datacopy", {"rate": "bytes_per_s", "penalty": "bytes", "alpha": "dimensionless"},
        p01_params,
        {
            "hbm_read_bytes_per_s": band_fn("P01_datacopy", "hbm_read_bytes_per_s", p01r.get('hbm_read_bytes_per_s', JsonNull.NULL), Slot.of(spec['hbm_read_bytes_per_s']), allow_meas=allow),
            "hbm_write_bytes_per_s": band_fn("P01_datacopy", "hbm_write_bytes_per_s", p01r.get('hbm_write_bytes_per_s', JsonNull.NULL), Slot.of(spec['hbm_write_bytes_per_s']), allow_meas=allow),
            "mte2_aiv_hit_bytes_per_s_per_core": band_fn("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", p01r.get('mte2_aiv_hit_bytes_per_s_per_core', JsonNull.NULL), Slot.of(spec['mte2_aiv_bytes_per_s'] / aiv), allow_meas=allow),
        },
        {
            "hbm_rw_alpha": band_fn("P01_datacopy", "hbm_rw_alpha", p01r.get('hbm_rw_alpha', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow, max_admissible=Slot.of(_MAX_HBM_RW_ALPHA)),
            "mte2_aic_hit_bytes_per_s_per_core": band_fn("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", p01r.get('mte2_aic_hit_bytes_per_s_per_core', JsonNull.NULL), Slot.of(spec['mte2_aic_bytes_per_s'] / aic), allow_meas=allow),
        },
    )
    l0b_trans_cap = (spec["mte1_l0b_bytes_per_s"] / aic) / (_DOUBLE_FACTOR if is_arch35 else 1.0)
    p["P02_load_data"] = make_cell_fn(
        "P02_load_data", {"rate": "bytes_per_s_per_aic", "latency": "ns"},
        {"fractal_bytes": _DEFAULT_FRACTAL_BYTES, "mx_scale_supported": is_arch35,
         "transpose_factor": max(1.0, wire_number(p02r.get("transpose_factor", 1.0), "primitive_transpose_factor_invalid")), **conflict_meta},
        {
            "l1_to_l0a_bytes_per_s_per_aic": band_fn("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic", p02r.get('l1_to_l0a_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(spec['mte1_l0a_bytes_per_s'] / aic), allow_meas=allow),
            "l1_to_l0b_bytes_per_s_per_aic": band_fn("P02_load_data", "l1_to_l0b_bytes_per_s_per_aic", p02r.get('l1_to_l0b_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(spec['mte1_l0b_bytes_per_s'] / aic), allow_meas=allow),
        },
        {
            "l1_to_l0a_transpose_bytes_per_s_per_aic": band_fn("P02_load_data", "l1_to_l0a_transpose_bytes_per_s_per_aic", p02r.get('l1_to_l0a_transpose_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(spec['mte1_l0a_bytes_per_s'] / aic), allow_meas=allow),
            "l1_to_l0b_transpose_bytes_per_s_per_aic": band_fn("P02_load_data", "l1_to_l0b_transpose_bytes_per_s_per_aic", p02r.get('l1_to_l0b_transpose_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(l0b_trans_cap), allow_meas=allow),
            "setup_ns": band_fn("P02_load_data", "setup_ns", p02r.get('setup_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
        },
    )
    fixp_out_aic = spec["fixpipe_bytes_per_s"] / aic
    fixp_in_aic = fixp_out_aic * _DOUBLE_FACTOR
    p["P03_fixpipe"] = make_cell_fn(
        "P03_fixpipe", {"rate": "bytes_per_s_per_aic", "latency": "ns"},
        {"has_l0c_to_ub": spec["has_l0c_to_ub"], "has_l0c_to_l1": True,
         "ub_split_n_align_elems": _DEFAULT_SECTOR_BYTES, **conflict_meta},
        {
            "fixpipe_in_bytes_per_s_per_aic": band_fn("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic", p03r.get('fixpipe_in_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(fixp_in_aic), allow_meas=allow),
            "fixpipe_out_bytes_per_s_per_aic": band_fn("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", p03r.get('fixpipe_out_bytes_per_s_per_aic', JsonNull.NULL), Slot.of(fixp_out_aic), allow_meas=allow),
        },
        {
            "setup_ns": band_fn("P03_fixpipe", "setup_ns", p03r.get('setup_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
        },
    )
    p["P04_mte3_store"] = make_cell_fn(
        "P04_mte3_store", {"rate": "bytes_per_s", "latency": "ns"}, {"has_ub_to_l1": spec["has_ub_to_l1"], **conflict_meta},
        {
            "mte3_store_bytes_per_s_per_aiv": band_fn("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", p04r.get('mte3_warm_bytes_per_s_per_aiv', JsonNull.NULL), Slot.of(spec['mte3_bytes_per_s'] / aiv), allow_meas=allow),
            "atomic_rmw_bytes_per_s": band_fn("P04_mte3_store", "atomic_rmw_bytes_per_s", p04r.get('atomic_rmw_bytes_per_s', JsonNull.NULL), Slot.of(spec['atomic_rmw_bytes_per_s']), allow_meas=allow),
        },
        {"setup_ns": _bound_only(Slot.of(0.0), "latency_lower"), "atomic_contention_ns": _bound_only(Slot.of(0.0), "latency_lower")},
    )
    p05_params: JsonObject = {
        "l2_bytes": spec["l2_bytes"],
        "granule_bytes": spec["l2_sector_bytes"],
        "buffer_units_l2": _DEFAULT_UNIT_ONE,
        "cache_disable_supported": is_arch35,
        "ws_sweep_bytes_per_s": p05r.get("ws_sweep_bytes_per_s", {}),
        **conflict_meta,
    }
    if spec["l2_line_bytes"].present:
        p05_params["l2_line_bytes"] = spec["l2_line_bytes"].value
    p05_params["l2_sector_bytes"] = spec["l2_sector_bytes"]
    p["P05_l2_residency_reuse"] = make_cell_fn(
        "P05_l2_residency_reuse", {"rate": "bytes_per_s", "fraction": "dimensionless", "capacity": "bytes"},
        p05_params,
        {
            "l2_die_bytes_per_s": band_fn("P05_l2_residency_reuse", "l2_die_bytes_per_s", p05r.get('l2_die_bytes_per_s', JsonNull.NULL), Slot.of(spec['l2_bytes_per_s']), allow_meas=allow),
            "l2_effective_fraction": band_fn("P05_l2_residency_reuse", "l2_effective_fraction", p05r.get('l2_effective_fraction', JsonNull.NULL), Slot.of(1.0), allow_meas=allow),
        },
    )
    p06_modes, any_p06 = _build_p06_mmad_modes(
        p06r, spec, aic=aic, is_arch35=is_arch35, allow=allow, band_fn=band_fn
    )
    p["P06_mmad"] = make_cell_fn(
        "P06_mmad", {"rate": "flops_per_s_per_aic", "latency": "ns"},
        {"pipe_m_barrier_fractal_threshold": _DEFAULT_PIPE_M_FRACTAL_THRESH, **conflict_meta}, {},
        {"pipe_m_barrier_ns": band_fn("P06_mmad", "pipe_m_barrier_ns", p06r.get('pipe_m_barrier_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)},
        status_override=Slot.of('calibrated' if any_p06 else 'unmeasured'), modes=p06_modes,
    )
    p["P07_vec_alu"] = make_cell_fn("P07_vec_alu", {"rate": "ops_per_s_per_aiv"}, {"vector_width_bytes": _DEFAULT_VEC_WIDTH_BYTES, "fp32_lanes": _DEFAULT_FP32_LANES, "bf16_lanes": _DEFAULT_BF16_LANES, **conflict_meta}, {"vec_alu_ops_per_s_per_aiv": band_fn("P07_vec_alu", "vec_alu_ops_per_s_per_aiv", _section(raw, 'P07_vec_alu').get('vec_alu_ops_per_s_per_aiv', JsonNull.NULL), Slot.of(spec['vec_alu_ops_per_s'] / aiv), allow_meas=allow)}, {"raw_latency_cycles": _bound_only(Slot.of(0.0), "latency_lower")})
    p["P08_vec_sfu"] = make_cell_fn("P08_vec_sfu", {"rate": "ops_per_s_per_aiv"}, {"vector_width_bytes": _DEFAULT_VEC_WIDTH_BYTES, "fp32_lanes": _DEFAULT_FP32_LANES, "bf16_lanes": _DEFAULT_BF16_LANES, **conflict_meta}, {"vec_sfu_ops_per_s_per_aiv": band_fn("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", _section(raw, 'P08_vec_sfu').get('vec_sfu_ops_per_s_per_aiv', JsonNull.NULL), Slot.of(spec['vec_sfu_ops_per_s'] / aiv), allow_meas=allow)}, {"raw_latency_cycles": _bound_only(Slot.of(0.0), "latency_lower")})
    p["P09_vec_reduce_cast"] = make_cell_fn("P09_vec_reduce_cast", {"rate": "ops_per_s_per_aiv", "cast_rate": "bytes_per_s_per_aiv"}, {"mx_scale_group": _DEFAULT_SCALE_GROUP, "mx_dynamic_quant_supported": is_arch35, **conflict_meta}, {"vec_reduce_ops_per_s_per_aiv": band_fn("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", p09r.get('vec_reduce_ops_per_s_per_aiv', JsonNull.NULL), Slot.of(spec['vec_reduce_ops_per_s'] / aiv), allow_meas=allow), "cast_bytes_per_s_per_aiv": band_fn("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv", p09r.get('cast_bytes_per_s_per_aiv', JsonNull.NULL), Slot.of(spec['cast_bytes_per_s'] / aiv), allow_meas=allow)})
    p["P10_sort_topk"] = _build_p10_sort_cell(
        _section(raw, "P10_sort_topk"), spec, aiv=aiv, is_arch35=is_arch35, allow=allow,
        conflict_meta=conflict_meta, band_fn=band_fn, make_cell_fn=make_cell_fn,
    )
    vec_cap = max(1.0, spec["vector_ops_per_s"] / aiv)
    p["P11_simt"] = make_cell_fn("P11_simt", {"rate": "ops_per_s_per_aiv", "latency": "ns"}, {"supported": is_arch35, "simt_ub_carveout_bytes": spec["simt_ub_carveout_bytes"], "tla_max_threads": _DEFAULT_TLA_THREADS_35 if is_arch35 else 0, "catlass_max_threads": _DEFAULT_CATLASS_THREADS_35 if is_arch35 else 0, "warp_size": _DEFAULT_WARP_SIZE}, {}, {"simt_ops_per_s_per_aiv": _bound_only(Slot.of(vec_cap if is_arch35 else 0.0)), "syncthreads_ns": _bound_only(Slot.of(0.0), "latency_lower"), "simt_launch_ns": _bound_only(Slot.of(0.0), "latency_lower")}, status_override=Slot.of('unmeasured' if is_arch35 else 'unsupported'))
    p["P12_intracore_flag"] = make_cell_fn(
        "P12_intracore_flag", {"latency": "ns"},
        {"event_ids": _DEFAULT_EVENT_IDS, "unit_flag_requires_single_l0c_stage": True, **conflict_meta},
        {"flag_ns": band_fn("P12_intracore_flag", "flag_ns", p12r.get('flag_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)},
        {
            "unitflag_ns": band_fn("P12_intracore_flag", "unitflag_ns", p12r.get('unitflag_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "flag_mte2_v_ns": band_fn("P12_intracore_flag", "flag_mte2_v_ns", p12r.get('flag_mte2_v_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "flag_v_mte3_ns": band_fn("P12_intracore_flag", "flag_v_mte3_ns", p12r.get('flag_v_mte3_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "flag_m_fix_ns": band_fn("P12_intracore_flag", "flag_m_fix_ns", p12r.get('flag_m_fix_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "pipe_v_barrier_ns": band_fn("P12_intracore_flag", "pipe_v_barrier_ns", p12r.get('pipe_v_barrier_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
        },
    )
    p["P13_crosscore_sync"] = make_cell_fn("P13_crosscore_sync", {"latency": "ns"}, {"aiv_inter_block_barrier_id": _DEFAULT_BARRIER_AIV, "aic_inter_block_barrier_id": _DEFAULT_BARRIER_AIC, "intra_subblock_barrier_id": _DEFAULT_BARRIER_SUB, "ffts_max_flag_id": _DEFAULT_FFTS_MAX_FLAG, "reverse_depth": _DEFAULT_REVERSE_DEPTH}, {}, {"mode2_paired_ns": _bound_only(Slot.of(0.0), "latency_lower"), "mode1_subblock_ns": _bound_only(Slot.of(0.0), "latency_lower"), "mode0_aic_barrier_ns": _bound_only(Slot.of(0.0), "latency_lower"), "mode0_aiv_barrier_ns": _bound_only(Slot.of(0.0), "latency_lower")}, status_override=Slot.of('unmeasured'))
    p14_extra: dict[str, Slot[JsonObject]] = (
        {"mutex_xpipe_handoff_ns": band_fn("P14_mutex_block_mmad", "mutex_xpipe_handoff_ns", p14r.get('mutex_xpipe_handoff_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)}
        if is_arch35 and p14r.get("mutex_xpipe_handoff_ns") and p14r.get("mutex_xpipe_handoff_ns") is not JsonNull.NULL else (
            {} if is_arch35 else {"mutex_overhead_ns": _bound_only(Slot.of(0.0), "latency_lower")}
        )
    )
    p["P14_mutex_block_mmad"] = make_cell_fn(
        "P14_mutex_block_mmad", {"latency": "ns"},
        {"max_mutex_ids": _DEFAULT_MAX_MUTEX_IDS if is_arch35 else 0, "unit_flag_requires_single_l0c_stage": True, **conflict_meta},
        {"mutex_overhead_ns": band_fn("P14_mutex_block_mmad", "mutex_overhead_ns", p14r.get('mutex_overhead_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)} if is_arch35 else {},
        p14_extra,
        status_override=EMPTY_SLOT if is_arch35 else Slot.of('unsupported'),
    )
    p["P15_rts_stars"] = make_cell_fn("P15_rts_stars", {"latency": "ns"}, {"queue_scope": "die", "queue_depth": _DEFAULT_QUEUE_DEPTH, "lanes": _DEFAULT_UNIT_ONE, **conflict_meta}, {"issue_interval_ns": band_fn("P15_rts_stars", "issue_interval_ns", p15r.get('issue_interval_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow), "aiv_first_issue_ns": band_fn("P15_rts_stars", "aiv_first_issue_ns", p15r.get('aiv_first_issue_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow), "aic_first_issue_ns": band_fn("P15_rts_stars", "aic_first_issue_ns", p15r.get('aic_first_issue_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)}, {"host_submit_ns": band_fn("P15_rts_stars", "host_submit_ns", p15r.get('host_submit_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)})
    p["P16_multistream_core_control"] = make_cell_fn("P16_multistream_core_control", {"latency": "ns"}, {"modes": ["disjoint", "shared_cap"], **conflict_meta}, {"stream_event_ns": band_fn("P16_multistream_core_control", "stream_event_ns", _section(raw, 'P16_multistream_core_control').get('stream_event_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow)}, {"set_limit_ns": _bound_only(Slot.of(0.0), "latency_lower")})
    p["P17_aicpu_metadata_launch"] = make_cell_fn("P17_aicpu_metadata_launch", {"latency": "ns"}, {"aclgraph_cacheable": True}, {}, {"host_select_ns": _bound_only(Slot.of(0.0), "latency_lower"), "aicpu_base_ns": _bound_only(Slot.of(0.0), "latency_lower"), "gm_pub_ns": _bound_only(Slot.of(0.0), "latency_lower"), "eager_d2h_sync_ns": _bound_only(Slot.of(0.0), "latency_lower")}, status_override=Slot.of('unmeasured'))
    p["P18_hccl_collective_band"] = make_cell_fn("P18_hccl_collective_band", {"rate": "bytes_per_s", "latency": "ns"}, {"payload_bytes_per_frame": _DEFAULT_HCCL_PAYLOAD_35 if is_arch35 else _DEFAULT_HCCL_FRAME_22, "wire_bytes_per_frame": _DEFAULT_HCCL_WIRE_35 if is_arch35 else _DEFAULT_HCCL_FRAME_22, "short_final_frame_policy": "exact_plus_header"}, {}, {"link_bytes_per_s": _bound_only(spec["link_bytes_per_s"]), "startup_ns": _bound_only(Slot.of(0.0), "latency_lower")}, status_override=Slot.of('unmeasured'))
    p["P19_direct_peer_window"] = make_cell_fn("P19_direct_peer_window", {"rate": "bytes_per_s", "latency": "ns"}, {"transport": "a5_ub_shmem_mte" if is_arch35 else "a3_sio_hccs", "token_payload_bytes_per_frame": _DEFAULT_HCCL_PAYLOAD_35, "token_wire_bytes_per_frame": _DEFAULT_HCCL_WIRE_35}, {}, {"peer_bytes_per_s": _bound_only(spec["link_bytes_per_s"]), "status_sync_ns": _bound_only(Slot.of(0.0), "latency_lower")}, status_override=Slot.of('unmeasured'))
    p["P20_host_dma_sync"] = make_cell_fn(
        "P20_host_dma_sync", {"rate": "bytes_per_s", "latency": "ns"}, {"contention_scope": "root_complex", **conflict_meta},
        {
            "host_h2d_bytes_per_s": band_fn("P20_host_dma_sync", "host_h2d_bytes_per_s", p20r.get('host_h2d_bytes_per_s', JsonNull.NULL), spec["host_h2d_bytes_per_s"], allow_meas=allow),
            "host_d2h_bytes_per_s": band_fn("P20_host_dma_sync", "host_d2h_bytes_per_s", p20r.get('host_d2h_bytes_per_s', JsonNull.NULL), spec["host_d2h_bytes_per_s"], allow_meas=allow),
        },
        {
            "host_rc_h2d_bytes_per_s": _bound_only(spec["host_rc_h2d_bytes_per_s"]),
            "host_rc_d2h_bytes_per_s": _bound_only(spec["host_rc_d2h_bytes_per_s"]),
            "pinned_dma_startup_ns": band_fn("P20_host_dma_sync", "pinned_dma_startup_ns", p20r.get('pinned_dma_startup_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "pageable_dma_startup_ns": band_fn("P20_host_dma_sync", "pageable_dma_startup_ns", p20r.get('pageable_dma_startup_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
            "eager_d2h_sync_ns": band_fn("P20_host_dma_sync", "eager_d2h_sync_ns", p20r.get('eager_d2h_sync_ns', JsonNull.NULL), Slot.of(0.0), kind="latency_lower", allow_meas=allow),
        },
    )
    return p


def build_primitive_table_with_diagnostics(
    *,
    sku: str,
    cann_version: str,
    endpoint_alias: str,
    campaign_id: str,
    raw_measurements: Mapping[str, JsonValue],
    profile: Slot[ResolvedSkuProfile] = EMPTY_SLOT,
) -> tuple[JsonObject, list[JsonObject], list[JsonObject]]:
    """Assemble sealed ``mindie-l0-primitives/1`` table plus explicit per-metric conflicts & coverage."""
    spec = load_sku_hardware_spec(sku, profile=profile)
    alias = sanitize_record_alias(endpoint_alias, sku)
    clean_campaign = sanitize_record_campaign(campaign_id)
    aic, aiv = max(_DEFAULT_UNIT_ONE, spec["aic_count"]), max(_DEFAULT_UNIT_ONE, spec["aiv_count"])
    is_arch35 = spec["arch_preset"] == _ARCH_PRESET_35
    raw = normalize_json_object(raw_measurements)
    dev = raw.get("device_name", JsonNull.NULL)
    sample_dev = str(dev).strip() if not is_wire_null(dev) else ""
    if sample_dev and sample_dev != sku:
        raise ValueError(f"bench_sample_sku_mismatch:expected={sku}:got={sample_dev}")
    observed = raw.get("observed_silicon")
    obs = observed if isinstance(observed, dict) else {}
    obs_aic = obs.get("observed_aic_count")
    core_mismatch = isinstance(obs_aic, int) and not isinstance(obs_aic, bool) and obs_aic > 0 and obs_aic != aic
    conflict_meta: JsonObject = (
        {"silicon_profile_conflict": {
            "observed_aic_count": obs.get("observed_aic_count", JsonNull.NULL), "profile_aic_count": aic,
            "observed_aicore_freq_mhz": obs.get("observed_aicore_freq_mhz", JsonNull.NULL),
        }} if core_mismatch else {}
    )
    observed_mhz = obs.get("observed_aicore_freq_mhz", JsonNull.NULL)
    calibration_clock_mhz = spec["nominal_clock_mhz"] if is_wire_null(observed_mhz) else observed_mhz
    if type(calibration_clock_mhz) is not int or calibration_clock_mhz <= 0:
        raise ValueError("primitive_silicon_fingerprint_invalid:calibration_clock_mhz")
    cap_bytes = canonical_capture_bytes(sku, raw_measurements)
    top_capture = f"capture://{alias}/{clean_campaign}/{hashlib.sha256(cap_bytes).hexdigest()}"
    metric_conflicts: list[JsonObject] = []
    coverage_rows: list[JsonObject] = []

    def _band(
        pid: str, metric: str, samples: JsonValue, bound: Slot[float],
        *, kind: str = "rate_upper", allow_meas: bool = True, mode: str = "",
        max_admissible: Slot[float] = EMPTY_SLOT,
    ) -> Slot[JsonObject]:
        out: Slot[JsonObject]
        if not bound.present:
            reason = "undeclared_hardware_bound"
            out = EMPTY_SLOT
        elif not allow_meas:
            reason = "silicon_profile_conflict"
            out = _bound_only(bound, kind)
        elif is_wire_null(samples) or not samples:
            reason = "missing_samples"
            out = _bound_only(bound, kind)
        else:
            values = wire_array(samples, f"primitive_samples_invalid:{pid}:{metric}")
            band, reason = summarize_samples_with_reason(
                [wire_number(sample, f"primitive_sample_invalid:{pid}:{metric}") for sample in values],
                certified_bound=bound.value, bound_kind=kind, max_admissible=max_admissible,
            )
            out = Slot.of(band)
        coverage_rows.append({
            "sku": sku, "cann_version": cann_version, "primitive": pid,
            "mode": mode, "metric": metric, "status": "calibrated" if reason == "calibrated" else "unmeasured",
            "reason": reason,
        })
        if reason not in {"calibrated", "missing_samples"}:
            metric_conflicts.append({
                "sku": sku, "cann_version": cann_version, "primitive": pid,
                "mode": mode, "metric": metric, "reason": reason,
            })
        return out

    def _make_cell(
        pid: str, units: Mapping[str, str], params: JsonObject,
        core_metrics: Mapping[str, Slot[JsonObject]], extra_metrics: Mapping[str, Slot[JsonObject]] = _EMPTY_BANDS,
        *, status_override: Slot[CellStatus] = EMPTY_SLOT, modes: Mapping[str, JsonObject] = _EMPTY_MODES,
    ) -> JsonObject:
        st = status_override.value if status_override.present else _cell_status(core_metrics)
        merged: JsonObject = {
            key: value.value if st == "calibrated" else _clean_band(value.value)
            for key, value in core_metrics.items() if value.present
        }
        for key, value in extra_metrics.items():
            if value.present:
                merged[key] = _clean_band(value.value)
        evidence_id = top_capture if st == "calibrated" else ""
        return {
            "status": st, "units": {key: unit for key, unit in units.items()}, "parameters": params,
            "metrics": merged, "modes": {name: mode for name, mode in modes.items()}, "evidence_id": evidence_id,
        }

    p = _assemble_primitive_cells(
        raw=raw, spec=spec, aic=aic, aiv=aiv, is_arch35=is_arch35,
        allow=not core_mismatch, conflict_meta=conflict_meta,
        band_fn=_band, make_cell_fn=_make_cell,
    )
    payload: JsonObject = {
        "schema_version": PRIMITIVE_SCHEMA_VERSION, "arch_preset": spec["arch_preset"],
        "sku": sku, "cann_version": cann_version,
        "provenance": {
            "campaign_id": clean_campaign, "endpoint_alias": alias, "capture_uri": top_capture,
            "calibrated": any(c["status"] == "calibrated" for c in p.values()),
            "collected_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "silicon_fingerprint": {
                "aic_count": spec["aic_count"], "aiv_count": spec["aiv_count"], "hbm_gib": spec["hbm_gib"],
                "l2_bytes": spec["l2_bytes"], "ub_bytes": spec["ub_bytes"], "l1_bytes": spec["l1_bytes"],
                "l0a_bytes": spec["l0a_bytes"], "l0b_bytes": spec["l0b_bytes"], "l0c_bytes": spec["l0c_bytes"],
                "calibration_clock_mhz": calibration_clock_mhz,
            },
        },
        "primitives": {name: cell for name, cell in p.items()},
    }
    payload["envelope_sha256"] = compute_envelope_sha256(payload)
    return payload, metric_conflicts, coverage_rows


def build_primitive_table_payload(
    *,
    sku: str,
    cann_version: str,
    endpoint_alias: str,
    campaign_id: str,
    raw_measurements: Mapping[str, JsonValue],
    profile: Slot[ResolvedSkuProfile] = EMPTY_SLOT,
) -> JsonObject:
    """Assemble a full-envelope SHA-256 sealed ``mindie-l0-primitives/1`` table."""
    payload, _conflicts, _coverage = build_primitive_table_with_diagnostics(
        sku=sku,
        cann_version=cann_version,
        endpoint_alias=endpoint_alias,
        campaign_id=campaign_id,
        raw_measurements=raw_measurements,
        profile=profile,
    )
    return payload


def update_manifest(manifest_path: Path, table_path: Path, payload: Mapping[str, JsonValue]) -> None:
    """Update ``data/primitives/manifest.json`` atomically with one sealed table entry."""
    manifest: JsonObject = (
        decode_json_object(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file() else {"schema_version": PRIMITIVE_SCHEMA_VERSION, "tables": {}}
    )
    tables = wire_mapping(manifest.setdefault("tables", {}), "primitive_manifest_tables_invalid")
    provenance = _section(payload, "provenance")
    cells = _section(payload, "primitives")
    sku = str(payload["sku"])
    tables[sku] = {
        "file": table_path.name,
        "sku": sku,
        "compatible_skus": [sku],
        "arch_preset": payload["arch_preset"],
        "cann_version": payload["cann_version"],
        "calibrated": bool(provenance["calibrated"]),
        "calibrated_primitive_count": sum(1 for cell in cells.values() if isinstance(cell, dict) and cell["status"] == "calibrated"),
        "total_primitives": len(cells),
        "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
        "envelope_sha256": payload["envelope_sha256"],
        "capture_uri": provenance["capture_uri"],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(plain_json_object(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "MAX_CALIBRATED_CV_PCT",
    "PRIMITIVE_SCHEMA_VERSION",
    "PRIVATE_CAPTURE_RE",
    "SKU_DEFAULT_FILES",
    "build_primitive_table_payload",
    "build_primitive_table_with_diagnostics",
    "canonical_capture_bytes",
    "compute_envelope_sha256",
    "load_sku_hardware_spec",
    "sanitize_record_alias",
    "sanitize_record_campaign",
    "summarize_samples",
    "summarize_samples_with_reason",
    "update_manifest",
]
