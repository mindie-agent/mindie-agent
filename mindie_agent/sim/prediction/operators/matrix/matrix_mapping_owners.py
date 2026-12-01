# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Matrix tile ownership and per-owner resource supply.

[Role] Derive matrix owner rectangles, tail totals and pinned pipe supply.
[Invariants] Owner aggregates retain the exact ragged output extents. A pinned
  stage draws only its assigned fraction of the declared physical pipe rate.
[Timeouts & Locks] Closed-form owner arithmetic and bounded explicit tile
  enumeration; no locks.
[Side-Effect Policy] Pure calculations over caller-supplied shapes and rates.
"""
import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from fractions import Fraction
from functools import lru_cache
from typing import Literal

from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun, AddressRunPlan
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.device_input import DEFAULT_HBM_BURST_GRANULE_BYTES

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_OPS_TRANSFORMER_REV = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_matmul_tiling.cpp",
        "f1c1a40e70a11e475467c923698af3297fc55b90588ab8a0bd7ee1b4110d3c5b",
    ),
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "gmm/grouped_matmul/op_kernel/grouped_matmul_kernel.h",
        "b5d4e80ce395887f5d95db83e5f36b6f13edf170208c9a7cf0f927858b0c1025",
    ),
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "mc2/3rd/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.cpp",
        "1a1ba337c283965aa9495220b1df8b868c082591768c4b82e6c1d251b2def497",
    ),
)

_FRACTAL_ROWS = 16
#: L2 cache sector widths for DAV_2201 (512 B) and DAV_3510 (128 B, also hardware HBM burst alignment).
DAV2201_L2_SECTOR_BYTES = 512
DAV3510_L2_SECTOR_BYTES = 128
#: DAV_2201 on-the-fly ND->FRACTAL_NZ B transfer runs at 0.5x L0B (64 B/cycle).
DAV2201_ND2NZ_B_L0B_RATIO = 0.5
DAV2201_ND2NZ_B_BYTES_PER_CYCLE = 64.0
#: Ratio threshold separating asymmetric DAV_2201 L0B (0.50x) from symmetric DAV_3510 (1.0x).
DAV2201_ASYMMETRIC_L0B_RATIO_MAX = 0.75
#: Hardware L0A bus width (256 B/cycle).
LOAD_DATA_L0A_BYTES_PER_CYCLE = 256.0
#: Multi-wave grouped HBM cold ramp-up before reaching streaming HBM saturation.
GROUPED_HBM_RAMP_WAVES = 2.0
MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
#: Upstream arch35/matmul_v3_basic_streamk_tiling.cpp:124 GetNegPerf cycle model.
STREAMK_NEG_CYCLES_PER_SPLIT = 60.0
STREAMK_NEG_BASE_CYCLES = 1000.0
#: Dual-side AIC + AIV RTS/STARS sub-block launches for MIX_AIC Stream-K kernels.
MIX_AIC_SUBBLOCK_DISPATCHES = 2.0
#: Largest standard MatMul baseM tile in DEFAULT_CANDIDATES (for single-M-tile L2 checks).
MAX_SINGLE_M_TILE = 256
#: Upstream DAV_2201 QuantBatchMatmulV3 small-M baseN (quant_batch_matmul_v3_basic_tiling.cpp:812).
DAV2201_QBMM_BASE_N = 128
#: Small-M single-M-tile threshold for DAV_2201 QuantBatchMatmulV3 host tiling.
DAV2201_QBMM_SMALL_M_MAX = 64
#: Upstream DAV_2201 QuantBatchMatmulV3 wide-N/K multi-round threshold
#: (quant_batch_matmul_v3_tiling.cpp:716: N>=7168 and K>=4096 keep baseN=256).
DAV2201_QBMM_WIDE_MIN_N = 7168
DAV2201_QBMM_WIDE_MIN_K = 4096
_QUANT_INT8_FORMATS = frozenset(("int8", "w8a8"))
_GEMM_SHAPE_AXES = 3
#: Blocking scalar GM load latency per group in grouped_matmul_kernel.h:314
#: (groupListGm.GetValue(groupIdx) across declared groupNum).
GROUP_LIST_SCALAR_LOAD_CYCLES = 200.0
#: Distinct (row, stride, rows, sector) panel geometries memoized per process.
PANEL_SECTOR_CACHE_ENTRIES = 4096


def mte_owner_unit_count(resource_units):
    """Hardware unit count that pins one matrix output owner.

    Native ``owned(core, core_count, read_role)`` partitions ``mte2_aic``.
    A supply that never declares those units has no per-owner split.
    """
    units = dict(resource_units or ())
    for name in ("mte2_aic", "mte2", "compute_units"):
        value = int(units.get(name, 0) or 0)
        if value > 0:
            return value
    return 0


def gemm_fractal_operand_bytes(tokens, n_tiles, n_pad, k_pad, act_bytes, weight_bytes,
                               *, fractal=_FRACTAL_ROWS):
    """Summed operand bytes of the piecewise GEMM copy, before partials.

    Activation is copied once per N tile at the 16-row fractal height.
    Weights move once at the padded N.  Split-K cancels: each split carries
    ``K / splits``.  This is the family's summed copy, not the slowest owner.
    """
    tokens = int(tokens)
    if tokens <= 0 or int(n_tiles) <= 0 or int(k_pad) <= 0:
        return Fraction(0)
    rows = (tokens + int(fractal) - 1) // int(fractal) * int(fractal)
    act = Fraction(act_bytes)
    weight = Fraction(weight_bytes)
    return (Fraction(int(n_tiles)) * rows * Fraction(int(k_pad)) * act
            + Fraction(int(k_pad)) * Fraction(int(n_pad)) * weight)


def critical_output_owner_rate_fraction(
    m, n, k, tile_m, tile_n, units, *,
    act_bytes, weight_bytes, charged_bytes=None, groups=1,
):
    """Share of an aggregate pipe that elapses as the slowest output owner.

    ``SteadyMatmul`` pins each output tile with ``owned(core, core_count, ...)``.
    Idle units stay idle.  One tile on a 20-unit pipe therefore runs at
    ``1/20`` of the aggregate, and the makespan is the maximum private copy

        act_bytes * m_extent * k + weight_bytes * n_extent * k

    using the exact local tail from ``owner_tiles`` (a 288-wide N on a
    128 tile is 128, 128, 32, not the average 96).  Piecewise stage work
    sums every owner and, for the GEMM family, the fractal row pad.  Passing
    that summed ``charged_bytes`` makes

        charged / (aggregate * fraction) = max_copy / (aggregate / units)

    without rewriting the charged bytes and without reading a duration.
    HBM is unpinned and is not this share.  A missing unit count returns 1.
    """
    units = int(units)
    if units <= 0 or int(m) <= 0 or int(n) <= 0 or int(k) <= 0:
        return Fraction(1)
    owners = owner_tiles(
        int(m), int(n), max(1, int(tile_m)), max(1, int(tile_n)),
        units, int(groups))
    if not owners:
        return Fraction(1)
    act = Fraction(act_bytes)
    weight = Fraction(weight_bytes)
    kk = Fraction(int(k))
    copies = [
        act * Fraction(extent_m) * kk + weight * Fraction(extent_n) * kk
        for _count, extent_m, extent_n, _area in owners
    ]
    peak = max(copies)
    if peak <= 0:
        return Fraction(1)
    # Each output owner copies its own private A and B panels on its pinned
    # MTE2 pipe; idle units stay idle, so the makespan scales with the peak
    # private owner copy ``act * extent_m * k + weight * extent_n * k``.
    basis = Fraction(charged_bytes) if charged_bytes is not None else sum(copies, Fraction(0))
    if basis <= 0:
        return Fraction(1)
    return min(Fraction(1), basis / (peak * Fraction(units)))


def owner_tiles(m, n, tm, tn, cores, groups=1):
    """Return count, summed M extents, N extents and output areas per owner."""
    nm, nn = math.ceil(m / tm), math.ceil(n / tn)
    if not nm:
        return ()
    dm, dn = nm * tm - m, nn * tn - n
    last_m_start = (nm - 1) * nn
    last_n_counts = [0] * cores
    period = cores // math.gcd(nn, cores)
    for row in range(min(nm, period)):
        last_n_counts[(row * nn + nn - 1) % cores] += (nm - 1 - row) // period + 1
    result = []
    for core in range(min(cores, nm * nn)):
        count = (nm * nn - 1 - core) // cores + 1
        before = max(0, (last_m_start - 1 - core) // cores + 1)
        last_m = count - before
        last_n = last_n_counts[core]
        corner = int((nm * nn - 1) % cores == core)
        result.append((count, count * tm - last_m * dm, count * tn - last_n * dn,
                       count * tm * tn - last_m * dm * tn - last_n * dn * tm
                       + corner * dm * dn))
    if groups == 1:
        return tuple(result)
    totals = [[0, 0, 0, 0] for _ in range(cores)]
    period = cores // math.gcd(nm * nn, cores)
    for group in range(min(groups, period)):
        repeats = (groups - 1 - group) // period + 1
        for core, values in enumerate(result):
            target = totals[(core + group * nm * nn) % cores]
            for axis, value in enumerate(values):
                target[axis] += repeats * value
    return tuple(tuple(row) for row in totals if row[0])


def freeze_owner_tiles(tile_sources):
    """Materialize a finite owner-tile declaration exactly once."""
    result = []
    for count, shapes in tile_sources:
        shapes = tuple((int(a), int(b)) for a, b in shapes)
        result.append((int(count), shapes))
    return tuple(result)


def owner_records(tile_sources):
    """Aggregate finite explicit owner rectangles without losing tails.

    ``tile_sources`` is the same shape accepted by ``HierarchicalMatmul``:
    ``((count, ((m, n), ...)), ...)`` for active owners.  The returned record
    is the common ``(count, summed_m, summed_n, output_area)`` tuple used by
    ``owner_tiles``.  This entry lets a grouped/source adapter supply unequal
    group rows without a second matrix geometry implementation.
    """
    result = []
    for count, shapes in tile_sources:
        shapes = tuple((int(a), int(b)) for a, b in shapes)
        if (isinstance(count, bool) or not isinstance(count, int) or count < 0
                or len(shapes) != count):
            raise ModelingError("matrix_explicit_owner_tiles_require_matching_count")
        if any(a < 0 or b < 0 for a, b in shapes):
            raise ModelingError("matrix_explicit_owner_tiles_require_nonnegative_extents")
        result.append((count, sum(a for a, _ in shapes),
                       sum(b for _, b in shapes),
                       sum(a * b for a, b in shapes)))
    return tuple(row for row in result if row[0])


def grouped_owner_rectangles(group_rows, n, tm, tn, cores, *, max_tiles=1_000_000):
    """Finite group-major owner rectangles for explicit group rows.

    Each group contributes its own tail rows; rotating owners never replaces a
    group's row extent by the widest group.  Empty groups consume no tile.  The
    bound prevents a large declaration from becoming an unbounded enumeration.
    This is the executable entry consumed by both the detailed and steady
    matrix recipes; ``grouped_owner_tiles`` is its aggregate projection.
    """
    rows = tuple(int(value) for value in group_rows)
    n, tm, tn, cores = int(n), int(tm), int(tn), int(cores)
    if cores < 1 or tm < 1 or tn < 1 or n < 0 or any(row < 0 for row in rows):
        raise ModelingError("matrix_grouped_owner_geometry_invalid")
    tiles = sum(math.ceil(row / tm) for row in rows) * math.ceil(n / tn)
    if tiles > int(max_tiles):
        raise ModelingError(f"matrix_grouped_owner_enumeration_exceeds_bound:{tiles}")
    owners = [[] for _ in range(cores)]
    index = 0
    for row in rows:
        for start in range(0, row, tm):
            a = min(tm, row - start)
            for column in range(0, n, tn):
                b = min(tn, n - column)
                owners[index % cores].append((a, b))
                index += 1
    return tuple((len(shapes), tuple(shapes)) for shapes in owners if shapes)


def grouped_owner_tiles(group_rows, n, tm, tn, cores, *, max_tiles=1_000_000):
    """Owner/tail aggregate for explicit, possibly unequal group rows."""
    return owner_records(grouped_owner_rectangles(
        group_rows, n, tm, tn, cores, max_tiles=max_tiles))


def physical_owner_units(context, resource):
    """Declared physical units reached by one Engine resource name."""
    values = {int(context.resource_units.get(role, context.core_count))
              for role, name in context.resource_names.items() if name == resource}
    if not values:
        return int(context.core_count)
    if len(values) != 1:
        raise ModelingError(f"matrix_resource_owner_units_conflict:{resource}")
    return values.pop()


def _declared_rate(context, resource):
    """Engine rate for one declared pipe; cube is canonical peak_ms work."""
    if resource in context.rates:
        return float(context.rates[resource])
    if resource == context.resource_names.get("cube"):
        return 1.0
    raise ModelingError(f"matrix_resource_rate_missing:{resource}")


def physical_owner_rate(context, resource, placement=None):
    """Isolated service of one owner's fixed physical unit subset.

    The declared Engine rate is an aggregate over all units.  A stage pinned to
    ``placement`` receives only its fraction of that aggregate; an unpinned
    stage (for example shared HBM) receives the full declared rate.  This is a
    capacity projection, not a calibration factor.
    """
    rate = _declared_rate(context, resource)
    if not placement:
        return rate
    units = physical_owner_units(context, resource)
    if units < 1 or len(placement) > units:
        raise ModelingError(f"matrix_placement_exceeds_resource_units:{resource}")
    return rate * len(placement) / units


def is_arch35_context(context) -> bool:
    """True iff the execution context explicitly targets DAV_3510 via ComputeArch / PrimitiveTable."""
    compute_arch = getattr(context, "compute_arch", None)
    if compute_arch is None:
        datapath = getattr(context, "datapath", None)
        compute_arch = getattr(datapath, "compute_arch", None)
    if compute_arch is not None:
        arch_id = str(getattr(compute_arch, "arch_id", "") or "").strip().lower()
        preset = str(getattr(compute_arch, "preset", "") or "").strip().lower()
        if arch_id or preset:
            return arch_id in {"arch35", "dav_3510", "npu_arch_3510"} or preset == "npu_arch_3510"
    pt = getattr(context, "primitive_table", None)
    if pt is not None:
        arch = str(getattr(pt, "arch_preset", "") or "").strip().lower()
        if arch:
            return arch == "npu_arch_3510"
    return False


def _table_cell(context, primitive_id: str):
    """Return the declared primitive cell when a PrimitiveTable is bound (fail-closed)."""
    pt = getattr(context, "primitive_table", None)
    cell_fn = getattr(pt, "cell", None)
    if cell_fn is None:
        return None
    return cell_fn(primitive_id)


def primitive_core_clock_hz(context) -> float | None:
    """Read AIC core frequency in Hz strictly from declared ComputeArch/Datapath."""
    for owner in (
        getattr(context, "compute_arch", None),
        getattr(context, "datapath", None),
        getattr(getattr(context, "datapath", None), "compute_arch", None),
    ):
        val = getattr(owner, "clock_hz", None)
        if val is None:
            continue
        if isinstance(val, bool) or float(val) <= 0.0:
            raise ModelingError(f"compute_arch_clock_hz_invalid:{val!r}")
        return float(val)
    return None


def primitive_p01_scaling_bps(context, active_cores: int, *, warm: bool) -> float | None:
    """Interpolate P01_datacopy AIC cold/warm scaling curve at ``active_cores``."""
    if active_cores < 1:
        return None
    cell = _table_cell(context, "P01_datacopy")
    if cell is None:
        return None
    params = cell.parameters or {}
    key = "mte2_aic_warm_scaling_bps" if warm else "mte2_aic_cold_scaling_bps"
    curve = params.get(key)
    if not isinstance(curve, Mapping) or not curve:
        return None
    pts = sorted((int(k), float(v)) for k, v in curve.items() if float(v) > 0.0)
    if not pts:
        return None
    c = int(active_cores)
    if c <= pts[0][0]:
        return pts[0][1] * (float(c) / float(pts[0][0]))
    if c >= pts[-1][0]:
        return pts[-1][1]
    for (c0, v0), (c1, v1) in zip(pts, pts[1:]):
        if c0 <= c <= c1:
            return v0 + (float(c - c0) / float(c1 - c0)) * (v1 - v0)
    return pts[-1][1]


def primitive_p01_strided_cold_bps(
    context, row_bytes: int, stride_bytes: int, *, l2_cached: bool = True,
) -> float | None:
    """Interpolate P01 strided bandwidth only within the admitted cache mode."""
    if row_bytes < 1:
        return None
    cell = _table_cell(context, "P01_datacopy")
    if cell is None:
        return None
    params = cell.parameters or {}
    surface_key = "strided_cold_surface" if l2_cached else "strided_cold_bypass_surface"
    surface = tuple(entry for entry in params.get(surface_key, ())
                    if entry.get("l2_cached", l2_cached) == l2_cached)
    if not surface:
        return None
    rows = sorted({int(entry["row_bytes"]) for entry in surface})
    if not rows:
        return None
    r_sel = max((r for r in rows if r <= int(row_bytes)), default=rows[0])
    pts = sorted(
        (int(entry["stride_bytes"]), float(entry["bps_p50"]))
        for entry in surface
        if int(entry["row_bytes"]) == r_sel and float(entry.get("bps_p50", 0.0)) > 0.0
    )
    if not pts:
        return None
    stride = int(stride_bytes)
    if stride <= pts[0][0]:
        return pts[0][1]
    if stride >= pts[-1][0]:
        return pts[-1][1]
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s0 <= stride <= s1:
            return v0 + (float(stride - s0) / float(s1 - s0)) * (v1 - v0)
    return pts[-1][1]


def _interp_p05_stride_curve(
    curve: Sequence[Mapping[str, object]], kinds: tuple[str, ...], stride: int,
) -> float | None:
    """Log2-interpolate a filtered P05 ``l2_stride_conflict`` curve."""
    pts = sorted(
        (int(entry["stride_bytes"]), float(entry["bps_p50"]))
        for entry in curve
        if str(entry.get("kind", "")) in kinds and float(entry.get("bps_p50", 0.0)) > 0.0
    )
    if not pts:
        return None
    if stride <= pts[0][0]:
        return pts[0][1]
    if stride >= pts[-1][0]:
        return pts[-1][1]
    log_s = math.log2(float(stride))
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s0 <= stride <= s1:
            l0, l1 = math.log2(float(s0)), math.log2(float(s1))
            frac = (log_s - l0) / (l1 - l0) if l1 > l0 else 0.0
            return v0 + frac * (v1 - v0)
    return pts[-1][1]


def _p05_coprime_straddle_inverse(curve: Sequence[Mapping[str, object]]) -> float:
    """Calibrated ratio ``pow2(s_min) / coprime(s_min)`` removing 1-sector straddling."""
    pow2_pts = sorted(
        (int(entry["stride_bytes"]), float(entry["bps_p50"]))
        for entry in curve
        if str(entry.get("kind", "")) == "pow2" and float(entry.get("bps_p50", 0.0)) > 0.0
    )
    cop_pts = sorted(
        (int(entry["stride_bytes"]), float(entry["bps_p50"]))
        for entry in curve
        if str(entry.get("kind", "")) == "coprime" and float(entry.get("bps_p50", 0.0)) > 0.0
    )
    if pow2_pts and cop_pts and cop_pts[0][1] > 0.0 and pow2_pts[0][1] > cop_pts[0][1]:
        return pow2_pts[0][1] / cop_pts[0][1]
    return 1.0


def primitive_p05_stride_conflict_bps(context, stride_bytes: int) -> float | None:
    """Interpolate calibrated P05 L2-set and TLB/page-stride ceiling on log2 stride.

    Strides divisible by the 128 B hardware HBM burst line (``DAV3510_L2_SECTOR_BYTES``)
    avoid the sub-line straddling baked into P05 ``coprime`` probes (``stride % 128 == 32``):
    - Pure power-of-2 strides pay the full L2-set + TLB ``pow2`` curve.
    - Non-power-of-2 128 B-aligned strides alias L2 sets only by their power-of-2 factor
      ``gcd(stride, 2^k) = stride & -stride`` (modular bijection modulo 2^k sets) while
      retaining the pure physical-stride TLB/DRAM-page ceiling
      ``coprime(stride) * pow2(s_min) / coprime(s_min)``.
    - Sub-128 B misaligned strides pay the full ``coprime`` curve.
    """
    if stride_bytes < 1:
        return None
    cell = _table_cell(context, "P05_l2_residency_reuse")
    if cell is None:
        return None
    params = cell.parameters or {}
    curve = params.get("l2_stride_conflict")
    if not curve:
        return None
    stride = int(stride_bytes)
    if (stride % DAV3510_L2_SECTOR_BYTES) != 0:
        return _interp_p05_stride_curve(curve, ("contiguous", "coprime"), stride)
    if (stride & (stride - 1)) == 0:
        return _interp_p05_stride_curve(curve, ("contiguous", "pow2"), stride)
    set_cap = _interp_p05_stride_curve(curve, ("contiguous", "pow2"), stride & -stride)
    cop_val = _interp_p05_stride_curve(curve, ("contiguous", "coprime"), stride)
    tlb_cap = (cop_val * _p05_coprime_straddle_inverse(curve)) if cop_val is not None else None
    if set_cap is not None and tlb_cap is not None:
        return min(set_cap, tlb_cap)
    return set_cap if set_cap is not None else tlb_cap


def primitive_metric_bps(context, primitive_id: str, metric: str) -> float | None:
    cell = _table_cell(context, primitive_id)
    if cell is None or not cell.supported:
        return None
    band = cell.metrics.get(metric)
    return band.p50 if band is not None and band.p50 is not None and band.p50 > 0.0 else None


def primitive_p01_hbm_read_bps(context) -> float | None:
    """Calibrated full-die cold-HBM streaming read rate in bytes/s."""
    return primitive_metric_bps(context, "P01_datacopy", "hbm_read_bytes_per_s")


def primitive_p02_l0_bps_per_aic(context) -> tuple[float, float] | None:
    """Calibrated P02 L1->L0A and L1->L0B rates in bytes/s/AIC."""
    l0a = primitive_metric_bps(context, "P02_load_data", "l1_to_l0a_bytes_per_s_per_aic")
    l0b = primitive_metric_bps(context, "P02_load_data", "l1_to_l0b_bytes_per_s_per_aic")
    if l0a is None or l0b is None or float(l0a) <= 0.0 or float(l0b) <= 0.0:
        return None
    return float(l0a), float(l0b)


def primitive_l2_params(context) -> tuple[int, int]:
    """Return ``(l2_bytes, l2_sector_bytes)`` from P05 or device pools."""
    pt = getattr(context, "primitive_table", None)
    l2_bytes = int((getattr(context, "pool_capacities", None) or {}).get("l2", 0))
    sector = DAV3510_L2_SECTOR_BYTES if is_arch35_context(context) else DAV2201_L2_SECTOR_BYTES
    if pt is not None:
        fp = getattr(getattr(pt, "provenance", None), "silicon_fingerprint", None)
        if fp is not None and int(getattr(fp, "l2_bytes", 0) or 0) > 0:
            l2_bytes = int(fp.l2_bytes)
        p05_cell = _table_cell(context, "P05_l2_residency_reuse")
        p05 = (p05_cell.parameters or {}) if p05_cell is not None else {}
        if int(p05.get("l2_sector_bytes", 0) or 0) > 0:
            sector = int(p05["l2_sector_bytes"])
    return l2_bytes, sector


def _primitive_band_ms(context, primitive_id: str, metric: str) -> float:
    """Calibrated primitive latency band in ms (0.0 when explicitly unmeasured)."""
    pt = getattr(context, "primitive_table", None)
    if pt is None:
        raise ModelingError(f"matrix_primitive_table_required:{primitive_id}:{metric}")
    cell_fn = getattr(pt, "cell", None)
    if cell_fn is None:
        return 0.0
    cell = cell_fn(primitive_id)
    band = cell.band(metric)
    if band.p50 is None:
        return 0.0
    if float(band.p50) <= 0.0:
        raise ModelingError(f"matrix_primitive_band_invalid:{primitive_id}:{metric}")
    return float(band.p50) / NS_PER_MS


def primitive_p13_sync_ms(context, metric: str) -> float:
    """Calibrated P13 cross-core sync latency in ms (0.0 when absent)."""
    return _primitive_band_ms(context, "P13_crosscore_sync", metric)


def is_grouped_matmul_context(context, *, groups: int = 1) -> bool:
    """True iff ``context`` targets a grouped matmul op (including single-active-expert)."""
    if int(groups) > 1:
        return True
    op = getattr(context, "op", None)
    if op is None:
        return False
    meta = dict(getattr(op, "metadata", ()) or ())
    if int(meta.get("matrix_groups", 1) or 1) > 1:
        return True
    if int(meta.get("declared_group_count", 1) or 1) > 1:
        return True
    family = str(getattr(op, "family", "") or "").strip().lower()
    return family == "grouped_gemm"


def is_dav2201_int8_quant_matmul(context) -> bool:
    """True iff ``context`` targets dense DAV_2201 int8 QuantBatchMatmulV3."""
    if is_arch35_context(context) or is_grouped_matmul_context(context):
        return False
    op = getattr(context, "op", None)
    if op is None:
        return False
    meta = dict(getattr(op, "metadata", ()) or ())
    fmt = str(meta.get("compute_format") or getattr(op, "dtype", "") or "").strip().lower()
    return fmt in _QUANT_INT8_FORMATS


def _infer_nd2nz_m_tiles(context, left_bytes: float) -> tuple[int, bool]:
    """Infer ``(m_tiles, is_grouped)`` when a caller omits explicit ``m_tiles``."""
    op = getattr(context, "op", None)
    if op is None or left_bytes <= 0.0:
        return 1, False
    meta = dict(getattr(op, "metadata", ()) or ())
    groups = max(1, int(meta.get("matrix_groups", 1) or 1))
    shape = getattr(op, "local_shape", ()) or ()
    if len(shape) < _GEMM_SHAPE_AXES:
        return 1, groups > 1
    total_m = int(shape[-_GEMM_SHAPE_AXES])
    k = max(1, int(shape[-1]))
    fmt = str(meta.get("compute_format") or getattr(op, "dtype", "") or "bf16")
    width = float(dtype_bytes(fmt))
    m_per_group = max(1, total_m // groups)
    group_a_bytes = float(m_per_group) * float(k) * width
    return max(1, math.ceil(group_a_bytes / float(left_bytes))), groups > 1


def primitive_nd2nz_mte2_rate_bps_per_aic(
    context, active_cores: int, left_bytes: float, right_bytes: float, *,
    weight_layout: str = "ND", row_bytes: int = 0, stride_bytes: int = 0,
    m_tiles: int | None = None,
) -> float | None:
    """Effective per-AIC MTE2 L2->L1 rate separating cold HBM vs warm L2->L1 ND2NZ.

    Per-AIC private time blends contiguous A at single-core warm MTE2 rate
    with ND2NZ B (64 B/cycle = 0.5 * L0B on asymmetric DAV_2201, full rate on
    symmetric DAV_3510 or FRACTAL_NZ). On DAV_2201 sub-sector strided B rows,
    cold HBM fetches (``1 / m_tiles`` when L2 caches weights across M-waves, or
    ``1.0`` when ``m_tiles == 1`` or weight L2 cache is disabled) pay the
    1-cycle burst turnaround, while warm L2->L1 refills retain the full
    ``0.5 * L0B`` ND2NZ bus rate without dropping ND2NZ.
    """
    pt = getattr(context, "primitive_table", None)
    if pt is None:
        return None
    total = float(left_bytes) + float(right_bytes)
    if total <= 0.0:
        return None
    cores = max(1, int(active_cores))
    single_bps = primitive_p01_scaling_bps(context, 1, warm=True)
    warm_agg = primitive_p01_scaling_bps(context, cores, warm=True)
    if single_bps is None or single_bps <= 0.0:
        hit = primitive_metric_bps(context, "P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
        if hit is None or float(hit) <= 0.0:
            return None
        single_bps = float(hit)
    a_bps = single_bps
    b_bps = single_bps
    if not is_arch35_context(context) and str(weight_layout).upper() != "FRACTAL_NZ":
        l0 = primitive_p02_l0_bps_per_aic(context)
        if l0 is not None and (l0[1] / l0[0]) < DAV2201_ASYMMETRIC_L0B_RATIO_MAX:
            b_warm_bps = min(single_bps, DAV2201_ND2NZ_B_L0B_RATIO * l0[1])
            b_bps = b_warm_bps
            _, sector = primitive_l2_params(context)
            if 0 < int(row_bytes) < int(sector) and int(row_bytes) < int(stride_bytes):
                # 1-cycle burst turnaround on cold sub-sector B fetches; warm
                # L2->L1 refills across m_tiles > 1 keep the full ND2NZ B bus.
                b_cold_bps = (
                    b_warm_bps
                    * float(row_bytes)
                    / (float(row_bytes) + DAV2201_ND2NZ_B_BYTES_PER_CYCLE)
                )
                inferred_m_tiles, is_grouped = _infer_nd2nz_m_tiles(context, float(left_bytes))
                eff_m_tiles = max(1, int(m_tiles)) if m_tiles is not None else inferred_m_tiles
                cache_disabled = weight_l2_cache_disabled(
                    context, m_tiles=eff_m_tiles, row_bytes=row_bytes,
                    stride_bytes=stride_bytes, is_grouped=is_grouped,
                )
                if cache_disabled or eff_m_tiles <= 1:
                    b_bps = b_cold_bps
                else:
                    cold_frac = 1.0 / float(eff_m_tiles)
                    warm_frac = 1.0 - cold_frac
                    b_bps = 1.0 / (cold_frac / b_cold_bps + warm_frac / b_warm_bps)
    t_private = float(left_bytes) / a_bps + float(right_bytes) / b_bps
    t_l2_agg = (total * float(cores) / warm_agg) if (warm_agg is not None and warm_agg > 0.0) else 0.0
    t_eff = max(t_private, t_l2_agg)
    return total / t_eff if t_eff > 0.0 else single_bps


def weight_l2_cache_disabled(
    context, *, m_tiles: int | None, row_bytes: int, stride_bytes: int, is_grouped: bool,
) -> bool:
    """Upstream CANN operand-scoped weight B CACHE_MODE_DISABLE rule.

    - Dense MatMulV3 on A5/DAV_3510 (arch35/matmul_v3_base_tiling_advanced.h:146-189):
      requires total GM >= L2 capacity, single M-tile (baseM >= M and mCnt <= 1),
      and 128B alignment on both inner stride and tile row.
    - Dense MatMulV3 on A3/DAV_2201: never disables weight B L2 cache (the
      ``SetDisableL2cache`` / ``l2CacheDisable`` path is exclusive to ``arch35``).
    - A3/DAV_2201 GroupedMatmul (grouped_matmul_kernel.h:561-562) and dense
      int8 QuantBatchMatmulV3 (quant_batch_matmul_v3_pertoken.h:77-78,
      quant_batch_matmul_v3_cube_basic.h:82-83):
      disables weight L2 cache whenever ``blockDimM == 1`` (``m <= baseM``)
      regardless of L2 size.
    - A5/DAV_3510 GroupedMatmul (arch35/grouped_no_quant_matmul_tiling.cpp:186-200):
      requires total GM >= L2 capacity AND (FRACTAL_NZ OR 128B-aligned ND
      stride and panel width).
    """
    op = getattr(context, "op", None)
    meta = dict(getattr(op, "metadata", ()) or ()) if op is not None else {}
    if "l2_weight_cache_disable" in meta:
        return bool(meta["l2_weight_cache_disable"])
    is_arch35 = is_arch35_context(context)
    if not is_arch35:
        if not (is_grouped or is_dav2201_int8_quant_matmul(context)):
            return False
        if m_tiles is not None:
            return int(m_tiles) == 1
        if op is not None:
            shape = getattr(op, "local_shape", ()) or ()
            if len(shape) >= _GEMM_SHAPE_AXES:
                groups = max(1, int(meta.get("matrix_groups", 1) or 1))
                return (int(shape[-_GEMM_SHAPE_AXES]) // groups) <= MAX_SINGLE_M_TILE
        return False
    l2_bytes, _ = primitive_l2_params(context)
    if l2_bytes <= 0:
        return False
    op_hbm_bytes = float(getattr(op, "hbm_bytes", 0.0) or 0.0) if op is not None else 0.0
    if op_hbm_bytes < float(l2_bytes):
        return False
    weight_nz = str(meta.get("weight_layout", "ND")).strip().upper() == "FRACTAL_NZ"
    if is_grouped and is_arch35:
        if weight_nz:
            return True
        if int(stride_bytes) <= 0 or int(row_bytes) <= 0:
            return False
        return (
            (int(stride_bytes) % DAV3510_L2_SECTOR_BYTES) == 0
            and (int(row_bytes) % DAV3510_L2_SECTOR_BYTES) == 0
        )
    if m_tiles is not None:
        if int(m_tiles) > 1:
            return False
    elif op is not None:
        shape = getattr(op, "local_shape", ()) or ()
        if len(shape) >= _GEMM_SHAPE_AXES:
            groups = max(1, int(meta.get("matrix_groups", 1) or 1))
            if (int(shape[-_GEMM_SHAPE_AXES]) // groups) > MAX_SINGLE_M_TILE:
                return False
    if int(stride_bytes) <= 0 or int(row_bytes) <= 0:
        return False
    return (
        (int(stride_bytes) % DAV3510_L2_SECTOR_BYTES) == 0
        and (int(row_bytes) % DAV3510_L2_SECTOR_BYTES) == 0
    )


@lru_cache(maxsize=PANEL_SECTOR_CACHE_ENTRIES)
def panel_sector_efficiency(*, row_bytes: int, stride_bytes: int, rows: int,
                            sector_bytes: int) -> float:
    """Useful/fetched bytes of one ``rows``-row panel from its L2 sector union.

    Contiguous rows (``row_bytes >= stride_bytes``) coalesce into one run;
    narrow strided rows share a sector whenever ``stride_bytes < sector_bytes``
    (e.g. 32 B every 64 B gives 1/2, not 32/512).  Without a row count, a
    strided row is charged one full sector per row.
    """
    row = max(1, int(row_bytes))
    stride = max(row, int(stride_bytes))
    sector = max(1, int(sector_bytes))
    if rows <= 0:
        return 1.0 if stride == row else min(1.0, float(row) / float(sector))
    union = AddressRun(0, int(rows), row, stride).sector_union_bytes(sector)
    return min(1.0, float(int(rows) * row) / float(max(1, union)))


def grouped_wave_address_runs(
    *,
    wave_tiles: Sequence[tuple[int, int, int]],
    stride_bytes: int,
    panel_rows: int,
    sector_bytes: int,
) -> tuple[AddressRunPlan, tuple[tuple[int, int], ...], int, int]:
    """Exact per-wave grouped ``AddressRunPlan`` and sector union per expert.

    Each element of ``wave_tiles`` is ``(expert_id, n_offset_bytes, width_bytes)``.
    Adjacent N-tiles of the same expert merge into a single contiguous
    ``AddressRun``; tiles on distinct experts or non-adjacent N-offsets remain
    distinct runs so sector unions never conflate contiguous vs strided panels.
    """
    stride = max(1, int(stride_bytes))
    rows = max(1, int(panel_rows))
    sector = max(1, int(sector_bytes))
    by_expert: dict[int, list[tuple[int, int]]] = {}
    for expert_id, n_offset, tile_w in wave_tiles:
        w = int(tile_w)
        if w <= 0:
            continue
        lo = max(0, int(n_offset))
        hi = min(stride, lo + w)
        if hi <= lo:
            continue
        by_expert.setdefault(int(expert_id), []).append((lo, hi))
    if not by_expert:
        return AddressRunPlan((), sector_bytes=sector), (), 0, 0
    expert_stride = ((rows * stride + sector - 1) // sector) * sector
    all_runs: list[AddressRun] = []
    span_entries: list[tuple[int, int]] = []
    useful_bytes = 0
    sector_union_bytes = 0
    for expert_rank, expert_id in enumerate(sorted(by_expert)):
        raw = sorted(by_expert[expert_id])
        merged: list[tuple[int, int]] = [raw[0]]
        for lo, hi in raw[1:]:
            p_lo, p_hi = merged[-1]
            if lo <= p_hi:
                if hi > p_hi:
                    merged[-1] = (p_lo, hi)
            else:
                merged.append((lo, hi))
        expert_base = expert_rank * expert_stride
        expert_runs: list[AddressRun] = []
        for lo, hi in merged:
            span_w = hi - lo
            span_bytes = span_w * rows
            useful_bytes += span_bytes
            span_entries.append((span_w, span_bytes))
            run = AddressRun(expert_base + lo, rows, span_w, stride)
            expert_runs.append(run)
            all_runs.append(run)
        if len(expert_runs) == 1:
            sector_union_bytes += expert_runs[0].sector_union_bytes(sector)
        else:
            sector_union_bytes += AddressRunPlan(
                tuple(expert_runs), sector_bytes=sector,
            ).sector_coverage().measure_bytes()
    return (
        AddressRunPlan(tuple(all_runs), sector_bytes=sector),
        tuple(span_entries),
        useful_bytes,
        sector_union_bytes,
    )


def _grouped_expert_m_tiles(
    *,
    group_rows: Sequence[int] | None,
    tile_m: int | None,
    m_tiles: int | None,
    nn_tiles: int,
    total_tiles: int,
) -> tuple[int, ...]:
    """Resolve per-expert M-tile counts matching ``grouped_owner_rectangles``."""
    nn = max(1, int(nn_tiles))
    if group_rows is not None:
        rows = tuple(int(r) for r in group_rows)
        if tile_m is not None and int(tile_m) > 0:
            tm = int(tile_m)
        else:
            max_r = max(rows, default=0)
            mt = max(1, int(m_tiles)) if (m_tiles is not None and int(m_tiles) > 0) else 1
            tm = max(1, math.ceil(max_r / mt)) if max_r > 0 else 1
        return tuple((math.ceil(r / tm) if r > 0 else 0) for r in rows)
    per_m = max(1, int(m_tiles)) if (m_tiles is not None and int(m_tiles) > 0) else 1
    per_expert = max(1, per_m * nn)
    groups = max(1, math.ceil(max(1, int(total_tiles)) / per_expert))
    return (per_m,) * groups


def _group_major_wave_tiles(
    *, wave_start: int, active_tiles: int, nn_tiles: int,
    row_bytes: int, stride_bytes: int,
    group_rows: Sequence[int] | None = None,
    tile_m: int | None = None,
    m_tiles: int | None = None,
    first_m_only: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    """Enumerate ``(expert_id, n_offset_bytes, width_bytes)`` in ``grouped_owner_rectangles`` order.

    Derives B addresses from ``(expert, K panel, N offset)`` so repeated M tiles
    of the same expert reference the same B backing while preserving empty
    groups, tail N widths, and optional first-M-only compulsory visits.
    """
    nn = max(1, int(nn_tiles))
    row = max(1, int(row_bytes))
    stride = max(row, int(stride_bytes))
    start = max(0, int(wave_start))
    count = max(0, int(active_tiles))
    if count <= 0:
        return ()
    expert_m = _grouped_expert_m_tiles(
        group_rows=group_rows, tile_m=tile_m, m_tiles=m_tiles,
        nn_tiles=nn, total_tiles=start + count,
    )
    starts: list[int] = []
    experts: list[int] = []
    cursor = 0
    for expert_id, m_cnt in enumerate(expert_m):
        if m_cnt <= 0:
            continue
        starts.append(cursor)
        experts.append(expert_id)
        cursor += m_cnt * nn
    if cursor <= 0 or start >= cursor:
        return ()
    stop = min(cursor, start + count)
    tiles: list[tuple[int, int, int]] = []
    pos = bisect_right(starts, start) - 1
    for idx in range(start, stop):
        while pos + 1 < len(starts) and starts[pos + 1] <= idx:
            pos += 1
        offset_in_expert = idx - starts[pos]
        m_idx, n_idx = divmod(offset_in_expert, nn)
        if first_m_only and m_idx > 0:
            continue
        n_off = n_idx * row
        if n_off >= stride:
            continue
        tiles.append((experts[pos], n_off, min(row, stride - n_off)))
    return tuple(tiles)


def _grouped_wave_geometry_key(
    wave_tiles: Sequence[tuple[int, int, int]],
    *,
    stride_bytes: int,
    wave_coalesced: bool,
) -> tuple[int, bool, tuple[tuple[tuple[int, int], ...], ...]]:
    """Canonical physical B-address geometry signature for exact wave folding."""
    stride = max(1, int(stride_bytes))
    by_expert: dict[int, list[tuple[int, int]]] = {}
    for expert_id, n_offset, tile_w in wave_tiles:
        w = int(tile_w)
        if w <= 0:
            continue
        lo = max(0, int(n_offset))
        hi = min(stride, lo + w)
        if hi > lo:
            by_expert.setdefault(int(expert_id), []).append((lo, hi))
    expert_spans: list[tuple[tuple[int, int], ...]] = []
    for intervals in by_expert.values():
        raw = sorted(intervals)
        merged: list[tuple[int, int]] = [raw[0]]
        for lo, hi in raw[1:]:
            p_lo, p_hi = merged[-1]
            if lo <= p_hi:
                if hi > p_hi:
                    merged[-1] = (p_lo, hi)
            else:
                merged.append((lo, hi))
        expert_spans.append(tuple(merged))
    expert_spans.sort()
    return (len(wave_tiles), bool(wave_coalesced), tuple(expert_spans))


def _grouped_wave_bandwidth_bps(
    context, *, wave_tiles: Sequence[tuple[int, int, int]],
    stride_bytes: int, panel_rows: int, sector_bytes: int,
    p01_cold: float, hbm_rd: float | None, cache_disable: bool,
) -> float | None:
    """Effective cold-HBM bandwidth for one grouped wave from its ``AddressRun`` union."""
    _plan, span_entries, useful_bytes, union_bytes = grouped_wave_address_runs(
        wave_tiles=wave_tiles, stride_bytes=stride_bytes,
        panel_rows=panel_rows, sector_bytes=sector_bytes,
    )
    if useful_bytes <= 0 or not span_entries:
        return None
    wave_sector_eff = min(1.0, float(useful_bytes) / float(max(1, union_bytes)))
    base_cap = min(p01_cold, hbm_rd) if hbm_rd is not None else p01_cold
    inv_time = 0.0
    for span_w, span_bytes in span_entries:
        span_eff = panel_sector_efficiency(
            row_bytes=span_w, stride_bytes=stride_bytes,
            rows=panel_rows, sector_bytes=sector_bytes,
        )
        span_cap = min(base_cap, p01_cold * span_eff)
        if span_w < stride_bytes:
            strided = primitive_p01_strided_cold_bps(
                context, span_w, stride_bytes, l2_cached=not cache_disable or sector_bytes == DAV2201_L2_SECTOR_BYTES,
            )
            if strided is not None and strided > 0.0:
                span_cap = min(span_cap, strided)
            if not cache_disable:
                stride_conflict = primitive_p05_stride_conflict_bps(context, stride_bytes)
                if stride_conflict is not None and stride_conflict > 0.0:
                    span_cap = min(span_cap, stride_conflict)
        inv_time += float(span_bytes) / max(1.0, span_cap)
    if inv_time <= 0.0:
        return None
    return min(p01_cold * wave_sector_eff, float(useful_bytes) / inv_time)


def _is_fractal_nz_weight(context) -> bool:
    """True iff the op declares physically contiguous ``FRACTAL_NZ`` weights."""
    op = getattr(context, "op", None)
    if op is None:
        return False
    meta = dict(getattr(op, "metadata", ()) or ())
    return str(meta.get("weight_layout", "ND") or "ND").strip().upper() == "FRACTAL_NZ"


def primitive_cold_hbm_bps(
    context, *, active_cores: int, row_bytes: int, stride_bytes: int,
    total_tiles: int, is_grouped: bool, is_full_row_coalesced: bool = False,
    m_tiles: int | None = None, weight_cache_disable: bool | None = None,
    panel_rows: int | None = None, nn_tiles: int | None = None,
    wave_start: int = 0, group_rows: Sequence[int] | None = None,
    tile_m: int | None = None, first_m_only: bool = False,
    wave_tiles: Sequence[tuple[int, int, int]] | None = None,
) -> float | None:
    """Effective die cold-HBM read bandwidth from P01 scaling, strided surface and P05 stride cap."""
    pt = getattr(context, "primitive_table", None)
    if pt is None or active_cores < 1:
        return None
    hbm_rd = primitive_p01_hbm_read_bps(context)
    p01_cold = primitive_p01_scaling_bps(context, active_cores, warm=False)
    if p01_cold is None:
        return hbm_rd
    cores = max(1, int(getattr(context, "core_count", 1) or 1))
    if _is_fractal_nz_weight(context):
        # FRACTAL_NZ stores each (K, C0) weight panel contiguously in HBM
        # without 2D ND row-stride scatter or ND L2 stride-conflict aliasing.
        cap = min(hbm_rd, p01_cold) if hbm_rd is not None else p01_cold
        if is_grouped and is_full_row_coalesced and hbm_rd is not None and active_cores >= cores:
            waves = float(math.ceil(max(1, int(total_tiles)) / cores))
            if waves > GROUPED_HBM_RAMP_WAVES and cap >= hbm_rd:
                return hbm_rd
        return cap
    _, sector = primitive_l2_params(context)
    cache_disable = (
        bool(weight_cache_disable)
        if weight_cache_disable is not None
        else weight_l2_cache_disabled(
            context, m_tiles=m_tiles, row_bytes=row_bytes,
            stride_bytes=stride_bytes, is_grouped=is_grouped,
        )
    )
    if cache_disable:
        sector = int(_table_cell(context, "P01_datacopy").parameters.get(
            "hbm_burst_granule_bytes", DEFAULT_HBM_BURST_GRANULE_BYTES,
        ))
    eff_row = max(1, int(row_bytes))
    eff_stride = max(eff_row, int(stride_bytes))
    rows = int(panel_rows) if (panel_rows is not None and int(panel_rows) > 0) else 0
    if rows <= 0:
        op = getattr(context, "op", None)
        shape = getattr(op, "local_shape", ()) or ()
        if len(shape) >= _GEMM_SHAPE_AXES:
            rows = max(1, int(shape[-1]))
    # Coalesce concurrent wave N-tiles across the shared AddressRun union for
    # grouped ops and for sector-complete dense ND waves (row_bytes >= sector).
    # Sub-sector dense ND tiles (row_bytes < sector) retain per-AIC sector and
    # strided turnaround caps because each AIC issues sub-line bursts.
    if is_grouped or (eff_row >= sector and eff_row < eff_stride and int(active_cores) > 1):
        nn = (
            max(1, int(nn_tiles))
            if (nn_tiles is not None and int(nn_tiles) > 0)
            else max(1, math.ceil(eff_stride / eff_row))
        )
        eff_wave_tiles = (
            tuple(wave_tiles)
            if wave_tiles is not None
            else _group_major_wave_tiles(
                wave_start=int(wave_start), active_tiles=int(active_cores),
                nn_tiles=nn, row_bytes=eff_row, stride_bytes=eff_stride,
                group_rows=group_rows, tile_m=tile_m, m_tiles=m_tiles,
                first_m_only=first_m_only,
            )
        )
        if eff_wave_tiles:
            wave_bw = _grouped_wave_bandwidth_bps(
                context, wave_tiles=eff_wave_tiles, stride_bytes=eff_stride,
                panel_rows=max(1, rows), sector_bytes=sector,
                p01_cold=p01_cold, hbm_rd=hbm_rd, cache_disable=cache_disable,
            )
            if wave_bw is not None and wave_bw > 0.0:
                if is_grouped and is_full_row_coalesced and hbm_rd is not None and active_cores >= cores:
                    waves = float(math.ceil(max(1, int(total_tiles)) / cores))
                    if waves > GROUPED_HBM_RAMP_WAVES and wave_bw >= hbm_rd:
                        return hbm_rd
                return wave_bw
    sector_eff = panel_sector_efficiency(
        row_bytes=eff_row, stride_bytes=eff_stride, rows=rows, sector_bytes=sector)
    cap = p01_cold * sector_eff
    if hbm_rd is not None:
        cap = min(cap, hbm_rd)
    if eff_row < eff_stride:
        if not (cache_disable and is_arch35_context(context)):
            strided = primitive_p01_strided_cold_bps(context, row_bytes, stride_bytes)
            if strided is not None:
                cap = min(cap, strided)
        if not cache_disable:
            stride_conflict = primitive_p05_stride_conflict_bps(context, stride_bytes)
            if stride_conflict is not None:
                cap = min(cap, stride_conflict)
        return cap
    return min(hbm_rd, cap) if hbm_rd is not None else cap


def _grouped_wave_inv_bw(
    context, *, cold_tiles: int, cores: int, row_bytes: int, stride_bytes: int,
    is_full_row_coalesced: bool, nn: int, m_tiles: int | None,
    weight_cache_disable: bool | None, panel_rows: int | None,
    group_rows: Sequence[int] | None, tile_m: int | None, first_m_only: bool,
) -> float | None:
    """Evaluate exact grouped wave inverse-bandwidth, folding only identical geometries."""
    eff_row = max(1, int(row_bytes))
    eff_stride = max(eff_row, int(stride_bytes))
    expert_m = _grouped_expert_m_tiles(
        group_rows=group_rows, tile_m=tile_m, m_tiles=m_tiles,
        nn_tiles=nn, total_tiles=cold_tiles,
    )
    sched_tiles = (
        sum(expert_m) * nn if group_rows is not None else int(cold_tiles)
    )
    if sched_tiles <= 0:
        return None
    sched_full, sched_tail = divmod(sched_tiles, cores)
    uniform = bool(expert_m) and len(set(expert_m)) == 1 and expert_m[0] > 0
    folded: dict[tuple, tuple[tuple[tuple[int, int, int], ...], int, int]] = {}
    if sched_full > 0:
        if uniform:
            expert_tiles = expert_m[0] * nn
            period_waves = max(1, expert_tiles // math.gcd(expert_tiles, cores))
            sampled = min(sched_full, period_waves)
        else:
            period_waves = 0
            sampled = sched_full
        for wave_idx in range(sampled):
            repeats = (
                (sched_full - 1 - wave_idx) // period_waves + 1
                if uniform else 1
            )
            w_tiles = _group_major_wave_tiles(
                wave_start=wave_idx * cores, active_tiles=cores, nn_tiles=nn,
                row_bytes=eff_row, stride_bytes=eff_stride,
                group_rows=group_rows, tile_m=tile_m, m_tiles=m_tiles,
                first_m_only=first_m_only,
            )
            if not w_tiles:
                continue
            w_coal = is_full_row_coalesced and (len(w_tiles) >= nn)
            key = (cores, _grouped_wave_geometry_key(
                w_tiles, stride_bytes=eff_stride, wave_coalesced=w_coal,
            ))
            prev = folded.get(key)
            folded[key] = (w_tiles, cores, (prev[2] if prev is not None else 0) + repeats)
    if sched_tail > 0:
        w_tiles = _group_major_wave_tiles(
            wave_start=sched_full * cores, active_tiles=sched_tail, nn_tiles=nn,
            row_bytes=eff_row, stride_bytes=eff_stride,
            group_rows=group_rows, tile_m=tile_m, m_tiles=m_tiles,
            first_m_only=first_m_only,
        )
        if w_tiles:
            w_coal = is_full_row_coalesced and (len(w_tiles) >= nn)
            key = (sched_tail, _grouped_wave_geometry_key(
                w_tiles, stride_bytes=eff_stride, wave_coalesced=w_coal,
            ))
            prev = folded.get(key)
            folded[key] = (w_tiles, sched_tail, (prev[2] if prev is not None else 0) + 1)
    inv_bw = 0.0
    for (_w_cores, (_cold_cnt, w_coal, _spans)), (w_tiles, wave_cores, mult) in folded.items():
        w_cold = len(w_tiles)
        bw_wave = primitive_cold_hbm_bps(
            context, active_cores=wave_cores, row_bytes=row_bytes,
            stride_bytes=stride_bytes, total_tiles=cold_tiles,
            is_grouped=True, is_full_row_coalesced=w_coal,
            m_tiles=m_tiles, weight_cache_disable=weight_cache_disable,
            panel_rows=panel_rows, nn_tiles=nn,
            group_rows=group_rows, tile_m=tile_m,
            first_m_only=first_m_only, wave_tiles=w_tiles,
        )
        if bw_wave is None or bw_wave <= 0.0:
            return None
        inv_bw += float(mult * w_cold) / bw_wave
    return inv_bw if inv_bw > 0.0 else None


def primitive_wave_cold_hbm_per_owner_bps(
    context, *, cold_tiles: int, row_bytes: int, stride_bytes: int,
    is_grouped: bool, is_full_row_coalesced: bool = False, nn_tiles: int = 1,
    m_tiles: int | None = None, weight_cache_disable: bool | None = None,
    panel_rows: int | None = None, group_rows: Sequence[int] | None = None,
    tile_m: int | None = None, first_m_only: bool = False,
) -> float | None:
    """Per-owner cold-HBM cap solving the shared-HBM fluid Engine wave equation.

    On the Engine, ``full_waves`` of ``cores`` owners followed by ``tail``
    owners complete in ``F*C/min(H, C*c) + T/min(H, T*c)``. Solving that
    equation for ``c`` against physical ``F*C/bw_full + T/bw_tail`` avoids
    double-throttling tail waves when the full waves already saturate ``H``.
    Grouped ops evaluate the exact per-wave ``AddressRun`` union over
    ``(expert, M tile, K-panel, N-offsets, wave)`` and fold only identical
    physical wave geometries.
    """
    if getattr(context, "primitive_table", None) is None or cold_tiles < 1:
        return None
    cores = max(1, int(getattr(context, "core_count", 1) or 1))
    full_waves, tail = divmod(int(cold_tiles), cores)
    max_waves = full_waves + (1 if tail > 0 else 0)
    nn = max(1, int(nn_tiles))
    if is_grouped:
        inv_bw = _grouped_wave_inv_bw(
            context, cold_tiles=cold_tiles, cores=cores,
            row_bytes=row_bytes, stride_bytes=stride_bytes,
            is_full_row_coalesced=is_full_row_coalesced, nn=nn,
            m_tiles=m_tiles, weight_cache_disable=weight_cache_disable,
            panel_rows=panel_rows, group_rows=group_rows,
            tile_m=tile_m, first_m_only=first_m_only,
        )
        if inv_bw is None or inv_bw <= 0.0:
            return None
    else:
        inv_bw = 0.0
        if full_waves > 0:
            period = (
                max(1, nn // math.gcd(nn, cores))
                if (not first_m_only and cores < nn and full_waves > 1)
                else 1
            )
            sampled = min(full_waves, period)
            for wave_idx in range(sampled):
                repeats = (
                    (full_waves - 1 - wave_idx) // period + 1
                    if period > 1 else full_waves
                )
                bw_full = primitive_cold_hbm_bps(
                    context, active_cores=cores, row_bytes=row_bytes,
                    stride_bytes=stride_bytes, total_tiles=cold_tiles,
                    is_grouped=False, is_full_row_coalesced=is_full_row_coalesced,
                    m_tiles=m_tiles, weight_cache_disable=weight_cache_disable,
                    panel_rows=panel_rows, nn_tiles=nn,
                    wave_start=wave_idx * cores, group_rows=group_rows,
                    tile_m=tile_m, first_m_only=first_m_only,
                )
                if bw_full is None or bw_full <= 0.0:
                    return None
                inv_bw += float(repeats * cores) / bw_full
        if tail > 0:
            tail_coalesced = is_full_row_coalesced and (tail >= nn)
            bw_tail = primitive_cold_hbm_bps(
                context, active_cores=tail, row_bytes=row_bytes,
                stride_bytes=stride_bytes, total_tiles=cold_tiles,
                is_grouped=False, is_full_row_coalesced=tail_coalesced,
                m_tiles=m_tiles, weight_cache_disable=weight_cache_disable,
                panel_rows=panel_rows, nn_tiles=nn,
                wave_start=full_waves * cores, group_rows=group_rows,
                tile_m=tile_m, first_m_only=first_m_only,
            )
            if bw_tail is None or bw_tail <= 0.0:
                return None
            inv_bw += float(tail) / bw_tail
        if inv_bw <= 0.0:
            return None
    cap = float(max_waves) / inv_bw
    hbm_name = (getattr(context, "resource_names", None) or {}).get("hbm")
    hbm_die_bps = (
        float(context.rates[hbm_name]) * MS_PER_SECOND
        if (hbm_name and hbm_name in getattr(context, "rates", {}))
        else (primitive_p01_hbm_read_bps(context) or 0.0)
    )
    if full_waves > 0 and tail > 0 and hbm_die_bps > 0.0 and (cap * float(cores)) > hbm_die_bps:
        # Full waves are saturated by shared Engine HBM ``hbm_die_bps``; solve
        # remaining tail-wave budget ``inv_bw - F*C/H`` for per-owner cap ``c``.
        tail_budget = inv_bw - float(full_waves * cores) / hbm_die_bps
        if tail_budget > 0.0:
            return min(hbm_die_bps / float(tail), 1.0 / tail_budget)
        return hbm_die_bps / float(tail)
    return cap


def streamk_fixup_latency_ms(
    context, *, k_splits: int, used_cores: int,
) -> float:
    """Upstream DAV_3510 Stream-K AIV fixup loop setup + cross-core sync."""
    if k_splits <= 1:
        return 0.0
    is_arch35 = is_arch35_context(context)
    neg_ms = 0.0
    if is_arch35:
        clock_hz = primitive_core_clock_hz(context)
        cores = max(1, int(getattr(context, "core_count", 1) or 1))
        used = max(1, min(cores, int(used_cores)))
        if clock_hz is not None and clock_hz > 0.0:
            cycles = float(k_splits) * STREAMK_NEG_CYCLES_PER_SPLIT + STREAMK_NEG_BASE_CYCLES
            neg_ms = (cycles / clock_hz) * MS_PER_SECOND * (float(cores) / float(used))
    if getattr(context, "primitive_table", None) is None:
        return neg_ms
    if is_arch35:
        sync_ms = (
            primitive_p13_sync_ms(context, "mode0_aiv_barrier_ns")
            + primitive_p13_sync_ms(context, "mode4_intra_block_ns")
        )
    else:
        sync_ms = primitive_p13_sync_ms(context, "mode0_aic_barrier_ns")
    if sync_ms <= 0.0:
        sync_ms = primitive_p13_sync_ms(context, "mode0_aic_barrier_ns")
    return neg_ms + sync_ms


def _pure_aic_launch_ms(context) -> float:
    """Pure-AIC RTS/STARS dispatch + Cube pipe fill/drain from L0 P02/P03/P15."""
    issue_ms = _primitive_band_ms(context, "P15_rts_stars", "issue_interval_ns")
    pipe_ms = (
        _primitive_band_ms(context, "P02_load_data", "setup_ns")
        + _primitive_band_ms(context, "P03_fixpipe", "setup_ns")
    )
    return issue_ms + pipe_ms


def _mix_aic_launch_ms(context) -> float:
    """MIX_AIC Stream-K dual-side AIC+AIV dispatch + Cube pipe setup from L0 P02/P03/P15.

    Cross-core Stream-K synchronization (1x mode-4 NotifyVector/WaitForCube +
    1x AIV SyncAll per kernel_matmul_streamk.h:187,205-206) is charged once at
    the ``split_sync`` dependency via ``streamk_fixup_latency_ms``.
    """
    issue_ms = _primitive_band_ms(context, "P15_rts_stars", "issue_interval_ns")
    pipe_ms = (
        _primitive_band_ms(context, "P02_load_data", "setup_ns")
        + _primitive_band_ms(context, "P03_fixpipe", "setup_ns")
    )
    return MIX_AIC_SUBBLOCK_DISPATCHES * issue_ms + pipe_ms


def matrix_kernel_setup_ms(
    context, *, is_streamk: bool = False, declared_groups: int = 1,
) -> float:
    """Additive device-side setup from calibrated L0 primitives + groupListGm scalar scan."""
    if getattr(context, "primitive_table", None) is None:
        return 0.0
    if is_streamk:
        base_ms = _mix_aic_launch_ms(context)
    elif is_arch35_context(context):
        base_ms = _pure_aic_launch_ms(context)
    else:
        # On DAV_2201 pure-AIC MatMulV3, AIC launch overlaps steady execution and
        # acts as an inclusive minimum_ms floor (see matrix_kernel_floor_ms).
        base_ms = 0.0
    clock_hz = primitive_core_clock_hz(context)
    scan_ms = (
        (float(declared_groups) * GROUP_LIST_SCALAR_LOAD_CYCLES / clock_hz) * MS_PER_SECOND
        if (int(declared_groups) > 1 and clock_hz is not None and clock_hz > 0.0)
        else 0.0
    )
    return base_ms + scan_ms


def matrix_kernel_floor_ms(context) -> float:
    """Inclusive pure-AIC kernel floor from calibrated L0 P15/P02/P03/P16 primitives."""
    if getattr(context, "primitive_table", None) is None:
        return 0.0
    return _pure_aic_launch_ms(context)
