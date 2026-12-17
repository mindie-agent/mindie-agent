# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Gate boundaries, physical versus calibrated provenance, and independent pipe demand."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from mindie_agent.sim.api import (
    FormulaKernelEvaluation,
    FormulaKernelSpec,
    FormulaTensorSpec,
    RooflineTier,
    evaluate_formula_kernel,
    score_measured_kernel,
)
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die

pytestmark = pytest.mark.tier0
_SKU = "Ascend950DT_9582"
_T = FormulaTensorSpec
_MIB = 1024**2


def _read_write(read: int, write: int) -> FormulaKernelSpec:
    return FormulaKernelSpec(
        "transfer", ("stream",),
        inputs=(_T("x", (read,), "int8"),) if read else (),
        outputs=(_T("y", (write,), "int8"),) if write else (),
    )


@pytest.fixture(scope="module")
def compute() -> FormulaKernelEvaluation:
    return evaluate_formula_kernel(
        FormulaKernelSpec("matrix", ("A @ B",), matrix_flops=(("bf16", 2 * 4096**3),)), _SKU,
    )


@pytest.fixture(scope="module")
def memory() -> FormulaKernelEvaluation:
    return evaluate_formula_kernel(_read_write(200 * _MIB, 100 * _MIB), _SKU)


@pytest.mark.parametrize(("tier", "bar", "warn"), (("deepseek_strict", 0.90, 0.85), ("standard", 0.85, 0.80)))
def test_compute_tier_and_warning_edges(
    compute: FormulaKernelEvaluation, tier: RooflineTier, bar: float, warn: float,
) -> None:
    for rate, verdict in ((bar, "pass"), (bar - 0.001, "warn_headroom"), (warn, "warn_headroom"),
                          (warn - 0.001, "fail_below_bar")):
        card = score_measured_kernel(compute, compute.cube_us / rate, tier=tier)
        assert card.regime == "compute_bound" and card.verdict == verdict
        assert card.target_bar == bar and card.observed_metric_name == "mfu"
        assert card.mfu.value == pytest.approx(rate) and card.theoretical_max_mfu == 1
        assert card.achieved_tflops.value == pytest.approx(rate * card.cube_peak_flops_per_s / 1e12)
        assert card.mbu.value == 0 and card.achieved_hbm_gbps.value == 0


@pytest.mark.parametrize(("tier", "bar", "warn"), (("deepseek_strict", 0.55, 0.48), ("standard", 0.50, 0.43)))
def test_hbm_tier_and_warning_edges(
    memory: FormulaKernelEvaluation, tier: RooflineTier, bar: float, warn: float,
) -> None:
    for rate, verdict in ((bar, "pass"), (bar - 0.001, "warn_headroom"), (warn, "warn_headroom"),
                          (warn - 0.001, "fail_below_bar")):
        card = score_measured_kernel(memory, memory.hbm_us / rate, tier=tier)
        assert card.regime == "hbm_bound" and card.verdict == verdict
        assert card.target_bar == bar and card.observed_metric_name == "mbu"
        assert card.mbu.value == pytest.approx(rate) and card.theoretical_max_mfu == 0
        assert card.achieved_hbm_gbps.value == pytest.approx(rate * card.directional_hbm_peak_bytes_per_s / 1e9)
        assert card.headroom_x.value == pytest.approx(1 / rate)
        assert card.dominant_pipe_util.value == pytest.approx(rate)


def test_tiny_projection_bars_do_not_override_inverted_physics() -> None:
    tiny = evaluate_formula_kernel(_read_write(_MIB, 0), _SKU)
    assert tiny.l_star_us < tiny.launch_floor_us <= tiny.projected_us
    for multiple, verdict in ((1.5, "pass"), (1.501, "warn_headroom"), (2, "warn_headroom"), (2.01, "fail_below_bar")):
        card = score_measured_kernel(tiny, tiny.projected_us * multiple)
        assert card.regime == "launch_bound" and card.verdict == verdict
        assert card.observed_metric_name == "vs_projected_ratio"
        assert card.vs_projected_ratio.value == pytest.approx(multiple)
    assert score_measured_kernel(tiny, tiny.l_star_us / 1.019).verdict == "pass"
    inverted = score_measured_kernel(tiny, tiny.l_star_us / 1.021)
    assert not inverted.physics_consistent.value and inverted.verdict == "fail_physics_inversion"
    assert "Physics inversion" in inverted.diagnosis
    assert inverted.mbu.value > 1 and inverted.dominant_pipe_util.value > 1


@pytest.mark.parametrize(("spec", "pipe", "regime"), (
    (FormulaKernelSpec("fix", ("store",), fixpipe_bytes=512 * _MIB), "fixpipe", "fixpipe_bound"),
    (FormulaKernelSpec("vec", ("add",), vector_ops_fp32=512 * _MIB), "vector", "vector_bound"),
    (FormulaKernelSpec("link", ("send",), link_bytes=512 * _MIB), "link", "link_bound"),
    (FormulaKernelSpec("load", ("copy",), mte2_bytes=512 * _MIB), "mte2", "hbm_bound"),
    (FormulaKernelSpec("store", ("copy",), mte3_bytes=512 * _MIB), "mte3", "hbm_bound"),
    (FormulaKernelSpec("reuse", ("cache",), l2_bytes=512 * _MIB), "l2", "hbm_bound"),
))
def test_pipe_constraints_are_independent_of_dram(spec: FormulaKernelSpec, pipe: str, regime: str) -> None:
    result = evaluate_formula_kernel(spec, _SKU)
    assert result.l_star_us == result.resource_limit_us >= 15
    strict = score_measured_kernel(result, result.l_star_us / 0.70)
    slow = score_measured_kernel(result, result.l_star_us / 0.60)
    standard = score_measured_kernel(result, result.l_star_us / 0.60, tier="standard")
    assert slow.dominant_pipe == pipe and slow.regime == regime
    assert slow.observed_metric_name == "dominant_pipe_util" and slow.mbu.value == 0
    assert slow.verdict == "fail_below_bar" and strict.verdict == standard.verdict == "pass"
    assert strict.to_dict()[pipe + "_floor_us"] == result.l_star_us


@pytest.mark.parametrize(("r", "w"), ((1, 0), (0, 1), (1, 1), (2, 1), (1, 4), (3, 2), (7, 2)))
def test_directional_hbm_interpolation_uses_all_four_measured_anchors(r: int, w: int) -> None:
    unit = 16 * _MIB
    env = resolve_hardware_env(_SKU)
    rates = env.rate_overlay.value
    read = 1e6 * unit / rates.hbm_read_bytes_per_s.value
    write = 1e6 * unit / rates.hbm_write_bytes_per_s.value
    pair = 1e6 * unit * 2 / rates.hbm_rw11_bytes_per_s.value
    triple = 1e6 * unit * 3 / rates.hbm_rw21_bytes_per_s.value
    result = evaluate_formula_kernel(_read_write(r * unit, w * unit), _SKU)
    assert result.hbm_read_us == pytest.approx(r * read)
    assert result.hbm_write_us == pytest.approx(w * write)
    blocks_21 = min(w, max(0, r - w))
    blocks_11 = min(w - blocks_21, r - 2 * blocks_21)
    timed = (blocks_21 * triple + blocks_11 * pair + max(0, w - r) * write + max(0, r - 2 * w) * read)
    assert result.hbm_us == pytest.approx(timed)
    assert result.projected_us >= result.hbm_us
    if (r, w) == (1, 0):
        cold = dict(env.routing_dma_ramps[0])[unit] * 1000
        assert result.projected_hbm_us == pytest.approx(cold) and cold > result.hbm_us


@pytest.mark.parametrize(("read", "write"), ((1, 0), (0, 1), (1, 1), (9, 1), (1, 3)))
def test_cold_transfer_never_gets_faster_at_the_ramp_boundary(read: int, write: int) -> None:
    projections: list[float] = []
    for size in (16, 32, 63, 64, 65, 80, 96, 127, 128, 129, 256):
        r = size * _MIB * read // (read + write)
        w = size * _MIB - r
        result = evaluate_formula_kernel(_read_write(r, w), _SKU)
        assert result.hbm_us <= result.projected_hbm_us <= result.projected_us
        projections.append(result.projected_hbm_us)
    assert projections == sorted(projections)


def test_explicit_table_binding_and_bundled_calibration_have_identical_prices() -> None:
    die = parse_hardware({"backend": "ascend", "sku": _SKU}).dies[0]
    env = resolve_hardware_env(_SKU)
    table = load_primitives(_SKU)
    spec = replace(_read_write(17 * _MIB, _MIB), fixpipe_bytes=111 * _MIB, cross_core_barriers=4)
    implicit = evaluate_formula_kernel(spec, _SKU)
    assert implicit == evaluate_formula_kernel(spec, datapath_for_die(die))
    assert implicit == evaluate_formula_kernel(spec, die, primitive_table=Slot.of(table))
    bound = evaluate_formula_kernel(spec, die, primitive_table=Slot.of(env.primitive_binding))
    # A verified binding carries the manifest's digest, while a materialized
    # table carries the digest of the parsed canonical envelope.
    digest = env.primitive_binding.manifest_sha256
    assert bound == replace(implicit, calibration_sha256=digest, projection_calibration_sha256=digest)
    assert implicit.calibration_sha256 == table.canonical_envelope_sha256()
    p50 = env.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value
    assert implicit.fixpipe_us == pytest.approx(1e6 * spec.fixpipe_bytes / env.chip_physical_upper_rate("fixpipe"))
    assert implicit.projected_fixpipe_us == pytest.approx(1e6 * spec.fixpipe_bytes / (p50 * die.aic_count))
    assert implicit.projected_fixpipe_us > implicit.fixpipe_us
    pinned = evaluate_formula_kernel(spec, die)
    assert not pinned.calibration_sha256 and pinned.projection_calibration_sha256 == implicit.calibration_sha256
    assert pinned.projected_hbm_us == implicit.projected_hbm_us


@pytest.mark.parametrize("aic", (True, False))
def test_waves_skew_and_barriers_only_affect_projection(aic: bool) -> None:
    if aic:
        spec = FormulaKernelSpec("mm", ("C = A B",), matrix_flops=(("bf16", 2 * 4096**3),))
        schedule = replace(spec, num_aic_tiles=33)
        expected = 64 / 33
    else:
        spec = FormulaKernelSpec("vector", ("add",), vector_ops_fp32=256 * _MIB)
        schedule = replace(spec, num_aiv_tiles=65)
        expected = 128 / 65
    schedule = replace(schedule, load_skew_ratio=1.2, cross_core_barriers=5)
    base, planned = (evaluate_formula_kernel(item, _SKU) for item in (spec, schedule))
    assert base.l_star_us == planned.l_star_us
    assert planned.aic_wave_ratio * planned.aiv_wave_ratio == expected
    env = resolve_hardware_env(_SKU)
    delay = 5 * env.primitive_binding.dispatch_envelope.value.aiv_barrier_ms * 1000
    assert planned.barrier_us == pytest.approx(delay) and delay > 0
    assert planned.projected_us == pytest.approx(base.projected_us * expected * 1.2 + delay)
    assert base.abi_signature_id != planned.abi_signature_id


def test_mixed_precision_serialization_and_low_intensity_ceiling() -> None:
    spec = replace(
        _read_write(256 * _MIB, 128 * _MIB),
        matrix_flops=(("bf16", 1e9), ("mxfp8", 3e9), ("bf16", 1e9)), vector_ops_fp32=1234,
    )
    result = evaluate_formula_kernel(spec, _SKU)
    card = score_measured_kernel(result, result.l_star_us * 2)
    assert card.cube_precision == "bf16"
    assert card.cube_floor_us == pytest.approx(1e6 * (2e9 + 3e9 / 2) / card.cube_peak_flops_per_s)
    assert card.total_flops == 5e9 + 1234
    assert card.arithmetic_intensity_flops_per_byte == pytest.approx(card.total_flops / (384 * _MIB))
    assert card.ridge_point_flops_per_byte == card.cube_peak_flops_per_s / card.directional_hbm_peak_bytes_per_s
    assert card.theoretical_max_mfu == pytest.approx(
        card.arithmetic_intensity_flops_per_byte / card.ridge_point_flops_per_byte
    )
    assert card.mfu.value < card.theoretical_max_mfu < 1.0
    assert json.loads(json.dumps(card.to_dict(), allow_nan=False))["mbu"] == pytest.approx(0.5)
    unmeasured = score_measured_kernel(result)
    assert unmeasured.verdict == "unmeasured" and not unmeasured.mbu.present and not unmeasured.mfu.present
    assert unmeasured.to_dict()["physics_consistent"] is None


@pytest.mark.parametrize("bad", (0.0, -1.0, True, float("inf"), float("nan")))
def test_invalid_timing_cannot_hide_as_missing(compute: FormulaKernelEvaluation, bad: float) -> None:
    with pytest.raises(ModelingError, match="positive_measured_us"):
        score_measured_kernel(compute, bad)
