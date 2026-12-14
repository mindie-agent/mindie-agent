# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sealed hardware observations, physical bounds and device-side pinned DMA."""

import os
from statistics import linear_regression

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import compute_envelope_sha256, parse_primitive_table
from mindie_agent.sim.primitives.sealer import (
    build_primitive_table_with_diagnostics,
    update_manifest,
)
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import encode_json
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_A3 = "Ascend910_9362"
_A3_WIDE = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_P01 = "P01_datacopy"
_P05 = "P05_l2_residency_reuse"
_P18 = "P18_hccl_collective_band"
_P20 = "P20_host_dma_sync"


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die")
def test_pinned_graph_copy_round_trip_on_assigned_die():
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    ordinal = torch.npu.current_device()
    sku = torch.npu.get_device_name(ordinal)
    assert sku in {_A3, _A3_WIDE, _A5}, f"unsupported hardware for this live contract: {sku}"
    table = load_primitives(sku, require_calibrated=True)
    dma = table.cell(_P20)
    size = dma.parameters["metric_diagnostics"]["pinned_h2d_startup_ns"]["payload_bytes"]
    src = torch.zeros((size,), dtype=torch.uint8, pin_memory=True)
    dst = torch.empty_like(src, pin_memory=True)
    device = torch.empty((size,), dtype=torch.uint8, device=torch.device("npu", ordinal))
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        device.copy_(src, non_blocking=True)
        dst.copy_(device, non_blocking=True)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            device.copy_(src, non_blocking=True)
            dst.copy_(device, non_blocking=True)
        first = torch.npu.Event(enable_timing=True)
        last = torch.npu.Event(enable_timing=True)
        for value in (17, 193):
            src.fill_(value)
            dst.zero_()
            first.record(stream)
            for _ in range(32):
                graph.replay()
            last.record(stream)
            stream.synchronize()
            assert torch.equal(src, dst)
            elapsed_ns = first.elapsed_time(last) * 1e6
            # Two serial directions, each at most its physical one-way port rate.
            minimum_ns = sum(
                size * 1e9 / dma.metrics[f"host_{direction}_bytes_per_s"].certified_upper_capacity
                for direction in ("h2d", "d2h")
            )
            assert elapsed_ns >= 32 * minimum_ns
            assert dma.metrics["pinned_dma_startup_ns"].p50.value > 0


def _seal(sku, payload):
    return build_primitive_table_with_diagnostics(
        sku=sku, cann_version="9.3.0.P253", endpoint_alias="example", campaign_id="microbench",
        raw_measurements=payload,
    )


@pytest.mark.parametrize(("sku", "alpha"), [
    ("Ascend910B4", 1.346356), (_A3, 1.354732), (_A3_WIDE, 1.341709), (_A5, 1.297963),
])
def test_native_mixed_turnaround_and_raw_capacity_knee(sku, alpha):
    table = load_primitives(sku, require_calibrated=True)
    cell = table.cell(_P01)
    observed = cell.metrics["hbm_rw_alpha"]
    evidence = cell.parameters["metric_diagnostics"]["hbm_rw_alpha"]
    assert evidence["capture_uri"] == table.provenance.capture_uri
    assert observed.p50.value == evidence["observed_p50"] == alpha
    assert evidence["observed_p05"] <= alpha <= evidence["observed_p99"] <= 2
    assert observed.cv_pct.value == evidence["cv_pct"] <= 5
    l2 = table.cell(_P05)
    assert l2.metrics["l2_effective_fraction"].p50.value == min(1, l2.parameters["raw_observed_knee_ratio"])


@pytest.mark.parametrize("sku", [_A3, _A3_WIDE, _A5])
def test_sealed_saturation_curves_on_native_die(sku):
    table = load_primitives(sku)
    hw = resolve_hardware_env(sku)
    count = table.provenance.silicon_fingerprint.aic_count
    params = table.cell(_P01).parameters
    warm = params["mte2_aic_warm_scaling_bps"]
    cold = params["mte2_aic_cold_scaling_bps"]
    assert hw.warm_aic_mte2_bw(count).value == warm[str(count)] == table.sim_rate_p50(_P05, "l2_die_bytes_per_s")
    assert hw.cold_aic_hbm_bw(count).value == cold[str(count)] <= table.sim_rate_p50(_P01, "hbm_read_bytes_per_s")
    assert hw.cold_aic_hbm_bw(3).value == pytest.approx((cold["2"] + cold["4"]) / 2)
    assert hw.warm_aic_mte2_bw(3).value == pytest.approx((warm["2"] + warm["4"]) / 2)
    assert not hw.warm_aic_mte2_bw(count + 1).found
    assert not resolve_hardware_env(sku, mode="disabled").cold_aic_hbm_bw(1).found
    with pytest.raises(ModelingError, match="aic_read_count_invalid"):
        hw.cold_aic_hbm_bw(0)
    slow = resolve_hardware_env(sku, observed_aicore_freq_mhz=Slot.of(hw.observed_clock.value.calibration_clock_mhz / 2))
    assert slow.warm_aic_mte2_bw(2).value == warm["2"] / 2
    assert slow.cold_aic_hbm_bw(2).value == cold["2"]


def test_upper_bound_rejections_and_valid_physical_knee():
    payload, conflicts, _ = _seal(_A5, {
        _P01: {"hbm_rw_alpha": [1.35, 1.36, 1.37]},
        "P02_load_data": {"l1_to_l0b_transpose_bytes_per_s_per_aic": [410e9, 411e9]},
        "P04_mte3_store": {"atomic_rmw_bytes_per_s": [1439e9, 1440e9]},
        _P05: {"l2_effective_fraction": [1.02, 1.03, 1.04]},
    })
    assert not conflicts
    table = parse_primitive_table(payload)
    assert table.cell(_P01).metrics["hbm_rw_alpha"].p50.value == 1.36
    assert table.cell("P02_load_data").metrics["l1_to_l0b_transpose_bytes_per_s_per_aic"].p50.value == 410.5e9
    assert table.cell("P04_mte3_store").metrics["atomic_rmw_bytes_per_s"].p50.value == 1439.5e9
    assert table.cell(_P05).parameters["raw_observed_knee_ratio"] == 1.03
    assert table.cell(_P05).metrics["l2_effective_fraction"].p50.value == 1
    invalid, conflicts, _ = _seal(_A5, {
        _P01: {"hbm_rw_alpha": [2.01, 2.01]},
        _P05: {"l2_effective_fraction": [1.01] * 19 + [1.9]},
        "P02_load_data": {"l1_to_l0b_transpose_bytes_per_s_per_aic": [1e12] * 3},
        "P04_mte3_store": {"atomic_rmw_bytes_per_s": [5e12] * 3},
        _P20: {"pinned_h2d_startup_ns": [3000.0] * 19 + [4100.0]},
    })
    assert len(conflicts) == 5
    for row in conflicts:
        metric = row["metric"]
        assert "p50" not in invalid["primitives"][row["primitive"]]["metrics"][metric]
        if metric in {"l2_effective_fraction", "pinned_h2d_startup_ns"}:
            assert row["reason"].startswith("cv_exceeds_5pct")


@pytest.mark.parametrize(("sku", "h2d", "d2h"), [
    (_A3, 229.37485, 158.96922), (_A3_WIDE, 229.37485, 158.96922), (_A5, 217.72, 250.69),
])
def test_pinned_startup_subtracts_payload_once_and_keeps_root_complex_scope(sku, h2d, d2h):
    cell = load_primitives(sku).cell(_P20)
    for direction, expected in (("h2d", h2d), ("d2h", d2h)):
        rc = cell.metrics[f"host_rc_{direction}_bytes_per_s"]
        assert rc.p50.value == pytest.approx(expected * 1e9)
        assert rc.cv_pct.value <= 5
        assert cell.metrics[f"host_{direction}_bytes_per_s"].p50.value < rc.p50.value <= rc.certified_upper_capacity
        name = f"pinned_{direction}_startup_ns"
        evidence = cell.parameters["metric_diagnostics"][name]
        rows = evidence["source_points"]
        assert all(row["cv_pct"] <= 5 for row in rows.values())
        if sku != _A5 and direction == "d2h":
            assert set(rows) == {"128", "256", "512"}
        fit = linear_regression([int(n) for n in rows], [row["p50_ns"] for row in rows.values()])
        service = evidence["payload_bytes"] * 1e9 / evidence["payload_bytes_per_s"]
        assert evidence["payload_bytes"] == 4096
        assert cell.metrics[name].p50.value == pytest.approx(fit.slope - service, abs=2e-6)
    assert cell.metrics["pinned_dma_startup_ns"].p50.value == max(
        cell.metrics[f"pinned_{direction}_startup_ns"].p50.value for direction in ("h2d", "d2h")
    )


def test_tilelang_manifest_is_revalidated_after_reseal_and_member_change(tmp_path):
    before = load_tilelang_calibration()
    table = load_primitives(_A5)
    assert before.envelope_sha256 == table.envelope_sha256
    payload = table.to_envelope_dict()
    payload["provenance"]["campaign_id"] = "camp-independent-reseal"
    payload["envelope_sha256"] = compute_envelope_sha256(payload)
    member = tmp_path / "arch35_a5_950dt.json"
    member.write_text(encode_json(payload), encoding="utf-8")
    update_manifest(tmp_path / "manifest.json", member, payload)
    after = load_tilelang_calibration(primitives_dir=Slot.of(tmp_path))
    assert after.envelope_sha256 == payload["envelope_sha256"] != before.envelope_sha256
    member.write_text(encode_json(payload) + "\n", encoding="utf-8")
    with pytest.raises(ModelingError, match="sha256_mismatch"):
        load_tilelang_calibration(primitives_dir=Slot.of(tmp_path))


def test_matrix_mode_and_directional_dma_sealing_require_explicit_evidence():
    payload, _, _ = _seal(_A3, {
        _P01: {"mte2_aic_warm_scaling_bps": {"1": [300e9, 302e9], "2": [500e9, 501e9]}},
        "P06_mmad": {"modes": {"int4": [44e12, 45e12]}, "cube_only_modes": {}},
        _P20: {"pinned_h2d_startup_ns": [2400, 2500], "pinned_d2h_startup_ns": [2500, 2600]},
    })
    table = parse_primitive_table(payload)
    assert table.cell("P06_mmad").modes["int4"]["status"] == "unmeasured"
    assert table.cell(_P20).metrics["pinned_dma_startup_ns"].p50.value == 2550
    assert table.cell(_P01).parameters["mte2_aic_warm_scaling_bps"]["2"] == 500.5e9
    for sku in (_A3, _A3_WIDE):
        int4 = load_primitives(sku).cell("P06_mmad").modes["int4"]["cube_only_rate"]
        assert int4.cv_pct.value <= 5
        assert int4.p50.value / load_primitives(sku).provenance.silicon_fingerprint.calibration_clock_mhz.value == pytest.approx(50.918405e12 / 1650)
    with pytest.raises(ValueError, match="p18_single_link_requires_two_rank_all_reduce"):
        _seal(_A5, {_P18: {
            "measured_scope": "node", "measured_world_size": 8, "measured_collective": "all_reduce",
            "link_bytes_per_s": [287e9, 288e9],
        }})


def test_ccu_bus_measurements_stay_scoped_and_reject_noisy_sources():
    hw = resolve_hardware_env(_A5)
    tier = "d2d_intra_node"
    assert hw.primitive_band(_P18, "link_bytes_per_s", mode=tier).value == pytest.approx(47.822592e9)
    assert hw.primitive_band(_P18, "unblocked_bus_128m_bytes_per_s", mode=f"{tier}.CCU_MS.2.allreduce").value == 27.92e9
    assert not hw.primitive_band(_P18, "unblocked_bus_128m_bytes_per_s", mode=f"{tier}.CCU_MS.8.allreduce").found
    assert hw.primitive_band(_P18, "bus_128m_bytes_per_s", mode=f"{tier}.AICPU_TS.8.allreduce").value == 287.7784e9
    assert not hw.primitive_band(_P18, "bus_128m_bytes_per_s", mode=f"{tier}.AICPU_TS.8.allgather").found
    assert hw.primitive_band(_P18, "bus_64m_bytes_per_s", mode=f"{tier}.AICPU_TS.8.allgather").value == 278.0322e9
    packet = load_primitives(_A5).to_envelope_dict()
    curves = packet["primitives"][_P18]["parameters"]["curves_by_topology"]
    curves["CCU_MS"][tier]["2"]["allreduce"]["unblocked_bus_128m_bytes_per_s"]["cv_pct"] = 5.01
    with pytest.raises(ModelingError, match="primitive_collective_point_invalid"):
        parse_primitive_table(packet, verify_envelope=False).binding_bands()


def test_arch35_register_and_ub_paths_preserve_per_owner_units():
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value
    rates = dict(hw.rate_overlay.value.rates)
    for pipe, primitive, metric in (
        ("reg_alu_lanes", "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"),
        ("reg_special_lanes", "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv"),
        ("reg_reduce_lanes", "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv"),
    ):
        assert rates[pipe] == hw.primitive_band(primitive, metric).value * arch.aiv_count
    for pipe in ("reg_ub_accesses", "reg_ub_stores", "reg_data_writes", "reg_shuffle_lanes", "scalar_store_issue"):
        assert arch.chip_pipe_rate(pipe) == pytest.approx(arch.aiv_count * arch.chip_pipe_rate(pipe, active_units=Slot.of(1)))
    service = dict(arch.service_mode_rates_per_s)
    for pipe in ("reg_issue_slots", "mte3_ub_l1", "mte1_l1_ub", "ub_copy"):
        assert service[pipe] > 0
    assert rates["fixpipe"] == rates["fixpipe_out"] < rates["fixpipe_in"]
    assert len({rates["mte1_l0a"], rates["mte1_l0b"], rates["mte1_l0b_transpose"]}) == 3
    peaks = dict(hw.rate_overlay.value.compute_peaks)
    assert peaks["fp4_e2m1"] == peaks["mxfp4"] > peaks["hifloat8"] > peaks["hf32"]


def test_absent_single_link_evidence_never_manufactures_scope_or_peers():
    payload, conflicts, rows = _seal(_A5, {_P18: {"link_bytes_per_s": []}})
    assert conflicts == []
    channels = payload["primitives"][_P18]
    assert channels["status"] == "unmeasured"
    assert not {"measured_scope", "measured_world_size", "measured_collective"}.intersection(channels["parameters"])
    assert {row["reason"] for row in rows if row["primitive"] == _P18} == {"missing_samples"}
    with pytest.raises(ValueError, match="p18_measured_scope_undeclared"):
        _seal(_A5, {_P18: {"startup_blocked_ns": [10, 10]}})
    with pytest.raises(ValueError, match="primitive_samples_array_required:startup_ns"):
        _seal(_A5, {_P18: {"startup_ns": 0}})


def test_sort_mode_must_exist_on_the_selected_die():
    p10 = "P10_sort_topk"
    with pytest.raises(ValueError, match="primitive_sort_algorithm_unsupported"):
        _seal(_A3, {p10: {"measured_algorithm": "masked_hist256", "sort_elems_per_s_per_aiv": [5e9, 5e9]}})
    with pytest.raises(ValueError, match="primitive_sort_modes_unsupported"):
        _seal(_A3, {p10: {"modes": {"masked_hist256": [5e9, 5e9]}}})
    payload, _, _ = _seal(_A5, {p10: {"measured_algorithm": "masked_hist256", "sort_elems_per_s_per_aiv": [5e9, 5e9]}})
    measured = parse_primitive_table(payload).cell(p10)
    assert measured.parameters["sort_algorithm"] == "masked_hist256"
    assert measured.modes["masked_hist256"]["status"] == "calibrated"
    assert measured.modes["sort32_mrgsort4"]["status"] == "unmeasured"
