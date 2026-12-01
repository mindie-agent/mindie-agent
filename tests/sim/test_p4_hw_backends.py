# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import pytest
from mindie_agent.sim.backends import parse_hardware, resolve_ascend_sku
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.custom_hardware import build_custom_hardware_machine
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.schema.common import ModelingError


def _machine(sku, **overrides):
    return parse_hardware({"backend": "ascend", "sku": sku, "num_devices": 16, **overrides})


@pytest.mark.parametrize("sku", ["910_9381", "Ascend910_9382"])
@pytest.mark.parametrize("preset", [None, "a3_16p"])
def test_compact_a3_keeps_eight_physical_ranks(sku, preset):
    hardware = _machine(sku, topology_preset=preset)
    assert hardware.physical_ranks_per_node == hardware.ranks_per_node == 8
    assert [die.node for die in hardware.dies] == [0] * 8 + [1] * 8


def test_compose_preserves_compact_a3_placement_when_a_preset_supplies_defaults():
    case = compose_case("qwen3-32b", {"sku": "Ascend910_9382", "topology_preset": "a3_16p"},
                        tp=16, layers=1)
    hardware = parse_hardware(case["machine"])
    assert hardware.physical_ranks_per_node == hardware.ranks_per_node == 8
    assert {die.node for die in hardware.dies} == {0, 1}


def test_ascend_aliases_and_hbm_capacity():
    assert resolve_ascend_sku("A5-SERVER-DT") == ("Ascend950DT_9581", "a5_server")
    assert _machine("a5-server-dt").dies[0].memory_bytes == 144 * 2**30
    assert _machine("950pr_958b").dies[0].memory_bytes == 112 * 2**30
    access = _machine("910_9382").dies[0].memory_access
    assert (access.l2_sector_bytes, access.hbm_burst_granule_bytes) == (512, 128)


@pytest.mark.parametrize("field", ["effective_uni_bw_gbps", "calibrated_uni_bw_gbps", "derived_uni_bw_gbps"])
def test_effective_link_rate_survives_preset_utilization_and_round_trip(field):
    hardware = _machine(
        "910_9382", topology_preset="a3_8p",
        transfer_channels={"d2d_intra_node": {field: 89.5, "bw_utilization": 0.8}},
    )
    for machine in (hardware, parse_hardware(hardware.to_dict())):
        link = next(link for link in machine.links if link.channel == "d2d_intra_node")
        assert link.capacity_bytes_per_ms == 89.5e6
        assert link.effective_peak_capacity_bytes_per_ms == 196e6


def test_profile_calibration_and_nominal_derating_keep_their_physical_peaks():
    hardware = _machine("800i-a2")
    links = {link.channel: link for link in hardware.links}
    assert links["d2d_intra_node"].semantics == "per_pair"
    assert links["d2d_intra_node"].capacity_bytes_per_ms == 18.2e6
    assert links["d2d_intra_node"].effective_peak_capacity_bytes_per_ms == 24e6
    assert links["d2d_inter_node"].capacity_bytes_per_ms == 20e6
    assert links["d2d_inter_node"].effective_peak_capacity_bytes_per_ms == 25e6
    with pytest.raises(ModelingError, match="transfer_channel_service_exceeds_peak"):
        _machine("800i-a2", transfer_channels={"d2d_intra_node": {"effective_uni_bw_gbps": 25}})


def test_custom_hardware_keeps_shared_service_with_declared_physical_peak():
    hardware = parse_hardware(build_custom_hardware_machine({}, num_devices=2))
    link = next(link for link in hardware.links if link.channel == "d2d_intra_node")
    assert link.semantics == "shared"
    assert link.capacity_bytes_per_ms == 680e6
    assert link.effective_peak_capacity_bytes_per_ms == 800e6


def test_clock_scales_derived_core_rates_once_and_leaves_hbm_and_fabric_invariant():
    sku = "Ascend910_9382"
    nominal = _machine(sku, num_devices=2)
    nominal_clock_mhz = nominal.dies[0].compute_arch.clock_hz / 1e6
    observed = _machine(sku, num_devices=2, observed_aicore_freq_mhz=nominal_clock_mhz / 2)
    derived_nominal = derive_hardware_sku(nominal, sku=sku, aic_count=12)
    derived_observed = derive_hardware_sku(observed, sku=sku, aic_count=12)
    expected = derived_nominal.dies[0]
    for hardware in (derived_observed, parse_hardware(derived_observed.to_dict())):
        die = hardware.dies[0]
        assert die.peak("bf16") == pytest.approx(expected.peak("bf16") / 2)
        assert die.total_rate("mte2_aic") == pytest.approx(expected.total_rate("mte2_aic") / 2)
        assert die.total_rate("hbm") == expected.total_rate("hbm")
        assert hardware.links == derived_nominal.links
        env = resolve_hardware_env(hardware, mode="disabled")
        assert env.native_cube_peak_tflops("bf16") == pytest.approx(die.peak("bf16") / 1e12)
    new_frequency = nominal_clock_mhz * 0.75
    retuned = resolve_hardware_env(derived_observed, mode="disabled", observed_aicore_freq_mhz=new_frequency)
    assert retuned.native_cube_peak_tflops("bf16") == pytest.approx(expected.peak("bf16") * 0.75 / 1e12)


def test_placement_core_override_preserves_hbm_bound_service():
    nominal = _machine("910_9382", num_devices=1).dies[0]
    sized = _machine("910_9382", num_devices=1, devices=[{"device": {"aic_count": 12, "aiv_count": 24}}]).dies[0]
    assert sized.peak("bf16") == pytest.approx(nominal.peak("bf16") / 2)
    assert sized.total_rate("mte2_aic") == pytest.approx(nominal.total_rate("mte2_aic") / 2)
    assert sized.total_rate("hbm") == nominal.total_rate("hbm")
    assert sized.owner_count("vector") == 24
