# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
from dataclasses import replace

import pytest
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, normalize_ascend_machine, profiles
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.custom_hardware import (
    list_custom_hardware_skus,
    parse_hardware,
    resolve_custom_hardware_sku,
    unregister_custom_hardware_sku,
)
from mindie_agent.sim.hub.hardware_env import _ascend_hardware, resolve_hardware_env
from mindie_agent.sim.hub.quant_resolver import (
    resolve_cache_state_abi,
    resolve_checkpoint_quant,
    resolve_checkpoint_weight_quant,
)
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    FusionPassFeatureConfig,
    GraphCaptureFeatureConfig,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    ResolvedFeaturePlan,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("sku", sorted(set(profiles()) | DERIVED_ASCEND_SKUS.keys()))
def test_sku_resolves_each_pipe_to_its_die_total_once(sku):
    machine = _ascend_hardware(sku, None)
    arch = resolve_hardware_env(machine).microarch.value
    scopes = dict(arch.pipe_rate_scopes)
    rates = dict(machine.dies[0].rates)
    assert scopes.keys() == rates.keys()
    assert {scopes[pipe] for pipe in ("mte1", "mte2_aic", "fixpipe")} == {"per_aic"}
    assert {scopes[pipe] for pipe in ("vector", "mte2_aiv", "mte3")} == {"per_aiv"}
    assert scopes["hbm"] == "chip_total"
    units = {"per_aic": arch.aic_count, "per_aiv": arch.aiv_count, "chip_total": 1}
    for name, total in rates.items():
        assert arch.chip_pipe_rate(name) == pytest.approx(total)
        assert arch.chip_pipe_rate(name, active_units=Slot.of(1)) == pytest.approx(total / units[scopes[name]])


@pytest.mark.parametrize("latency", [None, -1, True])
def test_active_channel_requires_declared_finite_latency(latency):
    with pytest.raises(ModelingError, match="transfer_channel_latency_required:d2d_intra_node"):
        normalize_ascend_machine({
            "sku": "Ascend910_9382", "num_devices": 4,
            "transfer_channels": {"d2d_intra_node": {"alpha_us": latency}},
        })


@pytest.mark.parametrize("latency", [float("nan"), float("inf")])
def test_transfer_channel_rejects_nonfinite_wire_latency(latency):
    with pytest.raises(ValueError, match=r'\["alpha_us"\]: non-finite JSON number'):
        normalize_ascend_machine({
            "sku": "Ascend910_9382", "num_devices": 4,
            "transfer_channels": {"d2d_intra_node": {"alpha_us": latency}},
        })


def test_active_channel_preserves_explicit_zero_latency():
    machine = normalize_ascend_machine({
        "sku": "Ascend910_9382", "num_devices": 4,
        "transfer_channels": {"d2d_intra_node": {"alpha_us": 0}},
    })
    assert next(link for link in machine["links"] if link["channel"] == "d2d_intra_node")["latency_us"] == 0


def test_invalid_custom_sku_file_leaves_registry_untouched(tmp_path, monkeypatch):
    path = tmp_path / "skus.json"
    good = {"C2-Hardware-Test": {"aliases": ["C2-Test-Alias"]}}
    path.write_text(json.dumps({"skus": {**good, "C2-Bad": {"hbm_gb": -1}}}), encoding="utf-8")
    monkeypatch.setenv("MINDIE_SIM_CUSTOM_SKUS", str(path))
    with pytest.raises(ModelingError, match="hbm_gb"):
        list_custom_hardware_skus()
    monkeypatch.delenv("MINDIE_SIM_CUSTOM_SKUS")
    assert resolve_custom_hardware_sku("C2-Test-Alias") is None
    assert resolve_custom_hardware_sku("C2-Hardware-Test") is None
    path.write_text(json.dumps({"skus": good}), encoding="utf-8")
    monkeypatch.setenv("MINDIE_SIM_CUSTOM_SKUS", str(path))
    try:
        assert resolve_custom_hardware_sku("c2-test-alias")["sku"] == "C2-Hardware-Test"
        path.unlink()
        with pytest.raises(ModelingError, match="custom_hardware_sku_file_not_found"):
            resolve_custom_hardware_sku("C2-Hardware-Test")
    finally:
        unregister_custom_hardware_sku("C2-Hardware-Test")


def test_a5_p18_service_uses_ub_direct_and_preserves_physical_peak():
    sku = "Ascend950DT_9582"
    table = load_primitives(sku)
    p18 = table.cell("P18_hccl_collective_band")
    mode = "d2d_intra_node"
    machine = parse_hardware({
        "backend": "ascend", "sku": sku, "num_devices": 4, "topology_preset": "a5_server",
        "transfer_channels": {mode: {"effective_uni_bw_gbps": 56}},
    })
    topo = Topology(machine, ParallelSpec(tp=4), primitive_table=table)
    blocked = lower_collective("allreduce", (0, 1), topo, 1 << 20, stack="graph")
    eager = lower_collective("allreduce", (0, 1), topo, 1 << 20, stack="eager")
    hop = blocked.phases[0].transfers[0].hops[0]
    assert blocked.collective_startup_us == pytest.approx(p18.band("startup_blocked_ns", mode=Slot.of(mode)).p50.value / 1e3)
    assert eager.collective_startup_us == pytest.approx(p18.band("startup_ns", mode=Slot.of(mode)).p50.value / 1e3)
    assert hop.pair_capacity_bytes_per_ms == 56e6
    assert hop.flow_cap_bytes_per_ms == pytest.approx(p18.band("link_bytes_per_s", mode=Slot.of(mode)).p50.value / 1e3)
    assert {rate for _, rate in hop.service_resource_capacities} == {hop.flow_cap_bytes_per_ms}

    pcie = _ascend_hardware(sku, "a5_pcie_16p")
    topo = Topology(pcie, ParallelSpec(), primitive_table=table)
    lowered = lower_collective("allreduce", (0, 1), topo, 1 << 20, stack="graph")
    hop = lowered.phases[0].transfers[0].hops[0]
    assert topo.links[hop.link_name].protocol == "PCIe_Gen5"
    assert lowered.collective_startup_us != blocked.collective_startup_us
    assert hop.flow_cap_bytes_per_ms is None
    assert hop.service_resource_capacities == topo.lowered_hop(hop.link_name, hop.source, hop.destination).service_resource_capacities
    hw = resolve_hardware_env(pcie)
    assert hw.primitive_band(p18.primitive_id, "link_bytes_per_s", mode=(mode or "")).value_or(None) is None


def test_core_clock_scales_only_core_rates_and_latencies():
    nominal = resolve_hardware_env("Ascend910_9382")
    slow = resolve_hardware_env("Ascend910_9382", observed_aicore_freq_mhz=Slot.of(900))
    assert slow.observed_clock.value.ratio_vs_nominal == 0.5
    assert slow.native_cube_peak_tflops("bf16") == nominal.native_cube_peak_tflops("bf16") / 2
    assert dict(slow.vector_peaks_tflops)["vector"] == dict(nominal.vector_peaks_tflops)["vector"] / 2
    assert slow.primitive_band("P06_mmad", "cube_only_rate", mode="bf16").value_or(None) == nominal.primitive_band(
        "P06_mmad", "cube_only_rate", mode="bf16",
    ).value_or(None) / 2
    assert slow.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(None) == 2 * nominal.primitive_band(
        "P13_crosscore_sync", "mode2_paired_ns",
    ).value_or(None)
    assert slow.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(None) == nominal.primitive_band(
        "P01_datacopy", "hbm_read_bytes_per_s",
    ).value_or(None)
    assert slow.hbm_peak_gbps == nominal.hbm_peak_gbps
    assert slow.fabric == nominal.fabric
    assert slow.primitive_binding.manifest_sha256 == nominal.primitive_binding.manifest_sha256
    assert slow.primitive_binding.verified_member_hashes == nominal.primitive_binding.verified_member_hashes


def test_fabric_and_task_queue_are_projected_from_runtime_semantics():
    base = resolve_hardware_env("Ascend910_9382")
    runtime = replace(base.runtime_env.value, task_queue_level=0, hccl_intra_roce_enable=True)
    resolved = resolve_hardware_env("Ascend910_9382", runtime_env=Slot.of(runtime))
    node = resolved.fabric.value.tier("d2d_intra_node").value
    roce = base.fabric.value.tier("d2d_inter_node").value
    assert node.protocol == roce.protocol
    assert node.physical_peak_gbps == roce.physical_peak_gbps
    assert node.bw_provenance == "caller_override"
    assert resolved.dispatch_envelope.value.task_queue_level == 0
    assert resolved.dispatch_envelope.value.issue_interval_ms > base.dispatch_envelope.value.issue_interval_ms
    assert resolved.dispatch_envelope.value.npugraph_issue_ms == base.dispatch_envelope.value.npugraph_issue_ms
    assert resolved.env_sha256 != base.env_sha256
    assert base.fabric.value.host_channel_service_gbps("h2d", 16) < base.fabric.value.host_channel_service_gbps("h2d")


def test_direct_fabric_fit_requires_qualification_and_driver_continuity():
    with pytest.raises(ModelingError, match="fabric_fit_unqualified"):
        resolve_hardware_env("a3", driver_version="26.1.1", fabric_profile=Slot.of({"status": "calibrated"}))
    profile = {
        "status": "calibrated", "usable_for_link_override": True, "driver_version": "26.1.1",
        "tiers": {"d2d_intra_node": {"operations": {"allreduce": {
            "qualified": True, "timing_mode": "eager", "beta_ns_per_byte": 0.02, "alpha_us": 1,
        }}}},
    }
    env = resolve_hardware_env("a3", driver_version="26.1.1", fabric_profile=Slot.of(profile))
    assert env.fabric.value.tier("d2d_intra_node").value.service_bw_gbps == 50
    assert env.calibration_receipt.value.driver_version == "26.1.1"
    with pytest.raises(ModelingError, match="CALIBRATION_ENVIRONMENT_CHANGED:driver_version"):
        resolve_hardware_env("a3", driver_version="26.2.rc1", fabric_profile=Slot.of(profile))


def test_split_weight_and_cache_resolution_preserves_roles():
    model = load_model("qwen3-32b")
    hw = resolve_hardware_env("a3")
    weights = resolve_checkpoint_weight_quant(model, hw=Slot.of(hw), runtime_quant=Slot.of("w8a8"))
    features = ResolvedFeaturePlan(
        stack_id="vllm_ascend", feature_track="shipping", phase="prefill", role="pd_prefill", features=(),
        capture=GraphCaptureFeatureConfig(), parallel=ParallelShardingFeatureConfig(), moe=MoeRoutingFeatureConfig(),
        fusions=FusionPassFeatureConfig(), speculative=SpeculativeRecurrentFeatureConfig(),
        serving=ServingAndOffloadFeatureConfig(),
        essence=EngineFeatureEssenceIR(),
    )
    producer = resolve_cache_state_abi(model, hw=Slot.of(hw), weight_quant=weights, feature_plan=Slot.of(features), kv_cache_dtype="c8")
    consumer = resolve_checkpoint_quant(
        model, hw=Slot.of(hw), runtime_quant=Slot.of("w8a8"), feature_plan=Slot.of(replace(features, role="pd_decode")), kv_cache_dtype="c8",
    )
    assert (producer.main_kv_dtype, producer.prefill_kv_handoff_dtype.value) == ("bf16", "int8")
    assert consumer.cache_state_abi.main_kv_dtype == "int8"
    assert consumer.layer_bindings == weights.layer_bindings
    assert weights.layer_bindings[0].post_load_weight_abi.value.physical_matrix_bytes(17, 33, 8) == (561, 1487, 136)
    with pytest.raises(ModelingError, match="step_concrete_deployment_role_required"):
        resolve_cache_state_abi(
            model, hw=Slot.of(hw), weight_quant=weights,
            feature_plan=Slot.of(replace(features, role="pd_disaggregated")), kv_cache_dtype="c8",
        )


def test_mxfp_cache_and_weight_layout():
    model = load_model("qwen3-32b")
    resolved = resolve_checkpoint_quant(model, hw_family="a5", runtime_quant=Slot.of("w4a8_mxfp"), kv_cache_dtype="mxfp8")
    assert resolved.cache_state_abi.kv_layout == "C8_MXFP"
    assert resolved.cache_state_abi.kv_block_size_tokens == 512
    assert resolved.cache_state_abi.fa_quant_mode == "mxfp8_qfa"
    assert resolved.post_load_weight_abi.value.scale_pair_padded


@pytest.mark.parametrize(("sku", "layout", "row_bytes"), [
    ("deepseek-v4-flash", "TURBOQUANT_V4", 258),
    ("glm-5.2", "TURBOQUANT_SFA", 386),
])
def test_turboquant_cache_uses_the_model_attention_layout(sku, layout, row_bytes):
    model = load_model(sku)
    resolved = resolve_checkpoint_quant(model, hw_family="a5", kv_cache_dtype="turboquant_4bit_nc")
    assert resolved.cache_state_abi.kv_layout == layout
    assert resolved.cache_state_abi.packed_row_bytes_override == row_bytes


def test_superpod_and_inter_pod_use_their_own_physical_links():
    fabric = resolve_hardware_env("950dt-96g-pod").fabric.value
    within = fabric.resolve_tier_for_group(256, spans_packages=True, spans_nodes=True, spans_pods=False)
    across = fabric.resolve_tier_for_group(16384, spans_packages=True, spans_nodes=True, spans_pods=True)
    assert (fabric.superpod_size.value, within.tier, within.physical_peak_gbps) == (8192, "d2d_superpod", 800.0)
    assert (across.tier, across.physical_peak_gbps) == ("d2d_inter_pod", 100.0)
