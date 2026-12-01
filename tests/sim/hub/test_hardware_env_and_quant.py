# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace

import pytest
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.quant_resolver import (
    resolve_cache_state_abi,
    resolve_checkpoint_quant,
    resolve_checkpoint_weight_quant,
)
from mindie_agent.sim.ir.feature_plan import (
    FusionPassFeatureConfig,
    GraphCaptureFeatureConfig,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    ResolvedFeaturePlan,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0


def test_core_clock_scales_only_core_rates_and_latencies():
    nominal = resolve_hardware_env("Ascend910_9382")
    slow = resolve_hardware_env("Ascend910_9382", observed_aicore_freq_mhz=900)
    assert slow.observed_clock.ratio_vs_nominal == 0.5
    assert slow.native_cube_peak_tflops("bf16") == nominal.native_cube_peak_tflops("bf16") / 2
    assert dict(slow.vector_peaks_tflops)["vector"] == dict(nominal.vector_peaks_tflops)["vector"] / 2
    assert slow.primitive_band("P06_mmad", "cube_only_rate", mode="bf16") == nominal.primitive_band(
        "P06_mmad", "cube_only_rate", mode="bf16",
    ) / 2
    assert slow.primitive_band("P13_crosscore_sync", "mode2_paired_ns") == 2 * nominal.primitive_band(
        "P13_crosscore_sync", "mode2_paired_ns",
    )
    assert slow.primitive_band("P01_datacopy", "hbm_read_bytes_per_s") == nominal.primitive_band(
        "P01_datacopy", "hbm_read_bytes_per_s",
    )
    assert slow.hbm_peak_gbps == nominal.hbm_peak_gbps
    assert slow.fabric == nominal.fabric
    assert slow.primitive_binding.manifest_sha256 == nominal.primitive_binding.manifest_sha256
    assert slow.primitive_binding.verified_member_hashes == nominal.primitive_binding.verified_member_hashes


def test_fabric_and_task_queue_are_projected_from_runtime_semantics():
    base = resolve_hardware_env("Ascend910_9382")
    runtime = replace(base.runtime_env, task_queue_level=0, hccl_intra_roce_enable=True)
    resolved = resolve_hardware_env("Ascend910_9382", runtime_env=runtime)
    node = resolved.fabric.tier("d2d_intra_node")
    roce = base.fabric.tier("d2d_inter_node")
    assert node.protocol == roce.protocol
    assert node.physical_peak_gbps == roce.physical_peak_gbps
    assert node.bw_provenance == "caller_override"
    assert resolved.dispatch_envelope.task_queue_level == 0
    assert resolved.dispatch_envelope.issue_interval_ms > base.dispatch_envelope.issue_interval_ms
    assert resolved.dispatch_envelope.npugraph_issue_ms == base.dispatch_envelope.npugraph_issue_ms
    assert resolved.env_sha256 != base.env_sha256
    assert base.fabric.host_channel_service_gbps("h2d", 16) < base.fabric.host_channel_service_gbps("h2d")


def test_quarantined_driver_cannot_admit_a_direct_fabric_fit():
    with pytest.raises(ModelingError, match="CALIBRATION_DRIVER_QUARANTINED"):
        resolve_hardware_env("a3", driver_version="26.1.1", fabric_profile={"status": "calibrated"})


def test_split_weight_and_cache_resolution_preserves_roles():
    model = load_model("qwen3-32b")
    hw = resolve_hardware_env("a3")
    weights = resolve_checkpoint_weight_quant(model, hw=hw, runtime_quant="w8a8")
    features = ResolvedFeaturePlan(
        stack_id="vllm_ascend", feature_track="shipping", phase="prefill", role="pd_prefill", features=(),
        capture=GraphCaptureFeatureConfig(), parallel=ParallelShardingFeatureConfig(), moe=MoeRoutingFeatureConfig(),
        fusions=FusionPassFeatureConfig(), speculative=SpeculativeRecurrentFeatureConfig(),
        serving=ServingAndOffloadFeatureConfig(),
    )
    producer = resolve_cache_state_abi(model, hw=hw, weight_quant=weights, feature_plan=features, kv_cache_dtype="c8")
    consumer = resolve_checkpoint_quant(
        model, hw=hw, runtime_quant="w8a8", feature_plan=replace(features, role="pd_decode"), kv_cache_dtype="c8",
    )
    assert (producer.main_kv_dtype, producer.prefill_kv_handoff_dtype) == ("bf16", "int8")
    assert consumer.cache_state_abi.main_kv_dtype == "int8"
    assert consumer.layer_bindings == weights.layer_bindings
    assert weights.layer_bindings[0].post_load_weight_abi.physical_matrix_bytes(17, 33, 8) == (561, 1487, 136)


def test_mxfp_cache_and_weight_layout():
    model = load_model("qwen3-32b")
    resolved = resolve_checkpoint_quant(model, hw_family="a5", runtime_quant="w4a8_mxfp", kv_cache_dtype="mxfp8")
    assert resolved.cache_state_abi.kv_layout == "C8_MXFP"
    assert resolved.cache_state_abi.kv_block_size_tokens == 512
    assert resolved.cache_state_abi.fa_quant_mode == "mxfp8_qfa"
    assert resolved.post_load_weight_abi.scale_pair_padded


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
    fabric = resolve_hardware_env("950dt-96g-pod").fabric
    within = fabric.resolve_tier_for_group(256, spans_packages=True, spans_nodes=True, spans_pods=False)
    across = fabric.resolve_tier_for_group(16384, spans_packages=True, spans_nodes=True, spans_pods=True)
    assert (fabric.superpod_size, within.tier, within.physical_peak_gbps) == (8192, "d2d_superpod", 800.0)
    assert (across.tier, across.physical_peak_gbps) == ("d2d_inter_pod", 100.0)
