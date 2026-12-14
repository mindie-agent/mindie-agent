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
from pathlib import Path
from typing import get_args

import pytest
from mindie_agent.contracts import calibration_custody
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import FabricTier
from mindie_agent.sim.primitives import custody, loader
from mindie_agent.sim.primitives.schema import SiliconFingerprint
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration
from mindie_agent.sim.schema.common import ModelingError
from scripts.ci.check_primitives_purity import audit

pytestmark = pytest.mark.tier0


def test_sealed_v1_infers_canonical_sku_and_preserves_driver(tmp_path):
    path = tmp_path / "bundle.json"
    document = {
        "schema_version": "mindie-calibration-bundle/1",
        "target_stack": {"sku": "Ascend910_9382"},
        "artifacts": [],
    }

    def seal():
        document["bundle_sha256"] = custody.canonical_bundle_sha256(document)
        path.write_text(json.dumps(document), encoding="utf-8")

    seal()
    assert custody.verify_calibration_bundle is calibration_custody.verify_calibration_bundle
    assert custody.verify_calibration_bundle(path).soc_arch == "A3"
    assert loader.verify_calibration_bundle(path).sku_id == "Ascend910_9382"
    for driver in ("26.1.1", "V100R001C10SPC009B220"):
        document["target_stack"]["driver_version"] = driver
        seal()
        sealed = custody.verify_calibration_bundle(path)
        assert sealed.driver_version == driver
        projected = loader.verify_calibration_bundle(path)
        assert projected.sku_id == sealed.sku_id
        assert projected.manifest_sha256 == sealed.bundle_sha256
    document["target_stack"]["soc_arch"] = "A5"
    seal()
    with pytest.raises(ValueError, match="soc_arch_mismatch"):
        custody.verify_calibration_bundle(path)
    for key in custody.FORBIDDEN_BLACKBOX_BUNDLE_KEYS:
        document["nested"] = [[{key: {"some_op": 2.0}}]]
        seal()
        with pytest.raises(ValueError, match="CALIBRATION_FIREWALL_BLACKBOX_REJECTED"):
            custody.verify_calibration_bundle(path)


def test_primitive_manifest_purity_and_sku_boundaries():
    assert audit() == []
    entries = loader.load_manifest()["tables"]
    for sku in entries:
        table = loader.load_primitives(sku)
        assert table.envelope_sha256 == entries[sku]["envelope_sha256"]
        assert set(table.cell("P18_hccl_collective_band").modes) <= set(get_args(FabricTier))
        clock = table.provenance.silicon_fingerprint.calibration_clock_mhz
        assert clock.present and type(clock.value) is int and clock.value > 0
    assert "Ascend950PR_958b" in entries["Ascend950PR_9579"]["compatible_skus"]
    assert not loader.load_primitives("Ascend950PR_958b").provenance.calibrated
    assert not loader.is_sku_compatible_with_table(loader.load_primitives("Ascend950DT_9582"), "Ascend950PR_958b")
    assert resolve_hardware_env("Ascend950PR_958b").installed_hbm_bytes == 112 * 2**30
    invalid = loader.load_primitives("Ascend910_9382").provenance.silicon_fingerprint.to_dict()
    with pytest.raises(ModelingError, match="calibration_clock_mhz"):
        SiliconFingerprint.from_mapping({**invalid, "calibration_clock_mhz": 1800.0})


def test_a3_hccs_receipts_and_cold_burst_geometry():
    for sku, groups in (("9362", {"2", "4", "8"}), ("9382", {"2"})):
        table = loader.load_primitives(f"Ascend910_{sku}")
        modes = table.cell("P18_hccl_collective_band").modes
        assert "d2d_intra_package" in modes
        node = modes["d2d_intra_node"]
        assert node["driver_version"] == "26.2.rc1"
        assert set(node["collective_payload_curves"]) == groups
    two = node["collective_payload_curves"]["2"]
    assert two["all_gather"][-1]["bus_bytes_per_s"] == 89_510_000_000
    assert two["all_reduce"][-1]["bus_bytes_per_s"] == 81_740_000_000
    env = resolve_hardware_env("Ascend910_9382")
    assert env.microarch.value.hbm_burst_granule_bytes == 128
    assert env.microarch.value.l2_sector_bytes == 512
    surface = env.primitive_binding.strided_cold_surface
    cached, bypass = [point for point in surface if (point.row_bytes, point.stride_bytes) == (128, 4096)]
    assert cached.l2_cached and not bypass.l2_cached
    assert bypass.bps_p50 == pytest.approx(4 * cached.bps_p50)


def test_tilelang_and_p15_load_from_canonical_primitives():
    profile = load_tilelang_calibration()
    table = loader.load_primitives("Ascend950DT_9582")
    assert profile.envelope_sha256 == table.envelope_sha256
    assert profile.ub_ceiling_bytes(uses_simt=True) == 216 * 1024
    assert profile.ub_ceiling_bytes(uses_simt=False) == 248 * 1024
    assert profile.cube_attainment("bf16") == 1
    dispatch = resolve_hardware_env("Ascend950DT_9582").primitive_binding.dispatch_envelope.value
    assert dispatch.stars_queue_depth == 64
    assert dispatch.host_submit_ms == pytest.approx(0.00717625)
    assert dispatch.host_submit_burst_ms == pytest.approx(0.00851055)
    assert dispatch.npugraph_issue_ms == pytest.approx(0.000923578133)
    fixture = Path(__file__).resolve().parents[2] / "fixtures/falsification/tilelang_a5_anchors.json"
    anchors = json.loads(fixture.read_text(encoding="utf-8"))
    assert len(anchors["L5_composite_anchors"]) == 10
    assert anchors["wave5b_dispatch_us"]["aclgraph"][1] < anchors["wave5b_dispatch_us"]["eager"][0]
