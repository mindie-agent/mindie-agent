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
from mindie_agent.sim.calibration import fit_primitives, seal_calibration_bundle
from mindie_agent.sim.calibration.primitive_fitter import (
    FabricSample,
    FitCapture,
    FitEnvironment,
    LaunchSample,
    PrimitiveSample,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.primitives.schema import PRIMITIVE_IDS
from mindie_agent.sim.primitives.sealer import load_sku_hardware_spec


@pytest.fixture
def capture():
    sku = "Ascend910_9382"
    spec = load_sku_hardware_spec(sku)
    env = FitEnvironment(sku, "9.3", "26.2.rc1", "env-9382", spec["nominal_clock_mhz"])
    return FitCapture(env, f"capture://offline/cold-hbm/{'a' * 64}", (
        PrimitiveSample("P01_datacopy", "hbm_read_bytes_per_s", 1_409.53e9,
                        l2_cached=False, working_set_bytes=2 * spec["l2_bytes"]),
        PrimitiveSample("P15_rts_stars", "issue_interval_ns", 1700),
        PrimitiveSample("P13_crosscore_sync", "mode0_aiv_barrier_ns", 450),
        PrimitiveSample("P13_crosscore_sync", "mode2_paired_ns", 900),
    ), (LaunchSample("eager_single", 10_000), LaunchSample("eager_burst", 60_000, 5),
        LaunchSample("aclgraph_replay", 2_000)), tuple(
        FabricSample("d2d_intra_node", "allgather", size, 168 + size / 89_510)
        for size in (65536, 8 * 2**20, 64 * 2**20)
    ))


def test_fit_seal_and_admit(capture, tmp_path):
    fit = fit_primitives((capture,))
    assert set(fit.table.primitives) == set(PRIMITIVE_IDS)
    assert fit.table.sim_rate_p50("P01_datacopy", "hbm_read_bytes_per_s") == 1_409.53e9
    stars = fit.table.cell("P15_rts_stars")
    assert stars.parameters["queue_depth"] == 64
    assert [stars.band(metric).p50 for metric in ("host_submit_ns", "host_submit_burst_ns", "npugraph_issue_ns")] == [
        10_000, 12_000, 2_000,
    ]
    assert fit.fabric[0].startup_ns == pytest.approx(168_000)
    assert 1 / fit.fabric[0].beta_ns_per_byte == pytest.approx(89.51)
    custody = seal_calibration_bundle(fit, tmp_path / "sealed")
    assert custody.schema_version == "mindie-calibration-bundle/2"
    assert custody.driver_version == capture.environment.driver_version
    assert custody.primitives_envelope_sha256 == fit.table.envelope_sha256
    assert custody.fabric_profile_path is not None
    manifest = json.loads((custody.primitives_overlay_dir / "manifest.json").read_bytes())
    assert manifest["tables"][fit.environment.sku]["fit_capture_uris"] == [capture.uri]
    hw = resolve_hardware_env(fit.environment.sku, calibration_bundle=tmp_path / "sealed/calibration_bundle.v2.json")
    assert hw.calibration_receipt.applied
    assert hw.dispatch_envelope.npugraph_issue_ms == pytest.approx(0.002)


def test_conflict_and_driver_quarantine(capture):
    bad = replace(capture.primitives[0], value=4e12)
    fit = fit_primitives((replace(capture, primitives=(bad,)),))
    cell = fit.table.cell("P01_datacopy")
    assert cell.status == "unmeasured"
    assert cell.parameters["metric_diagnostics"][bad.metric]["status"] == "conflict"
    assert cell.band(bad.metric).p50 is None
    with pytest.raises(ValueError, match="DRIVER_QUARANTINED"):
        fit_primitives((replace(capture, environment=replace(capture.environment, driver_version="26.1.1")),))
    with pytest.raises(ValueError, match="working_set_not_cold"):
        fit_primitives((replace(capture, primitives=(replace(bad, l2_cached=True),)),))
    with pytest.raises(ValueError, match="ENVIRONMENT_CHANGED"):
        fit_primitives((capture, replace(capture, environment=replace(capture.environment, env_fingerprint_id="other"))))


def test_onboarding_offline_capture(capture, tmp_path):
    from dataclasses import asdict

    from mindie_agent.sim.calibration.primitive_fitter import FIT_CAPTURE_SCHEMA
    from mindie_agent.sim.onboarding.sku_pipeline import calibrate_l0_and_fabric

    doc = asdict(capture)
    doc['capture_uri'] = doc.pop('uri')
    doc['schema_version'] = FIT_CAPTURE_SCHEMA
    source, destination = tmp_path / 'capture.json', tmp_path / 'primitives.json'
    source.write_text(json.dumps(doc), encoding='utf-8')
    result = calibrate_l0_and_fabric(sku=capture.environment.sku, raw_l0_json=source, out_primitives=destination)
    assert result['status'] == 'calibrated'
    assert result['cann_version'] == capture.environment.cann_version
    assert json.loads(destination.read_text(encoding='utf-8'))['provenance']['fit_capture_uris'] == [capture.uri]
