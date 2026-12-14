# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PG-01 through PG-06 for calibration evidence and physical SKU isolation."""

import json
from hashlib import sha256

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.sim.calibration import fit_primitives, seal_calibration_bundle
from mindie_agent.sim.calibration.primitive_fitter import (
    FabricSample,
    FitCapture,
    FitEnvironment,
    LaunchSample,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.sealer import load_sku_hardware_spec
from mindie_agent.sim.public.calibration_bundle import (
    _build_calibrated_solver_hardware,
)
from mindie_agent.sim.public.calibration_bundle import (
    load_calibration_bundle as load_sim_bundle,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.workflows.calibrate_stack import (
    CalibrationBundleIntegrityError,
    _require_acquisition_environment,
    discover_calibration_bundle,
    load_calibration_bundle,
)
from mindie_agent.workflows.model_advisor import (
    _validate_and_load_calibration_bundle,
    resolve_sku_profile,
)
from mindie_agent.workflows.model_ceiling import validate_calibration_overlay
from tests.property_guards.conftest import ASSETS, property_examples, tree_digest

SKU = "Ascend910_9382"


def _write_bundle(path, *, sku=SKU, arch="A3", driver="26.2.rc1", **fields):
    body = {"schema_version": "mindie-calibration-bundle/1", "phase": "phase_a_empirical",
            "privacy_verified": True,
            "target_stack": {"sku": sku, "soc_arch": arch, "driver_version": driver}, "artifacts": [], **fields}
    body["bundle_sha256"] = canonical_bundle_sha256(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return body["bundle_sha256"]


def test_pg01_blackbox_firewall_and_physical_peaks(tmp_path):
    path = tmp_path / "bundle.json"
    keys = ("resource_service_profile", "service_regimes", "response_functions", "resource_scales",
            "scale_factors", "per_op_lut")
    assets = tree_digest(ASSETS)
    before = resolve_hardware_env(SKU)

    def check(depth):
        for key in keys:
            payload = {key: {"matmul": 1.25}}
            for _ in range(depth):
                payload = {"nested": [payload]}
            _write_bundle(path, metadata=payload)
            with pytest.raises(ModelingError, match=f"CALIBRATION_FIREWALL_BLACKBOX_REJECTED.*{key}"):
                resolve_hardware_env(SKU, calibration_bundle=Slot.of(path))

    property_examples(check, lower=0, upper=12, name="pg01_blackbox_firewall")
    _write_bundle(path)
    after = resolve_hardware_env(SKU, calibration_bundle=Slot.of(path))
    assert (before.cube_peaks_tflops, before.hbm_peak_gbps) == (after.cube_peaks_tflops, after.hbm_peak_gbps)
    assert tree_digest(ASSETS) == assets


@pytest.mark.parametrize("sku", (SKU, "Ascend910_9362", "Ascend950DT_9582"))
def test_partial_fit_retains_execution_evidence_and_its_original_owner(sku):
    packaged = load_primitives(sku)
    spec = load_sku_hardware_spec(sku)
    env = FitEnvironment(sku, "9.3", "26.1.1", "pg-env", spec["nominal_clock_mhz"])
    donor = FitCapture(env, f"capture://fit/launch/{'b' * 64}", launch=(LaunchSample("eager_single", 10000),))
    fitted = fit_primitives((donor,)).table
    lineage = fitted.to_envelope_dict()["provenance"]
    assert "P15_rts_stars.host_submit_ns" in lineage["fitted_metrics"]
    assert lineage["packaged_prior_envelope_sha256"] == packaged.envelope_sha256
    for key, modes in (("P15_rts_stars", ("async", "sync_queue")), ("P20_host_dma_sync", ("async",))):
        prior = packaged.cell(key)
        result = fitted.cell(key)
        assert result.execution_metrics == prior.execution_metrics
        assert result.execution_metrics
        for mode in modes:
            slot = Slot.of(mode)
            assert result.mode_status(slot) == prior.mode_status(slot)
            assert result.modes[mode]["evidence_id"] == prior.evidence_id
            for metric in prior.execution_metrics:
                assert result.band(metric, mode=slot) == prior.band(metric, mode=slot)
                label = f"{key}.{mode}.{metric}"
                assert label in lineage["packaged_prior_bands"]
                assert label not in lineage["fitted_metrics"]
    with pytest.raises(ModelingError, match="primitive_mode_unknown"):
        fitted.cell("P15_rts_stars").band("issue_interval_ns", mode=Slot.of("not_measured"))


def test_pg02_sealed_member_tampering(tmp_path):
    portable = tmp_path / "calibration_bundle.v1.json"
    seal = _write_bundle(portable)
    assert load_calibration_bundle(portable).bundle_sha256 == seal
    assert load_sim_bundle(portable, target_sku=SKU)["bundle_sha256"] == seal
    assert validate_calibration_overlay(portable, skus=(SKU,))[SKU]["bundle_sha256"] == seal
    advisor = _validate_and_load_calibration_bundle(
        portable, sku_profile=resolve_sku_profile(SKU), allow_cross_sku_overlay=False,
    )
    assert advisor["bundle_sha256"] == seal

    spec = load_sku_hardware_spec(SKU)
    env = FitEnvironment(SKU, "9.3", "26.2.rc1", "pg-env", spec["nominal_clock_mhz"])
    fit = fit_primitives((FitCapture(
        env, f"capture://fit/cold/{'a' * 64}", launch=(LaunchSample("eager_single", 10000),),
        fabric=tuple(FabricSample("d2d_intra_node", "allgather", n, 10 + n / 80000)
                     for n in (65536, 8 * 2**20, 64 * 2**20)),
    ),))
    custody = seal_calibration_bundle(fit, tmp_path / "sealed")
    bundle = tmp_path / "sealed" / "calibration_bundle.v2.json"
    digest = json.loads(bundle.read_bytes())["bundle_sha256"]
    assert custody.bundle_sha256 == digest
    hw = resolve_hardware_env(SKU, calibration_bundle=Slot.of(bundle))
    assert hw.calibration_receipt.value.bundle_sha256 == digest
    members = tuple(member for member in custody.verified_members
                    if member.role in {"primitives_manifest", "primitives_table", "fabric_profile"})
    assert {member.role for member in members} == {"primitives_manifest", "primitives_table", "fabric_profile"}
    for member in members:
        path = member.resolved_path
        original = path.read_bytes()
        assert sha256(original).hexdigest() == member.sha256

        def check(offset, original=original, path=path):
            changed = bytearray(original)
            changed[offset] ^= 1
            path.write_bytes(changed)
            try:
                with pytest.raises(ModelingError, match="calibration_bundle_member_sha256_mismatch"):
                    resolve_hardware_env(SKU, calibration_bundle=Slot.of(bundle))
            finally:
                path.write_bytes(original)

        for offset in (0, len(original) // 2, len(original) - 1):
            check(offset)
        property_examples(check, lower=0, upper=len(original) - 1, name=f"pg02_{member.role}")


def test_pg03_driver_continuity_across_consumers(tmp_path):
    directory = tmp_path / "calibrations"
    directory.mkdir()
    path = directory / "calibration_bundle.v1.json"
    for sku, arch, driver in (
        (SKU, "A3", "26.1.1"), (SKU, "A3", "V100R001C10SPC009B220"),
        (SKU, "A3", "26.2.rc1"), ("Ascend910B4", "A2", "26.1.1"), ("Ascend950DT_9582", "A5", "26.1.1"),
    ):
        digest = _write_bundle(path, sku=sku, arch=arch, driver=driver)
        assert load_calibration_bundle(path).bundle_sha256 == digest
        assert discover_calibration_bundle(sku, data_home=tmp_path) == path
        hw = resolve_hardware_env(sku, calibration_bundle=Slot.of(path), driver_version=driver)
        assert hw.calibration_receipt.value.bundle_sha256 == digest
        assert hw.calibration_receipt.value.driver_version == driver
        with pytest.raises(ModelingError, match="CALIBRATION_ENVIRONMENT_CHANGED:driver_version"):
            resolve_hardware_env(sku, calibration_bundle=Slot.of(path), driver_version="different")


def test_pg04_resume_environment_continuity():
    stage1 = {"driver_version": "26.2.rc1", "cann_version": "9.3", "env_fingerprint_id": "stage1"}
    _require_acquisition_environment(stage1, stage1)
    for location in ("acquisition", "receipt"):
        for field in stage1:
            changed = {**stage1, field: "different"}
            if location == "acquisition" and field == "env_fingerprint_id":
                # The device acquisition has its own bucket, which its rows must match.
                _require_acquisition_environment(stage1, changed, acquisition=changed)
            with pytest.raises(CalibrationBundleIntegrityError) as exc:
                if location == "acquisition":
                    _require_acquisition_environment(stage1, stage1, acquisition=changed)
                else:
                    _require_acquisition_environment(stage1, changed)
            assert exc.value.error_code == "CALIBRATION_ENVIRONMENT_CHANGED"


def test_pg05_fabric_override_admission():
    row = {"qualified": True, "timing_mode": "device_event", "alpha_us": 12, "beta_ns_per_byte": 0.025}
    profile = {"usable_for_link_override": True, "status": "calibrated",
               "tiers": {"d2d_intra_node": {"operations": {"allgather": row}}}}
    baseline = resolve_hardware_env(SKU)
    measured = resolve_hardware_env(SKU, fabric_profile=Slot.of(profile))
    assert measured.calibration_receipt.value.fabric_tiers_applied == ("d2d_intra_node",)
    assert measured.fabric.value.tier("d2d_intra_node").value.service_bw_gbps == 40
    bundle = {"fabric_profile": profile}
    _, kv_bw, _, _ = _build_calibrated_solver_hardware(
        SKU, {**bundle, "bundle_sha256": canonical_bundle_sha256(bundle)},
        deployment_mode="pd_disaggregated",
    )
    assert kv_bw == 40
    for invalid in ({**profile, "usable_for_link_override": False}, {**profile, "status": "unmeasured"},
                    {**profile, "tiers": {"d2d_intra_node": {
                        "operations": {"allgather": {**row, "timing_mode": "host_fallback"}},
                    }}}):
        with pytest.raises(ModelingError, match="fabric_fit_unqualified"):
            resolve_hardware_env(SKU, fabric_profile=Slot.of(invalid))
        invalid_bundle = {"fabric_profile": invalid}
        with pytest.raises(ModelingError, match="fabric_fit_unqualified"):
            _build_calibrated_solver_hardware(
                SKU, {**invalid_bundle, "bundle_sha256": canonical_bundle_sha256(invalid_bundle)},
                deployment_mode="pd_disaggregated",
            )
    assert resolve_hardware_env(SKU).links == baseline.links


def test_pg06_sku_and_disabled_primitives():
    hw = resolve_hardware_env("a5-server-dt")
    assert (hw.canonical_sku, hw.installed_hbm_bytes) == ("Ascend950DT_9581", 144 * 2**30)
    assert resolve_hardware_env(SKU).die_count_per_node == 8
    for sku, mode in (("Ascend910_9392", "disabled"), (SKU, "disabled"), ("Ascend950DT_9582", "disabled")):
        hw = resolve_hardware_env(sku, mode=mode)
        assert hw.primitive_binding.mode == "disabled"
        assert hw.primitive_binding.bands == hw.primitive_binding.gather_cold_surface == ()
        assert not hw.dispatch_envelope.present
