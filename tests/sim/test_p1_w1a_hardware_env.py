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
from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.hub.hardware_env import normalize_l0_duration_us, resolve_hardware_env
from mindie_agent.sim.ir.hub_contracts import (
    LinkCalibrationOverlay,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.primitives import loader
from mindie_agent.sim.primitives.schema import compute_envelope_sha256
from mindie_agent.sim.primitives.sealer import update_manifest
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0
_GIB = 1024**3
_STARS_METRIC = "host_submit_ns"
_STARS_BAND = f"P15_rts_stars.{_STARS_METRIC}.p50"


def _stage_table(directory, sku, *, latency_scale=1.0):
    source = loader.default_primitives_dir()
    filename = loader.load_manifest(source)["tables"][sku]["file"]
    payload = json.loads((source / filename).read_bytes())
    metric = payload["primitives"]["P15_rts_stars"]["metrics"][_STARS_METRIC]
    for stat in ("p05", "p50", "p95", "p99", "trimmed_mean"):
        metric[stat] *= latency_scale
    payload["envelope_sha256"] = compute_envelope_sha256(payload)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    update_manifest(directory / "manifest.json", path, payload)
    return path, metric["p50"]


def _link(env, tier="d2d_intra_node"):
    return next(link for link in env.links if link.fabric_tier == tier)


def test_s3_02_a5_server_alias_retains_sku_and_installed_hbm():
    server = resolve_hardware_env(" A5-SERVER-DT ", usable_hbm_ratio=0.85)
    pod = resolve_hardware_env("950dt-96g-pod")

    assert isinstance(server, ResolvedHardwareEnv)
    assert (server.canonical_sku, server.soc_arch, server.die_count_per_node) == ("Ascend950DT_9581", "A5", 8)
    assert (server.installed_hbm_bytes, pod.installed_hbm_bytes) == (144 * _GIB, 96 * _GIB)
    assert server.usable_hbm_ratio == 0.85
    assert pod.die_count_per_node == 64
    assert server.primitive_binding.sku_id == server.canonical_sku
    assert resolve_hardware_env("a5-server-pr-pcie-16p").die_count_per_node == 16
    assert resolve_hardware_env("Ascend950PR_958b").installed_hbm_bytes == 112 * _GIB
    assert server == resolve_hardware_env(
        "Ascend950DT_9581", topology_preset="a5_server", usable_hbm_ratio=0.85,
    )
    assert len(server.env_sha256) == 64
    with pytest.raises(FrozenInstanceError):
        server.canonical_sku = pod.canonical_sku


@pytest.mark.parametrize(
    ("sku", "canonical", "width"),
    [
        ("910_9381", "Ascend910_9381", 8),
        ("ascend910_9382", "Ascend910_9382", 8),
        ("Ascend910_9392", "Ascend910_9392", 16),
        ("a3-8p", "Ascend910_9392", 8),
        ("a3-16p", "Ascend910_9392", 16),
    ],
)
def test_s3_03_compact_a3_width_and_topology_aliases(sku, canonical, width):
    env = resolve_hardware_env(sku)
    assert (env.canonical_sku, env.die_count_per_node, env.soc_arch) == (canonical, width, "A3")


def test_s8_01_duration_us_and_ms_reconcile_at_the_same_boundary():
    observation = {
        "schema": "mindie-bench-observation/2", "qualified": True, "validated": True,
        "timing_mode": "eager", "boundary": "device_kernel", "baseline_us": 30.0,
    }
    in_us = {**observation, "duration_us": 20.0}
    in_ms = {**observation, "duration_ms": 0.020}
    assert normalize_l0_duration_us(in_ms) == normalize_l0_duration_us(in_us) == 20.0
    assert normalize_l0_duration_us(in_us, timing_mode="stream_saturated") is None
    rejected = [
        {**in_ms, "qualified": False}, {**in_ms, "timing_mode": "host_fallback"},
        {**in_ms, "boundary": "host"}, {**in_ms, "schema": "other"},
        {**in_ms, "duration_ms": float("inf")}, {**in_ms, "duration_ms": True},
    ]
    assert all(normalize_l0_duration_us(row) is None for row in rejected)



def _fit_profile(*, usable=True, status="calibrated", qualified=True, timing_mode="eager"):
    return {
        "usable_for_link_override": usable,
        "status": status,
        "tiers": {
            "intra_node_hccs": {
                "operations": {
                    "allreduce": {
                        "qualified": qualified, "timing_mode": timing_mode,
                        "alpha_us": 12, "beta_ns_per_byte": 0.025,
                    },
                },
            },
        },
    }


@pytest.mark.parametrize(
    "fit",
    [
        _fit_profile(usable=False, status="partial", timing_mode="host_fallback"),
        _fit_profile(usable=1),
        _fit_profile(status="partial"),
        _fit_profile(qualified=False),
        _fit_profile(timing_mode="host_fallback"),
    ],
)
def test_s8_04_rejects_unqualified_fabric_fit(fit):
    with pytest.raises(ModelingError, match="fabric_fit_unqualified"):
        resolve_hardware_env("a3", fabric_profile=fit)


def test_s8_04_accepts_qualified_fabric_fit_for_its_tier_only():
    base = resolve_hardware_env("a3")
    assert _link(base).provenance == "base_profile"
    env = resolve_hardware_env("a3", fabric_profile=_fit_profile())
    expected = LinkCalibrationOverlay(
        "d2d_intra_node", 40.0, 12.0, True, "live_hccl_fit", physical_peak_gbps=196.0,
    )
    assert _link(env) == expected
    assert _link(env, "d2d_inter_node") == _link(base, "d2d_inter_node")
    assert env == resolve_hardware_env("a3", link_overlays=[expected])
    rejected = LinkCalibrationOverlay("d2d_intra_node", 40.0, 12.0, False, "live_hccl_fit")
    with pytest.raises(ModelingError, match="fabric_fit_unqualified"):
        resolve_hardware_env("a3", link_overlays=[rejected])


def test_s8_05_staged_overlay_binds_the_measured_bands(tmp_path):
    staged = tmp_path / "staged"
    path, latency = _stage_table(staged, "Ascend950DT_9582", latency_scale=1.1)
    env = resolve_hardware_env("a5", primitives_overlay_dir=str(staged))
    bundled = resolve_hardware_env("a5")
    binding = env.primitive_binding

    assert binding.mode == "sealed_overlay"
    assert binding.sku_id == env.canonical_sku
    assert dict(binding.bands)[_STARS_BAND] == latency
    assert dict(bundled.primitive_binding.bands)[_STARS_BAND] != latency
    assert binding.verified_member_hashes == ((path.name, sha256(path.read_bytes()).hexdigest()),)
    assert binding.manifest_sha256 == sha256((staged / "manifest.json").read_bytes()).hexdigest()
    assert env.hbm_peak_gbps == bundled.hbm_peak_gbps


@pytest.mark.parametrize("target", ["Ascend910_9382", "Ascend910_9392"])
def test_s8_06_staged_sku_cannot_borrow_same_arch_stars_bands(tmp_path, target):
    _stage_table(tmp_path, "Ascend910_9362")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["tables"]["Ascend910_9362"]["compatible_skus"].append(target)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ModelingError, match="primitive_table_sku_mismatch"):
        resolve_hardware_env(target, primitives_overlay_dir=tmp_path)

    binding = resolve_hardware_env(target).primitive_binding
    assert binding.sku_id == target
    if target == "Ascend910_9382":
        assert dict(binding.bands)[_STARS_BAND] == loader.load_primitives(target).sim_rate_p50(
            "P15_rts_stars", _STARS_METRIC,
        )
    else:
        assert binding.mode == "disabled"
        assert binding.bands == ()


def test_s8_07_disabled_skips_all_primitive_table_reads(tmp_path, monkeypatch):
    enabled = resolve_hardware_env("a5")
    assert any("ws_sweep_bytes_per_s." in key for key, _ in enabled.primitive_binding.bands)

    def unexpected_read(*args, **kwargs):
        pytest.fail("disabled primitive binding tried to read a manifest or table")

    monkeypatch.setattr(loader, "_read_document", unexpected_read)
    env = resolve_hardware_env("a5", mode="disabled", primitives_overlay_dir=tmp_path / "missing")
    assert env.primitive_binding == PrimitiveTableBinding("disabled", enabled.canonical_sku, "", (), ())


def _published_bundle(root, staged, members, *, fit=None):
    refs = {"primitives_overlay_dir": staged.relative_to(root).as_posix()}
    if fit is not None:
        fabric = root / "fabric.json"
        fabric.write_text(json.dumps(fit), encoding="utf-8")
        refs["fabric_profile"] = fabric.name
        members = [*members, fabric]
    manifest = {
        "schema_version": "mindie-calibration-bundle/1",
        "target_stack": {"sku": "Ascend950DT_9582"},
        "sim_alignment": {"overlay_refs": refs},
        "description": "校准",
        "artifacts": [
            {"path": path.relative_to(root).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in members
        ],
    }
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    digest = sha256(body.encode("ascii")).hexdigest()
    path = root / "calibration_bundle.v1.json"
    path.write_text(json.dumps({**manifest, "bundle_sha256": digest}), encoding="utf-8")
    return path, digest


@pytest.mark.parametrize("tamper", ["table", "other_artifact", "manifest_digest"])
def test_s8_09_verifies_every_published_member_before_trusting_bundle(tmp_path, tamper):
    staged = tmp_path / "sim_overlay" / "primitives_overlay"
    table, latency = _stage_table(staged, "Ascend950DT_9582")
    other = tmp_path / "raw_capture.blob"
    other.write_bytes(b"\x00\xff capture")
    members = [table, staged / "manifest.json", other]
    path, digest = _published_bundle(tmp_path, staged, members, fit=_fit_profile())
    env = resolve_hardware_env("a5", calibration_bundle=path)
    assert env.primitive_binding.manifest_sha256 == digest
    assert dict(env.primitive_binding.bands)[_STARS_BAND] == latency
    assert dict(env.primitive_binding.verified_member_hashes) == {
        member.relative_to(tmp_path).as_posix(): sha256(member.read_bytes()).hexdigest()
        for member in [*members, tmp_path / "fabric.json"]
    }
    assert _link(env).bw_gbps == 40.0
    receipt = env.calibration_receipt
    assert receipt.bundle_admitted and receipt.applied and receipt.primitives_applied
    assert receipt.bundle_sha256 == digest
    assert receipt.primitives_envelope_sha256 == compute_envelope_sha256(json.loads(table.read_bytes()))
    assert receipt.fabric_tiers_applied == ("d2d_intra_node",)
    if tamper == "manifest_digest":
        path.write_text(path.read_text(encoding="utf-8").replace(digest, "0" * 64), encoding="utf-8")
        reason = "calibration_bundle_sha256_mismatch"
    else:
        member = table if tamper == "table" else other
        member.write_bytes(member.read_bytes() + b" ")
        reason = f"calibration_bundle_member_sha256_mismatch:{member.relative_to(tmp_path)}"
    with pytest.raises(ModelingError, match=reason):
        resolve_hardware_env("a5", calibration_bundle=path)


def test_s8_09_rejects_an_unlisted_table_in_a_published_bundle(tmp_path):
    staged = tmp_path / "primitives_overlay"
    _stage_table(staged, "Ascend950DT_9582")
    path, _ = _published_bundle(tmp_path, staged, [staged / "manifest.json"])
    with pytest.raises(ModelingError, match="calibration_bundle_member_unsealed"):
        resolve_hardware_env("a5", calibration_bundle=path)


def test_s8_09_staged_manifest_checks_an_unused_table_blob(tmp_path):
    _stage_table(tmp_path, "Ascend950DT_9582")
    unused, _ = _stage_table(tmp_path, "Ascend910B4")
    unused.write_bytes(unused.read_bytes() + b"\n")
    with pytest.raises(ModelingError, match=f"primitive_member_sha256_mismatch:{unused.name}"):
        resolve_hardware_env("a5", primitives_overlay_dir=tmp_path)


def test_hbm_efficiency_keeps_the_declared_physical_peak():
    hardware = derive_hardware_sku(
        "Ascend950DT_9582", sku="Private-A5", hbm_peak_bytes_per_s=5e12, hbm_efficiency=0.5,
    )
    env = resolve_hardware_env(hardware)
    assert hardware.dies[0].total_rate("hbm") == 2.5e12
    assert env.hbm_peak_gbps == 5000.0
    assert env.primitive_binding == PrimitiveTableBinding("disabled", "Private-A5", "", (), ())
