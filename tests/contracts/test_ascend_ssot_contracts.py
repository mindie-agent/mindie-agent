# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for the stdlib Ascend and checksum contracts."""

import hashlib
import json

import pytest
from mindie_agent import contracts
from mindie_agent.contracts.calibration_custody import (
    read_archived_calibration_manifest,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.codec import CodecError
from mindie_agent.contracts.digest import canonical_bytes, canonical_digest

pytestmark = pytest.mark.tier0


def test_digest_profiles_and_manifest_lookup() -> None:
    digest = contracts.canonical_sha256({"é": 1})
    assert digest == hashlib.sha256(b'{"\\u00e9":1}').hexdigest()
    assert digest != canonical_digest("test", {"é": 1})
    with pytest.raises(ValueError):
        contracts.canonical_sha256({"e": float("inf")})
    with pytest.raises(ValueError, match="duplicate_key"):
        json.loads('{"outer":{"a":1,"a":2}}', object_pairs_hook=contracts.reject_duplicate_keys)
    other = "0" * 64
    sums = contracts.parse_sha256sums(
        f"\ufeff# comments\n{digest.upper()} *dir/a.whl\n{other}  sub/a.whl\n"
    )
    assert contracts.lookup_sha256sum(sums, "./dir/a.whl") == digest
    assert contracts.lookup_sha256sum(sums, "a.whl") is None
    assert contracts.lookup_sha256sum({"dir/a.whl": digest}, "a.whl") == digest
    with pytest.raises(ValueError, match="Duplicate filename"):
        contracts.parse_sha256sums(f"{digest}  a.whl\n{other} *a.whl")
    assert contracts.wheel_record_sha256(b"abc") == "ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0"


def test_cann_release_tokens_remain_distinct_from_abi_ordering() -> None:
    config = "# Version=8.0\nruntime_running_version=[9.0.0.2:26.2.rc1]\nVersion=9.0.0.2"
    assert (
        contracts.parse_cann_install_info(config)["runtime_running_version"] == "[9.0.0.2:26.2.rc1]"
    )
    assert contracts.extract_cann_version_from_text(config) == "26.2.rc1"
    assert contracts.extract_cann_version_from_text("Version=9.0.0.2") == "9.0.0.2"
    assert parse_cann_version("26.2.rc1") < parse_cann_version("26.2.0")
    with pytest.raises(ValueError):
        parse_cann_version("9.0.0.2")


def test_identity_topology_and_environment() -> None:
    assert len(contracts.HARDWARE_TOPOLOGY_ALIASES) == 20
    assert contracts.resolve_ascend_sku("800I-A3-8P") == ("Ascend910_9392", "a3_8p")
    assert contracts.normalize_soc_name("Ascend 910C") == "Ascend910C"
    assert contracts.resolve_ascend_sku("910C") == ("Ascend910_9392", None)
    assert contracts.normalize_soc_name("Ascend 910B4", hbm_mb=59_999) == "Ascend910B4"
    assert contracts.normalize_soc_name("910B4", hbm_mb=60_000) == "Ascend910B4-1"
    assert contracts.resolve_ascend_sku("950DT", hbm_mb=130_000) == ("Ascend950DT_9581", None)
    assert contracts.detect_chip_family("910B4") == "A2"
    assert contracts.detect_chip_family("910C") == "A3"
    assert contracts.normalize_compute_isa("npu_arch_2201") == "2201"
    assert contracts.normalize_compute_isa("dav-c310") == "3510"
    assert contracts.card_chip_to_phy_id(3, 1) == 7
    assert contracts.phy_id_to_card_chip(7) == (3, 1)
    assert contracts.partition_a3_siblings((7, 0, 1, 6, 10)) == (((0, 1), (6, 7)), (10,))
    assert contracts.is_a3_dual_die_aligned((0, 1, 4, 5))
    assert not contracts.is_a3_dual_die_aligned((0, 1, 1, 0))
    assert contracts.is_contiguous_pow2((4, 5, 6, 7))
    assert not contracts.is_contiguous_pow2((5, 6, 7, 8))
    env = contracts.parse_ascend_env_assignments(
        'export HCCL_OP_EXPANSION_MODE="CCU_SCHED"\nVLLM_HOST_IP=127.0.0.2\nPATH=/bin'
    )
    assert set(env) == {"HCCL_OP_EXPANSION_MODE", "VLLM_HOST_IP"}
    assert contracts.classify_hccl_mode(env["HCCL_OP_EXPANSION_MODE"]) == "ccu_sched"
    assert contracts.is_loopback_value(env["VLLM_HOST_IP"])
    assert contracts.is_loopback_value("0:0:0:0:0:0:0:1")
    assert contracts.is_truthy(" ON ")


def test_smi_table_preserves_explicit_ids_and_chip_scope() -> None:
    info = contracts.parse_npu_smi_info("""
| NPU Name | Health | Power(W) Temp(C) |
| Chip Phy-ID | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
+===+===+===+
| 3 910C | OK | 82.5 40 |
| 0 18 | 0000:C1:00.0 | 6 0/0 50/65536 |
| 1    | 0000:C1:00.1 | 0/0 20/65536 |
| NPU Chip Phy-ID | Process id | Process name | Process memory(MB) |
+===+===+===+
| 3 0 18 | 501 | python | 50 |
""")
    assert [(d.phy_id, d.has_explicit_phy_id) for d in info.devices] == [(18, True), (7, False)]
    assert (info.devices[1].hbm_used_mb, info.devices[1].aicore_util_pct) == (20, None)
    assert (info.processes[0].pid, info.processes[0].phy_id) == (501, 18)
    usages = "HBM Capacity(MB): 200\nChip ID: 1\nHBM Capacity(MB): 100\nHBM Usage Rate(%): 10"
    assert contracts.parse_npu_smi_usages(usages)[0].chip_id is None
    assert contracts.parse_hbm_usages_output(usages, chip_family="A3") == {1: (10, 100)}
    assert not contracts.parse_hbm_usages_output("HBM Capacity(MB): 200", chip_family="A3")
    assert contracts.parse_npu_smi_mapping("3 1 0 18")[0].phy_id == 18
    assert contracts.parse_npu_smi_topology("Phy-ID18 X HCCS_SW PIX")[0].links == (
        "X",
        "HCCS_SW",
        "PIX",
    )
    common = contracts.parse_npu_smi_common(
        "NPU ID: 3\nChip ID: 1\nAicore curFreq(MHZ): 800\nAicore Freq(MHZ): 1650"
    )
    assert len(common) == 1
    assert (common[0].chip_id, common[0].current_freq_mhz, common[0].configured_freq_mhz) == (
        1,
        800,
        1650,
    )


def test_smi_table_binds_unavailable_hbm_to_its_declared_column() -> None:
    source = """
| NPU Name | Health | Power(W) Temp(C) |
| Chip | Bus-Id | AICore(%) HBM-Usage(MB) Memory-Usage(MB) |
+===+===+===+
| 0 910C | OK | 82.5 40 |
| 0 | 0000:C1:00.0 | 6 N/A 20/1024 |
| 1 | 0000:C1:00.1 | 7 0/65536 30/1024 |
"""
    unavailable, idle = contracts.parse_npu_smi_info(source).devices
    assert unavailable.memory_counter_error == "counter_unavailable"
    assert (unavailable.hbm_used_mb, unavailable.hbm_total_mb) == (None, None)
    assert (idle.hbm_used_mb, idle.hbm_total_mb) == (0, 65536)
    with pytest.raises(CodecError, match=r"devices\[0\].chips\[0\].metrics"):
        contracts.parse_npu_smi_info(source.replace("6 N/A 20/1024", "6 20/1024"))

    accel_310p, _ = contracts.parse_npu_smi_info(source.replace("910C", "310P3")).devices
    assert (accel_310p.hbm_used_mb, accel_310p.hbm_total_mb) == (20, 1024)


def test_smi_usage_capacity_requires_measured_used_or_valid_utilization() -> None:
    sample = """
Chip ID: 0
HBM Capacity(MB): 100
Chip ID: 1
HBM Capacity(MB): 100
HBM Usage Rate(%): 101
Chip ID: 2
HBM Capacity(MB): 100
HBM Usage Rate(%): 0
Chip ID: 3
HBM Capacity(MB): 100
HBM Used(MB): 14
"""
    assert contracts.parse_hbm_usages_output(sample, chip_family="A3") == {
        0: None, 1: None, 2: (0, 100), 3: (14, 100),
    }
    sample_310p = "HBM Capacity(MB): 32\nHBM Used(MB): 0\nMemory Capacity(MB): 21527\n"
    assert contracts.parse_hbm_usages_output(sample_310p, chip_family="310P") == {0: None}
    assert contracts.parse_hbm_usages_output(
        sample_310p + "Memory Used(MB): 123\n", chip_family="310P",
    ) == {0: (123, 21527)}


def test_sealed_fabric_overlay_requires_declared_arch_and_continuity(tmp_path) -> None:
    manifest = tmp_path / "calibration.json"
    fabric_path = tmp_path / "fabric.json"
    fabric = {
        "schema_version": "mindie-calibrated-fabric-profile/3",
        "status": "calibrated",
        "usable_for_link_override": True,
        "tiers": {"d2d_intra_node": {"operations": {
            "allgather": {"qualified": True, "timing_mode": "device_event", "alpha_us": 168},
        }}},
    }
    target = {"sku": "Ascend910_9382"}
    bundle = {
        "schema_version": "mindie-calibration-bundle/1",
        "target_stack": target,
        "sim_alignment": {"overlay_refs": {"fabric_profile": fabric_path.name}},
    }

    def write_bundle():
        contents = json.dumps(fabric).encode()
        fabric_path.write_bytes(contents)
        bundle["artifacts"] = [{"path": fabric_path.name, "sha256": hashlib.sha256(contents).hexdigest()}]
        seal = hashlib.sha256(canonical_bytes(bundle)).hexdigest()
        manifest.write_bytes(canonical_bytes({**bundle, "bundle_sha256": seal}))
        return seal

    write_bundle()
    with pytest.raises(ValueError, match="calibration_bundle_soc_arch_invalid"):
        verify_calibration_bundle(manifest)
    assert json.loads(read_archived_calibration_manifest(manifest))["target_stack"] == target

    target.update(soc_arch="A3", cann={"version": "9.3"}, driver_version="26.2")
    bundle["env_fingerprint_id"] = "capture-stack-a3"
    fabric.update(env_fingerprint_id="capture-stack-a3", driver_version="26.2")
    v1_digest = write_bundle()
    assert verify_calibration_bundle(manifest).bundle_sha256 == v1_digest

    del target["soc_arch"], target["cann"], bundle["env_fingerprint_id"]
    fabric.pop("env_fingerprint_id", None)
    fabric.pop("driver_version", None)
    bundle["schema_version"] = "mindie-calibration-bundle/2"
    target.update(cann_version="9.3", driver_version="26.2")
    write_bundle()
    with pytest.raises(ValueError, match="calibration_bundle_soc_arch_invalid"):
        verify_calibration_bundle(manifest)

    target["soc_arch"] = "A3"
    write_bundle()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(manifest)

    bundle["env_fingerprint_id"] = "capture-stack-a3"
    fabric.update(env_fingerprint_id="capture-stack-a3", driver_version="other-stack")
    write_bundle()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(manifest)

    fabric["driver_version"] = target["driver_version"]
    digest = write_bundle()
    verified = verify_calibration_bundle(manifest)
    assert verified.bundle_sha256 == digest and verified.fabric_profile_path == fabric_path
    fabric_path.write_bytes(fabric_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="calibration_bundle_member_sha256_mismatch"):
        verify_calibration_bundle(manifest)


def test_primitive_table_seal_does_not_replace_environment_lineage(tmp_path) -> None:
    manifest = tmp_path / "calibration.json"
    primitives = tmp_path / "primitives"
    primitives.mkdir()
    sku = "Ascend910_9382"
    table = {
        "sku": sku, "cann_version": "9.3", "provenance": {},
        "primitives": {"P01_datacopy": {"parameters": {"hbm_read_bytes_per_s": 1.409e12}}},
    }

    def write_bundle():
        envelope = hashlib.sha256(canonical_bytes(table)).hexdigest()
        members = {
            "primitives/table.json": {**table, "envelope_sha256": envelope},
            "primitives/manifest.json": {"tables": {sku: {"file": "table.json", "envelope_sha256": envelope}}},
        }
        artifacts = []
        for name, doc in members.items():
            raw = canonical_bytes(doc)
            (tmp_path / name).write_bytes(raw)
            artifacts.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest()})
        bundle = {
            "schema_version": "mindie-calibration-bundle/2",
            "target_stack": {"sku": sku, "soc_arch": "A3", "cann_version": "9.3", "driver_version": "26.2"},
            "artifacts": artifacts,
            "sim_alignment": {"overlay_refs": {"primitives_overlay_dir": "primitives"}},
        }
        seal = hashlib.sha256(canonical_bytes(bundle)).hexdigest()
        manifest.write_bytes(canonical_bytes({**bundle, "bundle_sha256": seal}))
        return envelope

    write_bundle()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(manifest)

    table["provenance"]["driver_version"] = "26.2"
    envelope = write_bundle()
    verified = verify_calibration_bundle(manifest)
    assert verified.primitives_overlay_dir == primitives
    assert verified.primitives_envelope_sha256 == envelope
