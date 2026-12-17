# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise calibration wire compatibility, manifest custody and device replay."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.sim.calibration.bundle import (
    STANDARD_CALIBRATION_FAMILIES,
    calibrated_solver_hardware,
    load_calibration_bundle,
)
from mindie_agent.sim.calibration.parity import device_pairs
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree

pytestmark = pytest.mark.tier0
_SKU = "Ascend910B4"


def test_bundle_alias_priority_and_detached_family_projection() -> None:
    families = ["norm", "matmul"]
    info = load_calibration_bundle({
        "schema_version": "mindie-calibration-bundle/2", "schema": "older",
        "target_stack": {"sku": _SKU, "soc_arch": "unknown"}, "target": {"sku": "a5"},
        "sku_id": "unknown", "phase": " phase_b_sim_aligned ",
        "sim_alignment": {"covered_families": families},
        "empirical_summary": {"l0_families": {"ignored": {}}},
        "fabric_profile": {"status": "calibrated", "usable_for_link_override": True},
        "stack_fingerprint": ["a", None], "env_fingerprint_id": "env",
    })
    families.append("caller_mutation")
    assert info["schema"] == "mindie-calibration-bundle/2"
    assert info["bundle_sku"] == info["target_sku"] == _SKU
    assert info["bundle_arch"] == "A2"
    assert info["phase"] == info["bundle_tier"] == "phase_b_sim_aligned"
    assert info["covered_families"] == ["norm", "matmul"]
    assert info["raw_bundle"]["sim_alignment"] == {"covered_families": ["norm", "matmul"]}
    assert info["baseline_fallback_families"] == [f for f in STANDARD_CALIBRATION_FAMILIES if f not in families]
    assert info["fabric_profile"] is None
    assert info["warnings"] == ["fabric_fit_diagnostic_only"]
    assert info["provenance"] == "user-calibration-diagnostic"
    assert info["stack_fingerprint"] == ["a", None]
    assert info["env_fingerprint_id"] == "env"


def test_empirical_families_are_sorted_and_fabric_is_counted_once() -> None:
    info = load_calibration_bundle({
        "target": {"sku": "future", "arch": " a5 "}, "bundle_tier": "new",
        "sim_alignment": {"present": True, "covered_families": None},
        "empirical_summary": {"l0_families": {"quant": {}, "gmm": {}}, "hccl_summary": True},
        "fabric_profile": {"status": "calibrated", "usable_for_link_override": 1},
    })
    assert info["bundle_arch"] == "A5"
    assert info["phase"] == "phase_b_sim_aligned"
    assert info["covered_families"] == ["gmm", "quant", "hccl"]
    assert info["warnings"] == ["unrecognized_bundle_sku:future", "fabric_fit_unqualified"]


@pytest.mark.parametrize(("document", "error", "message"), [
    ({"schema": "v3"}, ValueError, "unsupported_calibration_bundle_schema:v3"),
    ({"target_stack": "invalid"}, AttributeError, "'str' object has no attribute 'get'"),
    ({"target": {"sku": 1}}, AttributeError, "'int' object has no attribute 'lower'"),
    ({"soc_arch": True}, AttributeError, "'bool' object has no attribute 'strip'"),
    ({"sim_alignment": {"covered_families": [1]}}, TypeError, "'list' object is not iterable"),
    ({"sim_alignment": {"baseline_fallback_families": 1}}, TypeError, "'int' object is not iterable"),
    ({"sim_alignment": {"overlay_refs": [1]}}, AttributeError, "'list' object has no attribute 'get'"),
    ({"bundle_sha256": None}, ModelingError, "calibration_bundle_sha256_mismatch"),
    ({"sim_alignment": {"overlay_refs": {"other": "a"}}}, ModelingError,
     "calibration_bundle_overlay_refs_require_verified_manifest"),
])
def test_bundle_wire_diagnostics(document: dict[str, JsonTree], error: type[Exception], message: str) -> None:
    with pytest.raises(error) as raised:
        load_calibration_bundle(document)
    assert type(raised.value) is error
    assert str(raised.value) == message


def test_target_admission_precedes_optional_evidence_and_cap_remains_independent() -> None:
    with pytest.raises(ModelingError, match="^CALIBRATION_SKU_MISMATCH:"):
        load_calibration_bundle({"sim_alignment": True}, target_sku=_SKU)
    with pytest.raises(ValueError, match="^invalid_device_memory_cap$"):
        load_calibration_bundle({"device_memory_cap_bytes": True, "calibration_bundle": None}, target_sku=_SKU)
    info = load_calibration_bundle({"device_memory_cap_bytes": 4096, "calibration_bundle": None}, target_sku=_SKU)
    assert calibrated_solver_hardware(_SKU, info) == ({"sku": _SKU, "device": {"memory_bytes": 4096}}, None, [], [])
    assert info["bundle_sha256"] is None
    assert info["provenance"] == "user-calibrated-bundle"


def _write_sealed_bundle(root: Path, rows: list[dict[str, JsonTree]]) -> Path:
    shard = root / "curve.jsonl"
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest: dict[str, JsonTree] = {
        "schema_version": "mindie-calibration-bundle/2",
        "target_stack": {"sku": _SKU, "soc_arch": "A2", "driver_version": "26.1", "cann_version": "9.3"},
        "empirical_summary": {"l0_families": {"matmul": {"artifact": shard.name}, "norm": {}}},
        "artifacts": [{"path": shard.name, "sha256": sha256(shard.read_bytes()).hexdigest()}],
    }
    manifest["bundle_sha256"] = canonical_bundle_sha256(manifest)
    (root / "calibration_bundle.v2.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "calibration_bundle.v1.json").write_text("{}", encoding="utf-8")
    return shard


def test_manifest_backed_shard_uses_one_qualified_geometry_and_rechecks_custody(tmp_path: Path) -> None:
    row: dict[str, JsonTree] = {
        "schema": "mindie-bench-observation/2", "qualified": True, "timing_mode": "device_elapsed",
        "boundary": "device_kernel", "op_family": "matmul", "duration_ms": 0.007,
        "shape": {"M": 128, "k": 128}, "params": {"n": 128}, "activation_dtype": "bf16",
    }
    shard = _write_sealed_bundle(tmp_path, [row, {**row, "qualified": False}, {**row, "m": False}])
    info = load_calibration_bundle(tmp_path, target_sku=_SKU)
    assert info["bundle_path"] == str(tmp_path / "calibration_bundle.v2.json")
    warnings: list[str] = []
    pairs = device_pairs(info, _SKU, warnings)
    assert set(pairs) == {"matmul"}
    pair, = pairs["matmul"]
    assert pair.locator == "curve.jsonl:1"
    assert pair.observed_us == 7.0 and pair.baseline_us > 0
    assert len(pair.baseline_receipt_sha256) == len(pair.observation_sha256) == 64
    assert warnings == [
        "calibration_baseline_receipt_unavailable:curve.jsonl:3:calibration_shape_or_dtype_missing",
        "calibration_shard_missing:norm",
    ]
    shard.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ModelingError, match="sha256_mismatch"):
        device_pairs(info, _SKU, [])


def test_shard_family_is_bound_before_timing_qualification(tmp_path: Path) -> None:
    _write_sealed_bundle(tmp_path, [{"op_family": "other", "qualified": False}])
    with pytest.raises(ValueError, match="^calibration_shard_family_mismatch:matmul:1$"):
        device_pairs(load_calibration_bundle(tmp_path), _SKU, [])
