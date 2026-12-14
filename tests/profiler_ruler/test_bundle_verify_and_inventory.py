# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify sealed profiler exports and the public inventory exit contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.ascend_smi import parse_npu_smi_common
from mindie_agent.profiler.capture.bundle_verify import (
    verify_bundle_dir,
    verify_bundles_root,
    verify_kernel_csv,
    write_bundle_sha256sums,
    write_harvest_index,
)

KERNEL_CSV = (
    "Name,Duration(us),aic_mac_ratio,aic_total_cycles\n"
    "MatMulV3,2.5,0.62,4125\n"
    "RmsNorm,1.5,0.18,2475\n"
)
PRECHECK = """\
| npu-smi {driver} Version: {driver} |
| NPU ID | Name        | Health  | Power(W) Temp(C) Hugepages-Usage(page) |
|        |             | Bus-Id  | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
+===============+===========+=================+
| 0      | Ascend950DT | OK       | 112.4 41 0 / 0 |
|        |             | NA       | 0 0 / 0 4812 / 131072 |
+===============+===========+=================+
| No running processes found in NPU 0 |
"""


def _write_bundle(root: Path, case: str) -> Path:
    bundle = root / "decode-eager"
    bundle.mkdir()
    csv_text = KERNEL_CSV
    if case == "empty":
        csv_text = ""
    elif case == "zero-duration":
        csv_text = "Name,Duration(us),aic_mac_ratio,aic_total_cycles\nMatMulV3,0,0,0\n"
    elif case == "missing-pipe":
        csv_text = "Name,Duration(us)\nMatMulV3,2.5\n"
    kernel = bundle / "kernel_details.csv"
    kernel.write_bytes(csv_text.encode("ascii"))
    digest = hashlib.sha256(kernel.read_bytes()).hexdigest()

    if case not in {"missing-clock", "configured-clock-only"}:
        trace = {"traceEvents": [
            {"name": "AI Core Freq Die 0", "ph": "C", "ts": 100, "pid": 0, "args": {"MHz": 1650}},
        ]}
        (bundle / "trace_view.json").write_text(json.dumps(trace), encoding="ascii")
    if case != "missing-precheck":
        driver = {
            "mixed-banner": "26.1.1",
            "mixed-build-banner": "V100R001C10SPC009B220",
        }.get(case, "26.2.0")
        precheck = PRECHECK.format(driver=driver)
        if case == "no-runtime":
            precheck = precheck.replace(" Version: 26.2.0", "")
        if case == "configured-clock-only":
            precheck += "Chip ID: 0\nAICore Freq(MHz): 1800\n"
        (bundle / "npu_smi_precheck.txt").write_text(precheck, encoding="ascii")
    metadata: dict[str, object] = {
        "capture_id": "decode-eager",
        "driver_version": {
            "mixed-metadata": "26.1.1",
            "mixed-build-metadata": "V100R001C10SPC009B220",
        }.get(case, "26.2.0"),
        "execution_mode": "eager",
        "kernel_details_path": kernel.name,
        "kernel_details_sha256": "f" * 64 if case == "metadata-checksum" else digest,
    }
    if case == "partial-status":
        metadata["status"] = "partial"
    elif case == "tainted":
        metadata["status"] = "tainted"
    elif case == "quarantined-sample":
        metadata["cases"] = [{"quarantined": True}]
    elif case == "mixed-cases":
        metadata["cases"] = [{"driver_version": "different"}]
    elif case == "failed-cells":
        metadata["failed_cells"] = [{"mode": "eager", "error": "server exited"}]
    elif case == "runtime-skipped-case":
        metadata["skipped_cases"] = [{"case_id": "k2-deadbeef", "op": "quant_matmul", "error": "EZ1001"}]
    (bundle / "capture_meta.json").write_text(json.dumps(metadata), encoding="ascii")
    if case == "partial-receipt":
        (bundle / "suite_receipt.json").write_text(
            json.dumps({"status": "partial", "timed_cases": 4}), encoding="ascii",
        )
    manifest = write_bundle_sha256sums(bundle)
    if case == "manifest-checksum":
        content = manifest.read_text(encoding="ascii")
        manifest.write_text(content.replace(digest, "f" * 64), encoding="ascii")
    return bundle


def test_verified_bundle_and_inventory_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle = _write_bundle(tmp_path, "verified")
    kernel = bundle / "kernel_details.csv"
    csv_result = verify_kernel_csv(kernel, root=tmp_path)
    assert csv_result.relative_path == "decode-eager/kernel_details.csv"
    assert csv_result.errors == ()
    assert csv_result.row_count == csv_result.nonzero_duration_rows == 2
    assert csv_result.total_duration_us == 4.0
    assert csv_result.sample_kernels == ("MatMulV3", "RmsNorm")
    assert csv_result.has_pipe_utilization is True

    manifest = (bundle / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    assert manifest == [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(bundle.iterdir()) if path.name != "SHA256SUMS"
    ]
    verified = verify_bundle_dir(
        bundle, root=tmp_path, require_pipe_utilization=True, require_aicore_freq=True,
    )
    assert verified.status == "verified"
    assert verified.errors == ()
    assert verified.driver_version == "26.2.0"
    assert verified.pipe_utilization_present is True
    assert verified.aicore_freq_present is True
    assert verified.observed_aicore_freq_mhz == 1650.0
    assert verified.sha256_verified is True

    report = verify_bundles_root(tmp_path, require_pipe_utilization=True, require_aicore_freq=True)
    assert (report.total_bundles, report.verified_count, report.rejected_count) == (1, 1, 0)
    assert report.bundles == (verified,)
    manual_index = tmp_path / "manual-index.json"
    assert write_harvest_index(report, manual_index) == manual_index
    assert json.loads(manual_index.read_bytes()) == json.loads(json.dumps(report.to_dict()))

    index = tmp_path / "HARVEST_INDEX.json"
    assert not index.exists()
    assert main([
        "profiler", "inventory", "--root", str(tmp_path), "--verify-bundles", "--write-index",
        "--require-pipe-utilization", "--require-aicore-freq",
    ]) == 0
    stdout = json.loads(capsys.readouterr().out)
    written = json.loads(index.read_bytes())
    assert stdout == {**written, "index_path": str(index)}
    assert written["bundles"] == json.loads(json.dumps(report.to_dict()))["bundles"]


@pytest.mark.parametrize(
    ("case", "error", "flags"),
    [
        ("empty", "empty CSV", ()),
        ("zero-duration", "no finite positive kernel durations", ()),
        ("mixed-metadata", "conflicting driver identities", ()),
        ("mixed-banner", "conflicting driver identities", ()),
        ("mixed-build-metadata", "conflicting driver identities", ()),
        ("mixed-build-banner", "conflicting driver identities", ()),
        ("mixed-cases", "conflicting driver identities", ()),
        ("no-runtime", "missing or ambiguous npu-smi driver identity", ()),
        ("tainted", "incomplete capture status: tainted", ()),
        ("quarantined-sample", "explicit contamination marker", ()),
        ("manifest-checksum", "SHA256SUMS: SHA-256 mismatch", ()),
        ("metadata-checksum", "metadata checksum: SHA-256 mismatch", ()),
        ("missing-precheck", "missing valid npu-smi precheck evidence", ()),
        ("missing-pipe", "missing PipeUtilization evidence", ("--require-pipe-utilization",)),
        ("missing-clock", "missing AI Core frequency evidence", ("--require-aicore-freq",)),
        ("configured-clock-only", "missing AI Core frequency evidence", ("--require-aicore-freq",)),
        ("partial-status", "incomplete capture status: partial", ()),
        ("partial-receipt", "incomplete capture status: partial", ()),
        ("failed-cells", "failed_cells", ()),
        ("runtime-skipped-case", "skipped/failed 1 scheduled case(s)", ()),
    ],
)
def test_inventory_rejects_each_invalid_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, error: str, flags: tuple[str, ...],
) -> None:
    bundle = _write_bundle(tmp_path, case)
    result = verify_bundle_dir(
        bundle,
        require_precheck=True,
        require_pipe_utilization="--require-pipe-utilization" in flags,
        require_aicore_freq="--require-aicore-freq" in flags,
    )
    assert result.status == "rejected"
    assert any(error in reason for reason in result.errors), result.errors
    if case == "configured-clock-only":
        (observation,) = parse_npu_smi_common((bundle / "npu_smi_precheck.txt").read_text(encoding="ascii"))
        assert observation.configured_freq_mhz == 1800
        assert observation.current_freq_mhz is None
        assert result.observed_aicore_freq_mhz is None
        assert result.aicore_freq_present is False
    if case in ("empty", "zero-duration"):
        csv_result = verify_kernel_csv(bundle / "kernel_details.csv", root=bundle)
        assert csv_result.nonzero_duration_rows == 0
        assert any(error in reason for reason in csv_result.errors)
    if case in ("manifest-checksum", "metadata-checksum"):
        assert result.sha256_verified is False

    assert main([
        "profiler", "inventory", "--root", str(tmp_path), "--verify-bundles", "--write-index", *flags,
    ]) == 1
    stdout = json.loads(capsys.readouterr().out)
    index = json.loads((tmp_path / "HARVEST_INDEX.json").read_bytes())
    assert (stdout["total_bundles"], stdout["verified_count"], stdout["rejected_count"]) == (1, 0, 1)
    assert stdout["bundles"] == index["bundles"]
    assert index["bundles"][0]["status"] == "rejected"
    assert any(error in reason for reason in index["bundles"][0]["errors"])


@pytest.mark.parametrize("driver", ["26.1.1", "26.2.rc1"])
def test_driver_identity_uses_runtime_across_metadata_and_precheck(tmp_path: Path, driver: str) -> None:
    bundle = _write_bundle(tmp_path, "verified")
    meta = bundle / "capture_meta.json"
    metadata = json.loads(meta.read_text(encoding="ascii"))
    metadata.update(driver_version=driver, cann_version="26.1.1")
    meta.write_text(json.dumps(metadata), encoding="ascii")
    raw = PRECHECK.format(driver=driver).replace(f"npu-smi {driver}", "npu-smi different-tool")
    (bundle / "npu_smi_precheck.txt").write_text(raw, encoding="ascii")
    write_bundle_sha256sums(bundle)
    result = verify_bundle_dir(bundle)
    assert result.status == "verified"
    assert result.driver_version == driver
    assert result.cann_version == "26.1.1"


def test_bundle_verify_rejects_idle_receipt_and_precheck_as_dvfs_fallback(tmp_path: Path) -> None:
    bundle = _write_bundle(tmp_path, "verified")
    raw_after = bundle / "npu_smi_after.txt"
    raw_after.write_text(PRECHECK.format(driver="26.2.0"), encoding="ascii")
    receipt = {
        "schema_version": "mindie-npu-smi-release-receipt/1",
        "phase": "release",
        "timestamp_utc": "2026-12-03T09:00:00+00:00",
        "target_phy_ids": [1],
        "all_idle": True,
        "healthy": True,
        "residual_pids": [],
        "dies": [
            {
                "phy_id": 1, "npu_id": 1, "chip_id": 0, "health": "OK", "idle": True,
                "aicore_util_pct": 0, "hbm_used_mb": 4800, "hbm_total_mb": 98304,
                "blocking_pids": [], "observed_aicore_freq_mhz": 100.0,
            }
        ],
        "raw_npu_smi_sha256": hashlib.sha256(raw_after.read_bytes()).hexdigest(),
        "raw_npu_smi_path": raw_after.name,
        "driver_version": "26.2.0",
    }
    (bundle / "npu_smi_release_receipt.json").write_text(json.dumps(receipt), encoding="ascii")
    write_bundle_sha256sums(bundle)

    with_trace = verify_bundle_dir(bundle, require_precheck=True, require_aicore_freq=True)
    assert with_trace.status == "verified"
    assert with_trace.observed_aicore_freq_mhz == 1650.0

    raw_after.write_text(PRECHECK.format(driver="26.1.1"), encoding="ascii")
    receipt["raw_npu_smi_sha256"] = hashlib.sha256(raw_after.read_bytes()).hexdigest()
    (bundle / "npu_smi_release_receipt.json").write_text(json.dumps(receipt), encoding="ascii")
    write_bundle_sha256sums(bundle)
    mixed = verify_bundle_dir(bundle)
    assert mixed.status == "rejected"
    assert any("inconsistent with receipt" in error for error in mixed.errors)
    receipt["driver_version"] = "26.1.1"
    (bundle / "npu_smi_release_receipt.json").write_text(json.dumps(receipt), encoding="ascii")
    write_bundle_sha256sums(bundle)
    assert any("conflicting driver identities" in error for error in verify_bundle_dir(bundle).errors)
    raw_after.write_text(PRECHECK.format(driver="26.2.0"), encoding="ascii")
    receipt["driver_version"] = "26.2.0"
    receipt["raw_npu_smi_sha256"] = hashlib.sha256(raw_after.read_bytes()).hexdigest()
    (bundle / "npu_smi_release_receipt.json").write_text(json.dumps(receipt), encoding="ascii")
    (bundle / "trace_view.json").unlink()
    write_bundle_sha256sums(bundle)
    receipt_only = verify_bundle_dir(bundle, require_precheck=True, require_aicore_freq=True)
    assert receipt_only.status == "rejected"
    assert receipt_only.aicore_freq_present is False
    assert receipt_only.observed_aicore_freq_mhz is None
    assert "missing AI Core frequency evidence" in receipt_only.errors
