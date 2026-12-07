# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for registry authority and native capture evidence."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.abi import hardware_presets, op_api_registry
from mindie_agent.profiler.abi.op_abi_binding import row_attrs
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.capture.native_capture_shm import audit_worker_steady_state
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError
from test_cann9_native_capture import (
    _cpu_capture_lease,
    _create_synthetic_cann_tree,
    _write_capture_msprof,
    _write_tool,
)


def _run_with_packaged_json(tmp_path, module, data_file, payload, code, *args):
    """Import the actual reader in a fresh process with an isolated package resource."""
    repo = Path(__file__).resolve().parents[2]
    module_path = Path(module.__file__).relative_to(repo)
    data_path = data_file.relative_to(repo)
    private_files = (module_path, data_path)

    def populate(relative):
        source = repo / relative
        target = tmp_path / relative
        if relative == data_path:
            target.write_text(json.dumps(payload), encoding="utf-8")
        elif relative == module_path:
            shutil.copyfile(source, target)
        elif any(path.is_relative_to(relative) for path in private_files):
            target.mkdir()
            for child in source.iterdir():
                populate(relative / child.name)
        else:
            target.symlink_to(source, target_is_directory=source.is_dir())

    populate(Path("mindie_agent"))
    return run_owned(ProcessSpec(
        argv=(sys.executable, "-B", "-c", code, *args), cwd=tmp_path,
        env_overrides=(("PYTHONPATH", str(tmp_path)),),
        deadline=Deadline.from_timeout(10),
    ))


def test_invocation_cannot_supply_its_own_catalog_slots(tmp_path):
    catalog = op_api_registry.registry_path()
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    operator = "aclnnMatmul"
    del payload["operators"][operator]["c_abi_slots"]["slot_specs"]
    result = _run_with_packaged_json(tmp_path, op_api_registry, catalog, payload, """
from mindie_agent.profiler.abi.native_abi_model import build_plan
invocation = {"api": {"entry": "aclnnMatmul"}, "tensors": {
    "invented": {"role": "input", "shape": [8], "dtype": "float16"},
}}
print(build_plan(invocation))
""")
    assert result.exit_code == 0, result.stderr.decode()
    assert result.stdout.decode().strip() == "(None, 't12_invocation_unavailable:descriptors_missing')"


@pytest.mark.parametrize(("builder", "name"), [("hc_pre", "HcPre"), ("hc_post", "HcPost")])
def test_cann_93_hyper_connection_builder_and_alias(builder, name):
    alias = f"aclnn{name}"
    assert op_api_registry.inspect_op_abi(alias, cann_version="9.3.0")["identity"]["version_supported"]
    recipe = op_api_registry.resolve_repro_recipe(f"builder.{builder}", cann_version="9.3.0")
    assert recipe["catalog_operator"] == name


@pytest.mark.parametrize("bad", ['{"broken":', "[]", "null", "", 42, None])
@pytest.mark.parametrize("field", ["attrs", "attributes", "op_attrs", "attr"])
def test_binding_rejects_invalid_present_attributes_with_locator(field, bad):
    row = {"op_type": "HcPost", "occurrence_id": "rank7:42", "attrs": {"axis": 2}, "attr": '{"axis": 2}'}
    row[field] = bad
    with pytest.raises(ProfilerSchemaError, match=rf"field '{field}'.*rank7:42"):
        op_api_registry.bind_captured_occurrence(row, cann_version="9.3.0")


def test_captured_attributes_keep_alias_precedence_and_absence():
    assert row_attrs({"op_type": "HcPost"}) == {}
    assert row_attrs({"attrs": '{"axis": 2}', "attributes": {"axis": 1, "groups": 4}}) == {
        "axis": 2, "groups": 4,
    }


@pytest.fixture
def hardware_profile():
    path = hardware_presets._PRESETS_PATH
    return "Ascend910B4", json.loads(path.read_text(encoding="utf-8")), path


@pytest.mark.parametrize(("field", "bad"), [
    ("architecture", "unknown"), ("aic_cores", False), ("aiv_cores", 0),
    ("dies_per_package", None), ("l2_bytes_per_die", 1.5), ("clock_mhz", float("inf")),
])
def test_bad_topology_is_rejected_during_preset_load(tmp_path, hardware_profile, field, bad):
    sku, payload, path = hardware_profile
    if bad is None:
        del payload["skus"][sku][field]
    else:
        payload["skus"][sku][field] = bad
    result = _run_with_packaged_json(tmp_path, hardware_presets, path, payload, """
from mindie_agent.profiler.abi.hardware_presets import supported_hardware_skus
supported_hardware_skus()
""")
    assert result.exit_code == 1
    assert re.search(rf"ProfilerSchemaError: .*{sku}.*{field}", result.stderr.decode())


@pytest.mark.parametrize(("field", "bad", "resource"), [
    ("hbm_bytes_per_s", None, "hbm_bytes_per_s"),
    ("vector_ops_per_s", 0, "vector_ops_per_s"),
    ("compute_peaks", {}, "compute_peaks"),
    ("compute_peaks", {"bf16": True}, r"compute_peaks\.bf16"),
])
def test_analysis_reports_named_missing_peak(tmp_path, hardware_profile, field, bad, resource):
    sku, payload, path = hardware_profile
    if bad is None:
        del payload["skus"][sku][field]
    else:
        payload["skus"][sku][field] = bad
    result = _run_with_packaged_json(tmp_path, hardware_presets, path, payload, """
import sys
from mindie_agent.profiler.abi.hardware_presets import resolve_hardware_peaks, resolve_hardware_preset
sku, field = sys.argv[1:]
if field == "vector_ops_per_s":
    print(resolve_hardware_preset(sku).peak_flops_per_s)
resolve_hardware_peaks(sku)
""", sku, field)
    assert result.exit_code == 1
    assert re.search(rf"ProfilerUsageError: hardware_missing_peak:{sku}:{resource}", result.stderr.decode())
    expected = str(float(payload["skus"][sku]["compute_peaks"]["bf16"])) if field == "vector_ops_per_s" else ""
    assert result.stdout.decode().strip() == expected


@pytest.mark.parametrize("dtype", [None, "", "  "])
def test_hardware_preset_requires_nonempty_dtype(dtype):
    with pytest.raises(ValueError, match="hardware_preset_dtype_required"):
        hardware_presets.resolve_hardware_preset("Ascend910_9362", dtype=dtype)


@pytest.fixture
def worker_summary():
    return {
        "captured_steps": 2,
        "capture_step_sum_ns": 4_000_000,
        "capture_wall_ns": 11_000_000,
        "interval_count": 2,
        "observed_event_span_ns": 3_000_000,
        "device_busy_union_ns": 2_000_000,
        "device_uncovered_ns": 1_000_000,
        "exposed_comm_ns": 0,
        "operators": [{"kind": "kernel", "name": "MatMul", "count": 2, "total_ns": 2_000_000}],
    }


@pytest.mark.parametrize("field", [
    "interval_count", "observed_event_span_ns", "device_busy_union_ns",
    "device_uncovered_ns", "exposed_comm_ns",
])
@pytest.mark.parametrize("gear", ["fast", "l0"])
def test_active_worker_requires_interval_counters(tmp_path, worker_summary, field, gear):
    worker_summary["gear"] = gear
    del worker_summary[field]
    path = tmp_path / "worker_0.json"
    path.write_text(json.dumps(worker_summary), encoding="utf-8")
    with pytest.raises(ProfilerSchemaError, match=field):
        native_capture._aggregate_gear1_worker_payload(worker_summary, top_n=5)
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["error_code"] == "INVALID_MSPTI_ARTIFACT"
    assert path.name in report["error_message"]
    assert field in report["error_message"]


@pytest.mark.parametrize(("field", "bad", "message"), [
    ("device_busy_union_ns", True, "device_busy_union_ns"),
    ("exposed_comm_ns", 2**64, "exposed_comm_ns"),
    ("device_uncovered_ns", 0, "inconsistent worker interval totals"),
    ("operators", [{"count": 2}], r"operators\[0\].*total_ns"),
])
def test_worker_summary_rejects_invalid_accounting(worker_summary, field, bad, message):
    worker_summary[field] = bad
    with pytest.raises(ProfilerSchemaError, match=message):
        native_capture._aggregate_gear1_worker_payload(worker_summary, top_n=5)


@pytest.mark.parametrize(("include_step_sum", "step_ms"), [(False, None), (True, 2.0)])
def test_rollup_uses_measured_step_sum_and_reports_wall_separately(
    tmp_path, worker_summary, include_step_sum, step_ms,
):
    if not include_step_sum:
        del worker_summary["capture_step_sum_ns"]
    (tmp_path / "worker_0.json").write_text(json.dumps(worker_summary), encoding="utf-8")
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["ok"] is True
    assert report["decomposition"]["step_ms"] == step_ms
    assert report["decomposition"]["capture_wall_ms"] == 11.0


@pytest.fixture
def audit_counters():
    return {
        "captured_steps": 2,
        "graph_captures_in_window": 0,
        "allocs_in_window": 0,
        "mspti_records_dropped": 0,
        "window_capture_sum_step_ns": 4_001_998,
        "window_capture_sum_sq_us": 8_000_000,
    }


@pytest.mark.parametrize("field", [
    "captured_steps", "graph_captures_in_window", "allocs_in_window", "mspti_records_dropped",
    "window_capture_sum_step_ns", "window_capture_sum_sq_us",
])
def test_active_audit_gate_requires_counters(audit_counters, field):
    del audit_counters[field]
    result = audit_worker_steady_state(
        audit_counters, target_capture_steps=2, max_cv_ppm=100_000, require_zero_alloc_steps=True,
    )
    assert result["steady_state_verified"] is False
    assert result["transient_contaminated"] is None
    assert f"missing_or_invalid_counter:{field}" in result["audit_flags"]


@pytest.mark.parametrize(("second_moment", "verified"), [(0, False), (8_000_000, True), (20_000_000, False)])
def test_audit_checks_moment_bounds_with_shim_rounding(audit_counters, second_moment, verified):
    audit_counters["window_capture_sum_sq_us"] = second_moment
    result = audit_worker_steady_state(
        audit_counters, target_capture_steps=2, max_cv_ppm=100_000, require_zero_alloc_steps=True,
    )
    assert result["steady_state_verified"] is verified
    assert result["captured_step_cv_ppm"] == (0 if verified else None)


def test_disabled_gates_allow_missing_allocation_and_timing_counters(audit_counters):
    for field in ("allocs_in_window", "window_capture_sum_step_ns", "window_capture_sum_sq_us"):
        del audit_counters[field]
    result = audit_worker_steady_state(
        audit_counters, target_capture_steps=2, max_cv_ppm=0, require_zero_alloc_steps=False,
    )
    assert result["steady_state_verified"] is True
    assert result["captured_step_cv_ppm"] is None


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN capture requires Linux")
def test_explicit_root_discovery_error_never_enters_backend_selection(tmp_path, monkeypatch):
    output = tmp_path / "output"
    calls = tmp_path / "msprof.jsonl"
    msprof = _write_capture_msprof(tmp_path / "bin" / "msprof", calls)
    monkeypatch.setenv("PATH", str(msprof.parent), prepend=os.pathsep)
    with pytest.raises(ProfilerUsageError, match="CANN root does not exist"):
        native_capture.capture_profile(
            command=[sys.executable], cann_root=tmp_path / "missing", output_dir=output,
        )
    assert not calls.exists()
    assert not output.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN capture requires Linux")
@pytest.mark.parametrize("attach", [False, True])
def test_pinned_install_requires_usable_backend(tmp_path, monkeypatch, attach):
    root = _create_synthetic_cann_tree(tmp_path / "cann")
    install = cann_abi.discover_cann9(root)
    install.libmspti_so.unlink()
    host_calls = tmp_path / "host-msprof.jsonl"
    host = _write_capture_msprof(tmp_path / "bin" / "msprof", host_calls)
    monkeypatch.setenv("PATH", str(host.parent), prepend=os.pathsep)
    if not attach:
        install.msprof_bin.unlink()
    capability = cann_abi.capability_matrix(install, allow_host_msprof=False)
    assert capability["msprof"] == (str(install.msprof_bin) if attach else None)
    assert capability["missing_paths"] == [str(install.libmspti_so)]
    with pytest.raises(ProfilerUsageError, match="lacks the native capture ABI.*missing ABI paths"):
        native_capture.capture_profile(
            command=None if attach else [sys.executable],
            attach_session_id="standby" if attach else None,
            cann_root=root, output_dir=tmp_path / "output",
        )
    assert not host_calls.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN capture requires Linux")
def test_unspecified_install_allows_discovered_msprof(tmp_path, monkeypatch):
    root = _create_synthetic_cann_tree(tmp_path / "cann", version="9.1.0")
    cann_abi.discover_cann9(root).msprof_bin.unlink()
    monkeypatch.setenv("MINDIE_CANN_ROOT", str(root))
    calls = tmp_path / "msprof.jsonl"
    msprof = _write_capture_msprof(tmp_path / "bin" / "msprof", calls)
    lease = _cpu_capture_lease(tmp_path, monkeypatch)
    assert cann_abi.capability_matrix(None)["msprof"] == str(msprof)
    workload = tmp_path / "workload.ran"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(workload)!r}).touch()"]
    report = native_capture.capture_profile(
        command=command, output_dir=tmp_path / "output", lease_overlay=lease,
        warmup_timeout_s=1, capture_timeout_s=1, export_timeout_s=1, cleanup_grace_s=0.1,
    )
    assert report["backend"] == "msprof", report
    assert report["status"] == "completed"
    assert workload.is_file()
    assert [json.loads(line)[1][0] for line in calls.read_text().splitlines()] == [str(msprof)] * 2


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN discovery requires Linux")
def test_install_scoped_msprof_lookup_skips_host_path(tmp_path, monkeypatch):
    root = _create_synthetic_cann_tree(tmp_path / "cann")
    install = cann_abi.discover_cann9(root)
    install.msprof_bin.unlink()
    executable = _write_tool(tmp_path / "bin" / "msprof", "import sys\nsys.exit(0)\n")
    monkeypatch.setenv("PATH", str(executable.parent), prepend=os.pathsep)
    assert cann_abi.resolve_msprof(install, allow_host_msprof=False) is None
    assert cann_abi.resolve_msprof(install) == str(executable)


def test_empty_worker_without_timing_stays_unusable():
    report = native_capture._aggregate_gear1_worker_payload({"interval_count": 0, "operators": []}, top_n=5)
    assert report["observed_event_span_ms"] is None
    assert report["device_busy_union_ms"] is None
    assert report["exposed_comm_ms"] is None
    assert report["limitations"][0]["code"] == "empty_window"


def test_rollup_cannot_hide_missing_step_timing_on_one_rank(tmp_path, worker_summary):
    (tmp_path / "worker_0.json").write_text(json.dumps(worker_summary), encoding="utf-8")
    del worker_summary["capture_step_sum_ns"]
    (tmp_path / "worker_1.json").write_text(json.dumps(worker_summary), encoding="utf-8")
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["rank_count"] == 2
    assert report["decomposition"]["step_ms"] is None
    assert report["decomposition"]["capture_wall_ms"] == 11.0


def test_declared_hardware_topology_and_peaks_remain_usable():
    topology = hardware_presets.resolve_chip_topology("a2")
    peaks = hardware_presets.resolve_hardware_peaks(topology.sku)
    assert topology.sku == "Ascend910B4"
    assert topology.dies_per_package == 1
    assert topology.hbm_gbps == peaks["hbm_peak_bytes_per_s"] / 1e9
    assert topology.vector_tflops_bf16 == peaks["vector_peak_ops_per_s"] / hardware_presets.FLOPS_PER_TFLOPS


def test_rollup_allows_async_zero_step_peers_when_driver_recorded_steps(tmp_path, worker_summary):
    (tmp_path / "worker_0.json").write_text(json.dumps(worker_summary), encoding="utf-8")
    async_peer = dict(worker_summary, captured_steps=0, capture_step_sum_ns=0)
    (tmp_path / "worker_1.json").write_text(json.dumps(async_peer), encoding="utf-8")
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["ok"] is True
    assert report["rank_count"] == 2
    assert report["decomposition"]["step_ms"] == 2.0
    assert report["top_kernels"][0]["total_ms"] == pytest.approx(4.0)


def test_rollup_fails_closed_when_all_workers_record_zero_steps(tmp_path, worker_summary):
    zero = dict(worker_summary, captured_steps=0, capture_step_sum_ns=0)
    (tmp_path / "worker_0.json").write_text(json.dumps(zero), encoding="utf-8")
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["ok"] is False
    assert report["error_code"] == "INVALID_MSPTI_ARTIFACT"
    assert "captured steps" in report["error_message"]


def test_rollup_fails_closed_when_async_peer_has_empty_window(tmp_path, worker_summary):
    (tmp_path / "worker_0.json").write_text(json.dumps(worker_summary), encoding="utf-8")
    (tmp_path / "worker_1.json").write_text(json.dumps({
        "captured_steps": 0, "interval_count": 0, "operators": [],
    }), encoding="utf-8")
    report = native_capture.summarize_mspti_artifacts(tmp_path, top_n=5)
    assert report["ok"] is False
    assert report["error_code"] == "INVALID_MSPTI_ARTIFACT"
    assert "worker_1.json" in report["error_message"]
