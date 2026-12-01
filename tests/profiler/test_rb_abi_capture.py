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

import pytest

from mindie_agent.profiler.abi import hardware_presets, native_abi_model, op_api_registry
from mindie_agent.profiler.abi.op_abi_binding import row_attrs
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.capture.native_capture_shm import audit_worker_steady_state
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError


def test_invocation_cannot_supply_its_own_catalog_slots(monkeypatch):
    monkeypatch.setattr(native_abi_model, "resolve_catalog_entry", lambda *args, **kwargs: {
        "entry": {"c_abi_slots": {"input_slots": ["declared_input"]}},
    })
    invocation = {"api": {"entry": "Synthetic"}, "tensors": {
        "invented": {"role": "input", "shape": [8], "dtype": "float16"},
    }}
    assert native_abi_model.build_plan(invocation) == (None, "t12_invocation_unavailable:descriptors_missing")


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
def hardware_profile(tmp_path, monkeypatch):
    payload = json.loads(hardware_presets._PRESETS_PATH.read_text(encoding="utf-8"))
    sku = "Ascend910B4"
    path = tmp_path / "hardware.json"
    monkeypatch.setattr(hardware_presets, "_PRESETS_PATH", path)
    hardware_presets._preset_payload.cache_clear()
    yield sku, payload, path
    hardware_presets._preset_payload.cache_clear()


@pytest.mark.parametrize(("field", "bad"), [
    ("architecture", "unknown"), ("aic_cores", False), ("aiv_cores", 0),
    ("dies_per_package", None), ("l2_bytes_per_die", 1.5), ("clock_mhz", float("inf")),
])
def test_bad_topology_is_rejected_during_preset_load(hardware_profile, field, bad):
    sku, payload, path = hardware_profile
    if bad is None:
        del payload["skus"][sku][field]
    else:
        payload["skus"][sku][field] = bad
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProfilerSchemaError, match=rf"{sku}.*{field}"):
        hardware_presets.supported_hardware_skus()


@pytest.mark.parametrize(("field", "bad", "resource"), [
    ("hbm_bytes_per_s", None, "hbm_bytes_per_s"),
    ("vector_ops_per_s", 0, "vector_ops_per_s"),
    ("compute_peaks", {}, "compute_peaks"),
    ("compute_peaks", {"bf16": True}, r"compute_peaks\.bf16"),
])
def test_analysis_reports_named_missing_peak(hardware_profile, field, bad, resource):
    sku, payload, path = hardware_profile
    if bad is None:
        del payload["skus"][sku][field]
    else:
        payload["skus"][sku][field] = bad
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match=rf"hardware_missing_peak:{sku}:{resource}"):
        hardware_presets.resolve_hardware_peaks(sku)
    if field == "vector_ops_per_s":
        assert hardware_presets.resolve_hardware_preset(sku).peak_flops_per_s > 0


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


def test_explicit_root_discovery_error_never_enters_backend_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(native_capture, "require_linux_capture", lambda: None)

    def invalid_root(root):
        raise ProfilerUsageError(f"invalid CANN root {root}")

    def unexpected_selection(*args, **kwargs):
        pytest.fail("explicit root error entered backend selection")

    monkeypatch.setattr(native_capture, "discover_cann9", invalid_root)
    monkeypatch.setattr(native_capture, "capability_matrix", unexpected_selection)
    with pytest.raises(ProfilerUsageError, match="invalid CANN root"):
        native_capture.capture_profile(command=["workload"], cann_root=tmp_path / "missing")


@pytest.mark.parametrize(("command", "attach_session_id", "msprof"), [
    (["workload"], None, None),
    (None, "standby", "/pinned/bin/msprof"),
])
def test_pinned_install_requires_usable_backend(tmp_path, monkeypatch, command, attach_session_id, msprof):
    monkeypatch.setattr(native_capture, "require_linux_capture", lambda: None)
    monkeypatch.setattr(native_capture, "discover_cann9", lambda root: object())

    def capabilities(installation, *, gear, allow_host_msprof):
        assert allow_host_msprof is False
        return {"native_shim": False, "msprof": msprof}

    monkeypatch.setattr(native_capture, "capability_matrix", capabilities)
    with pytest.raises(ProfilerUsageError, match="lacks the native capture ABI"):
        native_capture.capture_profile(command=command, attach_session_id=attach_session_id, cann_root=tmp_path)


def test_unspecified_install_allows_discovered_msprof(monkeypatch):
    monkeypatch.setattr(native_capture, "require_linux_capture", lambda: None)

    def no_install(root):
        assert root is None
        raise ProfilerUsageError("no toolkit discovered")

    def capabilities(installation, *, gear, allow_host_msprof):
        assert installation is None
        assert allow_host_msprof is True
        return {"native_shim": False, "msprof": "/host/bin/msprof"}

    def capture_with_msprof(command, *, msprof, **kwargs):
        assert command == ["workload"]
        assert msprof == "/host/bin/msprof"
        return {"backend": "msprof", "status": "completed"}

    monkeypatch.setattr(native_capture, "discover_cann9", no_install)
    monkeypatch.setattr(native_capture, "capability_matrix", capabilities)
    monkeypatch.setattr(native_capture, "_capture_msprof", capture_with_msprof)
    assert native_capture.capture_profile(command=["workload"])["backend"] == "msprof"


def test_install_scoped_msprof_lookup_skips_host_path(tmp_path, monkeypatch):
    monkeypatch.setattr(cann_abi._host_exec, "which_native", lambda name: "/host/bin/msprof")
    install = type("Install", (), {"cann_root": tmp_path})()
    assert cann_abi.resolve_msprof(install, allow_host_msprof=False) is None
    assert cann_abi.resolve_msprof(install) == "/host/bin/msprof"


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
