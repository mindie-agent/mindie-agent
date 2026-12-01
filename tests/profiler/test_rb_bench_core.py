# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for bench admission, measurement, and journal integrity."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from mindie_agent.profiler.bench import (
    campaign_runner,
    fabric_probe_fit,
    fabric_probe_samples,
    operators_common,
    operators_kv_cache,
    operators_moe_comm,
    pr_overlay_trials,
    subgraph_runtime,
)
from mindie_agent.profiler.bench.observations import (
    ObservationJournal,
    _emit_case_observations,
    case_complete_row,
    completion_key,
    physical_case_key,
)
from mindie_agent.profiler.bench.timing import StreamBlocker, case_over_budget, estimate_working_set_bytes
from mindie_agent.profiler.sources.events import ProfilerUsageError


@pytest.mark.parametrize("bad", [None, False, True, 0, -1, 1.5, "4", float("inf"), float("nan")])
def test_declared_dimension_cannot_be_replaced_by_default(bad):
    with pytest.raises(ProfilerUsageError, match="bench_dimension_invalid"):
        operators_common.dim_int({"m": bad}, "m", 8)


def test_only_an_omitted_optional_dimension_uses_its_default():
    assert operators_common.dim_int({}, "m", 8) == 8
    assert operators_common.dim_int({"m": 4.0}, "m") == 4
    with pytest.raises(ProfilerUsageError, match="bench_dimension_invalid"):
        operators_common.dim_int({}, "m")


@pytest.mark.parametrize("page", [None, True, 0, 32.5])
def test_invalid_page_evidence_cannot_fall_through(page):
    with pytest.raises(ProfilerUsageError, match="page_tokens"):
        operators_common.resolve_kv_block_size(
            {"page_geometry": {"page_tokens": page}, "shape": {"block_size": 128}}, default=64
        )


def test_page_evidence_agrees_across_carriers():
    case = {"page_geometry": {"page_tokens": 128}, "canonical_key": {
        "kv_kernel_block_size": 128, "kv_allocator_block_size": None, "page_geometry": None,
    }}
    assert operators_common.resolve_kv_block_size(case, {"block_size": 128}) == 128
    with pytest.raises(ProfilerUsageError, match="bench_kv_block_size_conflict"):
        operators_common.resolve_kv_block_size(case, {"block_size": 64})
    with pytest.raises(ProfilerUsageError, match="block_size"):
        operators_common.resolve_kv_sequence_geometry(
            {"shape": {"tokens": 4}}, builder="scatter_pa_kv_cache"
        )


@pytest.mark.parametrize("case", [
    {},
    {"shape": {"heads": None}},
    {"shape": {"heads": 16, "q_heads": 8}},
    {"shape": {"heads": 16}, "local_shape": [1, 8, 64]},
    {"shape": {"heads": 16}, "strides": {"input": [1024, 64.5, 1]}},
    {"strides": {"input": [1024, 64]}},
])
def test_head_sensitive_builder_requires_consistent_geometry(case):
    with pytest.raises(ProfilerUsageError):
        operators_common.resolve_head_count(case, default=1)


def test_head_count_can_be_derived_and_cross_checked():
    strides = {"strides": {"input": [1024, 64, 1]}}
    assert operators_common.resolve_head_count(strides) == 16
    assert operators_common.resolve_head_count({**strides, "shape": {"q_heads": 16}}) == 16
    assert operators_common.resolve_head_count({"local_shape": [8, 16, 64]}) == 16


@pytest.mark.parametrize("shape", [{}, {"head_dim": 0}, {"head_dim": 48}, {"head_dim": 64, "kv_heads": 3}])
def test_scatter_rejects_missing_or_inconsistent_heads(shape):
    with pytest.raises(ProfilerUsageError):
        operators_kv_cache._scatter_head_dims(shape, 256)


def test_scatter_derives_only_the_undeclared_dimension():
    assert operators_kv_cache._scatter_head_dims({"kv_heads": 4}, 256) == (4, 64)
    assert operators_kv_cache._scatter_head_dims({"head_dim": 64}, 256) == (4, 64)


def test_customized_cast_does_not_retry_plain_dispatch(monkeypatch):
    calls = []

    def cast(weight, code, **kwargs):
        calls.append(kwargs)
        if kwargs:
            raise TypeError("customized cast rejected")
        return weight

    monkeypatch.setattr(operators_common, "resolve_op", lambda *args, **kwargs: cast)
    weight, dtype = object(), object()
    with pytest.raises(TypeError, match="customized cast rejected"):
        operators_common.cast_weight_nz(object(), weight, {}, customize_dtype=dtype)
    assert calls == [{"customize_dtype": dtype}]
    assert operators_common.cast_weight_nz(object(), weight, {}) is weight


def test_subgroup_gather_never_retries_on_world():
    calls = []

    def gather(out, obj, **kwargs):
        calls.append(kwargs)
        if kwargs:
            raise TypeError("subgroup unsupported")
        out[0] = obj

    dist, subgroup = SimpleNamespace(all_gather_object=gather), object()
    with pytest.raises(TypeError, match="subgroup unsupported"):
        campaign_runner._call_all_gather(dist, [None], 3, group=subgroup, group_id="tp0")
    with pytest.raises(ProfilerUsageError, match="bench_all_gather_group_unavailable"):
        campaign_runner._call_all_gather(dist, [None], 3, group_id="tp0")
    assert calls == [{"group": subgroup}]
    result = [None]
    campaign_runner._call_all_gather(dist, result, 3, group_id="world")
    assert result == [3]


def test_graph_capture_never_drops_the_requested_pool():
    calls = []

    def graph_ctx(graph, **kwargs):
        calls.append((graph, kwargs))
        if kwargs:
            raise TypeError("pool binding rejected")
        return nullcontext()

    graph, pool = object(), object()
    with pytest.raises(TypeError, match="pool binding rejected"):
        subgraph_runtime._enter_graph_ctx(graph_ctx, graph, pool)
    assert calls == [(graph, {"pool": pool})]
    with subgraph_runtime._enter_graph_ctx(graph_ctx, graph, None):
        pass
    assert calls[-1] == (graph, {})


def test_graph_only_case_without_binding_has_no_measurement():
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported graph-only arm attempted a launch")

    case = {"case_id": "graph", "execution_modes": ["aclgraph"], "nodes": [{"node_id": "n0"}]}
    result = subgraph_runtime.execute_local_case(
        SimpleNamespace(torch=SimpleNamespace(), launch=forbidden), case, None
    )
    assert result["status"] == "unsupported_binding"
    assert result["timing"] is None
    assert "minimum_ms" not in result
    assert result["validated"] is False and result["qualified"] is False


@pytest.fixture
def matmul_case(monkeypatch):
    monkeypatch.setattr(operators_moe_comm, "require_npu_surface", lambda *args, **kwargs: None)
    monkeypatch.setattr(operators_moe_comm, "resolve_case_dtype", lambda *args: object())
    monkeypatch.setattr(operators_moe_comm, "cold_ring_slot_count", lambda *args: 1)
    monkeypatch.setattr(operators_moe_comm, "slice_ring_tensors", lambda *args, **kwargs: [object()])
    return {"dtype": "bf16", "shape": {"m": 2, "n": 3, "k": 4}}


def test_matmul_binds_out_during_build(matmul_case, monkeypatch):
    def allocating_matmul(left, right):
        pytest.fail("allocating matmul was called")

    monkeypatch.setattr(operators_moe_comm, "resolve_op", lambda *args, **kwargs: allocating_matmul)
    with pytest.raises(TypeError, match="out"):
        operators_moe_comm.build_matmul(object(), matmul_case, {})


def test_matmul_out_execution_failure_is_not_retried(matmul_case, monkeypatch):
    calls = []

    def matmul(left, right, *, out=None):
        calls.append(out)
        if len(calls) > 1:
            raise TypeError("out dispatch failed")
        return out

    monkeypatch.setattr(operators_moe_comm, "resolve_op", lambda *args, **kwargs: matmul)
    step = operators_moe_comm.build_matmul(object(), matmul_case, {})
    with pytest.raises(TypeError, match="out dispatch failed"):
        step()
    assert len(calls) == 2 and calls[0] is calls[1] and calls[0] is not None


@pytest.mark.parametrize("name", ["float4_e2m1fn_x2", "float8_e4m3fn", "float8_e8m0fnu"])
def test_mx_semantic_dtype_requires_exact_runtime_binding(name, monkeypatch):
    monkeypatch.delitem(operators_common.sys.modules, "torch_npu", raising=False)
    torch = SimpleNamespace(uint8=object(), int8=object())
    assert operators_common.resolve_npu_dtype(torch, {}, name) is None
    with pytest.raises(operators_common.BenchUnmodeledOperatorError, match="missing_native_dtype"):
        operators_moe_comm._require_mx_dtype(torch, {}, {}, name)
    binding = object()
    torch.npu = SimpleNamespace(**{name: binding})
    assert operators_moe_comm._require_mx_dtype(torch, {}, {}, name) is binding


def test_device_values_preserves_routing_indices():
    tensor = object()
    calls = []

    def factory(values, **options):
        calls.append((values, options))
        return tensor

    result = operators_common.device_values(SimpleNamespace(tensor=factory), (3, 1, 2), dtype="int32", device="npu:0")
    assert result is tensor
    assert calls == [([3, 1, 2], {"dtype": "int32", "device": "npu:0"})]
    with pytest.raises(ProfilerUsageError, match="bench_tensor_factory_missing"):
        operators_common.device_values(SimpleNamespace(), (3, 1, 2), dtype="int32", device="npu:0")


def test_bootstrap_propagates_execution_type_error_after_one_call():
    calls = []

    def bootstrap(**kwargs):
        calls.append(kwargs)
        if kwargs:
            raise TypeError("bootstrap execution failed")

    with pytest.raises(TypeError, match="bootstrap execution failed"):
        operators_common._call_bootstrap_custom_op_env(bootstrap)
    assert calls == [{"include_vendor_lib": True}]


def test_v2_duration_is_only_latency():
    [row] = fabric_probe_samples._normalize_v2_observation_item({
        "schema": "mindie-bench-observation/2", "duration_ms": 0.03, "validated": True,
    })
    assert row["latency_us"] == 30
    assert "device_completion_us" not in row


def test_rank_expansion_has_independent_timing():
    rows = fabric_probe_samples.parse_fabric_probe_samples({"samples": [{
        "schema": "mindie-bench-observation/2", "duration_ms": 0.1, "device_completion_us": 100,
        "timing_mode": "eager", "blocker": {"mode": "device_event"}, "qualified": True, "validated": True,
        "bytes": 4096, "rank": 0, "group_size": 3, "group_ranks": [0, 1, 2],
        "tier": "local", "op": "all_reduce",
        "rank_latencies_us": {"0": 27, "1": None, "bogus": 82, "2": 42},
    }]})
    by_rank = {row["rank"]: row for row in rows}
    assert by_rank[0]["device_completion_us"] == 27
    assert by_rank[2]["device_completion_us"] == 42
    for rank in (1, "bogus"):
        invalid = by_rank[rank]
        assert invalid["qualified"] is False
        assert invalid["disqualified_reason"] == "rank_timing_invalid"
        assert {"duration_ms", "latency_us", "device_completion_us"}.isdisjoint(invalid)


@pytest.mark.parametrize("schema", [None, "mindie-bench-observation/2", "fabric-probe/3"])
def test_fabric_fit_requires_device_evidence_for_all_schemas(schema):
    tier = {"ranks": [0]}
    record = {"schema": schema, "validated": True, "rank": 0, "group_size": 1, "group_ranks": [0]}
    assert fabric_probe_fit._sample_qualified(record, tier) == (False, "device_timing_mode_unverified")
    record.update(timing_mode="eager", device_completion_us=12)
    assert fabric_probe_fit._sample_qualified(record, tier) == (False, "device_timer_source_unverified")
    record.update(timer_source="device_event", device_completion_us=0)
    assert fabric_probe_fit._sample_qualified(record, tier) == (False, "device_completion_absent")
    record["device_completion_us"] = 12
    assert fabric_probe_fit._sample_qualified(record, tier) == (True, "")
    record["timing_mode"] = "host_fallback"
    assert fabric_probe_fit._sample_qualified(record, tier) == (False, "host_fallback")


@pytest.mark.parametrize(("stdout", "code", "validated"), [
    (b"noise", 0, False),
    (b'{"minimum_ms": 1}', 0, False),
    (b'{"minimum_ms": 1, "outputs_ok": "true"}', 0, False),
    (b'{"minimum_ms": 1, "outputs_ok": false}', 0, False),
    (b'{"minimum_ms": 1, "outputs_ok": true}', 1, False),
    (b'{"minimum_ms": 1, "validated": true}', 0, True),
])
def test_overlay_trial_requires_explicit_receipt_verdict(tmp_path, monkeypatch, stdout, code, validated):
    proc = SimpleNamespace(stdout=stdout, stderr=b"", wait=lambda *, timeout: code)
    monkeypatch.setattr(pr_overlay_trials, "spawn_owned", lambda spec: nullcontext(proc))
    monkeypatch.setattr(pr_overlay_trials, "_drain_tail", lambda stream, limit: stream)
    run = pr_overlay_trials.subprocess_trial_runner(["trial"], timeout_s=2)
    result = run(arm="A", tree=str(tmp_path), pythonpath="", env={}, sequence=0, trial=0)
    assert result["outputs_ok"] is validated
    assert result["returncode"] == code


@pytest.mark.parametrize("invalid", [None, -1, True, "0", float("nan"), float("inf")])
def test_blocker_invalid_host_timing_invalidates_previous_calibration(invalid):
    blocker = StreamBlocker(target_ms=2.5).calibrate(0.25, unit_host_ms=0.0)
    assert blocker.calibrated and blocker.device_bound and blocker.effective_hold_ms == 2.5
    blocker.calibrate(0.25, unit_host_ms=invalid)
    assert blocker.calibrated is False and blocker.device_bound is False
    assert blocker.effective_hold_ms == 0.0
    assert blocker.net_unit_hold_ms == 0.0
    assert blocker.receipt()["unit_host_ms"] is None


@pytest.mark.parametrize("bad_line", [b'{invalid}', b'"wrong type"', b'{"record_type":"unknown"}', b'\xff'])
def test_journal_reports_interior_corruption_with_offset(tmp_path, bad_line):
    path = tmp_path / "observations.jsonl"
    good_line = b'{"record_type":"observation"}\n'
    original = good_line + bad_line + b"\n" + good_line
    path.write_bytes(original)
    journal = ObservationJournal(path)
    with pytest.raises(ProfilerUsageError, match=f"byte offset {len(good_line)}"):
        list(journal.records())
    assert path.read_bytes() == original


def test_journal_only_repairs_a_torn_final_record(tmp_path):
    path = tmp_path / "observations.jsonl"
    line = b'{"record_type":"observation"}'
    torn = b'{"record_type": "obser'
    path.write_bytes(line + b"\n" + torn)
    journal = ObservationJournal(path)
    assert journal.repair() == len(torn)
    assert path.read_bytes() == line + b"\n"
    path.write_bytes(line)
    assert list(journal.records()) == [{"record_type": "observation"}]
    assert path.read_bytes() == line + b"\n"
    path.write_bytes(line + b"\n" + torn + b"\n")
    with pytest.raises(ProfilerUsageError, match=f"byte offset {len(line) + 1}"):
        journal.repair()


def _physical_observation(m, *, run_id="run"):
    return {"record_type": "observation", "sku": "sku", "plan_id": "plan", "run_id": run_id,
            "case_id": "same-label", "plan_key": {"builder": "matmul"}, "requested_shape": {"m": m}}


def test_journal_migrates_unique_physical_evidence_and_purges_by_geometry(tmp_path):
    journal = ObservationJournal(tmp_path / "observations.jsonl")
    completed = _physical_observation(4)
    collision = _physical_observation(8, run_id="partial")
    legacy_marker = case_complete_row(plan_id="plan", case_id="same-label", run_id="run", sku="sku")
    assert completion_key(legacy_marker) is None
    for row in (completed, legacy_marker, collision):
        journal.append(row)
    physical_key = physical_case_key("sku", completed)
    assert journal.completed_keys() == {physical_key}
    assert completion_key(list(journal.records())[1]) == physical_key
    assert journal.purge_incomplete_cases() == 1
    assert list(journal.records())[0] == completed
    assert journal.purge_incomplete_cases() == 0


@pytest.mark.parametrize("ambiguous", [False, True])
def test_journal_surfaces_unmigratable_history(tmp_path, ambiguous):
    journal = ObservationJournal(tmp_path / "observations.jsonl")
    if ambiguous:
        journal.append(_physical_observation(4))
        journal.append(_physical_observation(8))
    journal.append(case_complete_row(plan_id="plan", case_id="same-label", run_id="run", sku="sku"))
    original = journal.path.read_bytes()
    with pytest.raises(ProfilerUsageError, match="completion_unmigratable"):
        journal.completed_keys()
    assert journal.path.read_bytes() == original


def test_subgraph_writes_a_physical_completion_marker(tmp_path):
    journal = ObservationJournal(tmp_path / "observations.jsonl")
    case = {"case_id": "same-label", "nodes": [{"node_id": "mm", "builder": "matmul", "shape": {"m": 4}}]}
    _emit_case_observations(journal, {"plan_id": "plan", "sku": "sku"}, case, {"status": "ok"}, "run", "s0_local")
    [marker] = journal.records()
    assert marker["summary"]["requested_shape"] == {"mm": {"m": 4}}
    assert journal.completed_keys() == {completion_key(marker)}


@pytest.mark.parametrize("case", [
    {"shape": {"m": 2, "k": 4}},
    {"shape": {"m": 2, "k": 4}, "dtype": "unknown"},
    {"shape": {"m": 2, "k": 4}, "dtype": "bf16", "weight_dtype": "unknown"},
])
def test_memory_admission_rejects_unverified_operand_widths(case):
    with pytest.raises(ProfilerUsageError, match="bench_working_set_dtype_unresolved"):
        case_over_budget(case, None)


def test_memory_admission_accounts_for_widest_declared_operand():
    case = {"shape": {"m": 2, "n": 3, "k": 4}, "dtype": "bf16", "weight_dtype": "float32"}
    assert estimate_working_set_bytes(case) >= (2 * 4 + 4 * 3 + 2 * 3) * 4
    assert estimate_working_set_bytes({"shape": {"bytes": 1024}}) == 1024


def test_v1_residency_is_normalized_at_ingress():
    case = {"case_id": "v1", "builder": "matmul", "dtype": "bf16", "shape": {"m": 2, "n": 3, "k": 4},
            "hbm_bytes": 65536}
    plan = {"schema": campaign_runner.PLAN_V1_SCHEMA, "sku": "Ascend910B4", "cases": [case]}
    [normalized] = campaign_runner.normalize_plan(plan)["cases"]
    assert normalized["resident_hbm_bytes"] == 65536
    assert "hbm_bytes" not in normalized
    assert estimate_working_set_bytes(normalized) == 65536
    assert estimate_working_set_bytes(case) < 65536


def test_head_count_reads_bnsd_head_axis():
    case = {"layout": "BNSD", "shape": {"heads": 16}, "strides": {"input": [8192, 512, 64, 1]}}
    assert operators_common.resolve_head_count(case) == 16


def test_matmul_passes_the_preallocated_output(matmul_case, monkeypatch):
    def matmul(left, right, *, out):
        return out

    output = object()
    rings = iter(([object()], [object()], [output]))
    monkeypatch.setattr(operators_moe_comm, "slice_ring_tensors", lambda *args, **kwargs: next(rings))
    monkeypatch.setattr(operators_moe_comm, "resolve_op", lambda *args, **kwargs: matmul)
    assert operators_moe_comm.build_matmul(object(), matmul_case, {})() is output


def test_journal_migrates_historical_subgraph_arm_run(tmp_path):
    journal = ObservationJournal(tmp_path / "observations.jsonl")
    row = _physical_observation(4, run_id="run.base.eager.t1")
    row.pop("plan_id")
    row.pop("sku")
    row["source"] = "capture://bench-subgraph/same-label/base.eager.1.0"
    journal.append(row)
    journal.append(case_complete_row(plan_id="plan", case_id="same-label", run_id="run"))
    assert journal.completed_keys() == {physical_case_key(None, row)}


def test_execute_local_and_joint_fail_closed_when_timing_omits_qualified() -> None:
    from types import SimpleNamespace
    from mindie_agent.profiler.bench import subgraph_runtime as sr

    class DummyExecutor:
        def __init__(self):
            self.context = {"_actual_shape": {}}
            self.torch = None

        def launch(self, node, inputs=None, hot=False):
            return {"node_id": node["node_id"]}

    class UnqualifiedProtocol:
        def run(self, fn, *, case_id, **_kw):
            fn()
            return {
                "median_us": 10.0, "timer_source": "npu_event",
                "clock_source": "npu_event", "samples_us": [10.0],
                "trials": [{"trial": 1, "repeats": [10.0]}],
            }

    case = {
        "case_id": "missing_q",
        "execution_modes": ["eager"],
        "nodes": [{"node_id": "n1", "builder": "empty_event_pair", "shape": {"tokens": 4, "width": 8}}],
        "edges": [],
        "timed_boundary": {"include": ["n1"]},
    }
    local_rec = sr.execute_local_case(DummyExecutor(), case, UnqualifiedProtocol())
    assert local_rec["status"] == "unqualified"
    assert local_rec["qualified"] is False

    class DummyJointRuntime:
        def barrier(self):
            pass

        def synchronize(self):
            pass

    joint_rec = sr.execute_joint_case(DummyExecutor(), case, UnqualifiedProtocol(), DummyJointRuntime())
    assert joint_rec["status"] == "unqualified"
    assert joint_rec["qualified"] is False
