# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regression coverage for RB-7 profiler evidence and selectors."""

from __future__ import annotations

import json
import sys
from io import StringIO
from types import SimpleNamespace

import pytest

from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.cli import main as profiler_cli
from mindie_agent.profiler.cli.memory import _attribute_input
from mindie_agent.profiler.compare.compare import compare_profiles
from mindie_agent.profiler.memory.memory_db import discover_memory_evidence
from mindie_agent.profiler.memory.memory_forensics import (
    _normalize_block,
    analyze_memory_inefficiencies,
    detect_step_monotonic_leaks,
)
from mindie_agent.profiler.memory.memory_profile import _weight_candidates, attribute_memory
from mindie_agent.profiler.repro import repro_op, repro_storage
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError


def _make_db(path, sql):
    conn = open_database(path)
    assert conn is not None
    try:
        conn.executescript(sql)
    finally:
        conn.close()


def _module_db(path, device):
    _make_db(path, f"""
        CREATE TABLE ENUM_MODULE (id INTEGER, name TEXT);
        INSERT INTO ENUM_MODULE VALUES (1, 'RUNTIME');
        CREATE TABLE NPU_MODULE_MEM (moduleId INTEGER, timestampNs INTEGER, totalReserved INTEGER, deviceId INTEGER);
        INSERT INTO NPU_MODULE_MEM VALUES (1, 0, 4096, {device});
    """)


def test_memory_cli_keeps_db_evidence_alongside_json_and_records_all_locators(tmp_path):
    (tmp_path / "memory_manifest.json").write_text('{"tp": 2}', encoding="utf-8")
    dbs = [tmp_path / f"rank{i}" / "msprof_capture.db" for i in range(2)]
    for i, db in enumerate(dbs):
        _module_db(db, i)
    manifest = _attribute_input(str(tmp_path))
    assert manifest["tp"] == 2
    assert set(manifest["msprof_components_by_device"]) == {"0", "1"}
    assert manifest["memory_db_sources"] == {"NPU_MODULE_MEM": [str(db) for db in dbs]}
    result = attribute_memory(manifest)
    assert result["memory_db_sources"] == manifest["memory_db_sources"]
    direct = _attribute_input(str(dbs[1]))
    assert set(direct["msprof_components_by_device"]) == {"1"}
    assert direct["memory_db_sources"] == {"NPU_MODULE_MEM": [str(dbs[1])]}


def test_absent_optional_memory_table_is_distinct_from_malformed_table(tmp_path):
    (tmp_path / "memory_manifest.json").write_text('{"tp": 2}', encoding="utf-8")
    assert _attribute_input(str(tmp_path)) == {"tp": 2}
    db = tmp_path / "msprof_capture.db"
    _make_db(db, "CREATE TABLE unrelated (value INTEGER);")
    assert _attribute_input(str(tmp_path)) == {"tp": 2}
    with pytest.raises(ProfilerUsageError, match="no supported memory table"):
        discover_memory_evidence(db)
    _make_db(db, "CREATE TABLE NPU_MODULE_MEM (bad INTEGER);")
    for source in (tmp_path, db):
        with pytest.raises(ProfilerSchemaError, match=r"NPU_MODULE_MEM.*msprof_capture.db"):
            _attribute_input(str(source))


def test_memory_cli_passes_other_discovered_tables_and_rejects_invalid_rows(tmp_path):
    db = tmp_path / "msprof_capture.db"
    _module_db(db, 0)
    _make_db(db, """
        CREATE TABLE STRING_IDS (id INTEGER, value TEXT);
        INSERT INTO STRING_IDS VALUES (2, 'PTA');
        CREATE TABLE MEMORY_RECORD (
            component INTEGER, timestamp INTEGER, totalAllocated INTEGER, totalReserved INTEGER,
            totalActive INTEGER, streamPtr INTEGER, deviceId INTEGER
        );
        INSERT INTO MEMORY_RECORD VALUES (2, 0, 100, 200, 50, 0, 1);
    """)
    manifest = _attribute_input(str(db))
    assert set(manifest["memory_record_by_device"]) == {"1"}
    assert manifest["memory_db_sources"]["MEMORY_RECORD"] == [str(db)]
    _make_db(db, "INSERT INTO NPU_MODULE_MEM VALUES (1, 0, 'malformed', 0);")
    with pytest.raises(ProfilerSchemaError, match="NPU_MODULE_MEM.*invalid memory rows"):
        _attribute_input(str(db))


def test_memory_cli_preserves_memory_db_device_collision(tmp_path):
    for rank in range(2):
        _module_db(tmp_path / f"rank{rank}" / "msprof_capture.db", 0)
    with pytest.raises(ProfilerUsageError, match="occur in multiple DBs"):
        _attribute_input(str(tmp_path))


@pytest.mark.parametrize("row", [
    {"byte_size": 16},
    {"byte_size": 16, "shard_strategy": "mystery"},
    {"byte_size": -1, "shard_strategy": "replicated"},
    {"byte_size": False, "shard_strategy": "replicated"},
    {"byte_size": 1.5, "shard_strategy": "replicated"},
    {"shard_strategy": "replicated"},
    None,
])
def test_unresolved_weight_rows_withhold_exact_p3_even_with_declared_total(row):
    manifest = {"tp": 2, "dp": 2, "enable_expert_parallel": True, "per_device_bytes": 123,
                "tensors": [{"byte_size": 64, "shard_strategy": "col_parallel"}, row]}
    candidates, limitations = _weight_candidates(
        vllm={}, weight_manifest=manifest, model_config=None, tp=2, dp=2, enable_ep=True, device_id=0,
    )
    assert candidates == []
    assert [item["code"] for item in limitations] == ["weights_sharding_unresolved"]


def test_complete_weight_rows_use_canonical_tp_and_ep_sharding():
    tensors = [{"byte_size": 64, "shard_strategy": "row_parallel"},
               {"byte_size": 64, "shard_strategy": "expert_parallel"},
               {"byte_size": 8, "shard_strategy": "replicated"}]
    candidates, limitations = _weight_candidates(
        vllm={}, weight_manifest={"tensors": tensors}, model_config=None, tp=2, dp=2, enable_ep=True, device_id=0,
    )
    assert limitations == []
    assert (candidates[0]["bytes"], candidates[0]["exact"]) == (56, True)


@pytest.mark.parametrize(("field", "value"), [
    ("tp", 0), ("tp", True), ("tp", "2"), ("dp", -1), ("dp", None),
    ("enable_expert_parallel", "false"), ("enable_expert_parallel", 0),
])
def test_invalid_memory_topology_is_explicit(field, value):
    with pytest.raises(ProfilerSchemaError, match=field):
        attribute_memory({field: value})


def test_memory_topology_defaults_only_when_fields_are_absent():
    report = attribute_memory({})
    assert (report["tp"], report["dp"], report["enable_expert_parallel"]) == (1, 1, False)
    report = attribute_memory({"tp": 2}, dp=3, enable_expert_parallel=True)
    assert (report["tp"], report["dp"], report["enable_expert_parallel"]) == (2, 3, True)


@pytest.mark.parametrize("block", [{"size": "12 frogs"}, {"size": 12, "unit": "frogs"}])
def test_forensics_invalid_unit_identifies_input_field(block):
    with pytest.raises(ProfilerSchemaError, match=r"memory_blocks\[0\].size: unsupported memory unit"):
        analyze_memory_inefficiencies([block])


@pytest.mark.parametrize("block", [None, {}, {"size_bytes": None, "size": "1 MiB"}, {"size_bytes": -5}])
def test_forensics_rejects_missing_or_invalid_first_size(block):
    with pytest.raises(ProfilerSchemaError, match=r"memory_blocks\[0\]"):
        _normalize_block(block, 0)


def test_forensics_units_and_zero_coordinates():
    assert _normalize_block({"size": "2 MB"}, 0)["size_bytes"] == 2_000_000
    assert _normalize_block({"size": 2, "unit": "MiB"}, 0)["size_bytes"] == 2 * 1024**2
    row = _normalize_block({
        "size_bytes": 0, "size": "1 MiB", "alloc_ns": 0, "alloc_ms": 0,
        "malloc_api_id": 0, "alloc_seq": "0", "first_access_api_id": 0,
    }, 0)
    assert row["size_bytes"] == row["alloc_ns"] == row["malloc_api_id"] == row["first_access_api_id"] == 0


@pytest.mark.parametrize("coordinates", [
    {"alloc_ns": 0, "start_ns": 1}, {"alloc_ns": 0, "alloc_ms": 1},
    {"free_api_id": 0, "free_seq": 2}, {"last_use_ns": 1.5},
])
def test_forensics_rejects_invalid_or_conflicting_coordinates(coordinates):
    with pytest.raises(ProfilerSchemaError, match="coordinate"):
        _normalize_block({"size_bytes": 1, **coordinates}, 0)


def test_leak_detector_never_uses_observation_index_as_a_step():
    values = [{"allocated_bytes": i * 10} for i in range(4)]
    values[1]["step"] = "abc"
    values[2]["step"] = 1.5
    values[3]["step"] = 0
    report = detect_step_monotonic_leaks(values, warmup_steps=0, min_leak_bytes=1)
    assert not report["leak_detected"]
    assert report["step_count"] == 1
    assert [item["observation_index"] for item in report["excluded_step_observations"]] == [0, 1, 2]
    report = detect_step_monotonic_leaks(
        [{"step": i, "allocated_bytes": i * 10} for i in (0, 2, 5)], warmup_steps=0, min_leak_bytes=1,
    )
    assert report["leak_detected"]
    assert report["post_warmup_steps"] == [0, 2, 5]
    assert report["leak_rate_bytes_per_step"] == 10


def test_repro_uid_preserves_exact_coordinates_and_absence():
    uid = repro_op._row_uid
    large = 2**53 + 1
    assert uid("run", {"rank": str(large)}, 1) == uid("run", {"device_id": large}, 1)
    assert uid("run", {"rank": large}, 1) != uid("run", {"rank": large - 1}, 1)
    assert uid("run", {"step": 0}, 1) != uid("run", {}, 1)
    assert uid("run", {}, 0) != uid("run", {}, 1)


@pytest.mark.parametrize("row", [
    {"rank": 0.1}, {"step": "1.0"}, {"stream": False}, {"rank": "other"}, {"step": 0, "step_id": 1},
])
def test_repro_uid_rejects_invalid_coordinate(row):
    with pytest.raises(ProfilerUsageError, match="integer|conflicting"):
        repro_op._row_uid("run", row, 1)


def test_repro_selectors_agree_on_raw_coordinates(monkeypatch):
    row = {"op_type": "MatMul", "input_shapes": [[2, 2]], "rank": 0}
    raw_rows = [None, {"op_type": "host_launch"}, row]
    monkeypatch.setattr(repro_op, "load_cli_json", lambda _path: raw_rows)
    monkeypatch.setattr(repro_op, "_bind_raw_row", lambda item, **_kwargs: item)
    assert repro_op.extract_raw_rows(raw_rows) == [{}, raw_rows[1], row]
    args = repro_op._parser().parse_args([
        "--capture", "capture.json", "--occurrence-index", "2",
        "--op-uid", repro_op._row_uid("run", row, 2),
    ])
    assert repro_op._row_from_args(args) == (row, 2, "capture.json")
    args.occurrence_index = 1
    with pytest.raises(ProfilerUsageError, match="selector_mismatch"):
        repro_op._row_from_args(args)
    assert not hasattr(repro_op, "extract_capture_rows")


def test_retired_cli_switches_are_rejected():
    err = StringIO()
    assert profiler_cli(["analyze", "--root", ".", "--auto-step-fallback"], stderr=err, dfx_trace=False) == 2
    assert "--auto-step-fallback" in err.getvalue()
    assert not hasattr(profiler_cli, "build_parser")
    with pytest.raises(SystemExit) as error:
        repro_op._parser().parse_args(["--capture", "capture.json", "--index", "0"])
    assert error.value.code == 2


@pytest.mark.parametrize(("before", "after", "expected"), [
    (None, None, None), (1600, None, None), (False, 1600, None), (0, 1600, None),
    (float("inf"), 1600, None), (1600, 1590, True), (1600, 1500, False),
])
def test_generated_repro_clock_requires_two_valid_readings(before, after, expected):
    script = repro_op._render({}, warmup=0, iters=10, flush_mb=0, max_cv_pct=5.0, l2_bytes=None)
    namespace = {"__name__": "rb7_clock_test"}
    exec(script, namespace)
    average, stable = namespace["_clock_stability"](before, after)
    assert stable is expected
    assert (average is None) == (expected is None)


@pytest.mark.parametrize(("clocks", "status", "qualified"), [
    ((None, 1600), "clock_unavailable", False),
    ((1500, 1600), "unstable", False),
    ((1600, 1595), "ok", True),
])
def test_generated_repro_publishes_percentiles_only_after_clock_gate(clocks, status, qualified, monkeypatch, capsys):
    script = repro_op._render(
        {"call_plan": {"call": "torch_npu.example"}, "allocations": []},
        warmup=0, iters=10, flush_mb=0, max_cv_pct=5.0, l2_bytes=None,
    )
    namespace = {"__name__": "rb7_clock_gate"}
    exec(script, namespace)
    values = iter(clocks)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(memory_allocated=lambda: 64)))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    namespace.update(
        synthesize_metadata=lambda _occurrence: {"checks": {}, "effective_tokens": 1, "bucket_tokens": 1},
        allocate=lambda _occurrence: ({}, {}, {}),
        _apply_metadata=lambda *_args: None,
        _assert_invariants=lambda _occurrence: None,
        _npu_smi=lambda: {"aic_mhz": next(values)},
        _measure=lambda *_args, **_kwargs: (
            [12.0] * 10, {"qualified": True, "reason": "cv_within_threshold"}, 0,
            {"flush_invocations": 0, "flush_bytes": 0, "flush_min_bytes": 0},
        ),
    )
    assert namespace["main"]([]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == status
    assert receipt["gate"]["qualified"] is qualified
    assert receipt["p50_us"] == 12.0
    assert receipt["p90_us"] == 12.0
    assert receipt["samples_used"] == (10 if qualified else 0)


def test_abi_id_run_preserves_generation_execution_and_exit_code(monkeypatch, capsys):
    resolved = {"kind": "builder", "builder_id": "test"}
    generated = {"status": "ready", "script": "stub"}
    monkeypatch.setattr(repro_op, "resolve_repro_entry_by_abi_id", lambda *_args, **_kwargs: resolved)

    def generate(payload, args):
        assert payload is resolved and args.abi_id == "builder.test" and args.run
        return generated

    def run(payload, *, args, lease_overlay):
        assert payload is generated and args.dry_run and lease_overlay is None
        return 17, {"returncode": 17, "result": {"status": "dry_run"}}

    monkeypatch.setattr(repro_op, "_generate_abi_reproducer", generate)
    monkeypatch.setattr(repro_op, "_run_generated_reproducer", run)
    assert repro_op.main(["--abi-id", "builder.test", "--run", "--dry-run"]) == 17
    assert json.loads(capsys.readouterr().out)["execution"]["returncode"] == 17


def test_repro_index_corruption_requires_explicit_verified_rebuild(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINDIE_REPRO_SHORT_ROOT", "cas")
    script = "print('test artifact')\n"
    identifier = repro_storage.artifact_id(script)
    slot = repro_storage.short_root() / identifier.removeprefix("sha256:")[:12]
    slot.mkdir(parents=True)
    (slot / "repro.py").write_text(script, encoding="utf-8")
    manifest = slot / "manifest.json"
    manifest.write_text(json.dumps({"script_sha256": identifier}), encoding="utf-8")
    index = slot.parent / "index.json"
    assert repro_storage.resolve_repro_artifact(identifier)["error"] == "artifact_not_found"
    index.write_text("{broken", encoding="utf-8")
    assert repro_storage.resolve_repro_artifact(identifier)["error"] == "artifact_index_corrupt"
    manifest.write_text("{}", encoding="utf-8")
    assert repro_storage.rebuild_repro_index()["error"] == "artifact_integrity_mismatch"
    assert index.read_text(encoding="utf-8") == "{broken"
    manifest.write_text(json.dumps({"script_sha256": identifier}), encoding="utf-8")
    assert repro_op.main(["--rebuild-index"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"] == 1
    assert repro_storage.resolve_repro_artifact(identifier)["resolved"]
    index.write_text(json.dumps({identifier: []}), encoding="utf-8")
    assert repro_storage.resolve_repro_artifact(identifier)["error"] == "artifact_index_corrupt"


def _summary(*, rank="rank0", aggregate=False, duration=3.0):
    return {
        "schema_version": "mindie-profile-summary/1",
        "scene": {"scene_source": "provided", "framework": "vllm", "phase": "decode",
                  "runtime": "CANN 8.2", "device": "Ascend A3", "model": "org/model-r1",
                  "shape": [1, 256], "dtype": "bf16", "input_signature": {"prompt_hash": "prompt-a"}},
        "aggregate_only": aggregate,
        "step_accounting": {"steady_steps": [] if aggregate else [7], "rank_scope": [rank],
                            "observed_event_span_ms_p50": None if aggregate else duration},
        "window_accounting": [{"rank_id": rank, "step": None if aggregate else 7,
                               "observed_event_span_ms": duration}],
    }


def test_whole_capture_uses_measured_rows_without_synthetic_steps_or_medians():
    baseline = _summary(rank="dev0_pid42_gen1", aggregate=True, duration=3)
    candidate = _summary(rank="dev0_pid53_gen1", aggregate=True, duration=4)
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["comparable"]
    assert result["applicability"]["scope"] == "whole_capture"
    assert result["applicability"]["compared_steps"] == []
    assert result["step_accounting"] is None
    assert result["whole_capture"]["by_rank"]["dev0"]["observed_event_span_ms"]["delta"] == 1
    assert baseline["window_accounting"][0]["step"] is None
    assert baseline["step_accounting"]["steady_steps"] == []
    candidate["window_accounting"].append(dict(candidate["window_accounting"][0]))
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["reasons"][0]["code"] == "whole_capture_rows_invalid"


def test_step_comparison_uses_real_step_coordinates_and_measured_distributions():
    baseline, candidate = _summary(), _summary()
    candidate["window_accounting"][0]["step"] = None
    assert not compare_profiles(baseline, candidate)["comparable"]
    candidate["window_accounting"][0]["step"] = 7
    del candidate["window_accounting"][0]["observed_event_span_ms"]
    assert not compare_profiles(baseline, candidate)["comparable"]
    mixed = compare_profiles(baseline, _summary(aggregate=True))
    assert mixed["reasons"][0]["code"] == "capture_scope_mismatch"


@pytest.mark.parametrize("generic", [None, "ascend_observed", "transformer_24L", "generic"])
@pytest.mark.parametrize("scope", [None, "ranks=1_steps=1", {"ranks": 1, "steps": 1}])
def test_auto_scene_requires_workload_identity(generic, scope):
    baseline, candidate = _summary(), _summary()
    for report in (baseline, candidate):
        report["scene"].pop("input_signature")
        report["scene"]["model"] = generic
        report["scene"]["shape"] = scope
        report["model_structure"] = {"layer_count": 24}
    result = compare_profiles(baseline, candidate, auto_scene=True)
    reasons = {item["code"] for item in result["reasons"]}
    assert {"auto_scene_model_missing", "auto_scene_shape_missing"} <= reasons
    assert result["matching"]["input"]["status"] == "unavailable"


def test_auto_scene_accepts_declared_model_and_workload_shape_with_binding():
    baseline, candidate = _summary(), _summary()
    for report in (baseline, candidate):
        report["scene"].pop("input_signature")
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["comparable"]
    assert result["matching"]["input"]["status"] == "model_shape_match"


def test_comparison_defaults_to_strict_identity_and_binding():
    baseline, candidate = _summary(), _summary()
    candidate["scene"].pop("input_signature")
    candidate["scene"].pop("runtime")
    strict = compare_profiles(baseline, candidate)
    assert not strict["comparable"]
    assert {"input_identity_incomplete", "run_binding_field_unavailable"} <= {
        item["code"] for item in strict["reasons"]
    }
    diagnostic = compare_profiles(baseline, candidate, require_input_identity=False, require_binding=False)
    assert diagnostic["status"] == "diagnostic_only"
    assert not diagnostic["comparable"]
    assert diagnostic["step_accounting"]["metrics"]["observed_event_span_ms_p50"]["status"] == "compared"


def test_c7_historical_host_gap_maps_to_one_canonical_metric():
    baseline, candidate = _summary(), _summary()
    baseline["step_accounting"]["host_gap_ms_p50"] = 1.0
    baseline["window_accounting"][0]["host_gap_ms"] = 1.0
    candidate["step_accounting"].update(device_uncovered_ms_p50=2.0, host_gap_ms_p50=99.0)
    candidate["window_accounting"][0].update(device_uncovered_ms=2.0, host_gap_ms=99.0)
    result = compare_profiles(baseline, candidate)
    metrics = result["step_accounting"]["metrics"]
    assert "host_gap_ms_p50" not in metrics
    assert metrics["device_uncovered_ms_p50"]["delta"] == 1.0
    assert "host_gap_ms_p50" in baseline["step_accounting"]


@pytest.mark.parametrize("abi_id", [
    "builder.chunk_kda_fwd",
    "builder.block_sparse_attention_c8",
    "builder.fused_infer_attention",
    "builder.recurrent_gated_delta_rule",
    "builder.matmul",
    "builder.moe_ffn",
])
def test_abi_builder_repro_provides_valid_synthetic_shape_and_builds(abi_id: str) -> None:
    from mindie_agent.profiler.bench.operators import build_operator_enqueue
    from tests.profiler.test_bench_audit_287 import FakeBackend

    entry = repro_op.resolve_repro_entry_by_abi_id(abi_id)
    generated = repro_op._generate_abi_reproducer(entry, repro_op.argparse.Namespace(
        output=None, output_dir=None, warmup=1, iters=5, flush_mb=0,
        max_cv_pct=5.0, l2_bytes=None, seed=0, version=None, dry_run=False,
    ))
    case = generated["manifest"]["case"]
    assert isinstance(case.get("shape"), dict) and case["shape"]
    backend = FakeBackend()
    enqueue = build_operator_enqueue(backend.torch, case, backend.context())
    assert callable(enqueue)
