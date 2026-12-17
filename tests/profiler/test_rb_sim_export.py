# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regression coverage for production Case admission and observation scope."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli import main as mindie
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.abi.native_abi_model import build_plan
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.segment import RankSource
from mindie_agent.profiler.sim_export import sim_bridge as bridge
from mindie_agent.profiler.sim_export import sim_bridge_catalog as catalog
from mindie_agent.profiler.sim_export import sim_bridge_observed as observations
from mindie_agent.profiler.sim_export import sim_native_bridge as native
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sources.events import (
    Event,
    ProfilerSchemaError,
    ProfilerUsageError,
    Window,
)
from mindie_agent.profiler.sources.sources_db_schema import sha256_file
from mindie_agent.sim.prediction.structure import parse_case


def _compose_case(model: str, hardware: str, **kwargs):
    case = _sim_export_services().compose_case(model, hardware=hardware, **kwargs)
    if "block_size" not in kwargs:
        case["runtime"].pop("kv_block_size", None)
    return case


def _case():
    return {
        "machine": {"backend": "ascend", "sku": "Ascend910_9392"},
        "model": {"layers": 2},
        "workload": {"requests": [
            {"request_id": "r0", "arrival_ms": 0, "prompt_tokens": 32,
             "output_tokens": 2, "prefix_tokens": 0},
        ]},
        "runtime": {
            "parallel": dict.fromkeys(("tp", "dp", "ep", "pp", "cp", "pcp"), 1),
            "graph_capture_mode": "none", "max_num_seqs": 1,
            "max_num_batched_tokens": 32, "max_model_len": 128,
            "kv_block_size": 16, "enable_chunked_prefill": True,
        },
        "slo": {},
    }


def test_explicit_case_uses_canonical_validation_before_write(tmp_path, capsys):
    case = _compose_case("qwen3-32b", "a3", layers=2, prompt_tokens=32, output_tokens=2, block_size=16)
    case["model"]["unexpected_model_field"] = 1
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(case), encoding="utf-8")
    output = tmp_path / "case.json"

    assert mindie(("profiler", "export-sim-case", "--input", str(source),
                   "--output", str(output))) != 0
    error = capsys.readouterr().err
    assert "unknown_modelspec_fields:unexpected_model_field" in error
    assert not output.exists()


def test_case_without_kv_block_size_cannot_be_exported(tmp_path):
    case = _compose_case("qwen3-32b", "a3", layers=2, prompt_tokens=32, output_tokens=2)
    output = tmp_path / "no-block.json"
    with use_sim_export_services(_sim_export_services()), pytest.raises(
        ProfilerUsageError, match=r"sim_case_incomplete:runtime\.kv_block_size",
    ):
        bridge.export_sim_case(case, output=output)
    assert not output.exists()


def test_explicit_case_uses_shared_topology_check():
    case = _case()
    case["runtime"]["parallel"]["pp"] = 3
    with pytest.raises(ProfilerUsageError, match="pp_exceeds_layers"):
        bridge.export_sim_case(case)


def test_explicit_case_reports_original_invalid_member():
    case = _case()
    case["workload"]["requests"].append("bad")
    with pytest.raises(ProfilerUsageError, match=r"workload.requests\[1\]"):
        bridge.export_sim_case(case)


def _declared_capture():
    return {
        "hardware": "a3",
        "graph_mode": "eager",
        "model_name": "qwen3-32b",
        "parallelism": dict.fromkeys(("tp", "dp", "ep", "pp", "cp", "pcp"), 1),
        "workload": {"batch_size": 1, "seq_len": 32, "decode_steps": 2,
                     "phase": "decode", "prefix_len": 0},
        "runtime": {"max_num_seqs": 1, "max_num_batched_tokens": 64,
                    "max_model_len": 128, "kv_block_size": 16,
                    "enable_chunked_prefill": False},
    }


@pytest.mark.parametrize("name", ["run_meta", "client_cell", "capture", "benchmark_summary"])
@pytest.mark.parametrize("section", ["metadata", "admission"])
def test_rebuilding_capture_preserves_each_source_restriction(tmp_path, name, section):
    capture = _declared_capture()
    capture["runtime"][section] = {"production_prediction": False}
    options = {"runtime_overrides": {"kv_block_size": 16}}
    with use_sim_export_services(_sim_export_services()):
        with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
            bridge.export_sim_case({name: capture}, **options)
        (tmp_path / f"{name}.json").write_text(json.dumps(capture), encoding="utf-8")
        with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
            bridge.export_sim_case(tmp_path, **options)
        if name != "run_meta":
            with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
                bridge.export_sim_case({name: capture, "run_meta": _declared_capture()}, **options)


def test_constructed_case_uses_same_final_validator(tmp_path, capsys):
    capture = _declared_capture()
    source = tmp_path / "capture.json"
    output = tmp_path / "case.json"
    argv = ("profiler", "export-sim-case", "--input", str(source), "--output", str(output))
    source.write_text(json.dumps(capture), encoding="utf-8")
    assert mindie(argv) == 0, capsys.readouterr().err
    source_doc = json.loads(output.read_text(encoding="utf-8"))
    assert source_doc["machine"]["sku"] == "Ascend910_9392"
    assert source_doc["model"]["name"] == "qwen3-32b"
    assert source_doc["workload"]["requests"][0]["prompt_tokens"] == 32

    output.unlink()
    del capture["workload"]["prefix_len"]
    source.write_text(json.dumps(capture), encoding="utf-8")
    assert mindie(argv) != 0
    assert "workload.prefix_len" in capsys.readouterr().err
    assert not output.exists()


def test_selected_database_failure_is_not_replaced_by_report(tmp_path):
    rank = tmp_path / "rank_2"
    rank.mkdir()
    path = rank / "ascend_pytorch_profiler_2.db"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE unexpected_layout(id INTEGER)")
    source = RankSource("rank_2", 2, str(rank), str(path), None, "db")
    with pytest.raises(ProfilerUsageError, match="selected DB observation failed for rank rank_2") as error:
        bridge._observe_selected_source({"report": {}}, source, {})
    assert isinstance(error.value.__cause__, ProfilerSchemaError)
    diagnostic = {"report": None}
    bridge._observe_selected_source(diagnostic, source, {}, diagnostic=True)
    assert diagnostic["db_observed_error"] == str(error.value.__cause__)
    assert diagnostic["selected_rank"] == "rank_2"
    assert "source_observed" not in diagnostic


@pytest.mark.parametrize("mode", ["not_full", "piecwise", "eagerish"])
def test_graph_declarations_are_exact(mode):
    with pytest.raises(ProfilerUsageError, match="unknown_graph_mode"):
        catalog._graph_mode(mode, {}, {}, "", {}, {}, {})
    assert catalog._graph_mode("FULL_DECODE_ONLY", {}, {}, "", {}, {}, {}) == (
        "aclgraph_full", "full",
    )


@pytest.mark.parametrize("saved_mode", ["full_decode_only", "decode_only_graph_capture"])
def test_report_only_decode_capture_resolves_graph_mode(saved_mode):
    bundle = catalog._empty_bundle(None)
    bundle["report"] = {"capture_mode": {
        "canonical_mode": saved_mode, "raw_mode": "FULL_DECODE_ONLY", "source": "capture_mode",
    }}
    facts = catalog._extract_facts(bundle, {})

    _, mode, _ = facts["capture_provenance"]
    assert (mode.canonical_mode, mode.raw_mode, mode.source) == (
        "decode_only_graph_capture", "FULL_DECODE_ONLY", "capture_mode",
    )
    assert (facts["execution_mode"], facts["graph_capture_mode"]) == ("aclgraph_full", "full")


def test_missing_facts_remain_missing_before_admission():
    facts = catalog._extract_facts(catalog._empty_bundle(None), {})
    assert facts["hardware"] is None
    assert facts["graph_capture_mode"] is None
    assert facts["parallel"] == {}
    assert facts["workload"]["seq_len"] is None
    gaps = observations._production_gaps(facts)
    assert {"machine.hardware", "runtime.graph_capture_mode", "runtime.parallel.cp",
            "workload.seq_len", "workload.prefix_len"} <= set(gaps)


def test_canonical_launch_parser_and_ep_inputs():
    bundle = catalog._empty_bundle(None)
    bundle["cmd"] = "vllm serve checkpoint --enable-expert-parallel --tensor-parallel-size 2"
    with pytest.raises(ProfilerUsageError, match="canonical_launch_parser_required"):
        catalog._extract_facts(bundle, {})
    bundle["cmd"] += (
        " --data-parallel-size 2 --prefill-context-parallel-size 1"
        " --compilation-config '" '{"cudagraph_mode":"PIECEWISE"}' "'"
    )
    with use_sim_export_services(_sim_export_services()):
        facts = catalog._extract_facts(bundle, {})
    assert {axis: facts["parallel"][axis] for axis in ("tp", "dp", "pcp", "ep")} == {
        "tp": 2, "dp": 2, "pcp": 1, "ep": 4,
    }
    assert facts["parallel_origins"]["ep"] == "launch_script:tp*dp*pcp"
    assert facts["parallel_origins"]["tp"] == "launch_script"
    assert facts["graph_capture_mode"] == "piecewise"


def test_only_profiler_metadata_supplies_group_geometry(tmp_path):
    serialized = '{"parallel_group_info":{"g":{"group_name":"tp","global_ranks":[0,1]}}}'
    (tmp_path / "profiler_info.json").write_text(serialized, encoding="utf-8")
    assert catalog._extract_facts(bridge._load_input(tmp_path), {})["parallel"] == {}
    (tmp_path / "profiler_metadata.json").write_text(serialized, encoding="utf-8")
    facts = catalog._extract_facts(bridge._load_input(tmp_path), {})
    assert facts["parallel"] == {"tp": 2}
    assert facts["parallel_origins"] == {"tp": "profiler_metadata.json"}


def test_prefix_is_preserved_and_never_clipped():
    def workload(overrides, bench):
        return catalog._workload(overrides, {}, bench, {}, {}, {}, {})

    assert workload({}, {"prefix_cache_reuse_ratio": 0.5})["prefix_len"] is None
    assert workload({"seq_len": 32}, {"prefix_cache_reuse_ratio": 0.5})["prefix_len"] == 16
    assert workload({"seq_len": 32, "prefix_len": 0}, {})["prefix_len"] == 0
    with pytest.raises(ProfilerUsageError, match="prefix=33"):
        workload({"seq_len": 32, "prefix_len": 33}, {})
    with pytest.raises(ProfilerUsageError, match=r"benchmark.requests\[1\]"):
        workload({}, {"requests": [{"prompt_tokens": 16}, None]})


@pytest.mark.parametrize("mode, field", [
    ("full", "graph_capture_keys"), ("piecewise", "piecewise_capture_keys"),
])
def test_graph_bucket_geometry_stays_with_the_builder(mode, field):
    case = _case()
    facts = catalog._extract_facts(catalog._empty_bundle(None), {"graph_mode": mode})
    catalog._attach_metadata(case, facts, {}, [])
    assert field not in case["runtime"]
    assert case["runtime"]["metadata"]["graph_capture_gap"] == field
    case["runtime"][field] = [3, 6]
    case["runtime"]["metadata"].clear()
    catalog._attach_metadata(case, facts, {}, [])
    assert case["runtime"][field] == [3, 6]
    assert "graph_capture_gap" not in case["runtime"]["metadata"]


@pytest.mark.parametrize("header, row, activity, busy", [
    ("Computing,Communication", "4000,2000", 6, None),
    ("Stage,Free", "5000,1000", None, 4),
    ("Computing,Communication,Overlapped", "4000,2000,1000", 6, 5),
])
def test_step_summary_preserves_distinct_metrics(tmp_path, header, row, activity, busy):
    path = tmp_path / "step_trace_time.csv"
    path.write_text(f"Step ID,{header}\n1,{row}\n", encoding="utf-8")
    summary = observations._observed_from_step_trace(path)
    assert summary["device_activity_sum_ms"] == activity
    assert summary["device_busy_union_ms"] == busy


@pytest.mark.parametrize("invalid, field", [
    ("bad,2", "duration"), (",-1", "duration"), ("50,", "count"),
    ("50,1.5", "count"), ("50,0", "count"),
])
def test_operator_statistics_reject_corrupt_rows(tmp_path, invalid, field):
    path = tmp_path / "op_statistic.csv"
    path.write_text(f"OP Type,Total Time(us),Count\nMatmul,100,2\nMatmul,{invalid}\n", encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match=rf"op_statistic.csv:3:.*{field}"):
        observations._observed_from_op_csv(path)


def test_zero_count_does_not_create_an_occurrence(tmp_path):
    path = tmp_path / "op_statistic.csv"
    path.write_text("OP Type,Total Time(us),Count\nMatmul,100,2\nMatmul,0,0\n", encoding="utf-8")
    observed, _, _ = observations._observed_from_op_csv(path)
    assert observed["top_operators"][0]["count"] == 2


def test_host_share_requires_its_own_elapsed_window(tmp_path):
    path = tmp_path / "api_statistic.csv"
    path.write_text("API Name,Total Time(us)\nLaunch,2500\n", encoding="utf-8")
    observed = observations._extract_observed({
        "summary_csv": path, "selected_rank": "rank_4",
        "case_record": {"device_activity_sum_ms": 4, "device_busy_union_ms": 3},
    }, {})
    assert observed["host_activity_sum_ms"] == 2.5
    assert observed["host_share"] is None
    assert observed["host_share_gap"] == "matching_elapsed_ms_missing"
    assert observed["rank_id"] == "rank_4"
    assert observations._observed_from_api(path, elapsed_ms=5)["host_share"] == 0.5


def test_incomplete_bottleneck_is_only_a_candidate():
    observed = {"cube_share": 0.8}
    observations._finalize_observed(observed, {})
    assert observed["dominant_bottleneck"] is None
    assert observed["bottleneck_candidate"] == "compute_bound"
    assert observed["bottleneck_status"] == "indeterminate"


def test_event_projection_matches_canonical_accounting():
    events = [
        Event("rank_0", 0, "compute", "compute", "", "", "1", "1", "0",
              0, 4_000_000, "db", "events"),
        Event("rank_0", 0, "comm", "comm", "", "", "2", "2", "0",
              1_000_000, 5_000_000, "db", "events", is_comm=True),
    ]
    expected = account_window(events, Window(0, 2**63 - 1))
    observed = observations._rollup_events(lambda windows: ((event, (0,)) for event in events), {})
    assert observed["device_activity_sum_ms"] == expected.metric_ms("device_activity_sum")
    assert observed["device_busy_union_ms"] == expected.metric_ms("busy_union")
    assert observed["exposed_comm_ms"] == expected.metric_ms("exposed_comm")


def test_summary_selection_is_explicit_and_preserves_rank(tmp_path):
    directory = tmp_path / "rank_4"
    directory.mkdir()
    path = directory / "op_statistic.csv"
    path.write_text("OP Type,Total Time(us),Count\nMatmul,100,2\n", encoding="utf-8")
    bundle = bridge._load_input(tmp_path, observation_csv=Path("rank_4/op_statistic.csv"))
    assert bundle["summary_csv"] == path
    assert bundle["rank_selection"]["selection_basis"] == "explicit_summary_csv"
    assert bundle["selected_rank"] == "rank_4"
    implicit = bridge._load_input(tmp_path)
    assert observations._extract_observed(implicit, {})["scope_limit"] == "explicit_summary_csv_required"


def test_native_environment_has_one_constructor():
    services = _sim_export_services()
    with use_sim_export_services(services):
        result, gap = native._canonical_environment({
            "machine": {"backend": "ascend", "sku": "Ascend910_9392", "num_devices": 2},
            "runtime": {"parallel": {"tp": 2}, "graph_capture_mode": "none"},
        })
    assert gap is None
    assert result.machine.sku == "Ascend910_9392"
    assert len(result.machine.dies) == 2
    assert result.runtime.parallel.tp == 2
    assert result.runtime.graph_capture_mode == "none"
    factory = services.execution_environment()
    rebound = factory.from_hardware(result.machine, runtime=result.runtime)
    assert rebound.machine is result.machine
    assert rebound.runtime is result.runtime
    assert rebound.hardware_env == result.hardware_env
    from_sku = factory.from_hardware("Ascend910_9392")
    assert from_sku.machine.sku == result.machine.sku
    assert len(from_sku.machine.dies) == 1
    with pytest.raises(ValueError, match="num_devices_differs_from_explicit_device_records"):
        factory.from_hardware({"backend": "ascend", "sku": "Ascend910_9392", "num_devices": 1, "devices": [{}, {}]})


def test_native_declared_cost_needs_verified_source_for_prediction(tmp_path):
    invocation = {
        "api": {"namespace": "aclnn", "entry": "aclnnGroupedMatmulV4", "aclnn_symbol": "aclnnGroupedMatmulV4"},
        "attrs": {"transpose_b": False},
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "bf16", "layout": "ND", "role": "input"},
            "weight": {"shape": [4, 8], "dtype": "bf16", "layout": "ND", "role": "weight"},
            "out": {"shape": [2, 8], "dtype": "bf16", "layout": "ND", "role": "output"},
        },
    }
    plan, gap = build_plan(invocation)
    assert gap is None
    assert plan is not None
    assert plan.catalog_state == "pinned"
    assert plan.unresolved == ()

    # Exercise the supported provider with a content-addressed native plan declaration.
    source_path = tmp_path / "matmul-plan.json"
    source_path.write_text(json.dumps({"api": plan.api, "tensors": plan.tensors}), encoding="utf-8")
    source_digest = sha256_file(source_path)

    def resolve_source(candidate):
        if sha256_file(source_path) != source_digest:
            return None
        declaration = json.loads(source_path.read_text(encoding="utf-8"))
        if declaration == {"api": candidate.api, "tensors": candidate.tensors}:
            return f"sha256:{source_digest}"
        return None

    services = _sim_export_services()
    with use_sim_export_services(services):
        unbound = native._canonical_result(plan, {}, duration=1.0, execute=True)
    assert unbound.status == "declared_work_only"
    assert unbound.prediction["duration_ms"] is None
    assert unbound.prediction["declared_duration_ms"] == 1.0
    with use_sim_export_services(replace(services, resolve_native_source=resolve_source)):
        bound = native._canonical_result(plan, {}, duration=1.0, execute=True)
        source_path.write_text("{}", encoding="utf-8")
        changed = native._canonical_result(plan, {}, duration=1.0, execute=True)
    assert bound.status == "predicted"
    assert bound.binding.to_dict()["typed"]["source"] == f"sha256:{source_digest}"
    assert bound.prediction["duration_ms"] == 1.0
    assert changed.status == "declared_work_only"
    assert changed.prediction["duration_ms"] is None


def test_host_share_uses_elapsed_time_declared_by_same_summary(tmp_path):
    path = tmp_path / "api_statistic.csv"
    path.write_text(
        "API Name,Total Time(us),Window Elapsed Time(ms)\nLaunch,2500,5\n",
        encoding="utf-8",
    )
    observed = observations._extract_observed({"summary_csv": path}, {})
    assert observed["host_share"] == 0.5
    assert observed["window_basis"] == "exporter_api_summary_window"


def test_diagnostic_case_cannot_reenter_production():
    source = _compose_case("qwen3-32b", "a3", layers=2, prompt_tokens=32, output_tokens=2, block_size=16)
    with use_sim_export_services(_sim_export_services()):
        case = bridge.export_sim_case(source, diagnostic=True)
        with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
            bridge.export_sim_case(case)
        assert bridge.export_sim_case(case, diagnostic=True) == case
    assert case["runtime"]["metadata"]["diagnostic_mode"] is True
    assert case["runtime"]["metadata"]["production_prediction"] is False


@pytest.mark.parametrize("overrides", [{"tp": 1}, {"runtime_overrides": {"kv_block_size": 16}}])
def test_override_cannot_promote_diagnostic_evidence(tmp_path, overrides):
    source = _compose_case("qwen3-32b", "a3", layers=2, prompt_tokens=32, output_tokens=2, block_size=16)
    output = tmp_path / "production.json"
    with use_sim_export_services(_sim_export_services()):
        original = bridge.export_sim_case(source, diagnostic=True)
        before = json.dumps(original, sort_keys=True)
        with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
            bridge.export_sim_case(original, **overrides, output=output)
        assert not output.exists()
        retained = bridge.export_sim_case(original, **overrides, diagnostic=True)
        assert json.dumps(original, sort_keys=True) == before
        assert parse_case(retained).runtime.admission.diagnostic_mode is True
        assert parse_case(retained).runtime.admission.production_prediction is False
        assert parse_case(bridge.export_sim_case(source, **overrides)).runtime.admission.production_prediction is True


@pytest.mark.parametrize("section", ["admission", "metadata"])
def test_diagnostic_input_checked_before_reconstruction(tmp_path, capsys, section):
    original = _compose_case("qwen3-32b", "a3", layers=2, prompt_tokens=32, output_tokens=2, block_size=16)
    original["runtime"].setdefault(section, {})["production_prediction"] = False
    source, target = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(original), encoding="utf-8")
    assert mindie(("profiler", "export-sim-case", str(source), "--kv-block-size", "16",
                   "--output", str(target))) == 2
    assert "diagnostic_case_not_production" in capsys.readouterr().err
    assert not target.exists()

    original["runtime"].pop("kv_block_size", None)
    with use_sim_export_services(_sim_export_services()), pytest.raises(
        ProfilerUsageError, match="diagnostic_case_not_production",
    ):
        bridge.export_sim_case(original, runtime_overrides={"kv_block_size": 16})


def test_canonical_environment_uses_zero_inspect_signature() -> None:
    import ast
    src = Path(native.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "inspect" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "inspect"
