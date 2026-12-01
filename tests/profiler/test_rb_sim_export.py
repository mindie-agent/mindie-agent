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

from pathlib import Path
from types import SimpleNamespace

import pytest

from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.segment import RankSource
from mindie_agent.profiler.sim_export import SimExportServices, use_sim_export_services
from mindie_agent.profiler.sim_export import sim_bridge as bridge
from mindie_agent.profiler.sim_export import sim_bridge_catalog as catalog
from mindie_agent.profiler.sim_export import sim_bridge_observed as observations
from mindie_agent.profiler.sim_export import sim_native_bridge as native
from mindie_agent.profiler.sources.events import Event, ProfilerUsageError, Window


def _services(**overrides):
    return SimExportServices(**{
        **dict.fromkeys((
            "list_model_catalog", "compose_case", "export_structure", "compare_cohorts",
            "execution_environment", "op_spec", "simulate_native_call",
        ), lambda *args, **kwargs: None),
        **overrides,
    })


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


def test_explicit_case_uses_canonical_validation_before_write(tmp_path):
    case = _case()
    output = tmp_path / "case.json"

    def reject(value):
        assert value == case
        raise ValueError("canonical model invalid")

    with use_sim_export_services(_services(validate_case=reject)):
        with pytest.raises(ProfilerUsageError, match="canonical model invalid"):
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


def test_constructed_case_uses_same_final_validator(monkeypatch):
    case = _case()
    seen = []
    monkeypatch.setattr(bridge, "_production_gaps", lambda facts: [])
    monkeypatch.setattr(bridge, "_build_case", lambda *args, **kwargs: case)
    with use_sim_export_services(_services(validate_case=seen.append)):
        assert bridge.export_sim_case({}) is case
    assert seen == [case]


def test_selected_database_failure_is_not_replaced_by_report(monkeypatch):
    def failed_source(_):
        raise ProfilerUsageError("unrecognized schema")

    monkeypatch.setattr(bridge, "_source_observed_profile", failed_source)
    source = RankSource("rank_2", 2, "/capture/rank_2", "/capture/rank_2/events.db", None, "db")
    with pytest.raises(ProfilerUsageError, match="rank_2.*unrecognized schema"):
        bridge._observe_selected_source({"report": {}}, source, {})
    diagnostic = {"report": None}
    bridge._observe_selected_source(diagnostic, source, {}, diagnostic=True)
    assert diagnostic["db_observed_error"] == "unrecognized schema"


@pytest.mark.parametrize("mode", ["not_full", "piecwise", "eagerish"])
def test_graph_declarations_are_exact(mode):
    with pytest.raises(ProfilerUsageError, match="unknown_graph_mode"):
        catalog._graph_mode(mode, {}, {}, "", {}, {}, {})
    assert catalog._graph_mode("FULL_DECODE_ONLY", {}, {}, "", {}, {}, {}) == (
        "aclgraph_full", "full",
    )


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
    launch = SimpleNamespace(
        field_origins=(("parallel.tp", "launch_script"), ("parallel.ep", "launch_script")),
        raw_stack_flags={"env_vars": {}, "compilation_config": {"cudagraph_mode": "PIECEWISE"}},
        parallel=SimpleNamespace(to_dict=lambda: {"tp": 2, "ep": 2, "dp": 1, "pcp": 1}),
    )
    with use_sim_export_services(_services(parse_launch=lambda text: launch)):
        missing = catalog._extract_facts(bundle, {})
        complete = catalog._extract_facts(bundle, {"dp": 2, "pcp": 1})
    assert missing["parallel"] == {"tp": 2}
    assert complete["parallel"]["ep"] == 4
    assert complete["parallel_origins"]["ep"] == "launch_script:tp*dp*pcp"
    assert complete["graph_capture_mode"] == "piecewise"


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
    class Environment:
        @classmethod
        def from_hardware(cls, machine, *, runtime):
            return machine, runtime

    class Legacy:
        @classmethod
        def from_sku(cls, sku):
            pytest.fail(f"legacy constructor received {sku}")

    with use_sim_export_services(_services(execution_environment=lambda: Environment)):
        result, gap = native._canonical_environment({
            "machine": {"sku": "Ascend910_9392"}, "runtime": {"parallel": {}},
        })
    assert result == ({"sku": "Ascend910_9392"}, {"parallel": {}})
    assert gap is None
    with use_sim_export_services(_services(execution_environment=lambda: Legacy)):
        assert native._canonical_environment("Ascend910_9392") == (
            None, "t12_environment_unavailable:environment_service_contract_mismatch",
        )


def test_native_declared_cost_needs_verified_source_for_prediction():
    plan = SimpleNamespace(
        operator="Matmul", api={}, attrs={}, conditions={}, tensors={}, work={"flops": 8},
        unresolved=(), family="gemm", version={},
    )
    unbound = native._canonical_result(plan, {}, duration=1.0, execute=True)
    assert unbound.status == "declared_work_only"
    assert unbound.prediction["duration_ms"] is None
    assert unbound.prediction["declared_duration_ms"] == 1.0
    with use_sim_export_services(_services(resolve_native_source=lambda _: "verified:matmul")):
        bound = native._canonical_result(plan, {}, duration=1.0, execute=True)
    assert bound.status == "predicted"
    assert bound.binding.to_dict()["typed"]["source"] == "verified:matmul"
    assert bound.prediction["duration_ms"] == 1.0


def test_host_share_uses_elapsed_time_declared_by_same_summary(tmp_path):
    path = tmp_path / "api_statistic.csv"
    path.write_text(
        "API Name,Total Time(us),Window Elapsed Time(ms)\nLaunch,2500,5\n",
        encoding="utf-8",
    )
    observed = observations._extract_observed({"summary_csv": path}, {})
    assert observed["host_share"] == 0.5
    assert observed["window_basis"] == "exporter_api_summary_window"


def test_explicit_diagnostic_retains_defaults_and_reports_them():
    def compose(model, **options):
        assert options["hardware"] == "Ascend910_9392"
        assert options["graph_capture_mode"] == "none"
        assert options["prompt_tokens"] == 4096
        assert options["tp"] == 1
        return _case()

    with use_sim_export_services(_services(compose_case=compose)):
        case = bridge.export_sim_case({}, diagnostic=True)
    metadata = case["runtime"]["metadata"]
    assert metadata["diagnostic_mode"] is True
    assert metadata["production_prediction"] is False
    assert metadata["diagnostic_filled_values"]["workload.seq_len"] == 4096


def test_diagnostic_case_cannot_reenter_production():
    case = _case()
    case["runtime"]["metadata"] = {"diagnostic_mode": True, "production_prediction": False}
    with pytest.raises(ProfilerUsageError, match="diagnostic_case_not_production"):
        bridge.export_sim_case(case)
    assert bridge.export_sim_case(case, diagnostic=True) == case


def test_canonical_environment_uses_zero_inspect_signature() -> None:
    import ast
    src = Path(native.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "inspect" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "inspect"
