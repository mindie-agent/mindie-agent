# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check reconciliation boundaries before the engine slices are merged."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent.contracts.reconciliation import (
    RECONCILIATION_REPORT_SCHEMA_V3,
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ExpectedTensorLayout,
    ObservedKernelPMU,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations import profiler_adapter, reconciliation_bridge, sim_adapter
from mindie_agent.profiler.cli.main import run_cli
from mindie_agent.profiler.cli.reconcile import (
    build_reconcile_parser,
    run_reconcile,
    use_sim_reconcile_bridge,
)
from mindie_agent.profiler.reconcile import engine
from mindie_agent.profiler.sources.errors import ProfilerUsageError

pytestmark = pytest.mark.tier0

_PACKAGE = Path(__file__).resolve().parents[2] / "mindie_agent"
_ARGS = (
    "--case", "case.json", "--capture", "capture.json", "--kernel-csv", "kernel_details.csv",
    "--tokens", "8", "--context", "32", "--phase", "decode",
)


def _engine_imports(node: ast.AST, packages: set[str]) -> bool:
    if isinstance(node, ast.Import):
        names = (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module == "mindie_agent":
        names = (f"mindie_agent.{alias.name}" for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        names = (node.module or "",)
    else:
        return False
    return any(name.split(".")[:2] == ["mindie_agent", package] for name in names for package in packages)


@pytest.mark.parametrize("path", ("profiler/reconcile/engine.py", "profiler/cli/reconcile.py"))
def test_profiler_reconcile_is_isolated(path: str) -> None:
    source = (_PACKAGE / path).read_bytes()
    assert b"\r" not in source
    compile(source, path, "exec")
    tree = ast.parse(source)
    assert not any(_engine_imports(node, {"sim", "integrations"}) for node in ast.walk(tree))


def test_bridge_loads_engines_inside_functions() -> None:
    path = _PACKAGE / "integrations/reconciliation_bridge.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = {node for node in ast.walk(tree) if _engine_imports(node, {"sim", "profiler"})}
    local_imports = {
        node for function in tree.body if isinstance(function, ast.FunctionDef) for node in ast.walk(function)
    }
    assert imports
    type_imports = {
        node for block in tree.body
        if isinstance(block, ast.If) and isinstance(block.test, ast.Name) and block.test.id == "TYPE_CHECKING"
        for node in block.body
    }
    assert imports <= local_imports | type_imports

    code = """
import sys
from mindie_agent.integrations import reconciliation_bridge

def loaded(engine):
    package = f"mindie_agent.{engine}"
    return sorted(name for name in sys.modules if name == package or name.startswith(package + "."))

assert not (modules := loaded("sim") + loaded("profiler")), modules

from mindie_agent.integrations import profiler_adapter
assert profiler_adapter.run_cli(["version"]) == 0
assert not (modules := loaded("sim")), modules
"""
    child = run_owned(ProcessSpec((sys.executable, "-c", code), Deadline.from_timeout(10), cwd=_PACKAGE.parent))
    assert child.exit_code == 0, child.stderr.decode()


def test_reconcile_parser_defaults_and_options() -> None:
    parser = build_reconcile_parser()
    defaults = parser.parse_args(_ARGS)
    assert (defaults.scope, defaults.sequences, defaults.dvfs_mode, defaults.no_scorecard) == ("model", 1, "auto", False)
    args = parser.parse_args((
        *_ARGS, "--scope", "body", "--sequences", "4", "--trace", "trace.json",
        "--fit-capture", "first", "--fit-capture", "second",
        "--dvfs-mode", "scalar_callback", "--no-scorecard", "--json",
    ))
    assert (args.case_option, args.capture, args.kernel_csv, args.trace) == (
        "case.json", "capture.json", "kernel_details.csv", "trace.json",
    )
    assert (args.phase, args.tokens, args.context, args.sequences, args.scope) == ("decode", 8, 32, 4, "body")
    assert args.fit_capture == ["first", "second"]
    assert (args.dvfs_mode, args.no_scorecard, args.json) == ("scalar_callback", True, True)
    assert parser.parse_args(("case.json", *_ARGS[2:])).case == "case.json"
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args((*_ARGS, "--dvfs-mode", "unsupported"))


def test_bridge_binding_fails_closed_and_is_restored() -> None:
    args = build_reconcile_parser().parse_args(_ARGS)

    def bridge(parsed):
        assert parsed is args
        return {"capture": parsed.capture}

    def failing_bridge(parsed):
        raise ValueError(parsed.capture)

    with pytest.raises(ProfilerUsageError, match="mindie profiler reconcile"):
        run_reconcile(args)
    with use_sim_reconcile_bridge(bridge):
        assert run_reconcile(args) == {"capture": "capture.json"}
        with pytest.raises(ValueError, match=r"capture\.json"), use_sim_reconcile_bridge(failing_bridge):
            run_reconcile(args)
        assert run_reconcile(args) == {"capture": "capture.json"}
    with pytest.raises(ProfilerUsageError, match="mindie profiler reconcile"):
        run_reconcile(args)


def test_sim_reconciliation_runtime_is_restored() -> None:
    from mindie_agent.sim.reconciliation import ruler

    def require_unbound():
        with pytest.raises(RuntimeError, match=r"reconciliation_bridge\.install_reconciliation_runtime\(\)"):
            ruler.require_reconciliation_runtime()

    with ruler.use_reconciliation_runtime(None):
        require_unbound()
        with ruler.use_reconciliation_runtime(None):
            reconciliation_bridge.install_reconciliation_runtime()
            runtime = ruler.require_reconciliation_runtime()
            assert runtime.read_kernel_details is reconciliation_bridge.read_kernel_details
            with pytest.raises(ValueError, match="restore runtime"), ruler.use_reconciliation_runtime(None):
                require_unbound()
                raise ValueError("restore runtime")
            assert ruler.require_reconciliation_runtime() is runtime
        require_unbound()


def test_profiler_help_and_schema_work_without_bridge() -> None:
    stdout = StringIO()
    assert run_cli(["--help"], stdout=stdout) == 0
    assert "reconcile" in stdout.getvalue()
    stdout = StringIO()
    assert run_cli(["reconcile", "--help"], stdout=stdout) == 0
    assert "--dvfs-mode" in stdout.getvalue()
    stdout = StringIO()
    assert run_cli(["reconcile", "--schema"], stdout=stdout) == 0
    schema = stdout.getvalue()
    assert all(flag in schema for flag in ("--case", "--kernel-csv", "--dvfs-mode", "--no-scorecard", "--json"))


@pytest.mark.parametrize(
    ("adapter", "prefix", "command", "options"),
    (
        (profiler_adapter, (), "reconcile", ("--dvfs-mode=piecewise", "--no-scorecard")),
        (sim_adapter, (), "reconcile", ("--dvfs-mode=piecewise", "--no-scorecard")),
        (sim_adapter, (), "reconcile", ("--dvfs-mode", "piecewise")),
        (sim_adapter, (), "reconcile", ("--stdout-only",)),
    ),
)
def test_product_routes_emit_v3(adapter, prefix, command, options, tmp_path, capsys) -> None:
    from mindie_agent.sim.reconciliation.ruler import use_reconciliation_runtime

    case = tmp_path / "case.json"
    capture = tmp_path / "capture.json"
    kernels = tmp_path / "kernel_details.csv"
    # Both routes ingest a launch declaration and independently resolve the model.
    case.write_text(json.dumps({
        "model": "qwen3-8b", "hardware": {"sku": "Ascend910_9392", "num_devices": 1},
        "tp": 1, "layers": 1, "enforce_eager": True,
    }), encoding="utf-8")
    capture.write_text(json.dumps({
        "scope": "model", "capture_uri": "capture://audit", "capture_mode": "eager", "rank": 0,
        "accounting": {
            "observed_event_span_ms": 0.01, "device_busy_union_ms": 0.01, "device_activity_sum_ms": 0.01,
            "exposed_comm_ms": 0, "device_uncovered_ms": 0,
        },
        "clock_samples": [{"start_ns": 0, "mhz": 1000}],
    }), encoding="utf-8")
    kernels.write_text(
        "Name,Type,Task Type,Task Start Time(us),Duration(us),Step ID,Step Phase,Query Tokens\n"
        "aclnnRmsNorm,RmsNorm,MIX_AIV,0,10,step-1,prefill,1\n",
        encoding="utf-8",
    )
    with use_reconciliation_runtime(None):
        status = adapter.run_cli((
            *prefix, command, "--case", str(case), "--capture", str(capture), "--kernel-csv", str(kernels),
            "--tokens", "1", "--context", "32", "--phase", "prefill", *options, "--json",
        ))
    result = capsys.readouterr()
    receipt = json.loads(result.out)
    assert status == 0, (receipt.get("error_code"), receipt.get("message"), result.err)
    assert receipt["schema"] == "mindie.result/1"
    report = receipt["payload"]
    assert report["schema_version"] == RECONCILIATION_REPORT_SCHEMA_V3
    if "--stdout-only" in options:
        assert receipt["spill"] is None
        assert "truncated" not in receipt and "full_output_path" not in receipt
    elif receipt.get("truncated"):
        assert receipt["full_output_path"]
        report = json.loads(Path(receipt["full_output_path"]).read_text(encoding="utf-8"))
    assert report["dvfs"]["dvfs_estimation_mode"] == "timestamped"
    assert (report["scorecard_3d"] is None) == ("--no-scorecard" in options)


def test_sim_describes_replay_options_and_reports_syntax_errors(capsys) -> None:
    from mindie_agent.sim.reconciliation import ruler

    with ruler.use_reconciliation_runtime(None):
        for flag in ("--help", "--schema"):
            assert sim_adapter.run_cli(("reconcile", flag)) == 0
            result = capsys.readouterr()
            assert "--dvfs-mode" in result.out
            assert "--no-scorecard" in result.out
            assert result.err == ""
            with pytest.raises(RuntimeError, match=r"reconciliation_bridge\.install_reconciliation_runtime\(\)"):
                ruler.require_reconciliation_runtime()

        for arguments in (("--dvfs-mode", "unsupported"), ("--context", "invalid")):
            assert sim_adapter.run_cli(("reconcile", *_ARGS, *arguments, "--json")) == 2
            receipt = json.loads(capsys.readouterr().out)
            assert receipt["schema"] == "mindie.result/1"
            assert receipt["error_code"] == "INVALID_ARGUMENTS"
            with pytest.raises(RuntimeError, match=r"reconciliation_bridge\.install_reconciliation_runtime\(\)"):
                ruler.require_reconciliation_runtime()

        assert sim_adapter.run_cli(("catalog", "--hardware", "--json")) == 0
        assert json.loads(capsys.readouterr().out)["payload"]["hardware"]
        with pytest.raises(RuntimeError, match=r"reconciliation_bridge\.install_reconciliation_runtime\(\)"):
            ruler.require_reconciliation_runtime()


def test_placed_sim_reconcile_forwards_replay_options(capsys) -> None:
    from mindie_agent.sim.reconciliation.ruler import use_reconciliation_runtime

    forwarded = ("reconcile", *_ARGS, "--dvfs-mode", "scalar_callback", "--no-scorecard")
    argv = ("--target", "runner.example", *forwarded, "--json")
    assert sim_adapter._sim_placement(argv) == (forwarded, "runner.example", False)
    assert sim_adapter._sim_placement((*forwarded, "--target=runner.example")) == (forwarded, "runner.example", False)
    assert sim_adapter._sim_placement((*forwarded, "--", "--target=runner.example")) is None
    with use_reconciliation_runtime(None):
        pub_rc = sim_adapter.run_cli(argv)
    assert pub_rc == 10
    pub_receipt = json.loads(capsys.readouterr().out)
    assert pub_receipt["schema"] == "mindie.result/1"
    assert pub_receipt["is_error"] is True
    assert pub_receipt["error_code"] == "TARGET_CAPACITY_UNAVAILABLE"
    assert "runner.example" in pub_receipt["message"]


def _expected_step() -> ExpectedStepPlan:
    return ExpectedStepPlan(
        receipt_sha256="receipt", physical_plan_sha256="plan", scope="model", rank=0,
        hardware=ExpectedHardwareProfile("test-sku", "hardware", nominal_clock_mhz=1000, calibration_clock_mhz=1000),
        summary=ExpectedStepSummary(step_span_us=10, step_span_ns=10_000, exposed_vector_us=10),
        kernels=(ExpectedKernelSpec(
            occurrence_key=(0, 0, 0, "add"), aclnn_symbol="aclnnAdd", family="elementwise", core_type="AIV",
            start_us=0, duration_us=10, l_star_us=8, start_ns=0, end_ns=10_000, duration_ns=10_000,
            mfu=0.8, mbu=0.0, bound_type="aiv", clock_sensitive_ratio=1.0,
        ),),
        regions=(), capture_mode="eager", fit_capture_uris=("fit://capture",),
    )


def test_engine_reconciles_piecewise_and_scores() -> None:
    bundle = ObservedStepBundle(
        capture_uri="capture://decode", capture_sha256="capture", scope="model", rank=0, capture_mode="eager",
        kernels=(ObservedKernelRecord(
            "aclnnAdd", "Add", "AIV", 0, 12, supporting_capture_sha256s=("capture",),
        ),),
        accounting=ObservedStepAccounting(12, 12, 12, 0, 0),
        clock_samples=(ClockIntervalSample(0, 500), ClockIntervalSample(4000, 1000)),
    )

    def unexpected_scalar(plan, estimate):
        pytest.fail(f"auto selected scalar replay for {plan.physical_plan_sha256} at {estimate.intervals!r}")

    report = engine.reconcile_four_layer(
        _expected_step(), bundle, scope="model", replay_at_clock=unexpected_scalar,
    )
    assert report.schema_version == RECONCILIATION_REPORT_SCHEMA_V3
    assert report.layer1_ops[0].match_status == "matched"
    assert report.overall_step_ape_pct == 0
    assert report.waterfall.delta1_dvfs_ns == 2000
    assert "fit_evaluation_lineage_overlap" in report.regression_flags
    assert not report.accuracy_gate.passed
    assert report.scorecard_3d is not None


def test_engine_selects_scalar_replay_for_one_clock_interval() -> None:
    plan = _expected_step()
    estimate = DvfsEstimate("timestamped", 1000, 1000, (ClockIntervalSample(0, 800),), "test clock")
    calls = []

    def replay(expected, clock):
        calls.append((expected, clock))
        return replace(expected, hardware=replace(expected.hardware, observed_clock_mhz=800))

    nominal, active = engine._clock_plans(plan, estimate, replay, "auto")
    assert calls == [(plan, estimate)]
    assert nominal is plan
    assert active.hardware.observed_clock_mhz == 800

    with pytest.raises(ValueError, match="reconciliation_observed_clock_replay_required"):
        engine._clock_plans(plan, estimate, None, "scalar_callback")


@pytest.mark.parametrize(
    "tamper",
    (
        lambda plan: replace(plan, kernels=(replace(plan.kernels[0], aclnn_symbol="aclnnMul"),)),
        lambda plan: replace(plan, hardware=replace(plan.hardware, sku_id="other-sku")),
        lambda plan: replace(plan, hardware=replace(plan.hardware, aic_count=32)),
        lambda plan: replace(plan, kernels=(replace(plan.kernels[0], inputs=(
            ExpectedTensorLayout((1,), (1,), "ND", "bf16"),
        )),)),
        lambda plan: replace(plan, scope="body"),
        lambda plan: replace(plan, rank=1),
        lambda plan: replace(plan, physical_plan_sha256=""),
    ),
    ids=("kernel-symbol", "sku", "core-count", "input-geometry", "scope", "rank", "empty-plan-hash"),
)
def test_engine_rejects_tampered_scalar_replays(
    tamper: Callable[[ExpectedStepPlan], ExpectedStepPlan],
) -> None:
    plan = _expected_step()
    estimate = DvfsEstimate("timestamped", 1000, 1000, (ClockIntervalSample(0, 800),), "test clock")

    def replay(expected: ExpectedStepPlan, clock: DvfsEstimate) -> ExpectedStepPlan:
        hardware = replace(expected.hardware, observed_clock_mhz=clock.intervals[0].mhz)
        return tamper(replace(expected, hardware=hardware))

    with pytest.raises(ValueError, match="^reconciliation_counterfactual_plan_mismatch$"):
        engine._clock_plans(plan, estimate, replay, "scalar_callback")


def test_bridge_reports_scalar_replay_hashes() -> None:
    from mindie_agent.profiler.reconcile.dvfs import estimate_dvfs
    from mindie_agent.sim.reconciliation.contracts import (
        CaptureAccounting,
        ClockSample,
        ObservedKernel,
        ProfilerCapture,
        TraceStep,
    )
    from mindie_agent.sim.reconciliation.projection import (
        project_expected_step_plan,
        project_observed_step_bundle,
    )
    from mindie_agent.sim.reconciliation.ruler import (
        compile_reconciliation_step,
        reconcile_four_layer,
        use_reconciliation_runtime,
    )
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.schema.step import SimulationAdmissionMode, StepRequest
    from mindie_agent.sim.spec import (
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimulationSpec,
    )

    context_tokens = 32
    observed_clock_mhz = 1000
    kernel_duration_us = 10
    scenario = resolve_scenario(
        SimulationSpec(
            model="qwen3-8b",
            hardware=HardwareTarget(sku="Ascend910_9392", num_devices=1),
            parallel=ParallelSpec(tp=1),
            opt=OptimizationSpec(graph_capture="eager"),
            expert=ExpertOverrides(layers=1),
            admission_tier="counterfactual_hypothesis",
        ),
        enforce_production_admission=False,
    )
    case = resolve_deployment(scenario).as_case()
    request = StepRequest(
        "decode", tokens=1, context=context_tokens, scope="model",
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    capture = ProfilerCapture(
        capture_uri="capture://decode", capture_sha256="capture", scope="model", rank=0, capture_mode="eager",
        kernels=(ObservedKernel(
            "aclnnRmsNorm", "RmsNorm", "MIX", 0, kernel_duration_us,
            step=TraceStep("decode", phase="decode", query_tokens=request.tokens),
        ),),
        accounting=CaptureAccounting(kernel_duration_us, kernel_duration_us, kernel_duration_us, 0, 0),
        clock_samples=(ClockSample(0, observed_clock_mhz),),
    )
    plan, receipt, replay = compile_reconciliation_step(case, request, capture)
    source = project_expected_step_plan(receipt, plan, rank=capture.rank, scope=capture.scope)
    replayed_plan, replayed_receipt = replay(plan, estimate_dvfs(source.hardware, project_observed_step_bundle(capture)))
    replayed = project_expected_step_plan(replayed_receipt, replayed_plan, rank=capture.rank, scope=capture.scope)

    report = reconciliation_bridge.reconcile_sim_capture(
        receipt, plan, capture, scope=capture.scope, replay_at_clock=replay,
        dvfs_replay_mode="scalar_callback", include_scorecard_3d=False,
    )

    assert report.dvfs.dvfs_estimation_mode == "timestamped"
    assert replayed.hardware.observed_clock_mhz == observed_clock_mhz
    assert report.physical_plan_sha256 == replayed_plan.physical_plan_sha256 != source.physical_plan_sha256
    assert report.receipt_sha256 == replayed_receipt.receipt_sha256 != source.receipt_sha256
    assert report.hardware_env_sha256 == replayed.hardware.hardware_env_sha256 != source.hardware.hardware_env_sha256

    with use_reconciliation_runtime(None):
        reconciliation_bridge.install_reconciliation_runtime()
        legacy = reconcile_four_layer(
            receipt, plan, capture, scope=capture.scope, fit_capture_uris=(), replay_at_clock=replay,
        )
    assert legacy.schema_version == "mindie-sim.reconciliation-report/2"
    assert legacy.dvfs == report.dvfs
    assert legacy.physical_plan_sha256 == report.physical_plan_sha256
    assert legacy.receipt_sha256 == report.receipt_sha256
    assert legacy.hardware_env_sha256 == report.hardware_env_sha256
    assert legacy.non_kernel_ledger is not None

    estimate = estimate_dvfs(source.hardware, project_observed_step_bundle(capture))
    for mismatched_receipt in (
        replace(replayed_receipt, physical_plan_sha256=receipt.physical_plan_sha256),
        replace(replayed_receipt, hardware_env=receipt.hardware_env),
    ):
        replay_expected = reconciliation_bridge._project_clock_replay(
            plan, lambda _plan, _clock, mismatched=mismatched_receipt: (replayed_plan, mismatched),
        )
        with pytest.raises(ValueError, match="^reconciliation_counterfactual_plan_mismatch$"):
            replay_expected(source, estimate)



def test_piecewise_source_clock_preserves_the_original_plan():
    plan = _expected_step()
    first = replace(plan.kernels[0], end_ns=1001, duration_ns=1001, duration_us=1.001)
    plan = replace(
        plan, hardware=replace(plan.hardware, observed_clock_mhz=800), kernels=(first,),
        summary=ExpectedStepSummary(1.001, 1001, exposed_vector_us=1.001),
    )
    estimate = DvfsEstimate("timestamped", 1000, 1000, (ClockIntervalSample(0, 800),), "test clock")
    nominal, active = engine._clock_plans(plan, estimate, None, "piecewise")
    assert nominal.kernels[0].duration_ns == 801
    assert active is plan


@pytest.mark.parametrize(
    ("bound", "counter", "pipe", "match", "percentage"),
    (("aic", "fixpipe_ratio", "aic_fixpipe", True, 100.0), ("l2", "mte2_ratio", "aic_mte2", False, 0.0)),
)
def test_inline_scorecard_uses_layer1_pipe_match(bound, counter, pipe, match, percentage):
    plan = _expected_step()
    kernel = replace(plan.kernels[0], core_type="AIC", bound_type=bound)
    bundle = ObservedStepBundle(
        capture_uri="capture://fixpipe", capture_sha256="observed", scope="model", rank=0, capture_mode="eager",
        kernels=(ObservedKernelRecord(
            "aclnnAdd", "Add", "AIC", 0, 10, pmu=ObservedKernelPMU(counters=((counter, "0.8"),)),
        ),),
        accounting=ObservedStepAccounting(10, 10, 10, 0, 0),
    )
    report = engine.reconcile_four_layer(replace(plan, kernels=(kernel,)), bundle, scope="model")
    op, = report.layer1_ops
    assert op.match_status == "matched"
    assert op.obs_dominant_pipe == pipe
    assert op.pipe_bottleneck_match is match
    assert report.scorecard_3d is not None
    family, = report.scorecard_3d.families
    assert family.pipe_bottleneck_match_pct == percentage


def test_capture_prediction_binds_private_model_across_same_name_replays() -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.model_catalog import customize_model_spec
    from mindie_agent.sim.schema.step import StepRequest

    api = reconciliation_bridge.default_capture_prediction_api()
    request = StepRequest("decode", context=32, scope="model",
                          admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    small, large = (
        api.compose_case(replace(customize_model_spec(name, layers=1), name="private-capture"), "a3", options={})
        for name in ("qwen3-8b", "qwen3-32b")
    )
    assert small.model.name == large.model.name and small.model.hidden_size != large.model.hidden_size
    first, second, repeated = (api.evaluate_step(replace(case), request) for case in (small, large, small))
    assert first.physical_plan.physical_plan_sha256 == repeated.physical_plan.physical_plan_sha256
    assert first.evaluated_origin.summary.step_span_ns == repeated.evaluated_origin.summary.step_span_ns
    assert first.physical_plan.physical_plan_sha256 != second.physical_plan.physical_plan_sha256
    assert 0 < first.evaluated_origin.summary.step_span_ns < second.evaluated_origin.summary.step_span_ns
    with pytest.raises(ValueError, match="capture_padded_tokens_mismatch"):
        api.evaluate_step(small, replace(request, padded_tokens=2))
    with pytest.raises(ValueError, match="invalid_capture_parallelism:dp"):
        api.compose_case(small.model, "a3", options={"dp": 0})
    for flag in ("sp", "enable_force_eplb", "enable_chunked_prefill"):
        with pytest.raises(ValueError, match=f"capture_boolean_required:{flag}"):
            api.compose_case(small.model, "a3", options={flag: "false"})
