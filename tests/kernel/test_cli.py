# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Target-local CLI integration through the top-level router."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BenchMode,
    Buffer,
    Capability,
    Capacity,
    LogitRows,
    Memory,
    MultiRegionTimingRun,
    QualityRun,
    RegionTiming,
    ResourcePlan,
    TimingPair,
    TimingRun,
    VariantSpec,
)
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned

from .records import ABI, SOURCE, digest, elf, physics, run


def test_help_schema_and_validation(capsys):
    assert main(["--help"]) == 0 and "kernel " in capsys.readouterr().out
    assert main(["--schema"]) == 0 and "kernel" in json.loads(capsys.readouterr().out)["subcommands"]
    assert main(["kernel", "--schema"]) == 0
    expected_subcommands = [
        "build",
        "check",
        "comm-fusion",
        "init",
        "jit",
        "overlay",
        "scaffold",
        "tile-solve",
        "verify",
    ]
    assert json.loads(capsys.readouterr().out)["subcommands"] == expected_subcommands
    for command in expected_subcommands:
        assert main(["kernel", command, "--schema"]) == 0
        assert json.loads(capsys.readouterr().out)["command"] == "mindie-agent kernel " + command
    for command in expected_subcommands:
        assert main(["kernel", command, "--json"]) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["is_error"]


def test_check_and_verify_read_only(capsys, tmp_path: Path):
    folder = run().write(tmp_path / "run")
    abi = tmp_path / "abi.json"
    abi.write_bytes(KERNEL_CODEC.dumps(ABI))
    args = ["kernel", "check", "--elf", str(folder/"11.elf"), "--abi", str(abi), "--json", "--entry"]
    assert main([*args, "probe"]) == 0
    checked = json.loads(capsys.readouterr().out)["payload"]
    assert checked["artifact_sha256"] == digest(elf()) and checked["abi_checked"] and checked["mix"] == ["probe"]
    assert main([*args, "unknown"]) != 0
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
    verify = ["kernel", "verify", "--bundle", str(folder), "--json"]
    assert main(verify) == 0
    summary = json.loads(capsys.readouterr().out)["payload"]
    assert summary["expected"] == summary["matched"] == 6
    assert summary["performance"] == summary["quality"] == "uncollected"
    assert summary["sanitizer_verdict"] == "uncollected"
    assert "sanitizer" not in summary["requested_scope"]

    # Unified --sanitizer-report rejects zero-hit raw log in-place and records explicit scope separation.
    raw = tmp_path / "san.log"
    raw.write_text("direct-elf kernel=probe calls=1\n", encoding="utf-8")
    san_rep = tmp_path / "san_report.json"
    san_rep.write_text(
        json.dumps(
            {
                "schema": "mindie.sanitizer-run-report/2",
                "backend": "mssanitizer",
                "tool": "memcheck",
                "execution_mode": "direct_elf",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.1,
                "verdict": "pass",
                "passed": True,
                "target_kernel": "probe",
                "expected_calls": 1,
                "raw_log_path": str(raw),
                "raw_log_sha256": digest(raw.read_bytes()),
            }
        ),
        encoding="utf-8",
    )
    assert main([*verify, "--sanitizer-report", str(san_rep)]) == ExitCode.DOMAIN_GATE_3
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["payload"]["structure"] == "pass"
    assert rejected["payload"]["sanitizer_verdict"] == "fail"
    assert "sanitizer" in rejected["payload"]["requested_scope"]
    assert "sanitizer" not in rejected["payload"]["achieved_scope"]
    # Legacy flags and removed subcommands fail with USAGE_ERROR (zero compatibility shims).
    assert main(["kernel", "verify", "--bundle", str(folder), "--require-sanitizer-check", "bad_spec", "--json"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["is_error"]


def test_build_lease_requires_a_single_explicit_target_and_absolute_paths(capsys):
    base = ["kernel", "build", "--source", "/src/probe.asc", "--entry", "probe", "--abi", "/src/abi.json",
            "--output", "/cache", "--sdk", "9.3", "--json"]
    for extra in (["--lease-host", "worker"], ["--checkout", "/source"],
                  ["--lease-host", "worker/container/nested", "--checkout", "/source"],
                  ["--lease-host", "worker/container", "--checkout", "relative"]):
        assert main([*base, *extra]) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"


def test_resource_check_keeps_reserve_and_unknown_capability(capsys, tmp_path: Path):
    work = Buffer("work", Memory.UB, 64, 16, 1, 0, 1)
    path = tmp_path / "resources.json"
    args = ["kernel", "check", "--resources", str(path), "--json"]
    for capability, size, passed in (
        (Capability.UNKNOWN, 4096, False), (Capability.SUPPORTED, 300, False), (Capability.SUPPORTED, 304, True),
    ):
        item = VariantSpec("small", (("op",),), ("probe",), capability, ABI, (), (work,), ())
        capacities = tuple(Capacity(m, size, 16, 64, 128, 32, 16) for m in Memory)
        path.write_bytes(KERNEL_CODEC.dumps(ResourcePlan(item, capacities)))
        assert main(args) == (ExitCode.OK if passed else ExitCode.DOMAIN_GATE_3)
        result = json.loads(capsys.readouterr().out)["payload"]
        assert result["capability"] == capability and len(result["peaks"]) == 5
        ub, = (row for row in result["peaks"] if row["capacity"]["memory"] == Memory.UB)
        assert ub["required"] == 304 and ub["capacity"]["compiler_reserve"] == 16
        assert ub["fits"] == (size >= 304)


@pytest.mark.parametrize("mode", [BenchMode.STEADY, BenchMode.FLUSH])
def test_bench_modes_require_separate_timing_artifact(capsys, tmp_path: Path, mode):
    folder = run().write(tmp_path / "bundle")
    path = tmp_path / "timings.json"
    ab = TimingPair("AB", 10.0, 8.0, SOURCE, SOURCE, (0, 0) if mode is BenchMode.FLUSH else ())
    timing = TimingRun(mode, (ab, replace(ab, order="BA")), digest(b"baseline"), SOURCE, 1.1, False, False)
    args = ["kernel", "verify", "--json", "--bench-mode", mode.value, "--bundle", str(folder)]
    assert main(args) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["is_error"]
    path.write_bytes(KERNEL_CODEC.dumps(timing))
    assert main([*args, "--timings", str(path)]) == ExitCode.DOMAIN_GATE_3
    missing = json.loads(capsys.readouterr().out)["payload"]
    assert missing["timing"]["verdict"] == "pass" and missing["performance"] == "fail"
    assert len(missing["physics_failures"]) == 4
    (folder / "physics.json").write_text(json.dumps(physics()))
    assert main([*args, "--timings", str(path)]) == 0
    summary = json.loads(capsys.readouterr().out)["payload"]
    assert summary["performance"] == "pass" and summary["timing"]["median_ratio"] == 1.25
    path.write_bytes(KERNEL_CODEC.dumps(replace(timing, candidate_source=digest(b"elsewhere"))))
    assert main([*args, "--timings", str(path)]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["is_error"]


def test_multi_region_release_requires_matching_medians_for_every_bucket(capsys, tmp_path: Path):
    case = run()

    def bucket(row):
        return replace(row, key=replace(row.key, bucket=48)) if row.key.graph_generation == 2 else row

    expected = tuple(map(bucket, case.plan.expected))
    plan = replace(case.plan, expected=expected)
    log = replace(case.log, windows=tuple(map(bucket, case.log.windows)))
    folder = replace(case, plan=plan, log=log).write(tmp_path / "bundle")
    doc = physics()
    row = doc["regions"][0]
    doc["regions"].append(dict(row, bucket=48, scorecard=dict(row["scorecard"], measured_us=8.5)))
    (folder / "physics.json").write_text(json.dumps(doc))
    ab = TimingPair("AB", 25.0, 20.0, SOURCE, SOURCE)
    product = TimingRun(BenchMode.STEADY, (ab, replace(ab, order="BA")), digest(b"control"), SOURCE, 1.1, False, False)
    a = RegionTiming(expected[0].key.physics_target, (7.0, 9.0))
    b = RegionTiming(expected[2].key.physics_target, (7.5, 9.5))
    timing = MultiRegionTimingRun(product, (b, a))
    path = tmp_path / "release.json"
    args = ["kernel", "verify", "--json", "--bench-mode", "steady", "--bundle", str(folder), "--timings", str(path)]
    path.write_bytes(KERNEL_CODEC.dumps(timing))
    assert main(args) == ExitCode.OK
    report = json.loads(capsys.readouterr().out)["payload"]
    assert report["performance"] == "pass" and report["timing"]["candidate_median_us"] == 20
    assert {r["target"]["bucket"]: r["silicon"]["measured_us"] for r in report["physics"]} == {96: 8, 48: 8.5}
    for invalid in (product, replace(timing, regions=(a,)), replace(timing, regions=(a, a)),
                    *(replace(timing, regions=(a, replace(b, candidate_us=values))) for values in
                      ((9.0,), (0.0, 18.0), (8.0, 8.0), (8.0, 21.0)))):
        path.write_bytes(KERNEL_CODEC.dumps(invalid))
        assert main(args) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"


def test_quality_and_capture_hazards_are_independent(capsys, tmp_path: Path):
    folder = run().write(tmp_path / "bundle")
    a = LogitRows(digest(b"baseline"), digest(b"x"), digest(b"c"), (1, 0), (1,), ((0.5, 1.0),), True)
    b = replace(a, source_sha256=SOURCE, logits=((1.0, 0.5),))
    path = tmp_path / "quality.json"
    path.write_bytes(KERNEL_CODEC.dumps(QualityRun(a, a, b, b, b, b, 0.01, 0.01)))
    ops = tmp_path / "operations.json"
    ops.write_text(json.dumps({"operations": [{"op": "item"}]}))
    args = ["kernel", "verify", "--json", "--bundle", str(folder), "--quality", str(path),
            "--capture-operations", str(ops)]
    assert main(args) == ExitCode.DOMAIN_GATE_3
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["quality"] == "fail" and payload["structure"] == "pass"
    assert [r["verdict"] for r in payload["quality_pairs"]] == ["pass", "pass", "fail", "fail", "pass"]
    assert payload["capture_guard"]["status"] == "capture_hazard"


def test_control_plane_imports_no_torch_or_eager_engines():
    program = """
import sys
import mindie_agent.cli.kernel
import mindie_agent.integrations.kernel_bridge
for package in ('kernel', 'coord', 'debugger', 'remote', 'profiler', 'sim', 'exp'):
    assert 'mindie_agent.' + package not in sys.modules, package
import mindie_agent.kernel.api
import mindie_agent.kernel.build
import mindie_agent.kernel.evaluate
import mindie_agent.kernel.attribution
assert not {'torch', 'torch_npu'}.intersection(sys.modules)
"""
    proc = run_owned(ProcessSpec((sys.executable, "-c", program), Deadline.from_timeout(10),
                                 cwd=Path(__file__).resolve().parents[2]))
    assert proc.exit_code == 0, proc.stderr


def test_new_cli_subcommands_init_diagnose_verify_universal_and_overlay(capsys, tmp_path: Path):
    from mindie_agent.kernel.target_kit.overlay_stacker import (
        SAFE_ROLLBACK_COMMAND,
        KernelHitTracker,
    )

    # 1. mindie-agent kernel init --motif triton_vector_fusion --sku A5 AND --sku A3 (P1-01 / P2-08)
    motif_dir = tmp_path / "motif_triton"
    assert main(["kernel", "init", "--motif", "triton_vector_fusion", "--sku", "A5",
                 "--out", str(motif_dir), "--json"]) == ExitCode.OK
    init_out = json.loads(capsys.readouterr().out)["payload"]
    assert init_out["motif"] == "triton_vector_fusion" and (motif_dir / "kernel.py").is_file()

    motif_a3 = tmp_path / "motif_a3_paged"
    assert main(["kernel", "init", "--motif", "paged_gather_attn", "--sku", "A3",
                 "--out", str(motif_a3), "--json"]) == ExitCode.OK
    init_a3 = json.loads(capsys.readouterr().out)["payload"]
    assert init_a3["npu_arch"] == "dav-c220" and (motif_a3 / "kernel.asc").is_file()

    # 1b. A5 RegBase + Direct-ELF motif succeeds on A5 and rejects A3 cleanly.
    motif_regbase = tmp_path / "motif_a5_regbase"
    assert main(["kernel", "init", "--motif", "a5_regbase_vector", "--sku", "A5",
                 "--out", str(motif_regbase), "--json"]) == ExitCode.OK
    init_rb = json.loads(capsys.readouterr().out)["payload"]
    assert init_rb["motif"] == "a5_regbase_vector" and init_rb["npu_arch"] == "dav-3510"
    assert (motif_regbase / "kernel.asc").is_file() and (motif_regbase / "abi.json").is_file()
    assert main(["kernel", "init", "--motif", "a5_regbase_vector", "--sku", "A3",
                 "--out", str(tmp_path / "motif_regbase_a3_fail"), "--json"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"

    # 2a. Self-certified stub receipt MUST fail with UNCOLLECTED (P0-02)
    stub_receipt = tmp_path / "stub_receipt.json"
    stub_receipt.write_text(json.dumps({
        "schema": "mindie-universal-bench/1",
        "kernel_name": "unverified_stub",
        "backend": "direct_elf",
        "build_purpose": "release",
        "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
        "parity": {"passed": True},
    }))
    assert main(["kernel", "verify", "--universal-bench", str(stub_receipt), "--json"]) == ExitCode.DOMAIN_GATE_3
    stub_out = json.loads(capsys.readouterr().out)["payload"]
    assert stub_out["promotion_verdict"] == "uncollected"

    # 2a-bis. Missing build_purpose MUST fail closed as non-release (R22 hard cut)
    no_purpose_receipt = tmp_path / "no_purpose_receipt.json"
    no_purpose_receipt.write_text(json.dumps({
        "schema": "mindie-universal-bench/1",
        "kernel_name": "legacy_missing_purpose",
        "backend": "direct_elf",
        "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
        "parity": {"passed": True},
    }))
    assert main(["kernel", "verify", "--universal-bench", str(no_purpose_receipt), "--json"]) == ExitCode.DOMAIN_GATE_3
    no_purpose_out = json.loads(capsys.readouterr().out)["payload"]
    assert no_purpose_out["promotion_verdict"] == "fail"
    assert any("build_purpose" in r for r in no_purpose_out["promotion_reasons"])

    # 2b. Complete format-agnostic Triton receipt (balanced AB/BA, measured parity, graph replay, source_sha256)
    receipt = tmp_path / "triton_receipt.json"
    receipt.write_text(json.dumps({
        "schema": "mindie-universal-bench/1",
        "kernel_name": "k6_moe_unpermute_gate_add",
        "backend": "triton",
        "build_purpose": "release",
        "region": "moe_routing_quant_glue",
        "source_sha256": "a" * 64,
        "timing": {
            "baseline_us": 14.5,
            "candidate_us": 4.6,
            "order_effect_pct": 0.4,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "launch_count_before": 4,
            "launch_count_after": 1,
            "blocks": [
                {"order": "AB", "baseline_us": 14.5, "candidate_us": 4.6},
                {"order": "BA", "baseline_us": 14.4, "candidate_us": 4.6},
                {"order": "AB", "baseline_us": 14.6, "candidate_us": 4.6},
                {"order": "BA", "baseline_us": 14.5, "candidate_us": 4.6},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 3.2e-3,
            "cosine": 0.999995,
            "max_abs": 0.015,
            "nonfinite": 0,
            "baseline_nonfinite": 0,
            "checked_outputs": 1,
        },
        "graph_replay": {
            "passed": True,
            "deterministic": True,
            "replays": 10,
            "nonfinite": 0,
            "eager_vs_graph_max_abs": 0.0,
            "eager_vs_graph_rel_l2": 0.0,
            "eager_vs_graph_cosine": 1.0,
        },
        "poison_check_passed": True,
    }))
    assert main(["kernel", "verify", "--universal-bench", str(receipt), "--json"]) == ExitCode.OK
    ver_out = json.loads(capsys.readouterr().out)["payload"]
    assert ver_out["promotion_verdict"] == "pass" and ver_out["et_exec_required"] is False
    assert ver_out["evaluation_scope"] == "unit_op_only" and ver_out["service_trace_verified"] is False

    # 2b-service-trace: --require-service-trace without traces -> UNCOLLECTED; paired traces enforce host-gap & branch hits.
    assert main(["kernel", "verify", "--universal-bench", str(receipt),
                 "--require-service-trace", "--json"]) == ExitCode.DOMAIN_GATE_3
    req_st = json.loads(capsys.readouterr().out)["payload"]
    assert req_st["promotion_verdict"] == "uncollected" and req_st["evaluation_scope"] == "unit_op_only"
    assert req_st["service_trace_verified"] is False

    st_base = tmp_path / "svc_base.csv"
    st_base.write_text(
        "Step ID,Name,Type,Start Time(us),Duration(us)\n"
        "1,aclnnMoeUnpermute_0,MoeUnpermute,1000.0,100.0\n"
        "1,aclnnMoeUnpermute_1,MoeUnpermute,1105.0,100.0\n"
        "1,aclnnGroupedMatmul,GroupedMatmul,1210.0,500.0\n",
        encoding="utf-8",
    )
    st_win = tmp_path / "svc_win.csv"
    st_win.write_text(
        "Step ID,Name,Type,Start Time(us),Duration(us)\n"
        "1,k6_moe_unpermute_gate_add,K6Fused,1000.0,60.0\n"
        "1,aclnnGroupedMatmul,GroupedMatmul,1065.0,500.0\n",
        encoding="utf-8",
    )
    # Regex alone is discovery-only and fails closed without verified hit receipt + measured loaded SHA.
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_win),
        "--target-op-pattern", "k6_moe_unpermute", "--require-service-trace", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_regex_only = json.loads(capsys.readouterr().out)["payload"]
    assert svc_regex_only["service_trace_verified"] is False
    assert svc_regex_only["service_trace_delta"]["attribution_mode"] == "regex_discovery_only"

    svc_win_hit_file = tmp_path / "svc_win_hits.json"
    svc_win_tracker = KernelHitTracker(register_atexit=False, run_id="cli-win-1", worker_rank=0)
    svc_win_tracker.record(
        "k6_moe_unpermute_gate_add",
        shape=(128, 2048),
        backend="triton",
        phase="runtime_exec",
        loaded_artifact_sha256="b" * 64,
    )
    svc_win_tracker.write_receipt(svc_win_hit_file)
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_win),
        "--target-op-pattern", "k6_moe_unpermute",
        "--candidate-hit-receipt", str(svc_win_hit_file),
        "--service-run-id", "cli-win-1",
        "--artifact-sha256", "b" * 64,
        "--require-service-trace", "--json",
    ]) == ExitCode.OK
    svc_ok = json.loads(capsys.readouterr().out)["payload"]
    assert svc_ok["promotion_verdict"] == "pass"
    assert svc_ok["evaluation_scope"] == "service_trace_verified"
    assert svc_ok["service_trace_verified"] is True
    # Gate-1 launches remain immutable (4->1); Gate-2 trace launches live on service_trace_delta (3->2).
    assert (svc_ok["launch_count_before"], svc_ok["launch_count_after"]) == (4, 1)
    assert (svc_ok["service_trace_delta"]["launch_count_before"], svc_ok["service_trace_delta"]["launch_count_after"]) == (3, 2)
    assert svc_ok["service_trace_delta"]["target_branch_hits"] == 1
    assert svc_ok["service_trace_delta"]["window_matched"] is True

    # P0-1 CLI regression: raw traces lacking Step ID with explicit --baseline-steps / --candidate-steps
    # normalize spans for diagnostics ONLY and NEVER certify service_trace_verified=True!
    st_base_nostep = tmp_path / "svc_base_nostep.csv"
    st_base_nostep.write_text(
        "Name,Type,Start Time(us),Duration(us)\n"
        "aclnnMoeUnpermute_0,MoeUnpermute,1000.0,100.0\n"
        "aclnnGroupedMatmul,GroupedMatmul,1105.0,500.0\n",
        encoding="utf-8",
    )
    st_win_nostep = tmp_path / "svc_win_nostep.csv"
    st_win_nostep.write_text(
        "Name,Type,Start Time(us),Duration(us)\n"
        "k6_moe_unpermute_gate_add,K6Fused,1000.0,60.0\n"
        "aclnnGroupedMatmul,GroupedMatmul,1065.0,500.0\n",
        encoding="utf-8",
    )
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base_nostep), "--candidate-trace", str(st_win_nostep),
        "--baseline-steps", "1", "--candidate-steps", "1",
        "--target-op-pattern", "k6_moe_unpermute", "--require-service-trace", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_explicit = json.loads(capsys.readouterr().out)["payload"]
    assert svc_explicit["promotion_verdict"] == "uncollected"
    assert svc_explicit["service_trace_verified"] is False
    assert svc_explicit["evaluation_scope"] == "service_trace_failed"
    assert svc_explicit["service_trace_delta"]["window_matched"] is False
    assert svc_explicit["service_trace_delta"]["comparison_basis"] == "explicit_step_unverified"

    # P0-2 CLI regression: unchanged baseline captured twice (different timestamps/SHA-256) matching an
    # existing stock op (GroupedMatmul) MUST return UNCOLLECTED without a verified --candidate-hit-receipt,
    # and passes cleanly once a runtime_exec KernelHitTracker receipt binds candidate execution!
    st_base_copy2 = tmp_path / "svc_base_copy2.csv"
    st_base_copy2.write_text(
        "Step ID,Name,Type,Start Time(us),Duration(us)\n"
        "1,aclnnMoeUnpermute_0,MoeUnpermute,5000.0,100.0\n"
        "1,aclnnMoeUnpermute_1,MoeUnpermute,5105.0,100.0\n"
        "1,aclnnGroupedMatmul,GroupedMatmul,5210.0,500.0\n",
        encoding="utf-8",
    )
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_base_copy2),
        "--target-op-pattern", "GroupedMatmul", "--require-service-trace", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_unattr = json.loads(capsys.readouterr().out)["payload"]
    assert svc_unattr["promotion_verdict"] == "uncollected"
    assert svc_unattr["service_trace_verified"] is False
    assert svc_unattr["evaluation_scope"] == "service_trace_failed"
    assert svc_unattr["service_trace_delta"]["baseline_target_branch_hits"] == 1
    assert svc_unattr["service_trace_delta"]["target_branch_hits"] == 1
    assert svc_unattr["service_trace_delta"]["service_execution_attributed"] is False
    assert any("service_trace_unattributed_candidate_execution" in r for r in svc_unattr["promotion_reasons"])

    # Receipt lacking measured loaded_artifact_sha256 fails closed even if CLI supplies --artifact-sha256.
    svc_no_sha_file = tmp_path / "svc_cli_hits_no_sha.json"
    svc_no_sha_tracker = KernelHitTracker(register_atexit=False, run_id="cli-svc-nosha", worker_rank=0)
    svc_no_sha_tracker.record("k6_moe_unpermute_gate_add", shape=(128, 2048), backend="triton", phase="runtime_exec")
    svc_no_sha_tracker.write_receipt(svc_no_sha_file)
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_win),
        "--target-op-pattern", "GroupedMatmul",
        "--candidate-hit-receipt", str(svc_no_sha_file), "--service-run-id", "cli-svc-nosha",
        "--artifact-sha256", "c" * 64,
        "--require-service-trace", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_nosha_out = json.loads(capsys.readouterr().out)["payload"]
    assert svc_nosha_out["service_trace_verified"] is False
    assert svc_nosha_out["service_trace_delta"]["service_execution_attributed"] is False

    svc_hit_file = tmp_path / "svc_cli_hits.json"
    svc_tracker = KernelHitTracker(register_atexit=False, run_id="cli-svc-1", worker_rank=0)
    svc_tracker.record(
        "k6_moe_unpermute_gate_add",
        shape=(128, 2048),
        backend="triton",
        phase="runtime_exec",
        loaded_artifact_sha256="c" * 64,
    )
    svc_tracker.write_receipt(svc_hit_file)
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_win),
        "--target-op-pattern", "GroupedMatmul",
        "--candidate-hit-receipt", str(svc_hit_file), "--service-run-id", "cli-svc-1",
        "--artifact-sha256", "c" * 64,
        "--require-service-trace", "--json",
    ]) == ExitCode.OK
    svc_attr_ok = json.loads(capsys.readouterr().out)["payload"]
    assert svc_attr_ok["promotion_verdict"] == "pass"
    assert svc_attr_ok["service_trace_verified"] is True
    assert svc_attr_ok["evaluation_scope"] == "service_trace_verified"
    assert svc_attr_ok["service_trace_delta"]["service_execution_attributed"] is True
    assert svc_attr_ok["service_trace_delta"]["verified_execution_run_id"] == "cli-svc-1"
    assert svc_attr_ok["service_trace_delta"]["candidate_artifact_sha256"] == "c" * 64

    # P0-2 CLI regression: same CSV twice with omitted --target-op-pattern fails closed.
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_win), "--candidate-trace", str(st_win),
        "--require-service-trace", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_same = json.loads(capsys.readouterr().out)["payload"]
    assert svc_same["promotion_verdict"] == "fail"
    assert svc_same["evaluation_scope"] == "service_trace_failed"
    assert svc_same["service_trace_verified"] is False

    st_gap = tmp_path / "svc_gap_regressed.csv"
    st_gap.write_text(
        "Step ID,Name,Type,Start Time(us),Duration(us)\n"
        "1,k6_moe_unpermute_gate_add,K6Fused,1000.0,60.0\n"
        "1,aclnnGroupedMatmul,GroupedMatmul,1800.0,500.0\n",
        encoding="utf-8",
    )
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_gap),
        "--target-op-pattern", "k6_moe_unpermute", "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    svc_bad = json.loads(capsys.readouterr().out)["payload"]
    assert svc_bad["promotion_verdict"] == "fail"
    assert svc_bad["evaluation_scope"] == "service_trace_failed"
    assert svc_bad["service_trace_verified"] is False

    # Unpaired --baseline-trace fails loudly with USAGE_ERROR.
    assert main(["kernel", "verify", "--universal-bench", str(receipt),
                 "--baseline-trace", str(st_base), "--json"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"

    # 2b-aclgraph. --capture-operations on --universal-bench enforces ACLGraphCaptureGuard (clean PASS vs hazard FAIL)
    clean_ops = tmp_path / "aclgraph_clean_ops.json"
    clean_ops.write_text(json.dumps({"operations": [{"op": "add"}, {"op": "matmul"}]}))
    assert main(["kernel", "verify", "--universal-bench", str(receipt),
                 "--capture-operations", str(clean_ops), "--json"]) == ExitCode.OK
    acl_ok = json.loads(capsys.readouterr().out)["payload"]
    assert acl_ok["promotion_verdict"] == "pass" and acl_ok["capture_guard"]["status"] == "clean"

    hazard_ops = tmp_path / "aclgraph_hazard_ops.json"
    hazard_ops.write_text(json.dumps({"operations": [{"op": "add"}, {"op": "item"}]}))
    assert main(["kernel", "verify", "--universal-bench", str(receipt),
                 "--capture-operations", str(hazard_ops), "--json"]) == ExitCode.DOMAIN_GATE_3
    acl_bad = json.loads(capsys.readouterr().out)["payload"]
    assert acl_bad["promotion_verdict"] == "fail" and acl_bad["graph_replay_verdict"] == "fail"
    assert acl_bad["capture_guard"]["status"] == "capture_hazard"

    # P0-2 CLI regression: capture guard failure MUST clear service_trace_verified & mark evaluation_scope=service_trace_failed!
    assert main([
        "kernel", "verify", "--universal-bench", str(receipt),
        "--baseline-trace", str(st_base), "--candidate-trace", str(st_win),
        "--target-op-pattern", "k6_moe_unpermute",
        "--candidate-hit-receipt", str(svc_win_hit_file), "--service-run-id", "cli-win-1",
        "--artifact-sha256", "b" * 64,
        "--require-service-trace",
        "--capture-operations", str(hazard_ops), "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    acl_svc_bad = json.loads(capsys.readouterr().out)["payload"]
    assert acl_svc_bad["promotion_verdict"] == "fail"
    assert acl_svc_bad["graph_replay_verdict"] == "fail"
    assert acl_svc_bad["service_trace_verified"] is False
    assert acl_svc_bad["evaluation_scope"] == "service_trace_failed"

    # 2c. Incompatible --bench-mode with --universal-bench fails loudly (P1-02)
    assert main(["kernel", "verify", "--universal-bench", str(receipt),
                 "--bench-mode", "steady", "--json"]) == ExitCode.USAGE_ERROR
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["error_code"] == "KERNEL_INVALID_INPUT"

    # 2d. Incompatible build flags fail loudly (P1-03)
    dummy_src = tmp_path / "dummy.asc"
    dummy_src.write_text("int x = 0;\n", encoding="utf-8")
    assert main(["kernel", "build", "--source", str(dummy_src), "--kind", "shared",
                 "--output", str(tmp_path / "out"), "--ablate", "vec", "--sdk", "cann-9.3.0",
                 "--json"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"

    # 3. mindie-agent kernel build --explain-log diagnoses A5 RegBase / Direct-ELF pitfalls offline (read-only)
    compile_log = tmp_path / "bisheng_err.log"
    compile_log.write_text(
        "/work/gdn.asc:10:5: error: unknown type name 'CastTrait'\n"
        "/work/gdn.asc:14:27: error: reinterpret_cast from '__gm__ uint8_t *' to 'const uint16_t *' is not allowed\n"
        "/work/gdn.asc:22:12: error: use of undeclared identifier 'expf'\n",
        encoding="utf-8",
    )
    assert main(["kernel", "build", "--explain-log", str(compile_log), "--json"]) == ExitCode.OK
    explain_payload = json.loads(capsys.readouterr().out)["payload"]
    assert explain_payload["mode"] == "explain_log" and explain_payload["read_only"] is True
    comp_diag = explain_payload["compile_diagnosis"]
    assert comp_diag["status"] == "diagnosed" and comp_diag["error_count"] == 3
    assert {f["code"] for f in comp_diag["findings"]} == {
        "A5_REGBASE_MISSING_MICROAPI_NAMESPACE",
        "A5_ADDRESS_SPACE_CAST_MISMATCH",
        "A5_DEVICE_UNDECLARED_HOST_CMATH",
    }

    unknown_compile_log = tmp_path / "unknown_err.log"
    unknown_compile_log.write_text("/work/gdn.asc:5:1: error: expected '}'\n", encoding="utf-8")
    assert main(["kernel", "build", "--explain-log", str(unknown_compile_log), "--json"]) == ExitCode.DOMAIN_GATE_3
    unk_diag = json.loads(capsys.readouterr().out)["payload"]["compile_diagnosis"]
    assert unk_diag["status"] == "no_known_patterns" and unk_diag["error_count"] == 1

    # 4. mindie-agent kernel overlay compose + safe rollback + runtime_exec verify-receipt (P1-08 / P1-22)
    base_pkg = tmp_path / "base_pkg"
    base_pkg.mkdir()
    (base_pkg / "__init__.py").write_text("")
    (base_pkg / "ops.py").write_text("VAL = 1\n")
    patched = tmp_path / "ops_patched.py"
    patched.write_text("VAL = 2\n")
    overlay_dir = tmp_path / "overlay_out"
    assert main(["kernel", "overlay", "--base-package", str(base_pkg),
                 "--layer", f"k6:ops.py={patched}", "--out", str(overlay_dir), "--json"]) == ExitCode.OK
    ov_out = json.loads(capsys.readouterr().out)["payload"]
    assert ov_out["layers"] == ["k6"]
    assert ov_out["rollback_command"] == SAFE_ROLLBACK_COMMAND
    assert len(ov_out["overlay_sha256"]) == 64

    # Capture-only hit MUST fail serving execution proof (P1-22)
    cap_hit_file = tmp_path / "hits_capture_only.json"
    cap_tracker = KernelHitTracker(register_atexit=False, run_id="cli-cap-1", overlay_sha256=ov_out["overlay_sha256"])
    cap_tracker.record("k6_moe_glue", shape=(128, 2048), backend="triton", in_graph_capture=True)
    cap_tracker.write_receipt(cap_hit_file)
    assert main(["kernel", "overlay", "--verify-receipt", str(cap_hit_file),
                 "--require-kernel", "k6_moe_glue", "--json"]) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["passed"] is False

    # Runtime execution hit with run_id + overlay_sha256 + rank passes cleanly
    hit_file = tmp_path / "hits.json"
    tracker = KernelHitTracker(register_atexit=False, run_id="cli-run-1", overlay_sha256=ov_out["overlay_sha256"], worker_rank=0)
    tracker.record("k6_moe_glue", shape=(128, 2048), backend="triton", phase="runtime_exec")
    tracker.write_receipt(hit_file)
    assert main(["kernel", "overlay", "--verify-receipt", str(hit_file),
                 "--require-kernel", "k6_moe_glue", "--run-id", "cli-run-1",
                 "--overlay-sha256", ov_out["overlay_sha256"], "--expect-rank", "0",
                 "--json"]) == ExitCode.OK
    hit_out = json.loads(capsys.readouterr().out)["payload"]
    assert hit_out["passed"] is True
    assert main(["kernel", "overlay", "--verify-receipt", str(hit_file),
                 "--require-kernel", "missing_kernel", "--json"]) == ExitCode.DOMAIN_GATE_3
