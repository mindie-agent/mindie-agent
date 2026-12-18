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
    expected_subcommands = ["build", "check", "diagnose", "init", "overlay", "sanitize", "scaffold", "verify"]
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
    raw = tmp_path / "san.log"
    raw.write_text("direct-elf kernel=probe calls=1\n")
    assert main([*verify, "--sanitizer-log", str(raw), "--sanitizer-tool", "memcheck", "--sanitizer-target",
                 "probe", "--sanitizer-rc", "0", "--sanitizer-calls", "1"]) == ExitCode.DOMAIN_GATE_3
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["payload"]["structure"] == "pass" and rejected["payload"]["sanitizer"]["verdict"] == "fail"
    assert main([*verify, "--sanitizer-rc", "0"]) == ExitCode.USAGE_ERROR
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

    # 2a. Self-certified stub receipt MUST fail with UNCOLLECTED (P0-02)
    stub_receipt = tmp_path / "stub_receipt.json"
    stub_receipt.write_text(json.dumps({
        "schema": "mindie-universal-bench/1",
        "kernel_name": "unverified_stub",
        "backend": "direct_elf",
        "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
        "parity": {"passed": True},
    }))
    assert main(["kernel", "verify", "--universal-bench", str(stub_receipt), "--json"]) == ExitCode.DOMAIN_GATE_3
    stub_out = json.loads(capsys.readouterr().out)["payload"]
    assert stub_out["promotion_verdict"] == "uncollected"

    # 2b. Complete format-agnostic Triton receipt (balanced AB/BA, measured parity, graph replay, source_sha256)
    receipt = tmp_path / "triton_receipt.json"
    receipt.write_text(json.dumps({
        "schema": "mindie-universal-bench/1",
        "kernel_name": "k6_moe_unpermute_gate_add",
        "backend": "triton",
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

    # 3a. mindie-agent kernel diagnose --ablation-json (accepts drop_<pipe> too, P1-04)
    ablation = tmp_path / "ablation.json"
    ablation.write_text(json.dumps({
        "active_cores": 6,
        "total_cores": 32,
        "samples": [
            {"pipe": "baseline", "median_us": 71.1},
            {"pipe": "drop_mte2", "median_us": 20.0},
            {"pipe": "cube", "median_us": 56.0},
            {"pipe": "drop_vec", "median_us": 68.0},
        ],
    }))
    assert main(["kernel", "diagnose", "--ablation-json", str(ablation), "--json"]) == ExitCode.OK
    diag_out = json.loads(capsys.readouterr().out)["payload"]["pipe_ablation"]
    hint_codes = {h["code"] for h in diag_out["hints"]}
    assert "CORE_UNDERUTILIZATION_TRY_SPLIT_K" in hint_codes

    # 3b. Malformed ablation row returns structured KERNEL_INVALID_INPUT (P2-02)
    bad_ablation = tmp_path / "bad_ablation.json"
    bad_ablation.write_text(json.dumps({"samples": [{"pipe": "baseline"}]}))
    assert main(["kernel", "diagnose", "--ablation-json", str(bad_ablation), "--json"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"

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
