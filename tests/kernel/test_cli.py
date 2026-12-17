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
    assert json.loads(capsys.readouterr().out)["subcommands"] == ["build", "check", "scaffold", "verify"]
    for command in ("check", "build", "scaffold", "verify"):
        assert main(["kernel", command, "--schema"]) == 0
        assert json.loads(capsys.readouterr().out)["command"] == "mindie-agent kernel " + command
    for command in ("check", "build", "scaffold", "verify"):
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
