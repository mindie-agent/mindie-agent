# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cover benchmark admission, serving provenance, and profiler CLI routing."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main
from mindie_agent.profiler.analyze.scene_detector import capture_scene
from mindie_agent.profiler.bench.fabric_probe import build_fabric_probe_plan
from mindie_agent.profiler.bench.fabric_probe_fit import fit_p18_hccl_curves
from mindie_agent.profiler.bench.fabric_probe_supervisor import _resolve_topology_from_text
from mindie_agent.profiler.bench.l0_presets import (
    BENCH_SUITES,
    HARDWARE_CAPABILITY_GUARDS,
    build_bench_suite_plan,
    evaluate_hardware_guards,
)
from mindie_agent.profiler.bench.operators_common import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench.operators_kv_cache import build_scatter_pa_kv_cache
from mindie_agent.profiler.bench.operators_moe_comm import _noop_send_recv, build_grouped_matmul
from mindie_agent.profiler.bench.operators_recurrent_mhc import build_dtype_cast, build_ple_lookup
from mindie_agent.profiler.bench.timing import run_profiled_bench_suite
from mindie_agent.profiler.capture.bundle_verify import verify_bundle_dir
from mindie_agent.profiler.capture.collector_evidence import collect_text_profile
from mindie_agent.profiler.capture.framework_capture import (
    ProfileWindowError,
    build_serving_mode_matrix_plan,
    parse_mode_matrix,
    write_serving_capture_meta,
)
from mindie_agent.profiler.sources.capture_bundle import read_capture_evidence
from mindie_agent.profiler.sources.events import ProfilerUsageError

SUITE_OPERATORS = {
    "kv_cache": {"scatter_pa_kv_cache", "scatter_pa_cache"},
    "dsa_mla": {"sparse_flash_attention", "lightning_indexer", "kv_rmsnorm_rope_cache"},
    "w4a8_aiv": {"dynamic_quant", "swiglu", "add_rms_norm_quant", "dequant_swiglu_quant", "quant_matmul"},
    "p15_launch_floor": {"matmul", "rms_norm", "vector_add", "rmsnorm_matmul"},
}
SERVING_MODES = "full_decode_only,piecewise,eager"
MIB = 1024 * 1024


@pytest.mark.parametrize("suite", tuple(SUITE_OPERATORS))
@pytest.mark.parametrize("mode", ["eager", "aclgraph"])
@pytest.mark.parametrize(("sku", "arch"), [("Ascend910_9392", "A3"), ("Ascend950DT_9582", "A5")])
def test_bench_suite_plan(suite: str, mode: str, sku: str, arch: str) -> None:
    assert tuple(SUITE_OPERATORS) == BENCH_SUITES
    plan = build_bench_suite_plan(suite, sku=sku, mode=mode)

    assert (plan["suite"], plan["sku"], plan["soc_arch"], plan["capture_mode"]) == (
        suite, sku, arch, mode,
    )
    assert plan["aic_metrics"] == "PipeUtilization"
    assert len(plan["plan_sha256"]) == 64
    cases = plan["cases"]
    assert SUITE_OPERATORS[suite] <= {case["op"] for case in cases}
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert all(case["capture_mode"] == mode for case in cases)
    guards = {guard["guard_id"] for guard in plan["hardware_guards_applied"]}

    if suite == "dsa_mla":
        skips = plan["skipped_cases"]
        if arch == "A3":
            assert "arch22_ez1001_transpose_bmm" in guards
            assert len(skips) == 3
            assert all(row["op"] == "transpose_batchmatmul" and "EZ1001" in row["error"] for row in skips)
            assert all(case["op"] != "transpose_batchmatmul" for case in cases)
        else:
            assert skips == []
            assert any(case["op"] == "transpose_batchmatmul" for case in cases)
    if suite == "w4a8_aiv" and arch == "A5":
        assert "arch35_w4a8_group_size_256" in guards
        quant_cases = [case for case in cases if case["op"] == "quant_matmul"]
        assert len(quant_cases) == 3
        for case in quant_cases:
            assert (case["dtype"], case["group_size"], case["nodes"][0]["group_size"]) == ("w4a8", 256, 256)
            assert case["canonical_key"]["op_attrs"]["group_size"] == 256


def test_declared_hardware_guards() -> None:
    (transpose,) = evaluate_hardware_guards("Arch2201", "transpose_batchmatmul")
    (norm_bias,) = evaluate_hardware_guards("A5", "aclnnAddRmsNormBias")
    (mega_moe,) = evaluate_hardware_guards("A5", "mega_moe")
    assert {transpose, norm_bias, mega_moe} <= set(HARDWARE_CAPABILITY_GUARDS)
    assert (transpose.guard_id, transpose.action) == ("arch22_ez1001_transpose_bmm", "skip")
    assert (norm_bias.guard_id, norm_bias.action) == ("arch35_add_rms_norm_bias_absent", "skip")
    assert (mega_moe.guard_id, mega_moe.action, mega_moe.required_attr) == (
        "arch35_mega_moe_dispatch_quant_mode", "require_attr", "dispatch_quant_mode",
    )
    assert evaluate_hardware_guards("A3", "mega_moe") == ()
    assert evaluate_hardware_guards("A3", "reduce_scatter") == ()


@pytest.mark.parametrize("driver", ["25.6.rc1", "26.2.0"])
def test_fabric_probe_enforces_a5_hardware_caps(driver: str) -> None:
    plan = build_fabric_probe_plan(
        world_size=2, nodes=1, sku="Ascend950DT_9582", driver_version=driver,
        sizes=[MIB, 2 * MIB, 4 * MIB, 8 * MIB], ops=["reduce_scatter", "all_gather"],
        warmup=0, iterations=1,
    )

    assert plan["driver_version"] == driver
    for op, cap in (("reduce_scatter", 2 * MIB), ("all_gather", 4 * MIB)):
        (guard,) = evaluate_hardware_guards("A5", op)
        assert guard.action == "cap_bytes"
        assert guard.max_bytes == plan["hardware_caps_applied"][op] == cap
        admitted_sizes = {row["bytes"] for row in plan["admitted"] if row["op"] == op}
        assert cap in admitted_sizes
        assert max(admitted_sizes) == cap
        assert any(
            row["op"] == op and row["bytes"] > cap
            and row["reason"] == "hardware_size_cap" and row["max_bytes"] == cap
            for row in plan["unmeasured"]
        )


def test_driver_identity_does_not_apply_a5_limits_to_a3() -> None:
    plan = build_fabric_probe_plan(
        world_size=2, nodes=1, sku="Ascend910_9362", driver_version="25.6.rc1",
        sizes=[MIB, 8 * MIB], ops=["reduce_scatter", "all_gather"], warmup=0, iterations=1,
    )
    assert "hardware_caps_applied" not in plan
    for op in ("reduce_scatter", "all_gather"):
        assert {row["bytes"] for row in plan["admitted"] if row["op"] == op} == {MIB, 8 * MIB}


def test_p18_fit_reads_aicpu_launch_rows(tmp_path: Path) -> None:
    kernel = tmp_path / "kernel_details.csv"
    kernel.write_text(
        "Name,Start Time(us),Duration(us)\n"
        "HcclLaunchAicpuKernel,100,2\n"
        "HcclLaunchAicpuKernel,200,4\n"
        "MatMulV3,300,99\n",
        encoding="ascii",
    )
    report = fit_p18_hccl_curves([{
        "op": "all_reduce", "world_size": 2, "points": [
            {"bytes": 1024, "latency_us": 5},
            {"bytes": 2048, "latency_us": 7},
            {"bytes": 4096, "latency_us": 11},
        ],
    }], kernel_csv=kernel)

    assert report["status"] == "ok"
    (fit,) = report["collectives"]
    assert (fit["op"], fit["world_size"], fit["points"], fit["fit_quality"]) == (
        "all_reduce", 2, 3, "affine",
    )
    assert fit["alpha_us"] == pytest.approx(3.0)
    assert fit["beta_ns_per_byte"] == pytest.approx(2000 / 1024)
    assert report["aicpu_launch_us"] == fit["aicpu_launch_us"] == 3.0
    assert report["aicpu_sample_count"] == fit["aicpu_sample_count"] == 2


def test_serving_matrix_mode_flags(tmp_path: Path) -> None:
    assert parse_mode_matrix(f" {SERVING_MODES},full ") == ("full", "piecewise", "eager")
    plan = build_serving_mode_matrix_plan(
        SERVING_MODES, model_path=str(tmp_path / "model"), output_dir=tmp_path,
        devices=(18, 19), tp=2,
    )

    assert plan["devices"] == [18, 19]
    assert plan["modes"] == ["full", "piecewise", "eager"]
    assert [cell["port"] for cell in plan["cells"]] == [28600, 28601, 28602]
    for cell, mode in zip(plan["cells"], ("FULL_DECODE_ONLY", "PIECEWISE", "EAGER"), strict=True):
        assert cell["aclgraph_mode"] == mode
        argv = cell["serve_argv"]
        if mode == "EAGER":
            assert "--enforce-eager" in argv
            assert "--compilation-config" not in argv
        else:
            assert "--enforce-eager" not in argv
            assert json.loads(argv[argv.index("--compilation-config") + 1]) == {"cudagraph_mode": mode}


def test_serving_matrix_rejects_invalid_mode(tmp_path: Path) -> None:
    with pytest.raises(ProfileWindowError, match="unknown serving capture mode"):
        parse_mode_matrix("eager,invalid")
    with pytest.raises(ProfileWindowError, match="unknown serving capture mode"):
        build_serving_mode_matrix_plan(
            "invalid", model_path=str(tmp_path / "model"), output_dir=tmp_path, devices=(18,),
        )


@pytest.mark.parametrize("duplicate", [False, True], ids=["distinct-ranks", "duplicate-csv"])
def test_serving_capture_metadata(tmp_path: Path, duplicate: bool) -> None:
    rank_csvs = []
    for rank in range(2):
        path = tmp_path / f"rank{rank}" / "kernel_details.csv"
        path.parent.mkdir()
        path.write_text(f"Name,Duration(us)\nMatMulV3,{rank + 1}\n", encoding="ascii")
        rank_csvs.append(path)
    second = rank_csvs[0] if duplicate else rank_csvs[1]

    def write_metadata() -> Path:
        return write_serving_capture_meta(
            tmp_path,
            capture_id="full-tp2",
            model="local-model",
            model_path=str(tmp_path / "model"),
            mode="full",
            aclgraph_mode="FULL_DECODE_ONLY",
            phase="decode",
            devices=(18, 19),
            tp=2,
            batch_size=4,
            seq_len=256,
            kernel_csvs=[
                {"rank": 0, "path": rank_csvs[0]},
                {"rank": 1, "relative_path": second.relative_to(tmp_path).as_posix()},
            ],
        )

    if duplicate:
        with pytest.raises(ProfileWindowError, match="duplicate kernel artifact"):
            write_metadata()
        assert not (tmp_path / "capture_meta.json").exists()
        assert not (tmp_path / "SHA256SUMS").exists()
        return

    path = write_metadata()
    assert path == tmp_path / "capture_meta.json"
    metadata = json.loads(path.read_bytes())
    assert metadata["features"]["aclgraph_mode"] == "FULL_DECODE_ONLY"
    assert metadata["kernel_csvs"] == [
        {
            "rank": rank,
            "file": csv.relative_to(tmp_path).as_posix(),
            "relative_path": csv.relative_to(tmp_path).as_posix(),
            "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        }
        for rank, csv in enumerate(rank_csvs)
    ]
    assert metadata["kernel_details_sha256"] == metadata["kernel_csvs"][0]["sha256"]
    assert (tmp_path / "SHA256SUMS").read_text(encoding="ascii").splitlines() == [
        f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.relative_to(tmp_path).as_posix()}"
        for file in (path, *rank_csvs)
    ]


def test_dtype_cast_requires_explicit_output_dtype() -> None:
    with pytest.raises(ProfilerUsageError, match="bench_output_dtype_missing"):
        build_dtype_cast(None, {"dtype": "bf16", "shape": {"tokens": 1, "width": 128}}, {})


def test_ple_lookup_requires_explicit_dtype() -> None:
    with pytest.raises(ValueError, match="benchmark_case_missing_declared_dtype"):
        build_ple_lookup(None, {"shape": {"tokens": 1, "width": 128}}, {"allow_cpu_smoke": True})


def test_grouped_matmul_requires_explicit_dtype() -> None:
    with pytest.raises(ValueError, match="benchmark_case_missing_declared_dtype"):
        build_grouped_matmul(None, {"shape": {"m": 16, "n": 128, "k": 128}}, {"allow_cpu_smoke": True})


def test_bench_suite_dry_run_reports_sku_source(tmp_path: Path) -> None:
    output = tmp_path / "capture"
    default = run_profiled_bench_suite("dsa_mla", output_dir=output, dry_run=True)
    declared = run_profiled_bench_suite(
        "dsa_mla", output_dir=output, sku="Ascend950DT_9582", dry_run=True,
    )
    assert (default["sku_source"], default["plan"]["soc_arch"]) == ("default_placeholder", "A3")
    assert (declared["sku_source"], declared["plan"]["soc_arch"]) == ("declared", "A5")
    assert not output.exists()


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"suite": "unknown"}, "invalid benchmark suite"),
        ({"mode": "unknown"}, "invalid benchmark suite"),
        ({"aic_metrics": " "}, "invalid benchmark suite"),
        ({"max_cases": 0}, "max_cases must be a positive integer"),
    ],
)
def test_bench_suite_rejects_invalid_live_options_before_capture(
    tmp_path: Path, options: dict[str, Any], error: str,
) -> None:
    output = tmp_path / "capture"
    with pytest.raises(ProfilerUsageError, match=error):
        run_profiled_bench_suite(output_dir=output, **{"suite": "dsa_mla", **options})
    assert not output.exists()


def test_send_recv_requires_explicit_dtype() -> None:
    with pytest.raises(ProfilerUsageError, match="bench_collective_dtype_missing"):
        _noop_send_recv({"shape": {"bytes": 1024, "group_size": 2}}, {})


def test_scatter_pa_kv_cache_requires_a_scatter_kernel() -> None:
    with pytest.raises(BenchUnmodeledOperatorError) as rejected:
        build_scatter_pa_kv_cache(None, {"dtype": "bf16"}, {"allow_cpu_smoke": True})

    assert rejected.value.payload["candidates_checked"] == [
        "npu_scatter_pa_kv_cache", "scatter_pa_kv_cache",
    ]


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("capture", "--mode-matrix"), ("bench", "--suite"),
        ("fabric-probe", "--fit-p18"), ("inventory", "--verify-bundles"),
    ],
)
def test_profiler_help_is_ascii(command: str, option: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiler", command, "--help"]) == 0
    streams = capsys.readouterr()
    assert option in streams.out
    assert all(ord(char) < 128 for char in streams.out + streams.err)


def test_capture_cli_mode_matrix_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = tmp_path / "model"
    model.mkdir()
    out = tmp_path / "capture"
    assert main([
        "profiler", "capture", "--mode-matrix", SERVING_MODES, "--model-path", str(model),
        "--output-dir", str(out), "--devices", "18,19", "--dry-run",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["executed"] is False
    assert payload["modes"] == ["full", "piecewise", "eager"]
    assert [cell["aclgraph_mode"] for cell in payload["cells"]] == ["FULL_DECODE_ONLY", "PIECEWISE", "EAGER"]
    assert not out.exists()


def test_bench_cli_suite_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "profiler", "bench", "--suite", "w4a8_aiv", "--mode", "aclgraph", "--sku", "Ascend950DT_9582",
        "--dry-run",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["status"], payload["suite"], payload["mode"]) == ("dry_run", "w4a8_aiv", "aclgraph")
    assert payload["plan"]["soc_arch"] == "A5"
    assert any(guard["guard_id"] == "arch35_w4a8_group_size_256" for guard in payload["hardware_guards_applied"])


def test_bench_cli_multi_suite_comma_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "profiler", "bench", "--suite", "kv_cache,w4a8_aiv,p15_launch_floor",
        "--mode", "eager", "--sku", "Ascend950DT_9582", "--dry-run",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["suites"] == ["kv_cache", "w4a8_aiv", "p15_launch_floor"]
    assert [plan["suite"] for plan in payload["plans"]] == ["kv_cache", "w4a8_aiv", "p15_launch_floor"]
    assert all(plan["soc_arch"] == "A5" for plan in payload["plans"])


def test_fabric_probe_cli_sweep_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiler", "fabric-probe", "--world-sizes", "2", "--aicpu", "--fit-p18", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["world_sizes"] == [2]
    assert payload["results"] == []
    (plan,) = payload["plans"]
    assert plan["world_size"] == 2
    assert plan["aicpu_isolation"] is True
    assert plan["fit_p18"] is True
    assert plan["aic_metrics"] == "PipeUtilization"


def test_discover_custom_op_env_overrides_without_importing_torch_npu(tmp_path: Path) -> None:
    site = tmp_path / "site"
    vllm_vendor = site / "vllm_ascend" / "_cann_ops_custom" / "vendors" / "custom_transformer"
    vllm_lib = vllm_vendor / "op_api" / "lib"
    vllm_lib.mkdir(parents=True)
    (site / "vllm_ascend" / "__init__.py").write_text("", encoding="ascii")
    fla_vendor = site / "fla_npu" / "opp" / "vendors" / "fla_npu_transformer"
    fla_lib = fla_vendor / "op_api" / "lib"
    fla_lib.mkdir(parents=True)
    (site / "fla_npu" / "__init__.py").write_text("", encoding="ascii")

    repo_root = Path(__file__).resolve().parents[2]
    probe_env = dict(os.environ)
    probe_env["PYTHONPATH"] = os.pathsep.join([str(site), str(repo_root)])
    script = (
        "import json, sys; "
        "from mindie_agent.profiler.bench.operators_common import discover_custom_op_env_overrides; "
        "out = discover_custom_op_env_overrides("
        "{'ASCEND_CUSTOM_OPP_PATH': '/existing/opp', 'LD_LIBRARY_PATH': '/existing/lib'}); "
        "print(json.dumps({'overrides': out, 'torch_npu_loaded': 'torch_npu' in sys.modules}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=probe_env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["torch_npu_loaded"] is False
    opp_parts = payload["overrides"]["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep)
    lib_parts = payload["overrides"]["LD_LIBRARY_PATH"].split(os.pathsep)
    assert opp_parts[:3] == [str(vllm_vendor), str(fla_vendor), "/existing/opp"]
    assert lib_parts[:3] == [str(vllm_lib), str(fla_lib), "/existing/lib"]


def test_collect_text_profile_single_copy_and_analyze_contract(tmp_path: Path) -> None:
    src = tmp_path / "src_export"
    src.mkdir()
    (src / "kernel_details.csv").write_text(
        "Name,Type,Duration(us),Start Time(us),aic_mac_ratio\nMatMulV3,MatMul,12.5,1000.0,0.42\n",
        encoding="ascii",
    )
    (src / "trace_view.json").write_text(
        json.dumps([{"name": "AI Core Freq", "ph": "C", "args": {"MHz": "1650.0"}}]),
        encoding="ascii",
    )
    bundle = tmp_path / "full-tp1-bs4-s256-t64"
    bundle.mkdir()
    artifact = collect_text_profile(src, bundle, rank=0)
    assert artifact["file"] == "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    assert artifact["relative_path"] == "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    assert not (bundle / "kernel_details.csv").exists()
    assert not (bundle / "trace_view.json").exists()

    write_serving_capture_meta(
        bundle,
        capture_id="full-tp1-bs4-s256-t64",
        model="Qwen3.5-0.8B",
        model_path=str(tmp_path / "Qwen3.5-0.8B"),
        mode="full",
        aclgraph_mode="FULL_DECODE_ONLY",
        phase="decode",
        devices=(4,),
        tp=1,
        batch_size=4,
        seq_len=256,
        kernel_csvs=[{**artifact, "rank": 0, "physical_device_id": 4, "physical_device_ids": [4]}],
        observed_aicore_freq_mhz=1650.0,
        sku="Ascend950DT",
        quant="BF16",
        weights_mode="dummy",
        profiled_requests=[{"usage": {"prompt_tokens": 256, "completion_tokens": 64}} for _ in range(4)],
    )
    evidence = read_capture_evidence(bundle)
    assert evidence.sku == "Ascend950DT"
    assert evidence.launch is not None and evidence.launch.quantization == "BF16"
    assert evidence.ranks[0].filename == "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    scene = capture_scene(evidence)
    assert scene["device"] == "Ascend950DT"
    assert scene["dtype"] == "BF16"
    assert scene["dp"] == 1
    assert scene["shape"] == scene["input_signature"]
    verified = verify_bundle_dir(
        bundle, require_precheck=False, require_pipe_utilization=True, require_aicore_freq=True,
    )
    assert verified.status == "verified"
    assert verified.sha256_verified is True
    assert verified.observed_aicore_freq_mhz == 1650.0
    assert verified.errors == ()


def test_capture_bundle_accepts_legacy_relative_path_only(tmp_path: Path) -> None:
    bundle = tmp_path / "legacy_bundle"
    csv_path = bundle / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("Name,Duration(us)\nMatMulV3,5.0\n", encoding="ascii")
    (bundle / "capture_meta.json").write_text(
        json.dumps({
            "capture_id": "legacy",
            "kernel_csvs": [{
                "relative_path": "ASCEND_PROFILER_OUTPUT/kernel_details.csv",
                "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            }],
        }),
        encoding="ascii",
    )
    evidence = read_capture_evidence(bundle)
    assert len(evidence.ranks) == 1
    assert evidence.ranks[0].filename == "ASCEND_PROFILER_OUTPUT/kernel_details.csv"


def test_p18_fit_marks_zero_slope_degenerate_and_partial() -> None:
    report = fit_p18_hccl_curves([
        {
            "op": "all_reduce", "world_size": 2, "points": [
                {"bytes": 4 * MIB, "latency_us": 100.0},
                {"bytes": 16 * MIB, "latency_us": 360.0},
                {"bytes": 64 * MIB, "latency_us": 1400.0},
            ],
        },
        {
            "op": "all_gather", "world_size": 2, "points": [
                {"bytes": 4096, "latency_us": 62.0},
                {"bytes": 65536, "latency_us": 61.5},
                {"bytes": 4 * MIB, "latency_us": 59.0},
            ],
        },
    ])
    assert report["status"] == "partial"
    by_op = {row["op"]: row for row in report["collectives"]}
    assert by_op["all_reduce"]["fit_quality"] == "affine"
    assert by_op["all_reduce"]["algbw_gbps"] > 40.0
    assert by_op["all_gather"]["beta_ns_per_byte"] == 0.0
    assert by_op["all_gather"]["algbw_gbps"] is None
    assert by_op["all_gather"]["fit_quality"] == "degenerate_zero_slope"

    noisy_small_range = fit_p18_hccl_curves([
        {
            "op": "all_gather", "world_size": 2, "points": [
                {"bytes": 4096, "latency_us": 58.8},
                {"bytes": 65536, "latency_us": 59.1},
                {"bytes": 1024 * 1024, "latency_us": 59.4},
                {"bytes": 4 * MIB, "latency_us": 60.5},
            ],
        },
    ])
    assert noisy_small_range["status"] == "partial"
    (ag,) = noisy_small_range["collectives"]
    assert ag["fit_quality"] == "latency_dominated_small_range"
    assert ag["algbw_gbps"] is None


def test_resolve_topology_from_text_verifies_ub_and_a3_sio_hccs() -> None:
    a5_topo = (
        "        NPU0    NPU1    NPU2    NPU3\n"
        "NPU0    X       UB      UB      UB\n"
        "NPU1    UB      X       UB      UB\n"
        "NPU2    UB      UB      X       UB\n"
        "NPU3    UB      UB      UB      X\n"
    )
    ub = _resolve_topology_from_text(a5_topo, (2, 3))
    assert ub == {
        "topology_label": "verified_ub",
        "topology_source": "npu_smi_topo",
        "physical_verification": True,
        "observed_links": ["UB"],
    }
    a3_topo = (
        "          Phy-ID0   Phy-ID1   Phy-ID2   Phy-ID3\n"
        "Phy-ID0   X         SIO       HCCS_SW   HCCS_SW\n"
        "Phy-ID1   SIO       X         HCCS_SW   HCCS_SW\n"
        "Phy-ID2   HCCS_SW   HCCS_SW   X         SIO\n"
        "Phy-ID3   HCCS_SW   HCCS_SW   SIO       X\n"
    )
    sio = _resolve_topology_from_text(a3_topo, (0, 1))
    assert sio is not None and sio["topology_label"] == "verified_sio"
    mixed = _resolve_topology_from_text(a3_topo, (0, 1, 2, 3))
    assert mixed is not None and mixed["topology_label"] == "verified_mixed_hccs_sw_sio"
