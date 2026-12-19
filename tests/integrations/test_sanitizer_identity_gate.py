# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Slice 01 veto & cross-image identity gate tests for BOTH `--bundle` and `--universal-bench`."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildManifest, DevicePlan
from mindie_agent.contracts.sanitizer import SANITIZER_REPORT_SCHEMA
from mindie_agent.core.outcome import ExitCode
from tests.kernel.records import digest, elf
from tests.kernel.records import run as build_bundle_case


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_bundle_with_binding(
    tmp_path: Path,
    name: str = "bundle",
    *,
    sanitizer_artifact_sha256: str | None = None,
    purpose_flags: tuple[str, ...] = ("--cce-enable-sanitizer", "-g", "-lineinfo"),
    write_sanitizer_build: bool = True,
) -> tuple[Path, dict[str, object]]:
    from mindie_agent.contracts.kernel import BuildArtifact, BuildMode, BuildPurpose

    folder = build_bundle_case().write(tmp_path / name)
    plan = KERNEL_CODEC.loads((folder / "plan.json").read_bytes(), expect=DevicePlan)
    manifest = KERNEL_CODEC.loads((folder / "build.json").read_bytes(), expect=BuildManifest)
    assert isinstance(plan, DevicePlan) and isinstance(manifest, BuildManifest)
    art = manifest.artifacts[0]
    worker = plan.expected[0].key.worker
    san_sha = sanitizer_artifact_sha256 or digest(b"sanitizer-instrumented-elf-bytes")
    if write_sanitizer_build:
        san_art = BuildArtifact(
            digest(b"build-san-probe"),
            san_sha,
            art.entries,
            art.abi,
            BuildMode.SANITIZER,
            BuildPurpose.SANITIZER,
            sku="Ascend950DT_9582",
            purpose_flags=purpose_flags,
        )
        (folder / "sanitizer_build.json").write_bytes(
            KERNEL_CODEC.dumps(BuildManifest(plan.source_sha256, (san_art,)))
        )
    binding: dict[str, object] = {
        "source_sha256": plan.source_sha256,
        "headers_sha256": digest(b"headers-v1"),
        "gen_params_sha256": digest(b"gen-params-v1"),
        "abi_sha256": art.abi.digest,
        "release_artifact_sha256": art.artifact_sha256,
        "sanitizer_artifact_sha256": san_sha,
        "sku": "Ascend950DT_9582",
        "toolchain": "bisheng-9.3.0",
        "numeric_layout_policy": "fp16_nd_exact",
        "run_id": worker.run,
        "worker_id": worker.worker_incarnation,
        "case_id": "case_decode_b96",
        "variant": "v1_release",
        "expected_calls": 1,
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(binding, indent=2) + "\n", encoding="utf-8")
    return folder, binding


def _make_universal_receipt(
    tmp_path: Path,
    name: str = "ub.json",
    *,
    source_sha256: str | None = None,
    purpose_flags: tuple[str, ...] = ("--cce-enable-sanitizer",),
) -> tuple[Path, dict[str, object]]:
    from mindie_agent.contracts.kernel import (
        BuildArtifact,
        BuildMode,
        BuildPurpose,
        FieldKind,
        Parameter,
        ParameterABI,
    )

    ub_source_sha = source_sha256 or digest(b"triton-src-v1")
    ub_abi = ParameterABI(
        (
            Parameter("x", FieldKind.POINTER, 0, 8, 8),
            Parameter("y", FieldKind.POINTER, 8, 8, 8),
        ),
        16,
        8,
    )
    san_sha = digest(b"triton-sanitized-bin")
    san_manifest_path = tmp_path / f"{Path(name).stem}_sanitizer_build.json"
    san_art = BuildArtifact(
        digest(b"build-ub-san"),
        san_sha,
        ("k_fused_norm",),
        ub_abi,
        BuildMode.SANITIZER,
        BuildPurpose.SANITIZER,
        sku="Ascend950DT_9582",
        purpose_flags=purpose_flags,
    )
    san_manifest_path.write_bytes(KERNEL_CODEC.dumps(BuildManifest(ub_source_sha, (san_art,))))
    binding = {
        "source_sha256": ub_source_sha,
        "headers_sha256": digest(b"triton-hdr-v1"),
        "gen_params_sha256": digest(b"triton-gen-v1"),
        "abi_sha256": ub_abi.digest,
        "release_artifact_sha256": digest(b"triton-cubin-v1"),
        "sanitizer_artifact_sha256": san_sha,
        "sanitizer_build_manifest": san_manifest_path.name,
        "sku": "Ascend950DT_9582",
        "toolchain": "triton-ascend-9.3.0",
        "numeric_layout_policy": "bf16_nd_exact",
        "run_id": "ub-run-1",
        "worker_id": "worker-0",
        "case_id": "case_ub_0",
        "variant": "v1_triton",
    }
    receipt_doc = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "k_fused_norm",
        "backend": "triton",
        "region": "norm_glue",
        "build_purpose": "release",
        "source_sha256": binding["source_sha256"],
        "sanitizer_binding": binding,
        "timing": {
            "baseline_us": 20.0,
            "candidate_us": 8.0,
            "order_effect_pct": 0.2,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "launch_count_before": 3,
            "launch_count_after": 1,
            "blocks": [
                {"order": "AB", "baseline_us": 20.0, "candidate_us": 8.0},
                {"order": "BA", "baseline_us": 20.1, "candidate_us": 8.0},
                {"order": "AB", "baseline_us": 19.9, "candidate_us": 8.0},
                {"order": "BA", "baseline_us": 20.0, "candidate_us": 8.0},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 1.0e-3,
            "cosine": 0.999999,
            "max_abs": 0.005,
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
    }
    path = tmp_path / name
    path.write_text(json.dumps(receipt_doc, indent=2) + "\n", encoding="utf-8")
    return path, binding


def _write_canonical_report(
    tmp_path: Path,
    name: str,
    *,
    raw_log_text: str,
    identity: dict[str, object] | None,
    backend: str = "mssanitizer",
    tool: str = "memcheck",
    execution_mode: str = "direct_elf",
    target_kernel: str = "probe",
    expected_calls: int | None = 1,
    exit_code: int | None = 0,
    forged_passed: bool = True,
    forged_verdict: str = "pass",
    forged_hits: int = 1,
    forged_errors: int = 0,
    corrupt_log_sha: bool = False,
    omit_raw_log: bool = False,
    output_truncated: bool = False,
    failure_reasons: list[str] | None = None,
) -> tuple[Path, Path | None]:
    log_path: Path | None = None
    raw_sha: str | None = None
    if not omit_raw_log:
        log_path = tmp_path / f"{name}.log"
        encoded = raw_log_text.encode("utf-8")
        log_path.write_bytes(encoded)
        raw_sha = digest(b"tampered") if corrupt_log_sha else hashlib.sha256(encoded).hexdigest()

    report_doc = {
        "schema": SANITIZER_REPORT_SCHEMA,
        "backend": backend,
        "tool": tool,
        "tool_version": f"{backend} 9.3.0",
        "execution_mode": execution_mode,
        "exit_code": exit_code,
        "timed_out": False,
        "output_truncated": output_truncated,
        "elapsed_s": 0.12,
        "verdict": forged_verdict,
        "passed": forged_passed,
        "failure_reasons": list(failure_reasons) if failure_reasons is not None else [],
        "sync_completed": True,
        "target_kernel": target_kernel,
        "expected_calls": expected_calls,
        "harness_calls": expected_calls,
        "start_count": forged_hits,
        "end_count": forged_hits,
        "verified_kernel_hits": forged_hits,
        "unfinished_kernel_launches": 0,
        "error_count": forged_errors,
        "warning_count": 0,
        "dangerous_warning_count": 0,
        "findings": [],
        "raw_log_path": str(log_path) if log_path is not None else None,
        "raw_log_sha256": raw_sha,
        "identity": identity,
    }
    report_path = tmp_path / f"{name}.json"
    report_path.write_text(json.dumps(report_doc, indent=2) + "\n", encoding="utf-8")
    return report_path, log_path


def _clean_direct_elf_log(entry: str = "probe", tool: str = "memcheck", calls: int = 1) -> str:
    blocks = "".join(
        f"[mssanitizer] Start {tool} sanitizer on kernel {entry}\n"
        f"[mssanitizer] Sanitizer finished on kernel {entry}. No error detected.\n"
        for _ in range(calls)
    )
    return f"{blocks}direct-elf kernel={entry} calls={calls}\n"


def _bundle_identity(binding: dict[str, object], **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "variant": binding["variant"],
        "entry": "probe",
        "artifact_sha256": digest(b"sanitizer-instrumented-elf-bytes"),
        "release_artifact_sha256": binding["release_artifact_sha256"],
        "source_sha256": binding["source_sha256"],
        "headers_sha256": binding["headers_sha256"],
        "gen_params_sha256": binding["gen_params_sha256"],
        "abi_sha256": binding["abi_sha256"],
        "sku": binding["sku"],
        "toolchain": binding["toolchain"],
        "numeric_layout_policy": binding["numeric_layout_policy"],
        "instrumentation_delta": ["--cce-enable-sanitizer", "-g", "-lineinfo"],
        "case_id": binding["case_id"],
        "worker_id": binding["worker_id"],
        "run_id": binding["run_id"],
    }
    base.update(overrides)
    return base


def _ub_identity(binding: dict[str, object], **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "variant": binding["variant"],
        "entry": "k_fused_norm",
        "artifact_sha256": digest(b"triton-sanitized-bin"),
        "release_artifact_sha256": binding["release_artifact_sha256"],
        "source_sha256": binding["source_sha256"],
        "headers_sha256": binding["headers_sha256"],
        "gen_params_sha256": binding["gen_params_sha256"],
        "abi_sha256": binding["abi_sha256"],
        "sku": binding["sku"],
        "toolchain": binding["toolchain"],
        "numeric_layout_policy": binding["numeric_layout_policy"],
        "instrumentation_delta": ["--cce-enable-sanitizer"],
        "case_id": binding["case_id"],
        "worker_id": binding["worker_id"],
        "run_id": binding["run_id"],
    }
    base.update(overrides)
    return base


@pytest.mark.tier0
def test_end_to_end_dbg_sanitize_to_verify_bundle_and_universal_bench_pass(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    san_elf = tmp_path / "probe_sanitizer.elf"
    san_elf.write_bytes(elf() + b"\x00\x00\x00\x00")
    san_elf_sha = hashlib.sha256(san_elf.read_bytes()).hexdigest()
    bundle, b_binding = _make_bundle_with_binding(
        tmp_path,
        sanitizer_artifact_sha256=san_elf_sha,
        purpose_flags=("--cce-enable-sanitizer", "-lineinfo"),
    )
    san_bin = _write_executable(
        tmp_path / "fake_mssanitizer.py",
        """\
import subprocess, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
tool = "memcheck"
for a in sys.argv[1:]:
    if a.startswith("--tool="):
        tool = a.split("=", 1)[1]
kernel = "probe"
if "--kernel-name" in sys.argv:
    kernel = sys.argv[sys.argv.index("--kernel-name") + 1]
if "--" in sys.argv:
    child_cmd = sys.argv[sys.argv.index("--") + 1 :]
    if child_cmd:
        child = subprocess.run(child_cmd, check=False)
        if child.returncode != 0:
            sys.exit(child.returncode)
print(f"[mssanitizer] Start {tool} sanitizer on kernel {kernel}")
print(f"[mssanitizer] Sanitizer finished on kernel {kernel}. No error detected.")
print(f"direct-elf kernel={kernel} calls=1")
sys.exit(0)
""",
    )
    harness_loader = (
        "import hashlib, json, os, pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); "
        "sha = hashlib.sha256(p.read_bytes()).hexdigest(); "
        "out = os.environ['MINDIE_LOAD_RECEIPT_OUT']; "
        "pathlib.Path(out).write_text(json.dumps({'entry': 'probe', 'loaded_artifact_sha256': sha}), encoding='utf-8')"
    )

    report_mem = tmp_path / "rep_mem.json"
    report_sync = tmp_path / "rep_sync.json"
    for tool_name, out_path in (("memcheck", report_mem), ("synccheck", report_sync)):
        rc_san = main(
            [
                "dbg",
                "sanitize",
                "--backend",
                "mssanitizer",
                "--tool",
                tool_name,
                "--execution-mode",
                "direct_elf",
                "--target-kernel",
                "probe",
                "--expected-calls",
                "1",
                "--binary",
                str(san_elf),
                "--variant",
                str(b_binding["variant"]),
                "--release-artifact-sha256",
                str(b_binding["release_artifact_sha256"]),
                "--source-sha256",
                str(b_binding["source_sha256"]),
                "--headers-sha256",
                str(b_binding["headers_sha256"]),
                "--gen-params-sha256",
                str(b_binding["gen_params_sha256"]),
                "--abi-sha256",
                str(b_binding["abi_sha256"]),
                "--sku",
                str(b_binding["sku"]),
                "--toolchain",
                str(b_binding["toolchain"]),
                "--numeric-layout-policy",
                str(b_binding["numeric_layout_policy"]),
                "--instrumentation-flag=--cce-enable-sanitizer",
                "--instrumentation-flag=-lineinfo",
                "--case-id",
                str(b_binding["case_id"]),
                "--worker-id",
                str(b_binding["worker_id"]),
                "--run-id",
                str(b_binding["run_id"]),
                "--sanitizer-bin",
                str(san_bin),
                "--log-dir",
                str(tmp_path / "san_logs"),
                "--report-out",
                str(out_path),
                "--json",
                "--",
                sys.executable,
                "-c",
                harness_loader,
                str(san_elf),
            ]
        )
        assert rc_san == ExitCode.OK
        capsys.readouterr()

    # Verify Direct-ELF bundle with BOTH memcheck + synccheck reports and frozen check list -> PASS!
    rc_v = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(bundle),
            "--sanitizer-report",
            str(report_mem),
            "--sanitizer-report",
            str(report_sync),
            "--require-sanitizer-check",
            f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
            "--require-sanitizer-check",
            f"{b_binding['variant']}:probe:mssanitizer:synccheck:{b_binding['case_id']}",
            "--json",
        ]
    )
    assert rc_v == ExitCode.OK
    v_payload = json.loads(capsys.readouterr().out)["payload"]
    assert v_payload["sanitizer_verdict"] == "pass"
    assert "sanitizer" in v_payload["requested_scope"]
    assert "sanitizer" in v_payload["achieved_scope"]
    assert len(v_payload["sanitizer_gate"]["evaluated_checks"]) == 2
    assert all(ev["reparsed_in_place"] and ev["identity_verified"] for ev in v_payload["sanitizer_gate"]["evaluated_checks"])

    # Missing one frozen required check -> UNCOLLECTED and "sanitizer" NOT in achieved_scope!
    rc_missing = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(bundle),
            "--sanitizer-report",
            str(report_mem),
            "--require-sanitizer-check",
            f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
            "--require-sanitizer-check",
            f"{b_binding['variant']}:probe:mssanitizer:synccheck:{b_binding['case_id']}",
            "--json",
        ]
    )
    assert rc_missing == ExitCode.DOMAIN_GATE_3
    miss_payload = json.loads(capsys.readouterr().out)["payload"]
    assert miss_payload["sanitizer_verdict"] == "uncollected"
    assert "sanitizer" in miss_payload["requested_scope"]
    assert "sanitizer" not in miss_payload["achieved_scope"]

    # Universal-bench happy path with repeatable --sanitizer-report (npu-check backend!)
    ub_path, ub_binding = _make_universal_receipt(tmp_path)
    npu_log = (
        "[npu-check] Start memcheck on kernel k_fused_norm\n"
        "[npu-check] Finish memcheck on kernel k_fused_norm. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    ub_rep, _ = _write_canonical_report(
        tmp_path,
        "ub_npu_ok",
        raw_log_text=npu_log,
        identity=_ub_identity(ub_binding),
        backend="npu-check",
        tool="memcheck",
        execution_mode="standalone_binary",
        target_kernel="k_fused_norm",
        expected_calls=1,
    )
    rc_ub = main(
        [
            "kernel",
            "verify",
            "--universal-bench",
            str(ub_path),
            "--sanitizer-report",
            str(ub_rep),
            "--require-sanitizer-check",
            f"{ub_binding['variant']}:k_fused_norm:npu-check:memcheck:{ub_binding['case_id']}",
            "--json",
        ]
    )
    assert rc_ub == ExitCode.OK
    ub_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ub_payload["promotion_verdict"] == "pass"
    assert ub_payload["sanitizer_verdict"] == "pass"
    assert "sanitizer" in ub_payload["requested_scope"]
    assert "sanitizer" in ub_payload["achieved_scope"]


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("mut_name", "overrides"),
    [
        ("different_source_sha", {"source_sha256": digest(b"different-source")}),
        ("different_headers_sha", {"headers_sha256": digest(b"different-headers")}),
        ("different_gen_params_sha", {"gen_params_sha256": digest(b"different-gen-params")}),
        ("different_abi_sha", {"abi_sha256": digest(b"different-abi")}),
        ("different_release_artifact_sha", {"release_artifact_sha256": digest(b"different-release-elf")}),
        ("different_sku", {"sku": "Ascend910_9382"}),
        ("non_canonical_alias_sku", {"sku": "A5"}),
        ("different_toolchain", {"toolchain": "bisheng-8.5.0"}),
        ("different_numeric_layout_policy", {"numeric_layout_policy": "fp16_nz_approx"}),
        ("disallowed_instrumentation_flag", {"instrumentation_delta": ["--cce-enable-sanitizer", "-O3"]}),
        ("different_run_id", {"run_id": "stale-run-99"}),
        ("different_worker_id", {"worker_id": "different-worker"}),
        ("different_case_id", {"case_id": "different-case"}),
        ("missing_headers_sha", {"headers_sha256": None}),
        ("undeclared_binary_delta_empty_instrumentation", {"instrumentation_delta": []}),
    ],
)
def test_veto_same_name_different_artifact_rejected_on_both_surfaces(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    mut_name: str,
    overrides: dict[str, object],
) -> None:
    # 1. Direct-ELF --bundle rejects same kernel name with mutated cross-image identity!
    bundle, b_binding = _make_bundle_with_binding(tmp_path, name=f"b_{mut_name}")
    b_rep, _ = _write_canonical_report(
        tmp_path,
        f"rep_b_{mut_name}",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding, **overrides),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    rc_b = main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(b_rep), "--json"])
    assert rc_b == ExitCode.DOMAIN_GATE_3
    bp = json.loads(capsys.readouterr().out)["payload"]
    assert bp["sanitizer_verdict"] == "attribution_unknown"
    assert "sanitizer" in bp["requested_scope"] and "sanitizer" not in bp["achieved_scope"]

    # 2. --universal-bench rejects same kernel name with mutated cross-image identity!
    ub_path, ub_binding = _make_universal_receipt(tmp_path, name=f"ub_{mut_name}.json")
    ub_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n"
        "[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n"
    )
    ub_rep, _ = _write_canonical_report(
        tmp_path,
        f"rep_u_{mut_name}",
        raw_log_text=ub_log,
        identity=_ub_identity(ub_binding, **overrides),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    rc_u = main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(ub_rep), "--json"])
    assert rc_u == ExitCode.DOMAIN_GATE_3
    up = json.loads(capsys.readouterr().out)["payload"]
    assert up["sanitizer_verdict"] == "attribution_unknown"
    assert up["promotion_verdict"] != "pass"
    assert "sanitizer" in up["requested_scope"] and "sanitizer" not in up["achieved_scope"]


@pytest.mark.tier0
def test_veto_truncated_log_zero_hits_rc0_hazard_and_tool_unavailable(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    bundle, b_binding = _make_bundle_with_binding(tmp_path)
    ub_path, ub_binding = _make_universal_receipt(tmp_path)

    # 1. Truncated log (dangling Start, no Finish) rejected EVEN WITH forged passed=True in JSON!
    trunc_rep, _ = _write_canonical_report(
        tmp_path,
        "truncated",
        raw_log_text="[mssanitizer] Start memcheck sanitizer on kernel probe\n",
        identity=_bundle_identity(b_binding),
        forged_passed=True,
        forged_verdict="pass",
        forged_hits=1,
    )
    assert main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(trunc_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_trunc = json.loads(capsys.readouterr().out)["payload"]
    assert p_trunc["sanitizer_verdict"] in ("uncollected", "fail")
    assert "sanitizer" not in p_trunc["achieved_scope"]

    # 2. Post-run truncated/tampered raw log file (SHA mismatch) rejected -> FAIL!
    tamper_rep, _ = _write_canonical_report(
        tmp_path,
        "tampered_sha",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        corrupt_log_sha=True,
    )
    assert main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(tamper_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_tamper = json.loads(capsys.readouterr().out)["payload"]
    assert p_tamper["sanitizer_verdict"] == "fail"
    assert any("raw_log_sha256_mismatch" in f for f in p_tamper["sanitizer_gate"]["failures"])

    # 3. Zero hits (CPU no-op) rejected EVEN WITH forged passed=True, verified_kernel_hits=1!
    zero_rep, _ = _write_canonical_report(
        tmp_path,
        "zero_hits",
        raw_log_text="hello cpu noop\ndirect-elf kernel=probe calls=1\n",
        identity=_bundle_identity(b_binding),
        forged_passed=True,
        forged_hits=1,
    )
    assert main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(zero_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_zero = json.loads(capsys.readouterr().out)["payload"]
    assert p_zero["sanitizer_verdict"] == "fail"

    # 4. rc=0 with OOB error message rejected EVEN WITH forged passed=True, error_count=0!
    rc0_oob_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in k_fused_norm\n"
        "[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n"
    )
    rc0_oob_rep, _ = _write_canonical_report(
        tmp_path,
        "rc0_oob",
        raw_log_text=rc0_oob_log,
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
        exit_code=0,
        forged_passed=True,
        forged_errors=0,
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(rc0_oob_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_oob = json.loads(capsys.readouterr().out)["payload"]
    assert p_oob["sanitizer_verdict"] == "fail"
    assert p_oob["promotion_verdict"] == "fail"

    # 5. TOOL_UNAVAILABLE preserved (zero silent fallback) and --require-sanitizer without reports -> UNCOLLECTED!
    unavail_rep, _ = _write_canonical_report(
        tmp_path,
        "tool_unavail",
        raw_log_text="",
        identity=_ub_identity(ub_binding),
        backend="npu-check",
        execution_mode="python_script",
        target_kernel="k_fused_norm",
        exit_code=None,
        forged_passed=True,
        omit_raw_log=True,
        failure_reasons=["tool_unavailable:npu-check"],
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(unavail_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_unavail = json.loads(capsys.readouterr().out)["payload"]
    assert p_unavail["sanitizer_verdict"] == "tool_unavailable"
    assert "sanitizer" not in p_unavail["achieved_scope"]

    assert main(["kernel", "verify", "--bundle", str(bundle), "--require-sanitizer", "--json"]) == ExitCode.DOMAIN_GATE_3
    p_req = json.loads(capsys.readouterr().out)["payload"]
    assert p_req["sanitizer_verdict"] == "uncollected"
    assert "sanitizer" in p_req["requested_scope"] and "sanitizer" not in p_req["achieved_scope"]

    # 6. Cross-report identity drift (memcheck vs synccheck disagree on source_sha256) rejected!
    ub_drift, ub_drift_binding = _make_universal_receipt(
        tmp_path, name="ub_drift.json", source_sha256=digest(b"build-A")
    )
    r_mem, _ = _write_canonical_report(
        tmp_path,
        "drift_mem",
        raw_log_text="[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n",
        identity=_ub_identity(ub_drift_binding, source_sha256=digest(b"build-A")),
        tool="memcheck",
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    r_sync, _ = _write_canonical_report(
        tmp_path,
        "drift_sync",
        raw_log_text="[mssanitizer] Start synccheck sanitizer on kernel k_fused_norm\n[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n",
        identity=_ub_identity(ub_drift_binding, source_sha256=digest(b"build-B")),
        tool="synccheck",
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    assert main(
        ["kernel", "verify", "--universal-bench", str(ub_drift), "--sanitizer-report", str(r_mem), "--sanitizer-report", str(r_sync), "--json"]
    ) == ExitCode.DOMAIN_GATE_3
    p_drift = json.loads(capsys.readouterr().out)["payload"]
    assert p_drift["sanitizer_verdict"] == "attribution_unknown"
    assert any("cross_report_identity_drift" in f for f in p_drift["sanitizer_gate"]["failures"])

    # 7. Finding 3: Missing release-side binding anchors MUST fail closed (ATTRIBUTION_UNKNOWN) on BOTH surfaces!
    bundle_no_bind = build_bundle_case().write(tmp_path / "bundle_no_bind")
    b_clean_rep, _ = _write_canonical_report(
        tmp_path,
        "b_no_bind_rep",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    assert main(["kernel", "verify", "--bundle", str(bundle_no_bind), "--sanitizer-report", str(b_clean_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_b_nobind = json.loads(capsys.readouterr().out)["payload"]
    assert p_b_nobind["sanitizer_verdict"] == "attribution_unknown"
    assert any("missing_expected_binding_field:sku" in f for f in p_b_nobind["sanitizer_gate"]["failures"])

    ub_no_bind = tmp_path / "ub_no_bind.json"
    ub_nb_doc = json.loads(ub_path.read_text(encoding="utf-8"))
    ub_nb_doc.pop("sanitizer_binding", None)
    ub_no_bind.write_text(json.dumps(ub_nb_doc), encoding="utf-8")
    u_clean_rep, _ = _write_canonical_report(
        tmp_path,
        "u_no_bind_rep",
        raw_log_text="[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n",
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_no_bind), "--sanitizer-report", str(u_clean_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_u_nobind = json.loads(capsys.readouterr().out)["payload"]
    assert p_u_nobind["sanitizer_verdict"] == "attribution_unknown"
    assert any("missing_expected_binding_field:abi_sha256" in f for f in p_u_nobind["sanitizer_gate"]["failures"])

    # 8. Finding 1: Truncated capture report (output_truncated=True) stays UNCOLLECTED through kernel verify!
    trunc_cap_rep, _ = _write_canonical_report(
        tmp_path,
        "trunc_cap_bundle",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
        output_truncated=True,
        forged_passed=True,
        forged_verdict="pass",
    )
    assert main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(trunc_cap_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_tcap = json.loads(capsys.readouterr().out)["payload"]
    assert p_tcap["sanitizer_verdict"] == "uncollected"
    assert "sanitizer" not in p_tcap["achieved_scope"]

    # 9. Finding 2: Mid-line truncated non-strict mssanitizer & npu-check logs rejected through kernel verify!
    mid_trunc_ms, _ = _write_canonical_report(
        tmp_path,
        "mid_trunc_ms",
        raw_log_text=(
            "[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n"
            "[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n"
            "[mssanitizer] Start memcheck sanit\n"
        ),
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(mid_trunc_ms), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_mid_ms = json.loads(capsys.readouterr().out)["payload"]
    assert p_mid_ms["sanitizer_verdict"] == "uncollected"

    mid_trunc_npu, _ = _write_canonical_report(
        tmp_path,
        "mid_trunc_npu",
        raw_log_text=(
            "[npu-check] Start memcheck on kernel k_fused_norm\n"
            "[npu-check] Finish memcheck on kernel k_fused_norm. 0 errors detected.\n"
            "[npu-check] Device sync compl\n"
        ),
        identity=_ub_identity(ub_binding),
        backend="npu-check",
        execution_mode="standalone_binary",
        target_kernel="k_fused_norm",
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(mid_trunc_npu), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_mid_npu = json.loads(capsys.readouterr().out)["payload"]
    assert p_mid_npu["sanitizer_verdict"] == "uncollected"

    # 10. Finding 4: target_kernel != identity.entry rejected through kernel verify!
    tgt_mismatch_rep, _ = _write_canonical_report(
        tmp_path,
        "tgt_mismatch",
        raw_log_text="[mssanitizer] Start memcheck sanitizer on kernel other_kernel\n[mssanitizer] Sanitizer finished on kernel other_kernel. No error detected.\n",
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="other_kernel",
    )
    assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(tgt_mismatch_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_tmm = json.loads(capsys.readouterr().out)["payload"]
    assert p_tmm["sanitizer_verdict"] == "attribution_unknown"
    assert any("target_kernel_entry_mismatch" in f for f in p_tmm["sanitizer_gate"]["failures"])

    # 11. Finding 5: npu-check + racecheck and npu-check + python_script rejected as TOOL_UNAVAILABLE!
    npu_clean_log = (
        "[npu-check] Start memcheck on kernel k_fused_norm\n"
        "[npu-check] Finish memcheck on kernel k_fused_norm. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    for bad_tag, bad_tool, bad_mode in (
        ("npu_race_ub", "racecheck", "standalone_binary"),
        ("npu_py_ub", "memcheck", "python_script"),
    ):
        bad_rep, _ = _write_canonical_report(
            tmp_path,
            bad_tag,
            raw_log_text=npu_clean_log,
            identity=_ub_identity(ub_binding),
            backend="npu-check",
            tool=bad_tool,
            execution_mode=bad_mode,
            target_kernel="k_fused_norm",
        )
        assert main(["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(bad_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
        p_bad_npu = json.loads(capsys.readouterr().out)["payload"]
        assert p_bad_npu["sanitizer_verdict"] == "tool_unavailable"

    # 12. Missing raw_log_sha256 (attempt to bypass SHA tamper check) -> REJECTED!
    no_sha_rep, _ = _write_canonical_report(
        tmp_path,
        "missing_sha",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
    )
    no_sha_doc = json.loads(no_sha_rep.read_text(encoding="utf-8"))
    no_sha_doc["raw_log_sha256"] = None
    no_sha_rep.write_text(json.dumps(no_sha_doc), encoding="utf-8")
    assert main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(no_sha_rep), "--json"]) == ExitCode.DOMAIN_GATE_3
    p_nosha = json.loads(capsys.readouterr().out)["payload"]
    assert p_nosha["sanitizer_verdict"] == "attribution_unknown"
    assert any("missing_raw_log_sha256" in f for f in p_nosha["sanitizer_gate"]["failures"])

    # 8. Rerun-masking attempt (failing report + passing report for the SAME check key) -> FAIL!
    dup_fail, _ = _write_canonical_report(
        tmp_path,
        "dup_fail",
        raw_log_text=rc0_oob_log,
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    dup_pass, _ = _write_canonical_report(
        tmp_path,
        "dup_pass",
        raw_log_text="[mssanitizer] Start memcheck sanitizer on kernel k_fused_norm\n[mssanitizer] Sanitizer finished on kernel k_fused_norm. No error detected.\n",
        identity=_ub_identity(ub_binding),
        execution_mode="python_script",
        target_kernel="k_fused_norm",
    )
    assert main(
        ["kernel", "verify", "--universal-bench", str(ub_path), "--sanitizer-report", str(dup_fail), "--sanitizer-report", str(dup_pass), "--json"]
    ) == ExitCode.DOMAIN_GATE_3
    p_dup = json.loads(capsys.readouterr().out)["payload"]
    assert p_dup["sanitizer_verdict"] == "fail"
    assert any("duplicate_sanitizer_report_for_check" in f for f in p_dup["sanitizer_gate"]["failures"])


@pytest.mark.tier0
def test_hard_cut_zero_shims_and_zero_code_residue(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    bundle, _ = _make_bundle_with_binding(tmp_path)

    # 1. Deleted commands and 5 legacy flags MUST fail with USAGE_ERROR (zero shims / proxies).
    for legacy_argv in (
        ["kernel", "diagnose", "--json"],
        ["kernel", "sanitize", "--json"],
        ["kernel", "verify", "--bundle", str(bundle), "--sanitizer-log", "a.log", "--json"],
        ["kernel", "verify", "--bundle", str(bundle), "--sanitizer-tool", "memcheck", "--json"],
        ["kernel", "verify", "--bundle", str(bundle), "--sanitizer-target", "probe", "--json"],
        ["kernel", "verify", "--bundle", str(bundle), "--sanitizer-calls", "1", "--json"],
        ["kernel", "verify", "--bundle", str(bundle), "--sanitizer-rc", "0", "--json"],
    ):
        assert main(legacy_argv) == ExitCode.USAGE_ERROR
        capsys.readouterr()

    # 2. Deleted modules must not exist on disk.
    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / "mindie_agent" / "kernel" / "diagnostics.py").exists()
    assert not (repo_root / "mindie_agent" / "kernel" / "target_kit" / "sanitizer_runner.py").exists()

    # 3. Zero residue of deleted modules/commands/flags in production code and Slice 01 test suites.
    residue_re = re.compile(
        r"kernel\.diagnostics|sanitizer_runner|diagnose_kernel_artifacts|run_sanitizer_cli|"
        r"SanitizerInput|--sanitizer-(?:log|tool|target|calls|rc)\b"
    )
    this_file = Path(__file__).resolve()
    scan_roots = [
        repo_root / "mindie_agent",
        repo_root / "tests" / "core",
        repo_root / "tests" / "debugger",
        repo_root / "tests" / "kernel",
        repo_root / "tests" / "cli",
        repo_root / "tests" / "integrations",
    ]
    hits: list[str] = []
    for scan_root in scan_roots:
        if not scan_root.exists():
            continue
        for py_file in sorted(scan_root.rglob("*.py")):
            if py_file.resolve() == this_file:
                continue
            rel = py_file.relative_to(repo_root)
            if str(rel).startswith("mindie_agent/_guides/"):
                continue
            text = py_file.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if residue_re.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()}")
    assert hits == [], "Unexpected legacy Slice 01 residue found:\n" + "\n".join(hits)


def _make_two_entry_bundle(tmp_path: Path, name: str = "two_entry") -> tuple[Path, dict[str, object]]:
    """Build a valid 2-entry / 2-worker Direct-ELF bundle where entry_a != entry_b in artifact, ABI, and worker."""
    from mindie_agent.contracts.kernel import (
        BuildArtifact,
        BuildMode,
        BuildPurpose,
        CapturedTask,
        DeviceLoad,
        Dispatch,
        DispatchLog,
        ExpectedInvocation,
        FieldKind,
        InvocationKey,
        LoadLog,
        Parameter,
        ParameterABI,
        Role,
        TraceSource,
        Worker,
    )

    source_sha = digest(b"two-entry-source")
    abi_a = ParameterABI(
        (
            Parameter("in_a", FieldKind.POINTER, 0, 8, 8),
            Parameter("out_a", FieldKind.POINTER, 8, 8, 8),
            Parameter("n_a", FieldKind.UNSIGNED, 16, 8, 8),
        ),
        24,
        8,
    )
    abi_b = ParameterABI(
        (
            Parameter("in_b", FieldKind.POINTER, 0, 8, 8),
            Parameter("out_b", FieldKind.POINTER, 8, 8, 8),
            Parameter("n_b", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("scale_b", FieldKind.UNSIGNED, 24, 8, 8),
        ),
        32,
        8,
    )
    assert abi_a.digest != abi_b.digest

    import struct

    def _elf_for_params(tag: int, metadata: tuple[str, ...], n_params: int) -> bytes:
        desc = struct.pack("<HHIII", 0x10, 12, n_params, n_params * 8, 0)
        for i in range(n_params):
            desc += struct.pack("<HHIIIIHHIIII", 0x11, 36, 0, i, i * 8, 8, 8, 2 if i < 2 else 1, 0, 0, 0, 0)
        start = 64 + 56
        content = bytearray(start)
        sections = [bytes(64)]
        names = bytearray(b"\0")
        for label, data, kind, flags in [
            (".text", struct.pack("<Q", tag), 1, 6),
            *((m, desc, 7, 0) for m in metadata),
            (".shstrtab", None, 3, 0),
        ]:
            index = len(names)
            names.extend(label.encode() + b"\0")
            data = names if data is None else data
            sections.append(struct.pack("<IIQQQQIIQQ", index, kind, flags, 0, len(content), len(data), 0, 0, 1, 0))
            content.extend(data)
        content.extend(bytes(-len(content) % 8))
        struct.pack_into(
            "<16sHHIQQQIHHHHHH",
            content,
            0,
            b"\x7fELF\2\1\1",
            2,
            0x1029,
            1,
            0,
            64,
            len(content),
            0,
            64,
            56,
            1,
            64,
            len(sections),
            len(sections) - 1,
        )
        struct.pack_into("<IIQQQQQQ", content, 64, 1, 5, start, 0, 0, 8, 8, 8)
        return bytes(content) + b"".join(sections)

    elf_a = _elf_for_params(31, (".ascend.meta.entry_a_mix_aic", ".ascend.meta.entry_a_mix_aiv"), 3)
    elf_b = _elf_for_params(47, (".ascend.meta.entry_b_mix_aic", ".ascend.meta.entry_b_mix_aiv"), 4)
    art_a = BuildArtifact(
        digest(b"build-entry-a"),
        digest(elf_a),
        ("entry_a",),
        abi_a,
        BuildMode.RELEASE,
        BuildPurpose.RELEASE,
        sku="Ascend950DT_9582",
    )
    art_b = BuildArtifact(
        digest(b"build-entry-b"),
        digest(elf_b),
        ("entry_b",),
        abi_b,
        BuildMode.RELEASE,
        BuildPurpose.RELEASE,
        sku="Ascend950DT_9582",
    )
    san_art_a = BuildArtifact(
        digest(b"build-san-entry-a"),
        digest(b"san-elf-entry-a"),
        ("entry_a",),
        abi_a,
        BuildMode.SANITIZER,
        BuildPurpose.SANITIZER,
        sku="Ascend950DT_9582",
        purpose_flags=("--cce-enable-sanitizer", "-lineinfo"),
    )
    san_art_b = BuildArtifact(
        digest(b"build-san-entry-b"),
        digest(b"san-elf-entry-b"),
        ("entry_b",),
        abi_b,
        BuildMode.SANITIZER,
        BuildPurpose.SANITIZER,
        sku="Ascend950DT_9582",
        purpose_flags=("--cce-enable-sanitizer", "-lineinfo"),
    )

    worker_a = Worker("run-auth-1", "replica-a", "worker-a", 1, "ctx-a", 0)
    worker_b = Worker("run-auth-1", "replica-b", "worker-b", 2, "ctx-b", 1)

    key_a = InvocationKey(worker_a, Role.MAIN, "decode", 96, 1, 0, "entry_a", 1, 0)
    key_b = InvocationKey(worker_b, Role.MAIN, "decode", 96, 2, 0, "entry_b", 2, 0)
    plan = DevicePlan(
        source_sha,
        (
            ExpectedInvocation(key_a, art_a.build_key, "entry_a"),
            ExpectedInvocation(key_b, art_b.build_key, "entry_b"),
        ),
    )
    manifest = BuildManifest(source_sha, (art_a, art_b))
    san_manifest = BuildManifest(source_sha, (san_art_a, san_art_b))
    loads = LoadLog(
        (
            DeviceLoad(worker_a, "entry_a", art_a.artifact_sha256, abi_a.digest, 1, 1, 0, 0, 10_000, 19_000),
            DeviceLoad(worker_b, "entry_b", art_b.artifact_sha256, abi_b.digest, 2, 2, 0, 0, 20_000, 29_000),
        )
    )
    csv_a = (
        b"Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        b"1,7,3,entry_a,MIX_AIC,11.023,1.125,21\n"
    )
    csv_b = (
        b"Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        b"2,8,4,entry_b,MIX_AIC,21.023,1.125,22\n"
    )
    dispatch_log = DispatchLog(
        (
            CapturedTask(worker_a, 1, 21, 0, 1, 1, 3, 7),
            CapturedTask(worker_b, 2, 22, 0, 2, 2, 4, 8),
        ),
        (
            Dispatch(key_a, 1, 1, 3, 7, 11_000, 13_000),
            Dispatch(key_b, 2, 2, 4, 8, 21_000, 23_000),
        ),
        (
            TraceSource(worker_a, digest(csv_a)),
            TraceSource(worker_b, digest(csv_b)),
        ),
    )

    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_bytes(KERNEL_CODEC.dumps(plan))
    (folder / "build.json").write_bytes(KERNEL_CODEC.dumps(manifest))
    (folder / "sanitizer_build.json").write_bytes(KERNEL_CODEC.dumps(san_manifest))
    (folder / "loads.json").write_bytes(KERNEL_CODEC.dumps(loads))
    (folder / "dispatch.json").write_bytes(KERNEL_CODEC.dumps(dispatch_log))
    (folder / "entry_a.elf").write_bytes(elf_a)
    (folder / "entry_b.elf").write_bytes(elf_b)
    (folder / "op_summary_a.csv").write_bytes(csv_a)
    (folder / "op_summary_b.csv").write_bytes(csv_b)

    meta: dict[str, object] = {
        "source_sha256": source_sha,
        "headers_sha256": digest(b"two-entry-hdrs"),
        "gen_params_sha256": digest(b"two-entry-gen"),
        "sku": "Ascend950DT_9582",
        "toolchain": "bisheng-9.3.0",
        "numeric_layout_policy": "fp16_nd_exact",
        "run_id": "run-auth-1",
        "worker_a": "worker-a",
        "worker_b": "worker-b",
        "art_a": art_a.artifact_sha256,
        "art_b": art_b.artifact_sha256,
        "abi_a": abi_a.digest,
        "abi_b": abi_b.digest,
        "san_a": san_art_a.artifact_sha256,
        "san_b": san_art_b.artifact_sha256,
        "case_id": "case_multi",
        "variant": "v1_release",
    }
    return folder, meta


@pytest.mark.tier0
def test_r10_sidecar_cannot_widen_run_or_worker_and_vetoes_cross_entry_pairing(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R10: sidecar may ONLY narrow (intersect) run/worker; entry A can NEVER pair with entry B's artifact/ABI/worker."""
    folder, meta = _make_two_entry_bundle(tmp_path, "r10_bundle")
    base_binding = {
        "source_sha256": meta["source_sha256"],
        "headers_sha256": meta["headers_sha256"],
        "gen_params_sha256": meta["gen_params_sha256"],
        "sku": meta["sku"],
        "toolchain": meta["toolchain"],
        "numeric_layout_policy": meta["numeric_layout_policy"],
        "case_id": meta["case_id"],
        "variant": meta["variant"],
        "expected_calls": 1,
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(base_binding, indent=2) + "\n", encoding="utf-8")

    def _entry_a_ident(**overrides: object) -> dict[str, object]:
        ident: dict[str, object] = {
            "variant": meta["variant"],
            "entry": "entry_a",
            "artifact_sha256": meta["san_a"],
            "release_artifact_sha256": meta["art_a"],
            "source_sha256": meta["source_sha256"],
            "headers_sha256": meta["headers_sha256"],
            "gen_params_sha256": meta["gen_params_sha256"],
            "abi_sha256": meta["abi_a"],
            "sku": meta["sku"],
            "toolchain": meta["toolchain"],
            "numeric_layout_policy": meta["numeric_layout_policy"],
            "instrumentation_delta": ["--cce-enable-sanitizer", "-lineinfo"],
            "case_id": meta["case_id"],
            "worker_id": meta["worker_a"],
            "run_id": meta["run_id"],
        }
        ident.update(overrides)
        return ident

    check_a = f"{meta['variant']}:entry_a:mssanitizer:memcheck:{meta['case_id']}"

    # 1. Exact bound tuple for entry_a (verified via sanitizer_build.json) PASSES!
    rep_ok, _ = _write_canonical_report(
        tmp_path,
        "r10_ok_a",
        raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
        identity=_entry_a_ident(),
        execution_mode="direct_elf",
        target_kernel="entry_a",
    )
    rc_ok = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(rep_ok),
            "--require-sanitizer-check",
            check_a,
            "--json",
        ]
    )
    assert rc_ok == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["payload"]["sanitizer_verdict"] == "pass"

    # 2. Cross-entry pairing vetoes: entry_a paired with entry_b's release/ABI/worker/sanitizer artifact -> REJECTED!
    for tag, bad_overrides in (
        ("cross_release_and_abi", {"release_artifact_sha256": meta["art_b"], "abi_sha256": meta["abi_b"]}),
        ("cross_abi_only", {"abi_sha256": meta["abi_b"]}),
        ("cross_worker", {"worker_id": meta["worker_b"]}),
        ("cross_san_artifact", {"artifact_sha256": meta["san_b"]}),
    ):
        bad_rep, _ = _write_canonical_report(
            tmp_path,
            f"r10_{tag}",
            raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
            identity=_entry_a_ident(**bad_overrides),
            execution_mode="direct_elf",
            target_kernel="entry_a",
        )
        rc_cross = main(
            [
                "kernel",
                "verify",
                "--bundle",
                str(folder),
                "--sanitizer-report",
                str(bad_rep),
                "--require-sanitizer-check",
                check_a,
                "--json",
            ]
        )
        assert rc_cross == ExitCode.DOMAIN_GATE_3, f"expected cross-entry veto for {tag}"
        p_cross = json.loads(capsys.readouterr().out)["payload"]
        assert p_cross["sanitizer_verdict"] == "attribution_unknown"

    # 3. Sidecar attempting global manifest-wide release_artifact_sha256=art_b & abi_sha256=abi_b
    #    MUST NEVER let entry_a pass with entry_b's artifact/ABI!
    poison_binding = {
        **base_binding,
        "release_artifact_sha256": meta["art_b"],
        "abi_sha256": meta["abi_b"],
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(poison_binding, indent=2) + "\n", encoding="utf-8")
    spoof_a_with_b, _ = _write_canonical_report(
        tmp_path,
        "r10_spoof_global_b",
        raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
        identity=_entry_a_ident(release_artifact_sha256=meta["art_b"], abi_sha256=meta["abi_b"], artifact_sha256=meta["san_b"]),
        execution_mode="direct_elf",
        target_kernel="entry_a",
    )
    rc_poison = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(spoof_a_with_b),
            "--require-sanitizer-check",
            check_a,
            "--json",
        ]
    )
    assert rc_poison == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["sanitizer_verdict"] == "attribution_unknown"

    # 4. Sidecar widening allowed_run_ids / allowed_worker_ids MUST NEVER admit stale run or stale worker!
    widen_binding = {
        **base_binding,
        "allowed_run_ids": ["run-auth-1", "stale-run-999"],
        "allowed_worker_ids": ["worker-a", "stale-worker-999"],
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(widen_binding, indent=2) + "\n", encoding="utf-8")
    for tag, bad_overrides in (
        ("stale_run_widened", {"run_id": "stale-run-999"}),
        ("stale_worker_widened", {"worker_id": "stale-worker-999"}),
    ):
        stale_rep, _ = _write_canonical_report(
            tmp_path,
            f"r10_{tag}",
            raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
            identity=_entry_a_ident(**bad_overrides),
            execution_mode="direct_elf",
            target_kernel="entry_a",
        )
        rc_widen = main(
            [
                "kernel",
                "verify",
                "--bundle",
                str(folder),
                "--sanitizer-report",
                str(stale_rep),
                "--require-sanitizer-check",
                check_a,
                "--json",
            ]
        )
        assert rc_widen == ExitCode.DOMAIN_GATE_3, f"sidecar widening must be vetoed for {tag}"
        p_widen = json.loads(capsys.readouterr().out)["payload"]
        assert p_widen["sanitizer_verdict"] == "attribution_unknown"

    # 5. Sidecar overriding run_id to a completely disjoint stale run MUST reject even a report matching that stale run!
    override_binding = {**base_binding, "run_id": "stale-run-override"}
    (folder / "sanitizer_binding.json").write_text(json.dumps(override_binding, indent=2) + "\n", encoding="utf-8")
    override_rep, _ = _write_canonical_report(
        tmp_path,
        "r10_override_run",
        raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
        identity=_entry_a_ident(run_id="stale-run-override"),
        execution_mode="direct_elf",
        target_kernel="entry_a",
    )
    rc_ov = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(override_rep),
            "--require-sanitizer-check",
            check_a,
            "--json",
        ]
    )
    assert rc_ov == ExitCode.DOMAIN_GATE_3
    p_ov = json.loads(capsys.readouterr().out)["payload"]
    assert p_ov["sanitizer_verdict"] == "attribution_unknown"
    assert any("sidecar_run_id_outside_plan" in f for f in p_ov["sanitizer_gate"]["failures"])

    # 6. Without sanitizer_build.json, sidecar allowed_sanitizer_artifact_sha256s=[san_a, san_b] MUST NEVER
    #    cross-multiply onto entry_a or admit untrusted sidecar SHAs!
    folder_no_san, info_no_san = _make_two_entry_bundle(tmp_path, "r10_no_san_build")
    (folder_no_san / "sanitizer_build.json").unlink()
    sidecar_cross = {
        "source_sha256": info_no_san["source_sha256"],
        "headers_sha256": info_no_san["headers_sha256"],
        "gen_params_sha256": info_no_san["gen_params_sha256"],
        "sku": "Ascend950DT_9582",
        "toolchain": "bisheng-9.3.0",
        "numeric_layout_policy": "fp16_nd_exact",
        "case_id": info_no_san["case_id"],
        "variant": info_no_san["variant"],
        "expected_calls": 1,
        "allowed_sanitizer_artifact_sha256s": [info_no_san["san_a"], info_no_san["san_b"]],
        "authorized_instrumentation_delta": ["--cce-enable-sanitizer", "-lineinfo"],
    }
    (folder_no_san / "sanitizer_binding.json").write_text(json.dumps(sidecar_cross, indent=2) + "\n", encoding="utf-8")
    for tag_ns, san_sha_choice in (("cross_san_b", info_no_san["san_b"]), ("own_san_a", info_no_san["san_a"])):
        ns_rep, _ = _write_canonical_report(
            tmp_path,
            f"r10_nosan_{tag_ns}",
            raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
            identity=_entry_a_ident(artifact_sha256=san_sha_choice),
            execution_mode="direct_elf",
            target_kernel="entry_a",
        )
        rc_ns = main(
            [
                "kernel",
                "verify",
                "--bundle",
                str(folder_no_san),
                "--sanitizer-report",
                str(ns_rep),
                "--require-sanitizer-check",
                check_a,
                "--json",
            ]
        )
        assert rc_ns == ExitCode.DOMAIN_GATE_3, f"untrusted sidecar SHA must fail closed without BuildManifest ({tag_ns})"
        p_ns = json.loads(capsys.readouterr().out)["payload"]
        assert p_ns["sanitizer_verdict"] == "attribution_unknown"

    # 7. Universal-bench honors `entry_bindings` with verified sanitizer_build_manifest and vetoes mismatched worker/variant.
    ub_eb_path, ub_eb_binding = _make_universal_receipt(tmp_path, name="ub_entry_bindings.json")
    ub_eb_doc = json.loads(ub_eb_path.read_text(encoding="utf-8"))
    ub_eb_doc["sanitizer_binding"]["entry_bindings"] = [
        {
            "entry": "k_fused_norm",
            "variant": "v1_triton",
            "run_id": "ub-run-1",
            "worker_id": "worker-bound-only",
            "release_artifact_sha256": ub_eb_binding["release_artifact_sha256"],
            "abi_sha256": ub_eb_binding["abi_sha256"],
            "sanitizer_artifact_sha256": ub_eb_binding["sanitizer_artifact_sha256"],
            "authorized_instrumentation_delta": ["--cce-enable-sanitizer"],
        }
    ]
    ub_eb_doc["sanitizer_binding"]["worker_id"] = "worker-bound-only"
    ub_eb_path.write_text(json.dumps(ub_eb_doc, indent=2) + "\n", encoding="utf-8")
    ub_eb_log = (
        "[npu-check] Start memcheck on kernel k_fused_norm\n"
        "[npu-check] Finish memcheck on kernel k_fused_norm. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    ub_eb_bad, _ = _write_canonical_report(
        tmp_path,
        "ub_eb_bad_worker",
        raw_log_text=ub_eb_log,
        identity=_ub_identity(ub_eb_binding, worker_id="worker-0"),
        backend="npu-check",
        tool="memcheck",
        execution_mode="standalone_binary",
        target_kernel="k_fused_norm",
    )
    rc_ub_bad = main(
        [
            "kernel",
            "verify",
            "--universal-bench",
            str(ub_eb_path),
            "--sanitizer-report",
            str(ub_eb_bad),
            "--require-sanitizer-check",
            "v1_triton:k_fused_norm:npu-check:memcheck:case_ub_0",
            "--json",
        ]
    )
    assert rc_ub_bad == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["sanitizer_verdict"] == "attribution_unknown"

    ub_eb_ok, _ = _write_canonical_report(
        tmp_path,
        "ub_eb_good_worker",
        raw_log_text=ub_eb_log,
        identity=_ub_identity(ub_eb_binding, worker_id="worker-bound-only"),
        backend="npu-check",
        tool="memcheck",
        execution_mode="standalone_binary",
        target_kernel="k_fused_norm",
    )
    rc_ub_ok = main(
        [
            "kernel",
            "verify",
            "--universal-bench",
            str(ub_eb_path),
            "--sanitizer-report",
            str(ub_eb_ok),
            "--require-sanitizer-check",
            "v1_triton:k_fused_norm:npu-check:memcheck:case_ub_0",
            "--json",
        ]
    )
    assert rc_ub_ok == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["payload"]["sanitizer_verdict"] == "pass"


@pytest.mark.tier0
def test_r11_unfrozen_required_checks_and_inferred_expected_calls_veto(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R11: NEVER infer required_checks or expected_calls from submitted reports; missing check -> UNCOLLECTED."""
    bundle, b_binding = _make_bundle_with_binding(tmp_path, "r11_bundle")
    clean_mem, _ = _write_canonical_report(
        tmp_path,
        "r11_mem",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
        expected_calls=1,
    )

    # 1. Clean memcheck report WITH --require-sanitizer but WITHOUT frozen required_checks -> UNCOLLECTED!
    rc_unfrozen = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(bundle),
            "--sanitizer-report",
            str(clean_mem),
            "--require-sanitizer",
            "--json",
        ]
    )
    assert rc_unfrozen == ExitCode.DOMAIN_GATE_3
    p_unf = json.loads(capsys.readouterr().out)["payload"]
    assert p_unf["sanitizer_verdict"] == "uncollected"
    assert "sanitizer" in p_unf["requested_scope"] and "sanitizer" not in p_unf["achieved_scope"]
    assert any("missing_frozen_required_sanitizer_checks" in f for f in p_unf["sanitizer_gate"]["failures"])

    # 2. Binding freezes [memcheck, synccheck] in plan; dropping synccheck report -> UNCOLLECTED!
    frozen_binding = dict(b_binding)
    frozen_binding["required_checks"] = [
        f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
        f"{b_binding['variant']}:probe:mssanitizer:synccheck:{b_binding['case_id']}",
    ]
    (bundle / "sanitizer_binding.json").write_text(json.dumps(frozen_binding, indent=2) + "\n", encoding="utf-8")
    rc_drop_sync = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(bundle),
            "--sanitizer-report",
            str(clean_mem),
            "--json",
        ]
    )
    assert rc_drop_sync == ExitCode.DOMAIN_GATE_3
    p_drop = json.loads(capsys.readouterr().out)["payload"]
    assert p_drop["sanitizer_verdict"] == "uncollected"
    assert len(p_drop["sanitizer_gate"]["missing_checks"]) == 1
    assert p_drop["sanitizer_gate"]["missing_checks"][0]["tool"] == "synccheck"

    # 3. Binding omits expected_calls (only report JSON claims expected_calls=1) -> UNCOLLECTED (never inferred)!
    no_calls_binding = dict(b_binding)
    no_calls_binding.pop("expected_calls", None)
    no_calls_binding["required_checks"] = [
        f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
    ]
    (bundle / "sanitizer_binding.json").write_text(json.dumps(no_calls_binding, indent=2) + "\n", encoding="utf-8")
    rc_no_calls = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(bundle),
            "--sanitizer-report",
            str(clean_mem),
            "--json",
        ]
    )
    assert rc_no_calls == ExitCode.DOMAIN_GATE_3
    p_nc = json.loads(capsys.readouterr().out)["payload"]
    assert p_nc["sanitizer_verdict"] == "uncollected"
    assert any("missing_expected_calls_for_direct_elf" in f for f in p_nc["sanitizer_gate"]["failures"])


@pytest.mark.tier0
def test_r12_instrumented_sanitizer_artifact_and_delta_mismatch_veto(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R12: verifier binds exact executed instrumented image SHA and authorized delta through build records."""
    bundle, b_binding = _make_bundle_with_binding(tmp_path, "r12_bundle")
    b_binding["authorized_instrumentation_delta"] = ["--cce-enable-sanitizer", "-g", "-lineinfo"]
    b_binding["required_checks"] = [
        f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
    ]
    (bundle / "sanitizer_binding.json").write_text(json.dumps(b_binding, indent=2) + "\n", encoding="utf-8")

    # 1. Wrong instrumented binary artifact_sha256 (even with matching release_artifact_sha256) -> REJECTED!
    wrong_san_rep, _ = _write_canonical_report(
        tmp_path,
        "r12_wrong_san_sha",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding, artifact_sha256=digest(b"unrelated-unverified-binary")),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    rc_ws = main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(wrong_san_rep), "--json"])
    assert rc_ws == ExitCode.DOMAIN_GATE_3
    p_ws = json.loads(capsys.readouterr().out)["payload"]
    assert p_ws["sanitizer_verdict"] == "attribution_unknown"
    assert any("sanitizer_artifact_sha256_mismatch" in f for f in p_ws["sanitizer_gate"]["failures"])

    # 2. Instrumentation delta deviating from build record's authorized_instrumentation_delta -> REJECTED!
    wrong_delta_rep, _ = _write_canonical_report(
        tmp_path,
        "r12_wrong_delta",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding, instrumentation_delta=["--cce-enable-sanitizer"]),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    rc_wd = main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(wrong_delta_rep), "--json"])
    assert rc_wd == ExitCode.DOMAIN_GATE_3
    p_wd = json.loads(capsys.readouterr().out)["payload"]
    assert p_wd["sanitizer_verdict"] == "attribution_unknown"
    assert any("instrumentation_delta_mismatch" in f for f in p_wd["sanitizer_gate"]["failures"])

    # 3. Missing verified sanitizer_build.json while report declares instrumentation_delta -> FAIL CLOSED
    #    even if sidecar sanitizer_binding.json lists sanitizer_artifact_sha256!
    (bundle / "sanitizer_build.json").unlink()
    good_rep, _ = _write_canonical_report(
        tmp_path,
        "r12_unbound",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    rc_ub = main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(good_rep), "--json"])
    assert rc_ub == ExitCode.DOMAIN_GATE_3
    p_ub = json.loads(capsys.readouterr().out)["payload"]
    assert p_ub["sanitizer_verdict"] == "attribution_unknown"
    assert any("missing_expected_binding_field:sanitizer_artifact_sha256" in f for f in p_ub["sanitizer_gate"]["failures"])

    # 4. sanitizer_build.json with empty purpose_flags=() MUST fail closed (never admit arbitrary instrumentation_delta)!
    bundle_empty_flags, empty_flags_binding = _make_bundle_with_binding(
        tmp_path, "r12_empty_purpose_flags", purpose_flags=()
    )
    empty_flags_binding["required_checks"] = [
        f"{empty_flags_binding['variant']}:probe:mssanitizer:memcheck:{empty_flags_binding['case_id']}",
    ]
    (bundle_empty_flags / "sanitizer_binding.json").write_text(
        json.dumps(empty_flags_binding, indent=2) + "\n", encoding="utf-8"
    )
    rep_ef, _ = _write_canonical_report(
        tmp_path,
        "r12_empty_flags_rep",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(empty_flags_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    rc_ef = main(["kernel", "verify", "--bundle", str(bundle_empty_flags), "--sanitizer-report", str(rep_ef), "--json"])
    assert rc_ef == ExitCode.USAGE_ERROR
    err_ef = json.loads(capsys.readouterr().out)
    assert "non-empty authorized purpose_flags" in err_ef["message"]


@pytest.mark.tier0
def test_r2_03_per_binding_expected_calls_enforced_before_reparse_and_conflicts_rejected(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R2-03: carry entry_bindings[].expected_calls onto BoundSanitizerEntryRecord; reject global=1 + binding=2."""
    from mindie_agent.contracts.kernel import Verdict
    from mindie_agent.contracts.sanitizer import SanitizerRequiredCheck
    from mindie_agent.integrations.kernel_bridge import (
        BoundSanitizerEntryRecord,
        ExpectedSanitizerBinding,
        verify_sanitizer_reports,
    )

    folder, meta = _make_two_entry_bundle(tmp_path, "r2_03_bundle")

    def _ident_a() -> dict[str, object]:
        return {
            "variant": meta["variant"],
            "entry": "entry_a",
            "artifact_sha256": meta["san_a"],
            "release_artifact_sha256": meta["art_a"],
            "source_sha256": meta["source_sha256"],
            "headers_sha256": meta["headers_sha256"],
            "gen_params_sha256": meta["gen_params_sha256"],
            "abi_sha256": meta["abi_a"],
            "sku": meta["sku"],
            "toolchain": meta["toolchain"],
            "numeric_layout_policy": meta["numeric_layout_policy"],
            "instrumentation_delta": ["--cce-enable-sanitizer", "-lineinfo"],
            "case_id": meta["case_id"],
            "worker_id": meta["worker_a"],
            "run_id": meta["run_id"],
        }

    def _ident_b() -> dict[str, object]:
        return {
            "variant": meta["variant"],
            "entry": "entry_b",
            "artifact_sha256": meta["san_b"],
            "release_artifact_sha256": meta["art_b"],
            "source_sha256": meta["source_sha256"],
            "headers_sha256": meta["headers_sha256"],
            "gen_params_sha256": meta["gen_params_sha256"],
            "abi_sha256": meta["abi_b"],
            "sku": meta["sku"],
            "toolchain": meta["toolchain"],
            "numeric_layout_policy": meta["numeric_layout_policy"],
            "instrumentation_delta": ["--cce-enable-sanitizer", "-lineinfo"],
            "case_id": meta["case_id"],
            "worker_id": meta["worker_b"],
            "run_id": meta["run_id"],
        }

    rep_a_1call, _ = _write_canonical_report(
        tmp_path,
        "r2_03_a_1call",
        raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 1),
        identity=_ident_a(),
        execution_mode="direct_elf",
        target_kernel="entry_a",
        expected_calls=1,
    )
    rep_a_2calls, _ = _write_canonical_report(
        tmp_path,
        "r2_03_a_2calls",
        raw_log_text=_clean_direct_elf_log("entry_a", "memcheck", 2),
        identity=_ident_a(),
        execution_mode="direct_elf",
        target_kernel="entry_a",
        expected_calls=2,
    )
    rep_b_1call, _ = _write_canonical_report(
        tmp_path,
        "r2_03_b_1call",
        raw_log_text=_clean_direct_elf_log("entry_b", "memcheck", 1),
        identity=_ident_b(),
        execution_mode="direct_elf",
        target_kernel="entry_b",
        expected_calls=1,
    )

    check_a = f"{meta['variant']}:entry_a:mssanitizer:memcheck:{meta['case_id']}"
    check_b = f"{meta['variant']}:entry_b:mssanitizer:memcheck:{meta['case_id']}"

    # 1. Global expected_calls=1 conflicting with narrower entry_bindings[].expected_calls=2 MUST reject 1-call report!
    conflict_binding = {
        "source_sha256": meta["source_sha256"],
        "headers_sha256": meta["headers_sha256"],
        "gen_params_sha256": meta["gen_params_sha256"],
        "sku": meta["sku"],
        "toolchain": meta["toolchain"],
        "numeric_layout_policy": meta["numeric_layout_policy"],
        "case_id": meta["case_id"],
        "variant": meta["variant"],
        "expected_calls": 1,
        "entry_bindings": [
            {
                "entry": "entry_a",
                "variant": meta["variant"],
                "worker_id": meta["worker_a"],
                "run_id": meta["run_id"],
                "expected_calls": 2,
            }
        ],
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(conflict_binding, indent=2) + "\n", encoding="utf-8")
    rc_conflict = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(rep_a_1call),
            "--require-sanitizer-check",
            check_a,
            "--json",
        ]
    )
    assert rc_conflict == ExitCode.USAGE_ERROR
    err_conflict = json.loads(capsys.readouterr().out)
    assert "conflicting expected_calls" in err_conflict["message"]

    # 2. Direct Python API with global=1 + BoundSanitizerEntryRecord(expected_calls=2) MUST also reject 1-call report!
    direct_conflict_binding = ExpectedSanitizerBinding(
        allowed_entries=frozenset({"entry_a"}),
        source_sha256=str(meta["source_sha256"]),
        headers_sha256=str(meta["headers_sha256"]),
        gen_params_sha256=str(meta["gen_params_sha256"]),
        abi_sha256_by_entry={"entry_a": frozenset({str(meta["abi_a"])})},
        release_artifact_sha256_by_entry={"entry_a": frozenset({str(meta["art_a"])})},
        sanitizer_artifact_sha256_by_entry={"entry_a": frozenset({str(meta["san_a"])})},
        authorized_instrumentation_delta=frozenset({"--cce-enable-sanitizer", "-lineinfo"}),
        sku="Ascend950DT_9582",
        toolchain=str(meta["toolchain"]),
        numeric_layout_policy=str(meta["numeric_layout_policy"]),
        allowed_run_ids=frozenset({str(meta["run_id"])}),
        allowed_worker_ids=frozenset({str(meta["worker_a"])}),
        allowed_case_ids=frozenset({str(meta["case_id"])}),
        allowed_variants=frozenset({str(meta["variant"])}),
        expected_calls=1,
        strict_direct_elf=True,
        bound_records=(
            BoundSanitizerEntryRecord(
                entry="entry_a",
                run_id=str(meta["run_id"]),
                worker_id=str(meta["worker_a"]),
                release_artifact_sha256=str(meta["art_a"]),
                abi_sha256=str(meta["abi_a"]),
                variant=str(meta["variant"]),
                sku="Ascend950DT_9582",
                sanitizer_artifact_sha256=str(meta["san_a"]),
                authorized_instrumentation_delta=frozenset({"--cce-enable-sanitizer", "-lineinfo"}),
                expected_calls=2,
            ),
        ),
        enforce_bound_records=True,
    )
    direct_summary = verify_sanitizer_reports(
        (rep_a_1call,),
        binding=direct_conflict_binding,
        required_checks=(SanitizerRequiredCheck.parse_spec(check_a),),
        require_sanitizer=True,
    )
    assert direct_summary.verdict is Verdict.FAIL
    assert any("conflicting_expected_calls" in r for r in direct_summary.failures)

    # 3. Distinct per-binding expected_calls (entry_a/worker-a=2, entry_b/worker-b=1, no conflicting global):
    #    1-call report for entry_a fails BEFORE passing raw-log reparse; 2-call entry_a + 1-call entry_b PASS!
    per_binding_doc = {
        "source_sha256": meta["source_sha256"],
        "headers_sha256": meta["headers_sha256"],
        "gen_params_sha256": meta["gen_params_sha256"],
        "sku": meta["sku"],
        "toolchain": meta["toolchain"],
        "numeric_layout_policy": meta["numeric_layout_policy"],
        "case_id": meta["case_id"],
        "variant": meta["variant"],
        "entry_bindings": [
            {
                "entry": "entry_a",
                "variant": meta["variant"],
                "worker_id": meta["worker_a"],
                "run_id": meta["run_id"],
                "expected_calls": 2,
            },
            {
                "entry": "entry_b",
                "variant": meta["variant"],
                "worker_id": meta["worker_b"],
                "run_id": meta["run_id"],
                "expected_calls": 1,
            },
        ],
    }
    (folder / "sanitizer_binding.json").write_text(json.dumps(per_binding_doc, indent=2) + "\n", encoding="utf-8")

    rc_under = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(rep_a_1call),
            "--sanitizer-report",
            str(rep_b_1call),
            "--require-sanitizer-check",
            check_a,
            "--require-sanitizer-check",
            check_b,
            "--json",
        ]
    )
    assert rc_under == ExitCode.DOMAIN_GATE_3
    p_under = json.loads(capsys.readouterr().out)["payload"]
    assert p_under["sanitizer_verdict"] == "fail"
    ev_a_under = next(e for e in p_under["sanitizer_gate"]["evaluated_checks"] if e["check"]["entry"] == "entry_a")
    assert ev_a_under["expected_calls"] == 2
    assert ev_a_under["verdict"] == "fail"

    rc_exact = main(
        [
            "kernel",
            "verify",
            "--bundle",
            str(folder),
            "--sanitizer-report",
            str(rep_a_2calls),
            "--sanitizer-report",
            str(rep_b_1call),
            "--require-sanitizer-check",
            check_a,
            "--require-sanitizer-check",
            check_b,
            "--json",
        ]
    )
    assert rc_exact == ExitCode.OK
    p_exact = json.loads(capsys.readouterr().out)["payload"]
    assert p_exact["sanitizer_verdict"] == "pass"
    evals_by_entry = {e["check"]["entry"]: e for e in p_exact["sanitizer_gate"]["evaluated_checks"]}
    assert evals_by_entry["entry_a"]["expected_calls"] == 2
    assert evals_by_entry["entry_b"]["expected_calls"] == 1


@pytest.mark.tier0
def test_r2_04_and_r2_29_kernel_bridge_vetoes_producer_mutation_and_unqualified_npu_check(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R2-04: binary_modified_during_sanitizer_run never regains PASS; R2-29: clean npu-check summary stays UNCOLLECTED."""
    from mindie_agent.contracts.kernel import Verdict
    from mindie_agent.debugger.sanitize import load_and_reparse_sanitizer_report

    bundle, b_binding = _make_bundle_with_binding(tmp_path, "r2_04_bundle")
    b_binding["required_checks"] = [
        f"{b_binding['variant']}:probe:mssanitizer:memcheck:{b_binding['case_id']}",
    ]
    (bundle / "sanitizer_binding.json").write_text(json.dumps(b_binding, indent=2) + "\n", encoding="utf-8")

    # 1. Clean Direct-ELF log + valid identity, BUT producer_veto_reasons records binary_modified_during_sanitizer_run!
    mutated_rep, _ = _write_canonical_report(
        tmp_path,
        "r2_04_mutated",
        raw_log_text=_clean_direct_elf_log("probe", "memcheck", 1),
        identity=_bundle_identity(b_binding),
        execution_mode="direct_elf",
        target_kernel="probe",
    )
    doc = json.loads(mutated_rep.read_text(encoding="utf-8"))
    doc["passed"] = False
    doc["verdict"] = "attribution_unknown"
    doc["producer_veto_reasons"] = ["binary_modified_during_sanitizer_run"]
    doc["failure_reasons"] = ["binary_modified_during_sanitizer_run"]
    mutated_rep.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    reparsed = load_and_reparse_sanitizer_report(mutated_rep, strict_direct_elf=True, expected_calls=1)
    assert reparsed.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert reparsed.passed is False
    assert "binary_modified_during_sanitizer_run" in reparsed.producer_veto_reasons
    assert "binary_modified_during_sanitizer_run" in reparsed.failure_reasons

    rc_mut = main(["kernel", "verify", "--bundle", str(bundle), "--sanitizer-report", str(mutated_rep), "--json"])
    assert rc_mut == ExitCode.DOMAIN_GATE_3
    p_mut = json.loads(capsys.readouterr().out)["payload"]
    assert p_mut["sanitizer_verdict"] == "attribution_unknown"
    assert p_mut["sanitizer_gate"]["evaluated_checks"][0]["identity_verified"] is False
    assert any("binary_modified_during_sanitizer_run" in f for f in p_mut["sanitizer_gate"]["failures"])

    # 2. Even if someone deletes producer_veto_reasons while failure_reasons still carries binary_modified_during_sanitizer_run,
    #    raw-log reparse MUST STILL veto it!
    doc.pop("producer_veto_reasons", None)
    mutated_rep.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    reparsed_legacy = load_and_reparse_sanitizer_report(mutated_rep, strict_direct_elf=True, expected_calls=1)
    assert reparsed_legacy.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert "binary_modified_during_sanitizer_run" in reparsed_legacy.producer_veto_reasons

    # 3. R2-29: Clean CANN 9.3 npu-check summary without kernel names MUST NEVER pass target-entry universal-bench gate!
    ub_path, ub_binding = _make_universal_receipt(tmp_path, name="r2_29_ub.json")
    clean_cann93_summary = (
        "========= NPU-CHECK\n"
        "========= ERROR SUMMARY: 0 errors\n"
        "===== npu_check summary =====\n"
        "tool=memcheck errors=0 warnings=0 analysis_complete=true allocations=2 frees=2 device_operations=1\n"
        "callbacks=8 malformed_callbacks=0 framework_errors=0 dropped_messages=0 unconfirmed_launches=false\n"
        "status=ok aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=true report_truncated=false\n"
    )
    proc_only_rep, _ = _write_canonical_report(
        tmp_path,
        "r2_29_npu_check_proc_only",
        raw_log_text=clean_cann93_summary,
        identity=_ub_identity(ub_binding),
        backend="npu-check",
        tool="memcheck",
        execution_mode="standalone_binary",
        target_kernel="k_fused_norm",
    )
    rc_proc = main(
        [
            "kernel",
            "verify",
            "--universal-bench",
            str(ub_path),
            "--sanitizer-report",
            str(proc_only_rep),
            "--require-sanitizer-check",
            "v1_triton:k_fused_norm:npu-check:memcheck:case_ub_0",
            "--json",
        ]
    )
    assert rc_proc == ExitCode.DOMAIN_GATE_3
    p_proc = json.loads(capsys.readouterr().out)["payload"]
    assert p_proc["sanitizer_verdict"] == "uncollected"
    assert any("target_entry_not_qualified_by_process_summary" in f for f in p_proc["sanitizer_gate"]["failures"])
