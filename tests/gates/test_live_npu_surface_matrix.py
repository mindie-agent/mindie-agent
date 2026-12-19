# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Slice 03 governance, static-capability rejection, timeout, and lease-hygiene veto tests."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES, KernelBackend
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.motif_generator import (
    MOTIF_BACKEND_SKU_CAPABILITIES,
    SUPPORTED_MOTIFS,
    generate_motif_project,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_live_npu_matrix.py"
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "ci" / "run_live_npu_pytest.py"
MATRIX_PATH = REPO_ROOT / "tests" / "live_npu_surface_matrix.json"
FUTURE_PATH = REPO_ROOT / "tests" / "live_npu_future_surfaces.json"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_SUPPORTED_CAPABILITIES: frozenset[tuple[str, str, str]] = frozenset(
    (motif, backend, sku)
    for (motif, backend, sku), cap in MOTIF_BACKEND_SKU_CAPABILITIES.items()
    if cap.supported
)

_A3_SUPPORTED_STARTERS: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        triple
        for triple in _SUPPORTED_CAPABILITIES
        if triple[2] in ("Ascend910_9362", "Ascend910_9382")
    )
)

_UNSUPPORTED_CAPABILITIES: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        (m.value, b.value, sku)
        for m in SUPPORTED_MOTIFS
        for b in KernelBackend
        for sku in sorted(CANONICAL_SKU_PROFILES)
        if (m.value, b.value, sku) not in _SUPPORTED_CAPABILITIES
    )
)


@pytest.mark.parametrize(
    ("motif", "backend", "sku"),
    _UNSUPPORTED_CAPABILITIES,
    ids=[f"{m}-{b}-{s}" for m, b, s in _UNSUPPORTED_CAPABILITIES],
)
def test_unsupported_motif_backend_sku_rejected(
    tmp_path: Path, motif: str, backend: str, sku: str
) -> None:
    """Every static unsupported (motif, backend, sku) triple is rejected without fabricating artifacts."""
    out_dir = tmp_path / f"{motif}_{backend}_{sku}"
    with pytest.raises(ValueError, match="unsupported"):
        generate_motif_project(motif, out_dir, sku=sku, backend=backend)
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("motif", "backend", "sku"),
    _A3_SUPPORTED_STARTERS,
    ids=[f"{m}-{b}-{s}" for m, b, s in _A3_SUPPORTED_STARTERS],
)
def test_a3_starter_rejects_mismatched_arch_or_overwrite(
    tmp_path: Path, motif: str, backend: str, sku: str
) -> None:
    """A3 canonical starter generation rejects non-empty overwrite without force and unknown SKUs."""
    out_dir = tmp_path / f"{motif}_{backend}_{sku}"
    res = generate_motif_project(motif, out_dir, sku=sku, backend=backend, force=False)
    assert res.sku == sku
    assert res.npu_arch == "dav-c220"
    if backend == KernelBackend.TRITON.value:
        assert res.kernel_source.suffix == ".py"
    else:
        assert res.kernel_source.suffix == ".asc"

    with pytest.raises(FileExistsError, match="already exists"):
        generate_motif_project(motif, out_dir, sku=sku, force=False)
    with pytest.raises(ValueError, match="unsupported target SKU"):
        generate_motif_project(motif, tmp_path / "bad_sku", sku="Ascend999_INVALID")


@pytest.mark.parametrize(
    ("motif", "backend", "sku"),
    _A3_SUPPORTED_STARTERS,
    ids=[f"{m}-{b}-{s}" for m, b, s in _A3_SUPPORTED_STARTERS],
)
def test_a3_supported_starter_offline_syntax_generation(
    tmp_path: Path, motif: str, backend: str, sku: str
) -> None:
    """R2-20: offline starter generation & Python AST/syntax checks for every A3 supported (motif, backend, sku).

    Honest execution_mode is `offline_artifact` because this test checks starter generation and
    Python syntax without invoking a real `bisheng` or C++ compiler toolchain.
    """
    out_dir = tmp_path / f"{motif}_{backend}_{sku}"
    res = generate_motif_project(motif, out_dir, sku=sku, backend=backend, force=False)
    assert res.sku == sku
    assert res.npu_arch == "dav-c220"
    assert res.backend.value == backend
    assert res.kernel_source.is_file()

    if backend == KernelBackend.TRITON.value:
        assert res.kernel_source.suffix == ".py"
        assert res.bench_script is not None and res.bench_script.is_file()
        compile(res.bench_script.read_text(encoding="utf-8"), str(res.bench_script), "exec")
        kernel_src = res.kernel_source.read_text(encoding="utf-8")
        tree = ast.parse(kernel_src, filename=str(res.kernel_source))
        compile(tree, str(res.kernel_source), "exec")
        assert "triton" in kernel_src
        assert "@triton.jit" in kernel_src
        assert not (out_dir / "kernel.asc").exists()
    else:
        assert res.kernel_source.suffix == ".asc"
        kernel_src = res.kernel_source.read_text(encoding="utf-8")
        assert "__int128" not in kernel_src and "__uint128_t" not in kernel_src
        assert res.abi_path is not None and res.abi_path.is_file()
        abi_doc = json.loads(res.abi_path.read_text(encoding="utf-8"))
        assert isinstance(abi_doc, dict) and abi_doc
        assert res.build_script is not None and res.build_script.is_file()
        assert "dav-c220" in res.build_script.read_text(encoding="utf-8")
        for py_file in sorted(out_dir.glob("*.py")):
            compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")


def test_cli_profiler_op_pipe_biu_db_positive(
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R2-20: real `mindie profiler op-pipe --biu-db` CLI positive path over a real SQLite BiuInstrStatus DB."""
    from tests.conftest import record_live_npu_case_evidence

    biu_db = tmp_path / "biu_perf.db"
    conn = sqlite3.connect(str(biu_db))
    try:
        conn.execute(
            "CREATE TABLE BiuInstrStatus ("
            "group_id INTEGER, core_type TEXT, block_id INTEGER, instruction TEXT, "
            "timestamp INTEGER, duration INTEGER, checkpoint_info INTEGER)"
        )
        conn.executemany(
            "INSERT INTO BiuInstrStatus VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (0, "aic", 0, "CUBE", 1000, 300, None),
                (0, "aic", 0, "MTE2", 1100, 250, None),
                (0, "aiv0", 1, "VEC", 1050, 220, None),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    rc = cli_main(
        [
            "profiler",
            "op-pipe",
            "--biu-db",
            str(biu_db),
            "--expected-lane",
            "0:aic",
            "--expected-lane",
            "0:aiv0",
            "--window-ns",
            "1000:2000",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["verdict"] == "pass"
    assert payload["biu_perf"]["missing_expected_lanes"] == []
    pipe_names = {p["pipe"] for p in payload["biu_perf"]["pipes"]}
    assert "CUBE" in pipe_names and "VEC" in pipe_names
    record_live_npu_case_evidence(
        request,
        execution_mode="offline_artifact",
        backend="biu_perf",
        cli_invoked=True,
    )


def test_cli_kernel_init_positive_generates_starters_across_backends(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """R32: real `mindie kernel init` CLI positive coverage across Direct-ELF, Triton, and TileLang."""
    cases = (
        ("paged_gather_attn", "direct_elf", "Ascend950DT_9582", "kernel.asc"),
        ("triton_vector_fusion", "triton", "Ascend950DT_9582", "kernel.py"),
        ("mix_1c2v_gemm_epilogue", "tilelang", "Ascend950DT_9582", "kernel.py"),
    )
    for motif, backend, sku, expected_file in cases:
        out_dir = tmp_path / f"init_{motif}_{backend}"
        rc = cli_main(
            [
                "kernel",
                "init",
                "--motif",
                motif,
                "--backend",
                backend,
                "--sku",
                sku,
                "--out",
                str(out_dir),
                "--json",
            ]
        )
        env = json.loads(capsys.readouterr().out)
        assert rc == 0, env
        assert env["is_error"] is False
        payload = env["payload"]
        assert payload["motif"] == motif
        assert payload["backend"] == backend
        assert payload["sku"] == sku
        assert (out_dir / expected_file).is_file()


def test_cli_kernel_init_negative_rejects_unsupported_combo_and_overwrite(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """R32: real `mindie kernel init` CLI rejects unsupported (motif, backend, sku) and non-force overwrite."""
    bad_dir = tmp_path / "unsupported_init"
    rc_unsup = cli_main(
        [
            "kernel",
            "init",
            "--motif",
            "a5_regbase_vector",
            "--backend",
            "triton",
            "--sku",
            "Ascend910_9362",
            "--out",
            str(bad_dir),
            "--json",
        ]
    )
    env_unsup = json.loads(capsys.readouterr().out)
    assert rc_unsup != 0
    assert env_unsup["is_error"] is True
    assert not bad_dir.exists()

    existing_dir = tmp_path / "existing_starter"
    assert (
        cli_main(
            [
                "kernel",
                "init",
                "--motif",
                "paged_gather_attn",
                "--backend",
                "direct_elf",
                "--sku",
                "Ascend950DT_9582",
                "--out",
                str(existing_dir),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    rc_dup = cli_main(
        [
            "kernel",
            "init",
            "--motif",
            "mix_1c2v_gemm_epilogue",
            "--backend",
            "tilelang",
            "--sku",
            "Ascend950DT_9582",
            "--out",
            str(existing_dir),
            "--json",
        ]
    )
    env_dup = json.loads(capsys.readouterr().out)
    assert rc_dup != 0
    assert env_dup["is_error"] is True


_LIVE_NPU = os.environ.get("MINDIE_LIVE_NPU") == "1"


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE_NPU, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend950DT_9582 NPU target")
@pytest.mark.case_timeout(85)
def test_live_cli_kernel_jit_graph_strict_no_eager_fallback(
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R32: strict ACLGraph-only `mindie kernel jit` CLI live test forbidding silent eager fallback."""
    import torch
    import torch_npu
    from mindie_agent.contracts.jit import JitCandidateSpec, JitSessionPlan
    from mindie_agent.contracts.kernel import KERNEL_CODEC, FieldKind, Parameter, ParameterABI, Role
    from mindie_agent.kernel.build import detect_sdk_identity
    from mindie_agent.kernel.target_kit.direct_elf_harness import (
        compile_native_launcher,
        native_source_dir,
    )
    from mindie_agent.kernel.target_kit.jit_runtime import probe_native_launcher_capabilities
    from tests.conftest import record_live_npu_case_evidence

    assert torch.npu.is_available() and hasattr(torch_npu, "npu")

    launcher_res = compile_native_launcher(tmp_path / "launcher", enable_torch_npu_queue=True)
    caps = probe_native_launcher_capabilities(launcher_res.library_path, enable_torch_npu_queue=True)
    assert caps.runtime_available is True
    assert caps.graph_hot_swap_supported is True, (
        "Strict graph-mode JIT cell forbids silent eager fallback when graph_hot_swap_supported is False"
    )

    abi = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("stride", FieldKind.POINTER, 24, 8, 8),
            Parameter("status_out", FieldKind.POINTER, 32, 8, 8),
        ),
        40,
        8,
    )
    src = tmp_path / "jit_graph_strict.asc"
    src.write_text(
        "#include <stdint.h>\n"
        "#include <c_api/asc_simd.h>\n"
        "#ifndef MINDIE_JIT_SCALE\n#define MINDIE_JIT_SCALE 2\n#endif\n"
        "#ifndef MINDIE_JIT_BIAS\n#define MINDIE_JIT_BIAS 1\n#endif\n"
        "#ifndef MINDIE_JIT_TILE\n#define MINDIE_JIT_TILE 16\n#endif\n"
        "#ifndef MINDIE_JIT_PHYSICAL_ENTRY\n"
        "#define MINDIE_JIT_PHYSICAL_ENTRY jit_graph_strict_v_0000000000000000\n#endif\n"
        'extern "C" __global__ __aicore__ void MINDIE_JIT_PHYSICAL_ENTRY(\n'
        "    __gm__ float* input, __gm__ float* output, uint64_t count, __gm__ uint64_t* stride, __gm__ uint64_t* status_out) {\n"
        "  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
        "  if (get_block_idx() != 0) return;\n"
        "  dcci(static_cast<__gm__ void*>(input), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "  dcci(static_cast<__gm__ void*>(stride), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "  const uint64_t s = (stride != nullptr && stride[0] > 0) ? stride[0] : 1ULL;\n"
        "  const uint64_t step = static_cast<uint64_t>(MINDIE_JIT_TILE > 0 ? MINDIE_JIT_TILE : 16);\n"
        "  for (uint64_t base = 0; base < count; base += step) {\n"
        "    const uint64_t end = (base + step < count) ? (base + step) : count;\n"
        "    for (uint64_t i = base; i < end; ++i) {\n"
        "      const uint64_t idx = i * s;\n"
        "      output[idx] = input[idx] * static_cast<float>(MINDIE_JIT_SCALE) + static_cast<float>(MINDIE_JIT_BIAS);\n"
        "    }\n"
        "  }\n"
        "  status_out[0] = 0ULL;\n"
        "  pipe_barrier(PIPE_ALL);\n"
        "  dcci(static_cast<__gm__ void*>(output), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "  dcci(static_cast<__gm__ void*>(status_out), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "}\n",
        encoding="utf-8",
        newline="\n",
    )
    abi_path = tmp_path / "abi.json"
    abi_path.write_bytes(KERNEL_CODEC.dumps(abi))
    sdk = detect_sdk_identity()
    sku = "Ascend950DT_9582"

    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="jit_graph_strict",
        template_id="graph_strict_v1",
        specialization_params=(("BIAS", "1"), ("SCALE", "2"), ("TILE", "16")),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1", "MINDIE_JIT_TILE=16"),
        includes=(str(native_source_dir()),),
    )
    cand_b = JitCandidateSpec(
        candidate_id="B",
        logical_entry="jit_graph_strict",
        template_id="graph_strict_v1",
        specialization_params=(("BIAS", "1"), ("SCALE", "2"), ("TILE", "32")),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1", "MINDIE_JIT_TILE=32"),
        includes=(str(native_source_dir()),),
    )
    free_b, total_b = torch.npu.mem_get_info(0)
    live_hbm_budget = min(
        int(total_b),
        max(8 * 1024 * 1024 * 1024, (int(total_b) - int(free_b)) + (2 * 1024 * 1024 * 1024)),
    )
    plan = JitSessionPlan(
        session_id="live-cli-jit-graph-strict",
        sku=sku,
        worker_id="live-worker-0",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="jit_graph_strict",
        bucket=16,
        hbm_budget_bytes=live_hbm_budget,
        cache_root=str(tmp_path / "cache"),
        sdk=sdk,
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        require_graph_pin_support=True,
        max_session_seconds=70.0,
    )
    plan_path = tmp_path / "jit_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = tmp_path / "jit_report.json"

    rc = cli_main(
        [
            "kernel",
            "jit",
            "--plan",
            str(plan_path),
            "--launcher-so",
            str(launcher_res.library_path),
            "--out",
            str(report_path),
            "--benchmark-samples",
            "2",
            "--json",
        ]
    )
    env = json.loads(capsys.readouterr().out)
    assert rc == 0, f"CLI kernel jit strict graph run failed: {env}"
    assert env["is_error"] is False
    assert env["payload"]["passed"] is True
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["launcher_capability"]["graph_hot_swap_supported"] is True
    published_swaps = [s for s in payload["swaps"] if s["published"]]
    assert len(published_swaps) >= 2
    for swap in published_swaps:
        assert swap["graph_generation"] is not None, f"Expected captured graph_generation, got {swap}"
        assert "capture" in swap["state_history"], f"Expected ACLGraph capture state in {swap}"
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="direct_elf",
        graph_captured=True,
        cli_invoked=True,
    )


def test_live_npu_surface_matrix_passes_governance_and_collect_only() -> None:
    """Committed surface matrix passes independent-denominator governance, AST, and real pytest --collect-only."""
    mod = _load_module("check_live_npu_matrix_gate_mod", MATRIX_SCRIPT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))

    denom = mod.discover_independent_denominator(REPO_ROOT)
    assert len(denom.entries) > 0
    assert set(denom.by_source.keys()) == {"capability", "cli", "motif", "native", "py", "target_kit"}

    gov_findings = mod.validate_matrix_governance(denom, matrix_doc, future_doc)
    assert gov_findings == [], f"Governance findings: {gov_findings}"

    ast_findings = mod.ast_fast_check_matrix(REPO_ROOT, matrix_doc, scan_all_live_tests=True)
    assert ast_findings == [], f"AST findings: {ast_findings}"

    collect_res = mod.collect_verify_matrix(REPO_ROOT, matrix_doc)
    assert collect_res.ok, f"Collection findings: {collect_res.findings}"
    assert collect_res.default_live_npu_timeout_s is not None
    assert collect_res.default_live_npu_timeout_s < 90.0

    report = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=gov_findings,
        ast_findings=ast_findings,
        collection_result=collect_res,
    )
    assert report["governance_green"] is True
    assert report["all_green"] is False  # No execution reports supplied yet -> passed=0/required
    full = report["full_repo"]
    assert full["required"] == len(matrix_doc["cells"])
    assert full["mapped"] == full["required"]
    assert full["collected"] == full["required"]
    assert full["passed"] == 0


def test_veto_deleting_node_fails_ast_and_collect_only(tmp_path: Path) -> None:
    """Veto 1: deleting a mapped test node fails BOTH AST fast-check and pytest --collect-only."""
    mod = _load_module("check_live_npu_matrix_veto1", MATRIX_SCRIPT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(matrix_doc)
    mutated["cells"][0]["node_ids"] = [
        "tests/kernel/test_combat_scenarios_live_npu.py::test_deleted_node_does_not_exist"
    ]

    ast_findings = mod.ast_fast_check_matrix(REPO_ROOT, mutated, scan_all_live_tests=False)
    assert any(f.code == "AST_MISSING_TEST_NODE" for f in ast_findings)

    mini_matrix = {
        "schema": mod.MATRIX_SCHEMA,
        "surface_classifications": mutated["surface_classifications"],
        "cells": [mutated["cells"][0]],
    }
    collect_res = mod.collect_verify_matrix(REPO_ROOT, mini_matrix)
    assert collect_res.ok is False
    assert any(f.code == "UNCOLLECTED_NODE_ID" for f in collect_res.findings)
    assert len(collect_res.uncollected_cell_keys) == 1

    # Also prove deleting an actual function from a real temp test file fails collect_verify_matrix
    conftest_copy = tmp_path / "tests" / "conftest.py"
    conftest_copy.parent.mkdir(parents=True, exist_ok=True)
    conftest_copy.write_text((REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8")
    test_file = tmp_path / "tests" / "test_ephemeral_probe.py"
    atomic_write_text(
        test_file,
        "import pytest\n\n@pytest.mark.live_npu\n@pytest.mark.case_timeout(30)\ndef test_surviving():\n    assert True\n",
    )
    temp_cell = copy.deepcopy(matrix_doc["cells"][0])
    temp_cell["node_ids"] = ["tests/test_ephemeral_probe.py::test_was_deleted"]
    temp_cell["required_markers"] = ["live_npu"]
    temp_cell["max_timeout_s"] = 60.0
    temp_collect = mod.collect_verify_matrix(tmp_path, {"schema": mod.MATRIX_SCHEMA, "cells": [temp_cell]})
    assert temp_collect.ok is False
    assert any(f.code == "UNCOLLECTED_NODE_ID" for f in temp_collect.findings)


def test_veto_timeout_90s_or_disabled_fails(tmp_path: Path) -> None:
    """Veto 2: setting timeout >= 90s or disabling timeout fails governance, AST, and pytest --collect-only."""
    mod = _load_module("check_live_npu_matrix_veto2", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))

    # 2a. Matrix cell declaring max_timeout_s = 90.0 fails governance
    mutated = copy.deepcopy(matrix_doc)
    live_cell = next(c for c in mutated["cells"] if "live_npu" in c["required_markers"])
    live_cell["max_timeout_s"] = 90.0
    gov = mod.validate_matrix_governance(denom, mutated, future_doc)
    assert any(f.code == "TIMEOUT_BUDGET_VIOLATION" for f in gov)

    # 2b. Real test file declaring case_timeout(90), case_timeout(120), or case_timeout(0) fails AST & collect-only
    conftest_dst = tmp_path / "tests" / "conftest.py"
    conftest_dst.parent.mkdir(parents=True, exist_ok=True)
    conftest_dst.write_text((REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8")
    bad_file = tmp_path / "tests" / "test_bad_timeouts.py"
    atomic_write_text(
        bad_file,
        "import pytest\n\n"
        "@pytest.mark.live_npu\n"
        "@pytest.mark.case_timeout(90)\n"
        "def test_exact_90s():\n    assert True\n\n"
        "@pytest.mark.live_npu\n"
        "@pytest.mark.case_timeout(120)\n"
        "def test_120s():\n    assert True\n\n"
        "@pytest.mark.live_npu\n"
        "@pytest.mark.case_timeout(0)\n"
        "def test_disabled():\n    assert True\n",
    )
    bad_cells = []
    for fn_name in ("test_exact_90s", "test_120s", "test_disabled"):
        c = copy.deepcopy(live_cell)
        c["operation"] = fn_name
        c["node_ids"] = [f"tests/test_bad_timeouts.py::{fn_name}"]
        c["required_markers"] = ["live_npu"]
        c["max_timeout_s"] = 85.0
        bad_cells.append(c)

    mini_doc = {"schema": mod.MATRIX_SCHEMA, "cells": bad_cells}
    ast_res = mod.ast_fast_check_matrix(tmp_path, mini_doc, scan_all_live_tests=True)
    ast_codes = {f.code for f in ast_res}
    assert "AST_TIMEOUT_EXCEEDS_90S" in ast_codes
    assert "AST_DISABLED_TIMEOUT" in ast_codes

    collect_res = mod.collect_verify_matrix(tmp_path, mini_doc)
    assert collect_res.ok is False
    collect_codes = {f.code for f in collect_res.findings}
    assert "COLLECTED_TIMEOUT_EXCEEDS_90S" in collect_codes
    assert "DISABLED_COLLECTED_TIMEOUT" in collect_codes


def test_conftest_enforces_setup_call_teardown_total_timeout(tmp_path: Path) -> None:
    """tests/conftest.py enforces budget across setup + call + teardown combined, not call alone."""
    sample = tmp_path / "test_three_phase_timeout.py"
    report_out = tmp_path / "live_report.json"
    atomic_write_text(
        sample,
        "import time\n"
        "import pytest\n"
        "from tests.conftest import DEFAULT_TIER_TIMEOUT_S\n\n"
        "@pytest.fixture\n"
        "def slow_setup_and_teardown():\n"
        "    time.sleep(0.14)\n"
        "    yield\n"
        "    time.sleep(0.14)\n\n"
        "@pytest.mark.case_timeout(0.28)\n"
        "def test_combined_phases_exceed_budget(slow_setup_and_teardown):\n"
        "    assert DEFAULT_TIER_TIMEOUT_S['live_npu'] < 90.0\n"
        "    time.sleep(0.14)\n",
    )
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "-c",
                str(REPO_ROOT / "pyproject.toml"),
                "-o",
                "addopts=-ra --strict-markers",
                "--basetemp",
                str(tmp_path / "bt"),
                "-p",
                "tests.conftest",
                "--live-npu-report",
                str(report_out),
                str(sample),
            ),
            cwd=REPO_ROOT,
            deadline=Deadline.from_timeout(20),
        )
    )
    combined = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace")
    assert report_out.is_file(), combined
    rep = json.loads(report_out.read_text(encoding="utf-8"))
    assert rep["schema"] == "mindie-live-npu-pytest-report/1"
    if sys.platform != "win32":
        assert proc.exit_code != 0, combined
        assert "PERF_TIMEOUT_REGRESSION" in combined, combined
        case_entry = next(iter(rep["cases"].values()))
        assert case_entry["timed_out"] is True
        assert case_entry["passed_strict"] is False


def test_veto_missing_negative_test_and_shared_node_id_fail() -> None:
    """Veto 3: missing negative counterpart, missing unsupported rejection, or shared pos/neg node fails CI."""
    mod = _load_module("check_live_npu_matrix_veto3", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))

    # 3a. Drop negative cell for a supported drives_hardware surface
    no_neg = copy.deepcopy(matrix_doc)
    no_neg["cells"] = [
        c
        for c in no_neg["cells"]
        if not (c["surface_id"] == "cli:kernel/build" and c["polarity"] == "negative")
    ]
    gov_no_neg = mod.validate_matrix_governance(denom, no_neg, future_doc)
    assert any(f.code == "MISSING_NEGATIVE_COUNTERPART" and "cli:kernel/build" in f.subject for f in gov_no_neg)

    # 3b. Drop negative-rejection cell for a static unsupported (motif, backend, sku)
    no_unsup = copy.deepcopy(matrix_doc)
    no_unsup["cells"] = [
        c for c in no_unsup["cells"] if c["surface_id"] != "cap:a5_regbase_vector/direct_elf/Ascend910_9362"
    ]
    gov_no_unsup = mod.validate_matrix_governance(denom, no_unsup, future_doc)
    assert any(
        f.code == "UNMAPPED_REQUIRED_SURFACE" and f.subject == "cap:a5_regbase_vector/direct_elf/Ascend910_9362"
        for f in gov_no_unsup
    )

    # 3c. Unsupported capability marked positive fails
    bad_pol = copy.deepcopy(matrix_doc)
    unsup_cell = next(
        c for c in bad_pol["cells"] if c["surface_id"] == "cap:a5_regbase_vector/direct_elf/Ascend910_9362"
    )
    unsup_cell["polarity"] = "positive"
    gov_bad_pol = mod.validate_matrix_governance(denom, bad_pol, future_doc)
    assert any(f.code == "UNSUPPORTED_POSITIVE_CELL" for f in gov_bad_pol)

    # 3d. Reusing the exact same positive node_id for the negative cell fails
    shared = copy.deepcopy(matrix_doc)
    pos_cell = next(c for c in shared["cells"] if c["surface_id"] == "cli:kernel/build" and c["polarity"] == "positive")
    neg_cell = next(c for c in shared["cells"] if c["surface_id"] == "cli:kernel/build" and c["polarity"] == "negative")
    neg_cell["node_ids"] = list(pos_cell["node_ids"])
    gov_shared = mod.validate_matrix_governance(denom, shared, future_doc)
    assert any(f.code == "SHARED_POSITIVE_NEGATIVE_NODE_ID" for f in gov_shared)


def _make_full_passing_reports(
    matrix_doc: dict[str, Any],
    *,
    source_digest: str = "4f93b7410",
    recorded_at: str = "2026-12-20T00:00:00+00:00",
    expires_at: str = "2099-01-01T00:00:00+00:00",
) -> list[dict[str, Any]]:
    """Build deterministic multi-batch pytest reports covering every cell cleanly with full R2-14/18/20 evidence."""
    grouped: dict[tuple[str, str, int, bool], dict[str, dict[str, Any]]] = {}
    for cell in matrix_doc["cells"]:
        sku = str(cell["sku"])
        topo = str(cell["topology"])
        dies = int(cell["resource_requirements"]["dies"])
        fault_iso = bool(cell["resource_requirements"]["fault_isolated"]) or str(cell["execution_mode"]) == "fault_isolated"
        exec_mode = str(cell["execution_mode"])
        backend = str(cell["backend"])
        is_cli = str(cell["surface_id"]).startswith("cli:")
        key = ("", "none", 0, False) if dies == 0 else (sku, topo, dies, fault_iso)
        if key not in grouped:
            grouped[key] = {}
        for nid in cell["node_ids"]:
            nid_s = str(nid)
            entry = grouped[key].setdefault(
                nid_s,
                {"modes": set(), "backends": set(), "graph": False, "cli": False},
            )
            entry["modes"].add(exec_mode)
            entry["backends"].add(backend)
            if exec_mode == "graph":
                entry["graph"] = True
            if is_cli:
                entry["cli"] = True

    reports: list[dict[str, Any]] = []
    for (sku, topo, dies, fault_iso), node_meta in sorted(grouped.items()):
        visible = [str(i) for i in range(dies)]
        device_ints = [int(i) for i in range(dies)]
        lease_id = (
            f"lease-fi-matrix-{sku}-{topo}"
            if fault_iso
            else (f"lease-matrix-{sku}-{topo}" if dies > 0 else "")
        )
        coord_epoch = "ep-matrix-001" if dies > 0 else ""
        fence_token = 7 if dies > 0 else 0
        grant = (
            {
                "schema": "mindie-lease-receipt/1",
                "host_alias": "sim-matrix-host",
                "lease_id": lease_id,
                "coordination_epoch": coord_epoch,
                "fence_token": fence_token,
                "mode": "exclusive",
                "devices": device_ints,
                "allowed_phy_ids": device_ints,
                "expires_at": expires_at,
                "fault_isolated": fault_iso,
                "released": False,
            }
            if dies > 0
            else None
        )
        cases = {}
        for nid in sorted(node_meta):
            meta = node_meta[nid]
            modes_sorted = sorted(meta["modes"])
            backends_sorted = sorted(meta["backends"])
            primary_mode = "graph" if "graph" in modes_sorted else modes_sorted[0]
            primary_backend = backends_sorted[0]
            cases[nid] = {
                "nodeid": nid,
                "setup_outcome": "passed",
                "call_outcome": "passed",
                "teardown_outcome": "passed",
                "setup_duration_s": 0.1,
                "call_duration_s": 1.2,
                "teardown_duration_s": 0.1,
                "total_duration_s": 1.4,
                "timeout_budget_s": 85.0,
                "skipped": False,
                "xfailed": False,
                "xpassed": False,
                "timed_out": False,
                "skip_reason": "",
                "attempts_failed": 0,
                "passed_strict": True,
                "execution_mode_observed": primary_mode,
                "execution_modes_observed": modes_sorted,
                "backend_observed": primary_backend,
                "backends_observed": backends_sorted,
                "graph_captured": True if meta["graph"] else None,
                "cli_invoked": bool(meta["cli"]),
                "fault_isolation_unverified": False,
            }
        reports.append(
            {
                "schema": "mindie-live-npu-pytest-report/1",
                "exitstatus": 0,
                "environment": {
                    "observed_sku": sku if dies > 0 else "",
                    "observed_topology": topo if dies > 0 else "",
                    "identity_observation_source": "local_npu_smi" if dies > 0 else "none",
                    "visible_devices": visible,
                    "allowed_phy_ids": visible,
                    "mindie_live_npu": dies > 0,
                    "source_digest": source_digest,
                    "recorded_at": recorded_at,
                    "lease_id": lease_id,
                    "coordination_epoch": coord_epoch,
                    "fence_token": fence_token,
                    "lease_grant": grant,
                    "fault_isolated": fault_iso,
                    "fault_isolation_lease_id": lease_id if fault_iso else "",
                    "fault_isolation_coordination_epoch": coord_epoch if fault_iso else "",
                    "fault_isolation_fence_token": fence_token if fault_iso else 0,
                    "fault_isolation_grant": grant if fault_iso else None,
                },
                "collected_nodeids": sorted(node_meta),
                "duplicate_nodeids": [],
                "cases": cases,
            }
        )
    return reports


def test_veto_skipped_dual_die_wrong_sku_xfail_timeout_cannot_report_all_green() -> None:
    """Veto 4: skipped dual-die, xfail, wrong SKU, topology mismatch, or timeout NEVER counts as all-green."""
    mod = _load_module("check_live_npu_matrix_veto4", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    all_keys = tuple(mod.format_cell_key(c) for c in matrix_doc["cells"])
    collect_stub = mod.CollectionResult(
        ok=True,
        findings=(),
        collected_items={},
        collected_cell_keys=all_keys,
        uncollected_cell_keys=(),
        default_live_npu_timeout_s=85.0,
    )

    # Baseline: all batches strictly pass with anchored expected_source_digest -> all_green is True
    base_reports = _make_full_passing_reports(matrix_doc, source_digest="4f93b7410")
    rep_green = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=base_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_green["all_green"] is True
    assert rep_green["full_repo"]["passed"] == rep_green["full_repo"]["required"]

    # 4a. Dual-die cell skipped -> all_green MUST be False and cell listed in skipped_cells
    dual_skip_reports = copy.deepcopy(base_reports)
    dual_node = "tests/kernel/test_combat_scenarios_live_npu.py::test_live_combat_06_2die_hccl_ep_consumer"
    for r in dual_skip_reports:
        if dual_node in r["cases"]:
            r["cases"][dual_node]["skipped"] = True
            r["cases"][dual_node]["call_outcome"] = "skipped"
            r["cases"][dual_node]["passed_strict"] = False
            r["cases"][dual_node]["skip_reason"] = "requires 2 visible dies"
    rep_skip = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=dual_skip_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_skip["all_green"] is False
    assert rep_skip["full_repo"]["passed"] < rep_skip["full_repo"]["required"]
    assert any("2die_ub" in k for k in rep_skip["full_repo"]["gaps"]["skipped_cells"])

    # 4b. Wrong SKU (Ascend910_9362 report used for Ascend950DT_9582 batch) -> wrong_sku_cells
    wrong_sku_reports = copy.deepcopy(base_reports)
    for r in wrong_sku_reports:
        if r["environment"]["observed_sku"] == "Ascend950DT_9582" and r["environment"]["observed_topology"] == "2die_ub":
            r["environment"]["observed_sku"] = "Ascend910_9362"
    rep_sku = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=wrong_sku_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_sku["all_green"] is False
    assert len(rep_sku["full_repo"]["gaps"]["wrong_sku_cells"]) > 0

    # 4c. Xfail never counts as passed
    xfail_reports = copy.deepcopy(base_reports)
    for r in xfail_reports:
        if dual_node in r["cases"]:
            r["cases"][dual_node]["xfailed"] = True
            r["cases"][dual_node]["passed_strict"] = False
    rep_xfail = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=xfail_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_xfail["all_green"] is False
    assert len(rep_xfail["full_repo"]["gaps"]["xfailed_cells"]) > 0

    # 4d. Timed-out cell (> 90s) never counts as passed
    timeout_reports = copy.deepcopy(base_reports)
    for r in timeout_reports:
        if dual_node in r["cases"]:
            r["cases"][dual_node]["total_duration_s"] = 91.5
            r["cases"][dual_node]["timed_out"] = True
            r["cases"][dual_node]["passed_strict"] = False
    rep_to = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=timeout_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_to["all_green"] is False
    assert len(rep_to["full_repo"]["gaps"]["timed_out_cells"]) > 0

    # 4e. 1-die cell crammed into 2-die environment fails topology check
    topo_reports = copy.deepcopy(base_reports)
    for r in topo_reports:
        if r["environment"]["observed_sku"] == "Ascend910_9362" and r["environment"]["observed_topology"] == "1die":
            r["environment"]["visible_devices"] = ["0", "1"]
            r["environment"]["allowed_phy_ids"] = ["0", "1"]
    rep_topo = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=topo_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_topo["all_green"] is False
    assert len(rep_topo["full_repo"]["gaps"]["topology_mismatch_cells"]) > 0

    # 4f. Empty observed_topology for specific dual-die fabric (2die_ub) fails closed
    empty_topo_reports = copy.deepcopy(base_reports)
    for r in empty_topo_reports:
        if r["environment"]["observed_topology"] == "2die_ub":
            r["environment"]["observed_topology"] = ""
    rep_empty_topo = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=empty_topo_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_empty_topo["all_green"] is False
    assert any("2die_ub" in k for k in rep_empty_topo["full_repo"]["gaps"]["topology_mismatch_cells"])

    # 4g. Rerun-masked failure across two reports (report #1 failed, report #2 passed) -> NEVER passes
    failed_first = copy.deepcopy(
        next(r for r in base_reports if dual_node in r["cases"])
    )
    failed_first["cases"][dual_node]["call_outcome"] = "failed"
    failed_first["cases"][dual_node]["attempts_failed"] = 1
    failed_first["cases"][dual_node]["passed_strict"] = False
    rep_rerun_multi = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=[failed_first, *base_reports],
        expected_source_digest="4f93b7410",
    )
    assert rep_rerun_multi["all_green"] is False
    assert len(rep_rerun_multi["full_repo"]["gaps"]["rerun_masked_failure_cells"]) > 0

    # 4h. Single-report rerun-masked failure (attempts_failed=1 with final call_outcome=passed)
    single_rerun_reports = copy.deepcopy(base_reports)
    for r in single_rerun_reports:
        if dual_node in r["cases"]:
            r["cases"][dual_node]["attempts_failed"] = 1
            r["cases"][dual_node]["passed_strict"] = False
    rep_rerun_single = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=single_rerun_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_rerun_single["all_green"] is False
    assert len(rep_rerun_single["full_repo"]["gaps"]["rerun_masked_failure_cells"]) > 0

    # 4i. Stale / missing / cross-batch inconsistent source_digest fails closed
    rep_stale_digest = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=base_reports,
        expected_source_digest="deadbeef00000000",
    )
    assert rep_stale_digest["all_green"] is False
    assert rep_stale_digest["full_repo"]["passed"] == 0
    assert len(rep_stale_digest["full_repo"]["gaps"]["source_digest_mismatch_cells"]) == rep_stale_digest["full_repo"]["required"]

    inconsistent_reports = copy.deepcopy(base_reports)
    inconsistent_reports[0]["environment"]["source_digest"] = "different_commit_sha"
    rep_inconsistent = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=inconsistent_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_inconsistent["all_green"] is False
    assert len(rep_inconsistent["full_repo"]["gaps"]["source_digest_mismatch_cells"]) > 0

    empty_digest_reports = copy.deepcopy(base_reports)
    for r in empty_digest_reports:
        r["environment"]["source_digest"] = ""
    rep_empty_digest = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=empty_digest_reports,
        expected_source_digest="4f93b7410",
    )
    assert rep_empty_digest["all_green"] is False
    assert rep_empty_digest["full_repo"]["passed"] == 0
    assert len(rep_empty_digest["full_repo"]["gaps"]["source_digest_mismatch_cells"]) == rep_empty_digest["full_repo"]["required"]


def test_r30_r31_r32_r33_governance_and_reporting_vetoes(tmp_path: Path) -> None:
    """Dedicated veto regressions for R30 (fault-isolation lease), R31 (obligation denominator),
    R32 (graph no-eager-fallback & op-specific mappings), and R33 (checkout-anchored source_digest)."""
    mod = _load_module("check_live_npu_matrix_r30_r33", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))
    all_keys = tuple(mod.format_cell_key(c) for c in matrix_doc["cells"])
    collect_stub = mod.CollectionResult(
        ok=True,
        findings=(),
        collected_items={},
        collected_cell_keys=all_keys,
        uncollected_cell_keys=(),
        default_live_npu_timeout_s=85.0,
    )

    # R31 veto: deleting BOTH npu-compute cells from cli:profiler/op-pipe MUST fail governance
    # AND MUST NOT shrink the required denominator!
    orig_required = len(matrix_doc["cells"])
    pruned = copy.deepcopy(matrix_doc)
    pruned["cells"] = [
        c
        for c in pruned["cells"]
        if not (c["surface_id"] == "cli:profiler/op-pipe" and c["backend"] == "npu_compute")
    ]
    assert len(pruned["cells"]) == orig_required - 2
    gov_pruned = mod.validate_matrix_governance(denom, pruned, future_doc)
    missing_obs = [f for f in gov_pruned if f.code == "MISSING_REQUIRED_CELL_OBLIGATION"]
    assert any(
        f.subject == "cli:profiler/op-pipe::npu_compute_live_collect_and_stale_reject/npu_compute/Ascend950DT_9582/eager/1die/positive"
        for f in missing_obs
    )
    assert any(
        f.subject == "cli:profiler/op-pipe::npu_compute_stale_report_and_pmu_reject/npu_compute/Ascend950DT_9582/offline_artifact/none/negative"
        for f in missing_obs
    )
    pruned_rep = mod.compute_three_metric_report(
        denom,
        pruned,
        governance_findings=gov_pruned,
        ast_findings=(),
        collection_result=collect_stub,
    )
    assert pruned_rep["governance_green"] is False
    assert pruned_rep["full_repo"]["mapped"] == orig_required - 2
    assert pruned_rep["full_repo"]["required"] == orig_required
    assert len(pruned_rep["full_repo"]["gaps"]["missing_required_obligations"]) >= 2

    # R30 veto: fault-isolated cells require verified isolation lease; FAULT_ISOLATION_LEASE_REQUIRED -> not_executed
    checkout_digest = mod.compute_worktree_source_digest(REPO_ROOT)
    base_reports = _make_full_passing_reports(matrix_doc, source_digest=checkout_digest)

    unleased_claim = copy.deepcopy(base_reports)
    for r in unleased_claim:
        if r["environment"]["fault_isolated"]:
            r["environment"]["fault_isolated"] = False
            r["environment"]["fault_isolation_lease_id"] = ""
            r["environment"]["fault_isolation_grant"] = None
            r["environment"]["lease_grant"] = None
    rep_unleased = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=unleased_claim,
        root=REPO_ROOT,
    )
    assert rep_unleased["all_green"] is False
    assert len(rep_unleased["full_repo"]["gaps"]["missing_fault_isolation_lease_cells"]) == 3

    skipped_unleased = copy.deepcopy(base_reports)
    for r in skipped_unleased:
        if r["environment"]["fault_isolated"]:
            r["environment"]["fault_isolated"] = False
            r["environment"]["fault_isolation_lease_id"] = ""
            r["environment"]["fault_isolation_grant"] = None
            r["environment"]["lease_grant"] = None
            for case in r["cases"].values():
                case["skipped"] = True
                case["passed_strict"] = False
                case["fault_isolation_unverified"] = True
                case["skip_reason"] = "FAULT_ISOLATION_LEASE_REQUIRED: missing --fault-isolated"
    rep_fi_unexec = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=skipped_unleased,
        root=REPO_ROOT,
    )
    assert rep_fi_unexec["all_green"] is False
    assert len(rep_fi_unexec["full_repo"]["gaps"]["not_executed_cells"]) == 3
    assert rep_fi_unexec["full_repo"]["gaps"]["skipped_cells"] == []

    # R32 veto: graph cell executed with eager fallback (graph_captured=False / execution_mode_observed='eager') FAILS!
    jit_node = "tests/gates/test_live_npu_surface_matrix.py::test_live_cli_kernel_jit_graph_strict_no_eager_fallback"
    eager_fallback_reports = copy.deepcopy(base_reports)
    for r in eager_fallback_reports:
        if jit_node in r["cases"]:
            r["cases"][jit_node]["execution_mode_observed"] = "eager"
            r["cases"][jit_node]["execution_modes_observed"] = ["eager"]
            r["cases"][jit_node]["graph_captured"] = False
    rep_eager = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=eager_fallback_reports,
        root=REPO_ROOT,
    )
    assert rep_eager["all_green"] is False
    assert any(k.startswith("cli:kernel/jit/") for k in rep_eager["full_repo"]["gaps"]["execution_mode_mismatch_cells"])

    # R32 veto b: cli:kernel/jit graph cell omitting graph_captured evidence OR mismatching backend_observed FAILS!
    missing_graph_ev = copy.deepcopy(base_reports)
    for r in missing_graph_ev:
        if jit_node in r["cases"]:
            r["cases"][jit_node]["execution_mode_observed"] = None
            r["cases"][jit_node]["execution_modes_observed"] = []
            r["cases"][jit_node]["graph_captured"] = None
    rep_missing_graph = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=missing_graph_ev,
        root=REPO_ROOT,
    )
    assert rep_missing_graph["all_green"] is False
    assert any(k.startswith("cli:kernel/jit/") for k in rep_missing_graph["full_repo"]["gaps"]["execution_mode_mismatch_cells"])

    wrong_backend_ev = copy.deepcopy(base_reports)
    for r in wrong_backend_ev:
        if jit_node in r["cases"]:
            r["cases"][jit_node]["backend_observed"] = "triton"
            r["cases"][jit_node]["backends_observed"] = ["triton"]
    rep_wrong_backend = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=wrong_backend_ev,
        root=REPO_ROOT,
    )
    assert rep_wrong_backend["all_green"] is False
    assert any(k.startswith("cli:kernel/jit/") for k in rep_wrong_backend["full_repo"]["gaps"]["execution_mode_mismatch_cells"])

    # R32/R2-20 mapping assertions: all Codex-identified surfaces map to operation-specific honest tests
    by_sid = {}
    for c in matrix_doc["cells"]:
        by_sid.setdefault(c["surface_id"], []).append(c)
    triton_a3 = next(c for c in by_sid["cap:triton_vector_fusion/triton/Ascend910_9362"] if c["polarity"] == "positive")
    assert triton_a3["execution_mode"] == "offline_artifact"
    assert triton_a3["node_ids"] == [
        "tests/gates/test_live_npu_surface_matrix.py::test_a3_supported_starter_offline_syntax_generation[triton_vector_fusion-triton-Ascend910_9362]"
    ]
    biu_pos = next(
        c
        for c in by_sid["cli:profiler/op-pipe"]
        if c["backend"] == "biu_perf" and c["polarity"] == "positive"
    )
    assert biu_pos["operation"] == "op_pipe_biu_db_cli"
    assert biu_pos["node_ids"] == [
        "tests/gates/test_live_npu_surface_matrix.py::test_cli_profiler_op_pipe_biu_db_positive"
    ]
    k_init_pos = next(c for c in by_sid["cli:kernel/init"] if c["polarity"] == "positive")
    assert k_init_pos["node_ids"] == [
        "tests/gates/test_live_npu_surface_matrix.py::test_cli_kernel_init_positive_generates_starters_across_backends"
    ]
    k_verify_pos = next(c for c in by_sid["cli:kernel/verify"] if c["polarity"] == "positive")
    assert "tests/kernel/test_cli.py::test_check_and_verify_read_only" in k_verify_pos["node_ids"]
    assert not any("test_attribution.py" in n for n in k_verify_pos["node_ids"])
    k_jit_pos = next(c for c in by_sid["cli:kernel/jit"] if c["polarity"] == "positive")
    assert k_jit_pos["node_ids"] == [jit_node]
    k_comm_pos = next(c for c in by_sid["cli:kernel/comm-fusion"] if c["polarity"] == "positive")
    assert k_comm_pos["node_ids"] == [
        "tests/kernel/test_comm_fusion_live_npu.py::test_live_comm_fusion_cli_bench_2die"
    ]

    # R33 veto: mutually consistent reports from an OLD digest FAIL by default against checkout AND when unanchored!
    old_consistent_reports = _make_full_passing_reports(matrix_doc, source_digest="0000111122223333444455556666777788889999aaaabbbbccccddddeeeeffff")
    rep_old_default = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=old_consistent_reports,
        root=REPO_ROOT,
    )
    assert rep_old_default["all_green"] is False
    assert rep_old_default["expected_source_digest"] == checkout_digest
    assert rep_old_default["full_repo"]["passed"] == 0
    assert len(rep_old_default["full_repo"]["gaps"]["source_digest_mismatch_cells"]) == rep_old_default["full_repo"]["required"]

    # Unanchored (neither expected_source_digest nor root) also fails closed — NEVER infers digest from reports!
    rep_unanchored = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=old_consistent_reports,
    )
    assert rep_unanchored["all_green"] is False
    assert rep_unanchored["full_repo"]["passed"] == 0

    # Matching checkout digest passes cleanly without explicit expected_source_digest!
    rep_current_ok = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=base_reports,
        root=REPO_ROOT,
    )
    assert rep_current_ok["all_green"] is True
    assert rep_current_ok["expected_source_digest"] == checkout_digest

    # Real CLI invocation with mutually consistent stale report fails by default (no --source-digest passed)
    stale_report_file = tmp_path / "stale_consistent_report.json"
    stale_report_file.write_text(json.dumps(old_consistent_reports[0]), encoding="utf-8")
    cli_proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                str(MATRIX_SCRIPT),
                "--root",
                str(REPO_ROOT),
                "--ast-only",
                "--report",
                str(stale_report_file),
                "--json",
            ),
            cwd=REPO_ROOT,
            deadline=Deadline.from_timeout(45),
        )
    )
    assert cli_proc.exit_code == 1
    cli_payload = json.loads(cli_proc.stdout.decode("utf-8"))
    assert cli_payload["all_green"] is False
    assert cli_payload["expected_source_digest"] == checkout_digest


def test_veto_unclassified_surface_non_canonical_sku_and_landed_future_surface() -> None:
    """Unclassified surfaces, non-canonical SKU aliases, and landed future surfaces all fail CI."""
    mod = _load_module("check_live_npu_matrix_veto5", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))

    # 5a. Missing classification fails
    uncls = copy.deepcopy(matrix_doc)
    del uncls["surface_classifications"]["cli:kernel/build"]
    gov_uncls = mod.validate_matrix_governance(denom, uncls, future_doc)
    assert any(f.code == "UNCLASSIFIED_SURFACE" and f.subject == "cli:kernel/build" for f in gov_uncls)

    # 5b. Non-canonical SKU alias ("A5") fails
    alias_sku = copy.deepcopy(matrix_doc)
    alias_sku["cells"][0]["sku"] = "A5"
    gov_sku = mod.validate_matrix_governance(denom, alias_sku, future_doc)
    assert any(f.code == "NON_CANONICAL_SKU" for f in gov_sku)

    # 5c. Future surface that already exists in repo fails (forces promotion into active matrix)
    landed_future = copy.deepcopy(future_doc)
    landed_future["surfaces"].append({"surface_id": "cli:kernel/build", "planned_slice": "S01"})
    gov_future = mod.validate_matrix_governance(denom, matrix_doc, landed_future)
    assert any(f.code == "FUTURE_SURFACE_LANDED" and f.subject == "cli:kernel/build" for f in gov_future)

    # 5d. drives_hardware surface with ONLY offline_artifact cells fails governance
    offline_only_hw = copy.deepcopy(matrix_doc)
    for cell in offline_only_hw["cells"]:
        if cell["surface_id"] == "cli:kernel/build" and cell["polarity"] == "positive":
            cell["execution_mode"] = "offline_artifact"
            cell["topology"] = "none"
            cell["required_markers"] = []
            cell["resource_requirements"]["dies"] = 0
    gov_offline_hw = mod.validate_matrix_governance(denom, offline_only_hw, future_doc)
    assert any(
        f.code == "DRIVES_HARDWARE_MISSING_LIVE_CELL" and f.subject == "cli:kernel/build"
        for f in gov_offline_hw
    )


def test_three_metric_report_separates_full_repo_and_changed_subset() -> None:
    """3-metric reporter reports full-repo total separately from changed subset and uses N/A for 0 denominator."""
    mod = _load_module("check_live_npu_matrix_subset", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    all_keys = tuple(mod.format_cell_key(c) for c in matrix_doc["cells"])
    collect_stub = mod.CollectionResult(
        ok=True,
        findings=(),
        collected_items={},
        collected_cell_keys=all_keys,
        uncollected_cell_keys=(),
        default_live_npu_timeout_s=85.0,
    )

    rep_none = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        changed_files=["README.md"],
    )
    assert rep_none["full_repo"]["required"] == len(matrix_doc["cells"])
    assert rep_none["changed_subset"]["required"] == 0
    assert rep_none["changed_subset"]["mapped_ratio"] == "N/A"
    assert rep_none["changed_subset"]["collected_ratio"] == "N/A"
    assert rep_none["changed_subset"]["passed_ratio"] == "N/A"

    rep_native = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        changed_files=["mindie_agent/kernel/native/acl_graph_elf_launcher.cpp"],
    )
    assert 0 < rep_native["changed_subset"]["required"] < rep_native["full_repo"]["required"]
    assert rep_native["changed_subset"]["mapped"] == rep_native["changed_subset"]["required"]


def test_batch_isolation_and_strict_own_lease_hygiene(tmp_path: Path) -> None:
    """Execution batches stay SKU/topology/fault isolated; lease hygiene checks THIS run without assuming leases==[]."""
    mod = _load_module("check_live_npu_matrix_batch", MATRIX_SCRIPT)
    runner = _load_module("run_live_npu_pytest_hygiene", RUNNER_SCRIPT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))

    batches = mod.plan_execution_batches(matrix_doc)
    batch_ids = {b.batch_id for b in batches}
    assert "live_1die:Ascend950DT_9582:1die" in batch_ids
    assert "live_1die:Ascend910_9362:1die" in batch_ids
    assert "live_2die:Ascend950DT_9582:2die_ub" in batch_ids
    assert "live_fault_isolated:Ascend950DT_9582:1die" in batch_ids
    for batch in batches:
        if batch.execution_class == "live_1die":
            assert batch.required_dies == 1 and batch.fault_isolated is False
        elif batch.execution_class == "live_2die":
            assert batch.required_dies >= 2 and batch.fault_isolated is False
        elif batch.execution_class == "live_fault_isolated":
            assert batch.fault_isolated is True

    # Topology validation rejects cramming 1die into 2 devices or 2die into 1 device
    runner.validate_topology_and_devices((0,), "1die")
    runner.validate_topology_and_devices((0, 1), "2die_ub")
    with pytest.raises(ValueError, match="exactly 1"):
        runner.validate_topology_and_devices((0, 1), "1die")
    with pytest.raises(ValueError, match="at least 2"):
        runner.validate_topology_and_devices((0,), "2die_ub")

    # Observed SKU verification fails closed when expected_sku is set and observed is empty or mismatched
    assert runner.validate_observed_sku("Ascend950DT_9582", "Ascend950DT_9582", host_alias="sim-a5") == "Ascend950DT_9582"
    assert runner.validate_observed_sku("", "", host_alias="sim-a5") == ""
    with pytest.raises(RuntimeError, match="no resolvable SKU"):
        runner.validate_observed_sku("", "Ascend950DT_9582", host_alias="sim-a5")
    with pytest.raises(RuntimeError, match="Target SKU mismatch"):
        runner.validate_observed_sku("Ascend910_9362", "Ascend950DT_9582", host_alias="sim-a5")

    # --no-lease without --lease-id is rejected with exit code 2
    assert runner.main(["--host", "sim-a5", "--no-lease", "--devices", "0"]) == 2

    # Worktree tarball emits deterministic 64-hex source_digest and command exports MINDIE_LIVE_SOURCE_DIGEST
    tar_path = tmp_path / "stage.tar.gz"
    src_digest = runner._build_worktree_tarball(REPO_ROOT, tar_path)
    assert len(src_digest) == 64 and all(ch in "0123456789abcdef" for ch in src_digest)
    cmd_with_digest = runner._build_remote_execution_command(
        dies_csv="1",
        remote_tar="/tmp/t.tar.gz",
        remote_dir="/tmp/t",
        timeout_s=60.0,
        marker="live_npu",
        pytest_args=["tests/gates/test_live_npu_surface_matrix.py"],
        container_mode=runner.ContainerMode.NONE,
        container="msim-s5c-a5",
        observed_sku="Ascend950DT_9582",
        observed_topology="1die",
        source_digest=src_digest,
    )
    assert f"MINDIE_LIVE_SOURCE_DIGEST={src_digest}" in cmd_with_digest

    # Real SQLite HostQueue via LocalHostQueueTransport with 2 idle Ascend950DT dies (zero mocks!)
    two_die_smi = (
        "| npu-smi 26.2.0 Version: 26.2.0 |\n"
        "| NPU Name      | Health    | Power(W) Temp(C) |\n"
        "| Bus-Id        | AICore(%) | HBM-Usage(MB)    |\n"
        "+===============+===========+=================+\n"
        "| 0 Ascend950DT | OK        | 390.0 48        |\n"
        "| 0000:C1:00.0  | 0         | 4860 / 98304    |\n"
        "+===============+===========+=================+\n"
        "| 1 Ascend950DT | OK        | 391.0 49        |\n"
        "| 0000:C2:00.0  | 0         | 4862 / 98304    |\n"
        "+===============+===========+=================+\n"
        "| NPU PID | Process name | Process memory(MB) |\n"
        "+=========+==============+====================+\n"
        "| No running processes found in NPU 0 |\n"
        "| No running processes found in NPU 1 |\n"
    )
    hq_state_dir = tmp_path / "hq_state"
    hq_state_dir.mkdir(parents=True, exist_ok=True)
    machine = MachineRecord(alias="sim-a5", ssh_host="198.51.100.10", ssh_user="tester")
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": two_die_smi, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    hq = HostQueueClient(
        registry={"sim-a5": machine},
        transport=transport,
        host_state_dir=str(hq_state_dir),
        data_home=tmp_path / "data_home",
    )
    other_lease = hq.submit_acquire(
        LeaseRequest(
            host_alias="sim-a5",
            owner="other-agent",
            mode="exclusive",
            requested_count=0,
            requested_devices=(0,),
            heartbeat_ttl_s=300.0,
            estimated_duration_s=60.0,
        )
    )
    our_lease = hq.submit_acquire(
        LeaseRequest(
            host_alias="sim-a5",
            owner="slice03-runner",
            mode="exclusive",
            requested_count=0,
            requested_devices=(1,),
            heartbeat_ttl_s=300.0,
            estimated_duration_s=60.0,
        )
    )

    active_status = hq.status("sim-a5", active_only=True)
    # Outer lease ownership succeeds for our leased die (1,) and rejects other's die (0,) or wrong epoch
    owned = runner.verify_outer_lease_ownership(
        active_status,
        lease_id=our_lease.lease_id,
        expected_epoch=our_lease.coordination_epoch,
        requested_devices=(1,),
    )
    assert owned["verified"] is True
    with pytest.raises(RuntimeError, match="missing requested device"):
        runner.verify_outer_lease_ownership(
            active_status,
            lease_id=our_lease.lease_id,
            expected_epoch=our_lease.coordination_epoch,
            requested_devices=(0,),
        )
    with pytest.raises(RuntimeError, match="epoch mismatch"):
        runner.verify_outer_lease_ownership(
            active_status,
            lease_id=our_lease.lease_id,
            expected_epoch="wrong-epoch",
            requested_devices=(1,),
        )
    with pytest.raises(RuntimeError, match="requires explicit --coordination-epoch"):
        runner.verify_outer_lease_ownership(
            active_status,
            lease_id=our_lease.lease_id,
            expected_epoch="",
            requested_devices=(1,),
        )

    pre_other = runner.extract_other_active_lease_ids(active_status, own_lease_id=our_lease.lease_id)
    assert pre_other == (other_lease.lease_id,)

    # Before release, own lease hygiene reports released_clean=False
    before_hygiene = runner.verify_own_lease_hygiene(
        active_status,
        lease_id=our_lease.lease_id,
        coordination_epoch=our_lease.coordination_epoch,
        leased_dies=(1,),
        pre_dies_idle=True,
        post_dies_idle=True,
        pre_other_active_leases=pre_other,
    )
    assert before_hygiene["released_clean"] is False
    assert before_hygiene["own_lease_still_active"] is True

    # Release ONLY our lease; other_lease stays active -> released_clean=True & honest pre/post comparison!
    hq.release(
        "sim-a5",
        lease_id=our_lease.lease_id,
        coordination_epoch=our_lease.coordination_epoch,
        fence_token=our_lease.fence_token or None,
        quiet=True,
    )
    after_status = hq.status("sim-a5", active_only=True)
    after_hygiene = runner.verify_own_lease_hygiene(
        after_status,
        lease_id=our_lease.lease_id,
        coordination_epoch=our_lease.coordination_epoch,
        leased_dies=(1,),
        pre_dies_idle=True,
        post_dies_idle=True,
        pre_other_active_leases=pre_other,
    )
    assert after_hygiene["released_clean"] is True
    assert after_hygiene["own_lease_still_active"] is False
    assert after_hygiene["other_active_leases_count"] == 1
    assert after_hygiene["other_active_leases_untouched"] is True
    assert after_hygiene["missing_pre_other_leases"] == []

    # Clean up other_lease and prove hygiene detects when a pre-existing other lease disappeared
    hq.release(
        "sim-a5",
        lease_id=other_lease.lease_id,
        coordination_epoch=other_lease.coordination_epoch,
        fence_token=other_lease.fence_token or None,
        quiet=True,
    )
    empty_status = hq.status("sim-a5", active_only=True)
    disappeared_hygiene = runner.verify_own_lease_hygiene(
        empty_status,
        lease_id=our_lease.lease_id,
        coordination_epoch=our_lease.coordination_epoch,
        leased_dies=(1,),
        pre_dies_idle=True,
        post_dies_idle=True,
        pre_other_active_leases=pre_other,
    )
    assert disappeared_hygiene["other_active_leases_untouched"] is False
    assert disappeared_hygiene["missing_pre_other_leases"] == [other_lease.lease_id]


def test_cli_entrypoint_emits_three_metric_json_and_batches() -> None:
    """Real CLI invocation of scripts/ci/check_live_npu_matrix.py --plan-batches --json exits 0 cleanly."""
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                str(MATRIX_SCRIPT),
                "--root",
                str(REPO_ROOT),
                "--plan-batches",
                "--json",
            ),
            cwd=REPO_ROOT,
            deadline=Deadline.from_timeout(45),
        )
    )
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert payload["schema"] == "mindie-live-npu-three-metric-report/1"
    assert payload["governance_green"] is True
    assert payload["full_repo"]["mapped"] == payload["full_repo"]["required"]
    assert payload["full_repo"]["collected"] == payload["full_repo"]["required"]
    assert payload["full_repo"]["passed"] == 0
    assert len(payload["batches"]) >= 4


def test_record_live_npu_case_evidence_survives_conftest_dual_import(request: pytest.FixtureRequest) -> None:
    """Calling record_live_npu_case_evidence via tests.conftest writes into the active pytest Config evidence map."""
    from tests.conftest import record_live_npu_case_evidence

    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="direct_elf",
        graph_captured=True,
        cli_invoked=True,
    )
    ev_map = getattr(request.config, "_mindie_live_npu_case_evidence", {})
    nodeid = request.node.nodeid.replace("\\", "/")
    assert ev_map[nodeid] == {
        "execution_mode_observed": "graph",
        "execution_modes_observed": ["graph"],
        "backend_observed": "direct_elf",
        "backends_observed": ["direct_elf"],
        "graph_captured": True,
        "cli_invoked": True,
    }


def test_live_npu_report_emits_case_evidence_across_conftest_dual_import(tmp_path: Path) -> None:
    """Real pytest --live-npu-report preserves evidence recorded via `from tests.conftest import ...`."""
    rep_path = tmp_path / "evidence_report.json"
    sub_tmp = tmp_path / "sub_tmp"
    sub_tmp.mkdir(parents=True, exist_ok=True)
    nodeid = (
        "tests/gates/test_live_npu_surface_matrix.py::"
        "test_record_live_npu_case_evidence_survives_conftest_dual_import"
    )
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-m",
                "pytest",
                "-q",
                f"--basetemp={sub_tmp / 'basetemp'}",
                "--live-npu-report",
                str(rep_path),
                nodeid,
            ),
            cwd=REPO_ROOT,
            env_overrides=(
                ("TMPDIR", str(sub_tmp)),
                ("TEMP", str(sub_tmp)),
                ("TMP", str(sub_tmp)),
            ),
            deadline=Deadline.from_timeout(30),
        )
    )
    assert proc.exit_code == 0, proc.stdout.decode("utf-8", errors="replace") + proc.stderr.decode(
        "utf-8", errors="replace"
    )
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    rec = report["cases"][nodeid]
    assert rec["passed_strict"] is True
    assert rec["execution_mode_observed"] == "graph"
    assert rec["execution_modes_observed"] == ["graph"]
    assert rec["backend_observed"] == "direct_elf"
    assert rec["backends_observed"] == ["direct_elf"]
    assert rec["graph_captured"] is True
    assert rec["cli_invoked"] is True


def test_r2_14_and_r2_18_reject_bare_lease_id_expired_grant_and_runner_env_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-14 & R2-18: bare lease IDs, expired/shared/unanchored grants, and runner_env identity fail closed."""
    from tests.conftest import (
        has_verified_fault_isolation_lease,
        observe_local_live_npu_identity,
        validate_coordinator_lease_grant,
    )

    mod = _load_module("check_live_npu_matrix_r2_14_18", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    all_keys = tuple(mod.format_cell_key(c) for c in matrix_doc["cells"])
    collect_stub = mod.CollectionResult(
        ok=True,
        findings=(),
        collected_items={},
        collected_cell_keys=all_keys,
        uncollected_cell_keys=(),
        default_live_npu_timeout_s=85.0,
    )
    checkout_digest = mod.compute_worktree_source_digest(REPO_ROOT)
    base_reports = _make_full_passing_reports(matrix_doc, source_digest=checkout_digest)

    # R2-14a: conftest rejects bare MINDIE_LIVE_FAULT_LEASE_ID without a full validated coordinator grant JSON!
    monkeypatch.setenv("MINDIE_LIVE_NPU_FAULT_ISOLATED", "1")
    monkeypatch.setenv("MINDIE_LIVE_FAULT_LEASE_ID", "bare-lease-001")
    monkeypatch.setenv("MINDIE_LIVE_FAULT_COORD_EPOCH", "ep-001")
    monkeypatch.delenv("MINDIE_FAULT_ISOLATION_LEASE_JSON", raising=False)
    monkeypatch.delenv("MINDIE_ACTIVE_LEASE_JSON", raising=False)
    ok_bare, _ = has_verified_fault_isolation_lease()
    assert ok_bare is False

    # R2-14b: conftest rejects expired grant, shared mode, fence_token <= 0, and fault_isolated=False.
    valid_grant = {
        "schema": "mindie-lease-receipt/1",
        "host_alias": "a5-host",
        "lease_id": "lease-fi-999",
        "coordination_epoch": "ep-999",
        "fence_token": 11,
        "mode": "exclusive",
        "devices": [0],
        "allowed_phy_ids": [0],
        "expires_at": "2099-01-01T00:00:00+00:00",
        "fault_isolated": True,
        "released": False,
    }
    monkeypatch.setenv("MINDIE_FAULT_ISOLATION_LEASE_JSON", json.dumps(valid_grant))
    monkeypatch.setenv("MINDIE_LIVE_FAULT_LEASE_ID", "lease-fi-999")
    monkeypatch.setenv("MINDIE_LIVE_FAULT_COORD_EPOCH", "ep-999")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    ok_valid, reason_valid = has_verified_fault_isolation_lease()
    assert ok_valid is True, reason_valid

    for bad_patch, reason_substr in (
        ({"expires_at": "2020-01-01T00:00:00+00:00"}, "expired"),
        ({"mode": "shared"}, "exclusive"),
        ({"fence_token": 0}, "fence_token"),
        ({"fault_isolated": False}, "fault_isolated"),
        ({"devices": [1], "allowed_phy_ids": [1]}, "visible"),
    ):
        bad = dict(valid_grant)
        bad.update(bad_patch)
        grant_out, reason = validate_coordinator_lease_grant(
            bad,
            require_fault_isolated=True,
            visible_devices=("0",),
        )
        assert grant_out is None, f"expected rejection for {bad_patch}"
        assert reason_substr in reason, f"expected {reason_substr!r} in {reason!r}"
        monkeypatch.setenv("MINDIE_FAULT_ISOLATION_LEASE_JSON", json.dumps(bad))
        ok_bad, _ = has_verified_fault_isolation_lease()
        assert ok_bad is False

    # R2-14c: matrix checker rejects bare lease_id (no grant) and expired/shared grants on fault-isolated cells!
    bare_fi_reports = copy.deepcopy(base_reports)
    for r in bare_fi_reports:
        if r["environment"]["fault_isolated"]:
            r["environment"]["fault_isolation_grant"] = None
            r["environment"]["lease_grant"] = None
    rep_bare_fi = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=bare_fi_reports,
        root=REPO_ROOT,
    )
    assert rep_bare_fi["all_green"] is False
    assert len(rep_bare_fi["full_repo"]["gaps"]["missing_fault_isolation_lease_cells"]) == 3

    expired_fi_reports = copy.deepcopy(base_reports)
    for r in expired_fi_reports:
        if r["environment"]["fault_isolated"]:
            r["environment"]["fault_isolation_grant"]["expires_at"] = "2026-12-19T00:00:00+00:00"
            r["environment"]["lease_grant"]["expires_at"] = "2026-12-19T00:00:00+00:00"
    rep_exp_fi = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=expired_fi_reports,
        root=REPO_ROOT,
    )
    assert rep_exp_fi["all_green"] is False
    assert len(rep_exp_fi["full_repo"]["gaps"]["missing_fault_isolation_lease_cells"]) == 3

    # R2-18a: conftest observe_local_live_npu_identity NEVER trusts runner_env fallback when npu-smi is unavailable!
    with monkeypatch.context() as mp:
        mp.setenv("PATH", "")
        mp.setenv("MINDIE_LIVE_OBSERVED_SKU", "Ascend950DT_9582")
        mp.setenv("MINDIE_LIVE_OBSERVED_TOPOLOGY", "2die_ub")
        obs_sku, obs_topo, obs_src = observe_local_live_npu_identity(
            ["0", "1"],
            env_sku="Ascend950DT_9582",
            env_topo="2die_ub",
            live_flag=True,
        )
    assert obs_sku == ""
    assert obs_topo == "unknown"
    assert obs_src == "unverified_runner_env"

    # R2-18b: matrix checker rejects runner_env / unverified_runner_env / missing identity_observation_source!
    for bad_src in ("runner_env", "unverified_runner_env", ""):
        env_fallback_reports = copy.deepcopy(base_reports)
        for r in env_fallback_reports:
            if r["environment"]["mindie_live_npu"] and r["environment"]["observed_topology"] == "2die_ub":
                r["environment"]["identity_observation_source"] = bad_src
        rep_unver = mod.compute_three_metric_report(
            denom,
            matrix_doc,
            governance_findings=(),
            ast_findings=(),
            collection_result=collect_stub,
            execution_reports=env_fallback_reports,
            root=REPO_ROOT,
        )
        assert rep_unver["all_green"] is False, f"bad identity_observation_source={bad_src!r} must fail"
        assert len(rep_unver["full_repo"]["gaps"]["unverified_identity_cells"]) > 0


def test_r2_19_operation_aware_obligations_and_independent_denominator() -> None:
    """R2-19: mutating a BIU operation name fails exact 7-tuple obligation checks without shrinking denominator."""
    mod = _load_module("check_live_npu_matrix_r2_19", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))
    orig_required = len(matrix_doc["cells"])

    # Mutate BIU positive operation name from op_pipe_biu_db_cli -> unrelated_op_name
    mutated = copy.deepcopy(matrix_doc)
    biu_cell = next(
        c
        for c in mutated["cells"]
        if c["surface_id"] == "cli:profiler/op-pipe" and c["backend"] == "biu_perf" and c["polarity"] == "positive"
    )
    biu_cell["operation"] = "unrelated_op_name"
    gov = mod.validate_matrix_governance(denom, mutated, future_doc)
    codes = {f.code for f in gov}
    assert "MISSING_REQUIRED_CELL_OBLIGATION" in codes
    assert "UNEXPECTED_MAPPED_CELL_FOR_OBLIGATION_SURFACE" in codes
    assert any(
        f.code == "MISSING_REQUIRED_CELL_OBLIGATION"
        and "cli:profiler/op-pipe::op_pipe_biu_db_cli/" in f.subject
        for f in gov
    )
    assert any(
        f.code == "UNEXPECTED_MAPPED_CELL_FOR_OBLIGATION_SURFACE"
        and "cli:profiler/op-pipe/unrelated_op_name/" in f.subject
        for f in gov
    )
    rep = mod.compute_three_metric_report(
        denom,
        mutated,
        governance_findings=gov,
        ast_findings=(),
        collection_result=None,
    )
    assert rep["governance_green"] is False
    assert rep["full_repo"]["required"] >= orig_required


def test_r2_19_changed_subset_uses_independent_denominator_never_shrinks() -> None:
    """R2-19 (#152): changed_subset uses the same independent obligation/denominator formula as full_repo."""
    mod = _load_module("check_live_npu_matrix_r2_19_changed", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))

    # 1. Baseline healthy matrix with changed_files targeting cli:profiler/op-pipe's owner_path.
    prof_changed = ["mindie_agent/profiler/cli/main.py"]
    rep_base = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=None,
        changed_files=prof_changed,
    )
    orig_changed_req = rep_base["changed_subset"]["required"]
    assert orig_changed_req > 0
    assert rep_base["changed_subset"]["mapped"] == orig_changed_req

    # 2. Deleting BOTH npu_compute cells on cli:profiler/op-pipe MUST NOT shrink changed_subset['required']!
    pruned = copy.deepcopy(matrix_doc)
    pruned["cells"] = [
        c
        for c in pruned["cells"]
        if not (c["surface_id"] == "cli:profiler/op-pipe" and c["backend"] == "npu_compute")
    ]
    gov_pruned = mod.validate_matrix_governance(denom, pruned, future_doc)
    rep_pruned = mod.compute_three_metric_report(
        denom,
        pruned,
        governance_findings=gov_pruned,
        ast_findings=(),
        collection_result=None,
        changed_files=prof_changed,
    )
    assert rep_pruned["changed_subset"]["required"] == orig_changed_req
    assert rep_pruned["changed_subset"]["mapped"] == orig_changed_req - 2
    assert len(rep_pruned["changed_subset"]["gaps"]["missing_required_obligations"]) >= 2

    # 3. Mutating BIU operation name on cli:profiler/op-pipe MUST NOT shrink changed_subset['required']!
    mutated = copy.deepcopy(matrix_doc)
    biu_cell = next(
        c
        for c in mutated["cells"]
        if c["surface_id"] == "cli:profiler/op-pipe"
        and c["backend"] == "biu_perf"
        and c["polarity"] == "positive"
    )
    biu_cell["operation"] = "mutated_biu_op_changed_subset"
    gov_mut = mod.validate_matrix_governance(denom, mutated, future_doc)
    rep_mut = mod.compute_three_metric_report(
        denom,
        mutated,
        governance_findings=gov_mut,
        ast_findings=(),
        collection_result=None,
        changed_files=prof_changed,
    )
    assert rep_mut["changed_subset"]["required"] == orig_changed_req
    assert rep_mut["changed_subset"]["mapped"] == orig_changed_req - 1
    assert len(rep_mut["changed_subset"]["gaps"]["missing_required_obligations"]) == 1
    assert len(rep_mut["changed_subset"]["gaps"]["unexpected_mapped_cells"]) == 1

    # 4. Deleting a cell on a changed non-obligation drives_hardware surface keeps min required >= 2 for that surface.
    native_path = "mindie_agent/kernel/native/acl_graph_elf_launcher.cpp"
    rep_nat_base = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=None,
        changed_files=[native_path],
    )
    orig_nat_req = rep_nat_base["changed_subset"]["required"]
    assert orig_nat_req >= 2 and rep_nat_base["changed_subset"]["mapped"] == orig_nat_req
    pruned_nat = copy.deepcopy(matrix_doc)
    drop_idx = next(
        idx
        for idx, c in enumerate(pruned_nat["cells"])
        if c["surface_id"] == "native:acl_graph_elf_launcher.cpp" and c["polarity"] == "negative"
    )
    pruned_nat["cells"].pop(drop_idx)
    gov_nat = mod.validate_matrix_governance(denom, pruned_nat, future_doc)
    rep_nat_pruned = mod.compute_three_metric_report(
        denom,
        pruned_nat,
        governance_findings=gov_nat,
        ast_findings=(),
        collection_result=None,
        changed_files=[native_path],
    )
    assert rep_nat_pruned["changed_subset"]["required"] == orig_nat_req
    assert rep_nat_pruned["changed_subset"]["mapped"] == orig_nat_req - 1

    # 5. Unrelated doc file still yields required == 0 / 'N/A'; test-only & directory owner_path match cleanly.
    rep_doc = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=None,
        changed_files=["README.md"],
    )
    assert rep_doc["changed_subset"]["required"] == 0
    assert rep_doc["changed_subset"]["mapped_ratio"] == "N/A"

    rep_test_only = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=None,
        changed_files=["tests/gates/test_live_npu_surface_matrix.py"],
    )
    assert rep_test_only["changed_subset"]["required"] > 0
    assert rep_test_only["changed_subset"]["mapped"] == rep_test_only["changed_subset"]["required"]

    rep_dir_owner = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=None,
        changed_files=["mindie_agent/sim/cli/main.py"],
    )
    assert rep_dir_owner["changed_subset"]["required"] > 0
    assert rep_dir_owner["changed_subset"]["mapped"] == rep_dir_owner["changed_subset"]["required"]


def test_r2_20_explicit_mode_backend_cli_evidence_compile_only_guard_and_registered_live_nodes() -> None:
    """R2-20: non-JIT live cells require explicit mode/backend/graph/CLI evidence; compile_only requires compiler tool;
    all 3 previously unmapped live tests are registered in the matrix."""
    mod = _load_module("check_live_npu_matrix_r2_20", MATRIX_SCRIPT)
    denom = mod.discover_independent_denominator(REPO_ROOT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    future_doc = json.loads(FUTURE_PATH.read_text(encoding="utf-8"))
    all_keys = tuple(mod.format_cell_key(c) for c in matrix_doc["cells"])
    collect_stub = mod.CollectionResult(
        ok=True,
        findings=(),
        collected_items={},
        collected_cell_keys=all_keys,
        uncollected_cell_keys=(),
        default_live_npu_timeout_s=85.0,
    )
    checkout_digest = mod.compute_worktree_source_digest(REPO_ROOT)
    base_reports = _make_full_passing_reports(matrix_doc, source_digest=checkout_digest)

    # 20a: Omitting execution_mode_observed on a non-JIT eager live test fails execution_mode_mismatch_cells!
    comm_node = "tests/kernel/test_comm_fusion_live_npu.py::test_live_comm_fusion_2die_ub_bf16_sync_overlap_and_lowbit"
    no_mode_reports = copy.deepcopy(base_reports)
    for r in no_mode_reports:
        if comm_node in r["cases"]:
            r["cases"][comm_node]["execution_mode_observed"] = None
            r["cases"][comm_node]["execution_modes_observed"] = []
    rep_no_mode = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=no_mode_reports,
        root=REPO_ROOT,
    )
    assert rep_no_mode["all_green"] is False
    assert any("target_kit:comm_fusion_bench/" in k for k in rep_no_mode["full_repo"]["gaps"]["execution_mode_mismatch_cells"])

    # 20b: Omitting graph_captured on a non-JIT graph live cell fails execution_mode_mismatch_cells!
    combat_graph_node = (
        "tests/kernel/test_combat_scenarios_live_npu.py::"
        "test_live_combat_01_direct_elf_queued_launcher_and_graph_lifetime"
    )
    no_graph_reports = copy.deepcopy(base_reports)
    for r in no_graph_reports:
        if combat_graph_node in r["cases"]:
            r["cases"][combat_graph_node]["graph_captured"] = None
    rep_no_graph = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=no_graph_reports,
        root=REPO_ROOT,
    )
    assert rep_no_graph["all_green"] is False
    assert len(rep_no_graph["full_repo"]["gaps"]["execution_mode_mismatch_cells"]) > 0

    # 20c: Setting cli_invoked=False on a live cli:* cell (cli:kernel/comm-fusion) fails execution_mode_mismatch_cells!
    comm_cli_node = "tests/kernel/test_comm_fusion_live_npu.py::test_live_comm_fusion_cli_bench_2die"
    no_cli_reports = copy.deepcopy(base_reports)
    for r in no_cli_reports:
        if comm_cli_node in r["cases"]:
            r["cases"][comm_cli_node]["cli_invoked"] = False
    rep_no_cli = mod.compute_three_metric_report(
        denom,
        matrix_doc,
        governance_findings=(),
        ast_findings=(),
        collection_result=collect_stub,
        execution_reports=no_cli_reports,
        root=REPO_ROOT,
    )
    assert rep_no_cli["all_green"] is False
    assert any(k.startswith("cli:kernel/comm-fusion/") for k in rep_no_cli["full_repo"]["gaps"]["execution_mode_mismatch_cells"])

    # 20d: compile_only cell declaring tools=[] fails COMPILE_ONLY_WITHOUT_COMPILER_TOOL governance check!
    bad_compile_only = copy.deepcopy(matrix_doc)
    co_cell = next(c for c in bad_compile_only["cells"] if c["execution_mode"] == "compile_only")
    co_cell["resource_requirements"]["tools"] = []
    gov_co = mod.validate_matrix_governance(denom, bad_compile_only, future_doc)
    assert any(f.code == "COMPILE_ONLY_WITHOUT_COMPILER_TOOL" for f in gov_co)

    # 20e: All 3 previously unmapped live tests are now registered in tests/live_npu_surface_matrix.json!
    all_mapped_nodes = {str(n) for c in matrix_doc["cells"] for n in c["node_ids"]}
    for expected_suffix in (
        "test_live_jit_r07_honest_shadow_catches_status_error_and_input_aliasing",
        "test_live_s08a_npu_check_unsupported_capability_characterization",
        "test_live_milestone_e2e_s01_to_s05_production_cli_attribution_ledger_and_rollback",
    ):
        assert any(n.endswith(f"::{expected_suffix}") for n in all_mapped_nodes), f"missing {expected_suffix}"


def test_r2_34_xdist_merger_rejects_missing_duplicate_and_corrupt_worker_shards() -> None:
    """R2-34 unit veto: controller shard mergers reject missing workers, duplicates, and case collisions."""
    from tests.conftest import merge_xdist_worker_collections, merge_xdist_worker_reports

    def _mk_report(worker_id: str, nodeids: list[str], *, sku: str = "Ascend950DT_9582") -> dict[str, Any]:
        return {
            "schema": "mindie-live-npu-pytest-report/1",
            "exitstatus": 0,
            "worker_id": worker_id,
            "workercount": 2,
            "executed_count": len(nodeids),
            "environment": {
                "observed_sku": sku,
                "observed_topology": "1die",
                "identity_observation_source": "local_npu_smi",
                "visible_devices": ["0"],
                "allowed_phy_ids": ["0"],
                "mindie_live_npu": True,
                "source_digest": "a" * 64,
                "lease_id": "lease-001",
                "coordination_epoch": "ep-001",
                "fault_isolated": False,
                "fault_isolation_lease_id": "",
                "fault_isolation_coordination_epoch": "",
            },
            "collected_nodeids": list(nodeids),
            "duplicate_nodeids": [],
            "cases": {nid: {"nodeid": nid, "passed_strict": True} for nid in nodeids},
        }

    merged = merge_xdist_worker_reports(
        [_mk_report("gw0", ["t::a", "t::b"]), _mk_report("gw1", ["t::c"])],
        expected_workers=("gw0", "gw1"),
    )
    assert sorted(merged["cases"].keys()) == ["t::a", "t::b", "t::c"]
    assert merged["xdist"]["mode"] == "controller_merged"
    assert merged["xdist"]["worker_count"] == 2

    # Missing worker gw1 -> ValueError
    with pytest.raises(ValueError, match="missing xdist worker"):
        merge_xdist_worker_reports(
            [_mk_report("gw0", ["t::a"])],
            expected_workers=("gw0", "gw1"),
        )

    # Duplicate worker gw0 -> ValueError
    with pytest.raises(ValueError, match="duplicate xdist worker"):
        merge_xdist_worker_reports(
            [_mk_report("gw0", ["t::a"]), _mk_report("gw0", ["t::b"])],
            expected_workers=("gw0", "gw1"),
        )

    # Duplicate case across workers -> ValueError
    with pytest.raises(ValueError, match="duplicate case"):
        merge_xdist_worker_reports(
            [_mk_report("gw0", ["t::a"]), _mk_report("gw1", ["t::a"])],
            expected_workers=("gw0", "gw1"),
        )

    # Environment SKU mismatch across workers -> ValueError
    with pytest.raises(ValueError, match="inconsistent environment"):
        merge_xdist_worker_reports(
            [
                _mk_report("gw0", ["t::a"], sku="Ascend950DT_9582"),
                _mk_report("gw1", ["t::b"], sku="Ascend910_9362"),
            ],
            expected_workers=("gw0", "gw1"),
        )

    # Collection merger checks identical worker integrity
    c0 = {
        "schema": "mindie-live-npu-collect/1",
        "worker_id": "gw0",
        "workercount": 2,
        "default_live_npu_timeout_s": 85.0,
        "live_npu_max_case_timeout_s": 90.0,
        "total_collected": 2,
        "items": {"t::a": {"markers": [], "timeout_s": 30.0}, "t::b": {"markers": [], "timeout_s": 30.0}},
        "duplicate_nodeids": [],
    }
    c1 = {
        "schema": "mindie-live-npu-collect/1",
        "worker_id": "gw1",
        "workercount": 2,
        "default_live_npu_timeout_s": 85.0,
        "live_npu_max_case_timeout_s": 90.0,
        "total_collected": 2,
        "items": {"t::a": {"markers": [], "timeout_s": 30.0}, "t::b": {"markers": [], "timeout_s": 30.0}},
        "duplicate_nodeids": [],
    }
    mc = merge_xdist_worker_collections([c0, c1], expected_workers=("gw0", "gw1"))
    assert len(mc["items"]) == 2
    assert mc["xdist"]["worker_count"] == 2
    with pytest.raises(ValueError, match="missing xdist worker"):
        merge_xdist_worker_collections([c0], expected_workers=("gw0", "gw1"))


def test_r2_34_real_xdist_parallel_report_and_collect_aggregation(tmp_path: Path) -> None:
    """R2-34 end-to-end: real `pytest -n 4` preserves all 12 cases & evidence with zero overwrites or loss."""
    sample = tmp_path / "test_xdist_parallel_evidence.py"
    lines = [
        "import pytest",
        "from tests.conftest import record_live_npu_case_evidence",
        "",
    ]
    expected_ids: list[str] = []
    for idx in range(12):
        fn = f"test_parallel_case_{idx:02d}"
        mode = "graph" if idx % 3 == 0 else "eager"
        backend = "direct_elf" if idx % 2 == 0 else "hccl"
        cli_flag = idx % 4 == 0
        lines.extend(
            [
                f"def {fn}(request):",
                "    record_live_npu_case_evidence(",
                "        request,",
                f"        execution_mode={mode!r},",
                f"        backend={backend!r},",
                f"        graph_captured={True if mode == 'graph' else None!r},",
                f"        cli_invoked={cli_flag!r},",
                "    )",
                f"    assert {idx} >= 0",
                "",
            ]
        )
        expected_ids.append(fn)
    atomic_write_text(sample, "\n".join(lines) + "\n")

    rep_path = tmp_path / "xdist_report.json"
    col_path = tmp_path / "xdist_collect.json"
    sub_tmp = tmp_path / "sub_tmp"
    sub_tmp.mkdir(parents=True, exist_ok=True)
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-n",
                "4",
                "--dist",
                "load",
                "-p",
                "no:cacheprovider",
                "-c",
                str(REPO_ROOT / "pyproject.toml"),
                "-o",
                "addopts=-ra --strict-markers",
                f"--basetemp={sub_tmp / 'basetemp'}",
                "-p",
                "tests.conftest",
                "--live-npu-report",
                str(rep_path),
                "--live-npu-collect-out",
                str(col_path),
                str(sample),
            ),
            cwd=REPO_ROOT,
            env_overrides=(
                ("TMPDIR", str(sub_tmp)),
                ("TEMP", str(sub_tmp)),
                ("TMP", str(sub_tmp)),
            ),
            deadline=Deadline.from_timeout(45),
        )
    )
    combined = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace")
    assert proc.exit_code == 0, combined
    assert rep_path.is_file(), combined
    assert col_path.is_file(), combined

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["schema"] == "mindie-live-npu-pytest-report/1"
    assert rep["xdist"]["mode"] == "controller_merged"
    assert rep["xdist"]["worker_count"] == 4
    assert len(rep["xdist"]["workers"]) == 4
    assert len(rep["cases"]) == 12, f"lost/overwritten cases under -n 4: {sorted(rep['cases'])}"
    assert rep["duplicate_nodeids"] == []
    for idx, fn in enumerate(expected_ids):
        matches = [v for k, v in rep["cases"].items() if k.endswith(f"::{fn}")]
        assert len(matches) == 1, f"expected 1 record for {fn}, got {matches}"
        rec = matches[0]
        assert rec["passed_strict"] is True
        expected_mode = "graph" if idx % 3 == 0 else "eager"
        expected_backend = "direct_elf" if idx % 2 == 0 else "hccl"
        assert rec["execution_mode_observed"] == expected_mode
        assert rec["backend_observed"] == expected_backend
        assert rec["graph_captured"] is (True if expected_mode == "graph" else None)
        assert rec["cli_invoked"] is (idx % 4 == 0)

    col = json.loads(col_path.read_text(encoding="utf-8"))
    assert col["schema"] == "mindie-live-npu-collect/1"
    assert col["xdist"]["mode"] == "controller_merged"
    assert col["xdist"]["worker_count"] == 4
    assert len(col["items"]) == 12
    assert col["duplicate_nodeids"] == []

    # Verify shard staging directories were cleaned up after atomic merge.
    leftover_shards = list(tmp_path.glob(".*.xdist_shards.*"))
    assert leftover_shards == [], f"leftover xdist shard dirs: {leftover_shards}"


def test_multinode_cell_cross_report_evaluation_and_not_executed_honesty() -> None:
    """#170/#171: Multi-node cells split across matching same-digest batch reports pass when all nodes pass,
    report not_executed when a sibling node never ran, and still reject failures/reruns/digest mismatches."""
    mod = _load_module("check_live_npu_matrix_multinode", MATRIX_SCRIPT)
    matrix_doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    cell = next(
        c
        for c in matrix_doc["cells"]
        if c["surface_id"] == "target_kit:direct_elf_harness"
        and c["operation"] == "aba_graph_replay_and_attribution"
        and len(c["node_ids"]) >= 2
    )
    nid_a, nid_b = cell["node_ids"][0], cell["node_ids"][1]
    digest = "a" * 64

    def _mk_case(nid: str, *, passed: bool = True, attempts_failed: int = 0) -> dict[str, Any]:
        return {
            "nodeid": nid,
            "setup_outcome": "passed",
            "call_outcome": "passed" if passed else "failed",
            "teardown_outcome": "passed",
            "attempts_failed": attempts_failed,
            "skipped": False,
            "xfailed": False,
            "xpassed": False,
            "timed_out": False,
            "total_duration_s": 12.0,
            "passed_strict": passed and attempts_failed == 0,
            "execution_mode_observed": "graph",
            "execution_modes_observed": ["graph"],
            "backend_observed": "direct_elf",
            "backends_observed": ["direct_elf"],
            "graph_captured": True,
            "cli_invoked": False,
        }

    def _mk_batch(cases: dict[str, Any], *, src_digest: str = digest) -> dict[str, Any]:
        return {
            "schema": "mindie-live-npu-pytest-report/1",
            "environment": {
                "mindie_live_npu": True,
                "observed_sku": cell["sku"],
                "observed_topology": cell["topology"],
                "identity_observation_source": "local_npu_smi",
                "visible_devices": ["0"],
                "allowed_phy_ids": ["0"],
                "source_digest": src_digest,
                "fault_isolated": False,
            },
            "cases": cases,
        }

    rep_a = _mk_batch({nid_a: _mk_case(nid_a, passed=True)})
    rep_b_ok = _mk_batch({nid_b: _mk_case(nid_b, passed=True)})
    rep_b_fail = _mk_batch({nid_b: _mk_case(nid_b, passed=False, attempts_failed=1)})
    rep_b_stale = _mk_batch({nid_b: _mk_case(nid_b, passed=True)}, src_digest="b" * 64)

    # 1. Partial execution (nid_a passed, nid_b never executed) -> not_executed (NEVER failed!)
    ok_partial, reason_partial = mod._evaluate_cell_against_reports(
        cell,
        [rep_a],
        expected_source_digest=digest,
        cross_batch_digest_inconsistent=False,
    )
    assert ok_partial is False and reason_partial == "not_executed"

    # 2. Split across 2 valid same-digest matching batch reports -> passed!
    ok_split, reason_split = mod._evaluate_cell_against_reports(
        cell,
        [rep_a, rep_b_ok],
        expected_source_digest=digest,
        cross_batch_digest_inconsistent=False,
    )
    assert ok_split is True and reason_split == "passed"

    # 3. nid_a passed in Batch A, nid_b failed in Batch B -> failed (not passed, not rerun_masked!)
    ok_fail, reason_fail = mod._evaluate_cell_against_reports(
        cell,
        [rep_a, rep_b_fail],
        expected_source_digest=digest,
        cross_batch_digest_inconsistent=False,
    )
    assert ok_fail is False and reason_fail == "failed"

    # 4. nid_a passed in Batch A, nid_b failed in Batch B then passed on rerun in Batch C -> rerun_masked_failure!
    ok_rerun, reason_rerun = mod._evaluate_cell_against_reports(
        cell,
        [rep_a, rep_b_fail, rep_b_ok],
        expected_source_digest=digest,
        cross_batch_digest_inconsistent=False,
    )
    assert ok_rerun is False and reason_rerun == "rerun_masked_failure"

    # 5. Split across 2 reports with mismatched source_digest -> source_digest_mismatch!
    ok_stale, reason_stale = mod._evaluate_cell_against_reports(
        cell,
        [rep_a, rep_b_stale],
        expected_source_digest=digest,
        cross_batch_digest_inconsistent=True,
    )
    assert ok_stale is False and reason_stale == "source_digest_mismatch"
