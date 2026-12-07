# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Advisor solver receipts, calibration custody, launch bundles, and worker isolation."""

from __future__ import annotations

import ast
import base64
import json
import shlex
import struct
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.workflows import model_advisor
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CalibrationSkuMismatchError,
    CampaignSpecMismatchError,
    CampaignState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import CampaignKernel, compute_idempotency_key
from mindie_agent.workflows.model_advisor import (
    _DEFAULT_SIM_WORKER_TIMEOUT_S,
    ADVISOR_REPORT_SCHEMA,
    AdvisorUsageError,
    _resolve_sim_worker_timeout_s,
    build_model_advisor_campaign_spec,
    inspect_model_blueprint,
    rank_parallel_strategies,
    resolve_sku_profile,
    resume_model_advisor,
    run_model_advisor,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ADVISOR_PY = REPO_ROOT / "mindie_agent" / "workflows" / "model_advisor.py"
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"


@pytest.mark.tier0
def test_ad001_default_worker_budget_scales_and_explicit_deadlines_are_preserved(monkeypatch):
    monkeypatch.delenv("MINDIE_WORKFLOW_SIM_TIMEOUT_S", raising=False)
    assert _resolve_sim_worker_timeout_s(world_size=16) == _DEFAULT_SIM_WORKER_TIMEOUT_S * 64
    assert _resolve_sim_worker_timeout_s(150, world_size=16) == 150
    monkeypatch.setenv("MINDIE_WORKFLOW_SIM_TIMEOUT_S", "300")
    assert _resolve_sim_worker_timeout_s(world_size=16) == 300


@pytest.mark.tier0
def test_worker_keeps_budget_exhausted_incumbent_without_requiring_a_launcher(tmp_path, monkeypatch):
    solve = {
        "domain_outcome": "partial", "feasible": True, "error_code": "SIM_BUDGET_EXHAUSTED",
        "coverage_receipt": {"status": "deadline_exceeded", "unresolved_candidates": 3},
    }
    result = {"solve": solve, "dev_zero_ctx_verified": True, "stack_representable_only": True}
    bridge = SimpleNamespace(assert_dev_zero_ctx=lambda: None, rank_sim_advisor_strategies=lambda *a, **kw: result)
    monkeypatch.setattr(model_advisor, "_load_sim_bridge", lambda: bridge)
    request, response = tmp_path / "req.json", tmp_path / "resp.json"
    request.write_text(json.dumps({
        "model": "qwen3-8b", "sku": "Ascend910_9392", "deployment_mode": "colocated",
        "stack": "vllm-ascend", "max_model_len": 4096, "render_launch": True,
    }), encoding="utf-8")

    assert model_advisor._run_sim_rank_worker_cli(["--_sim-rank-worker", str(request), str(response)]) == 0
    assert json.loads(response.read_text(encoding="utf-8")) == {"ok": True, "result": result}
    assert model_advisor._validate_sim_result(result) == solve


@pytest.mark.tier1
def test_ad002_ad003_ranks_follow_goodput_and_count_exact_failures(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
        "intermediate_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 32768,
        "max_position_embeddings": 4096, "torch_dtype": "bfloat16", "tie_word_embeddings": True,
    }), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = run_model_advisor(
        model=config, sku="Ascend910_9392", num_cards=2, num_nodes=1,
        max_model_len=128, max_num_seqs=2, prompt_tokens=32, output_tokens=4,
        ttft_slo_ms=1000, tpot_slo_ms=50, target="local", force_local=True, auto_calibration=False,
        out_dir=out_dir, options=WorkflowRunOptions(state_dir=tmp_path / "state", workers=1),
    )
    assert summary.exit_code is ExitCode.OK
    report = json.loads((out_dir / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert report["coverage_receipt"]["status"] == "complete"
    assert tuple(report[key] for key in ("evaluated_count", "feasible_count", "infeasible_count")) == (4, 4, 0)
    assert type(report["infeasible_count"]) is int
    assert [(row["rank"], row["strategy_id"]) for row in report["feasible_strategies"]] == [
        (1, "tp1_pp1_ep1_dp2"),
        (2, "tp1_pp1_ep1_dp1"),
        (3, "tp1_pp2_ep1_dp1"),
        (4, "tp2_pp1_ep1_dp1"),
    ]
    goodput = [row["goodput_tps_per_die"] for row in report["feasible_strategies"]]
    assert goodput == sorted(goodput, reverse=True) and goodput[-1] > 0


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], int]],
) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes = hbytes.ljust((len(hbytes) + 7) // 8 * 8, b" ")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * offset))


def _make_tiny_checkpoint(base: Path, *, num_layers: int = 1) -> Path:
    model_dir = base / f"llama_{num_layers}l_bf16"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "llama",
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "model.embed_tokens.weight": ("BF16", [8, 4], 64),
        **{
            f"model.layers.{layer}.{weight}": ("BF16", shape, 64)
            for layer in range(num_layers)
            for weight, shape in (
                ("self_attn.q_proj.weight", [8, 4]),
                ("self_attn.k_proj.weight", [4, 8]),
                ("mlp.gate_proj.weight", [4, 8]),
            )
        },
        "lm_head.weight": ("BF16", [8, 4], 64),
    }
    _write_safetensors(model_dir / shard_name, tensors)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}),
        encoding="utf-8",
        newline="\n",
    )
    return model_dir


def _write_calibration_bundle(
    path: Path,
    *,
    sku: str,
    soc_arch: str,
    l0_families: dict[str, dict[str, Any]] | None = None,
    stack_fingerprint: str = "cal-test-vllm-cann9.2-0123456789abcdef",
) -> Path:
    doc = {
        "schema": "mindie-calibration-bundle/1",
        "privacy_verified": True,
        "bundle_version": 1,
        "bundle_tier": "phase_b_sim_aligned",
        "stack_fingerprint": stack_fingerprint,
        "env_fingerprint_id": f"env-{sku.lower()}-cann9.2-0123456789abcdef",
        "target_stack": {
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": "25.5.0",
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.2",
        },
        "empirical_summary": {
            "l0_families": l0_families
            or {
                "matmul": {"meas_p50_us": 98.0, "baseline_us": 100.0, "qualified": 4},
            },
            "hccl_summary": {"allreduce_bw_gbps": 182.0},
        },
        "sim_alignment": {
            "present": True,
            "phase": "phase_b_sim_aligned",
            "covered_families": sorted(set((l0_families or {"matmul": {}}).keys()) | {"hccl"}),
            "baseline_fallback_families": ["gmm", "mla", "fia", "moe", "norm", "quant", "recurrent", "dma"],
        },
    }
    doc["artifacts"] = []
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def short_worker_tempdir(isolate_host_environment, monkeypatch):
    if sys.platform != "linux":
        yield
        return
    # The child makes a multiprocessing socket under TMPDIR on Linux.
    with tempfile.TemporaryDirectory(prefix="mindie-adv-", dir="/tmp") as directory:
        monkeypatch.setenv("TMPDIR", directory)
        monkeypatch.setattr(tempfile, "tempdir", directory)
        yield


@pytest.fixture(autouse=True)
def fixed_host_telemetry(monkeypatch):
    from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
    from mindie_agent.offload import router

    route = router.route_workload

    def ram_checker(*, min_available_bytes):
        return LocalRamCheckResult(True, 48 * 1024**3, min_available_bytes, 64 * 1024**3, PlatformKind.LINUX)

    def route_with_fixture(policy, **kwargs):
        if kwargs.get("local_probe") is None:
            kwargs["local_probe"] = router.LocalProbeSnapshot(
                cpu_count=4, total_ram_gib=64, available_ram_gib=48,
                c11_accel_available=True, c11_accel_active=True,
            )
        return route(policy, ram_checker=ram_checker, **kwargs)

    monkeypatch.setattr(router, "route_workload", route_with_fixture)


@pytest.fixture
def advisor_worker_at_ssh_boundary():
    """Run the real worker on this machine and record the request sent across SSH."""
    requests: list[tuple[str, dict[str, Any]]] = []

    def run(host: str, command: str, _cwd: str | None, timeout_s: float) -> RemoteExecResult:
        tokens = shlex.split(command)
        first = tokens.index("--_sim-rank-worker-b64")
        last = next((idx for idx in range(first + 1, len(tokens)) if tokens[idx] in (")", "||", ";")), len(tokens))
        worker_args = tokens[first:last]
        request = json.loads(base64.b64decode("".join(worker_args[1:]), validate=True))
        requests.append((host, request))
        proc = run_owned(ProcessSpec(
            (sys.executable, "-m", "mindie_agent.workflows.model_advisor", *worker_args),
            Deadline.from_timeout(timeout_s),
        ))
        assert proc.exit_code == 0, (proc.timed_out, proc.stderr.decode(errors="replace"))
        return RemoteExecResult(True, 0, proc.stdout.decode(), proc.stderr.decode())

    return run, requests


@pytest.mark.tier0
def test_phase_b_isolation_ast_and_deployment_mode_guard(
    tmp_path: Path,
) -> None:
    """ISO-03/04/05: zero direct mindie_sim/torch/torch_npu/safetensors imports + DEV-ZERO-CTX fail-closed."""
    source = MODEL_ADVISOR_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODEL_ADVISOR_PY))

    forbidden = {"mindie_sim", "torch", "torch_npu", "safetensors"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden, f"Forbidden from-import: {node.module}"

    # Verify bridges are NEVER imported at module top level (strictly lazy inside def).
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert not alias.name.startswith("mindie_agent.integrations")
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            assert not stmt.module.startswith("mindie_agent.integrations")

    model_dir = _make_tiny_checkpoint(tmp_path)
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "out"

    # Domain-1: deployment_mode="auto" fails closed with ExitCode.USAGE_ERROR and 0 disk writes.
    with pytest.raises(AdvisorUsageError) as bad_mode:
        run_model_advisor(
            model=model_dir,
            sku="Ascend910B4-1",
            deployment_mode="auto",
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir),
        )
    assert bad_mode.value.exit_code is ExitCode.USAGE_ERROR
    assert bad_mode.value.error_code == "INVALID_DEPLOYMENT_MODE"
    assert _snapshot_tree(state_dir) == {}
    assert _snapshot_tree(out_dir) == {}

@pytest.mark.tier1
def test_advisor_solver_receipt_and_zero_data_mutation(tmp_path: Path) -> None:
    """Run the canonical solver in the isolated worker and publish its plan."""
    data_before = _snapshot_tree(SIM_DATA_DIR)
    model_dir = _make_tiny_checkpoint(tmp_path)
    state_dir = tmp_path / "campaigns_real"
    out_dir = tmp_path / "out_real"

    summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910B4-1",
        num_cards=2,
        num_nodes=1,
        max_model_len=256,
        max_num_seqs=4,
        prompt_tokens=128,
        output_tokens=16,
        stack="vllm-ascend",
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="adv_real_phase_b"),
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK

    report_path = out_dir / "advisor_report.v1.json"
    assert report_path.is_file()
    assert report_path.stat().st_size < SUMMARY_MAX_BYTES

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == ADVISOR_REPORT_SCHEMA
    assert report["engine_tier"] == "phase_b_sim_causal"
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["dev_zero_ctx_verified"] is True
    assert report["domain_outcome"] == "ok"
    assert report["calibration_overlay"]["applied"] is False

    sim_rank = report["sim_causal_ranking"]
    assert sim_rank["feasible"] is True
    assert sim_rank["provenance"] == "sim-builtin-baseline"
    assert sim_rank["predicted"]["tpot_ms"] > 0.0
    assert sim_rank["predicted"]["ttft_ms"] > 0.0
    assert sim_rank["predicted"]["goodput_tps_per_die"] > 0.0
    assert 0.0 <= sim_rank["efficiency_4d"]["roofline_efficiency"] <= 1.0
    assert report["recommended"]["tpot_ms"] == sim_rank["predicted"]["tpot_ms"]
    assert report["recommended"]["kpi_receipt"] == report["serving_plan"]["kpi_receipt"]

    sheets = report["launch_sheets"]
    assert set(sheets) == {"vllm-ascend"}
    sheet = sheets["vllm-ascend"]
    assert sheet["codec_verified"] is True
    assert "--tensor-parallel-size" in sheet["script"]
    assert "--max-model-len 256" in sheet["script"]
    assert report["model"]["model_path"] == str(model_dir)
    assert report["checkpoint_verified"] is False
    assert "/weights/<CHECKPOINT>" in sheet["script"]
    assert model_advisor._map_quant_for_sim({}, "auto", "w8a16") == "w8a16"

    # Zero mutations to installed mindie_sim/_data/
    assert _snapshot_tree(SIM_DATA_DIR) == data_before


@pytest.mark.tier1
@pytest.mark.case_timeout(180)
def test_phase_b_calibration_bundle_match_mismatch_cross_sku_and_pd_launch(
    tmp_path: Path,
) -> None:
    """Verify matching bundle, fail-closed SKU mismatch, cross-SKU warning provenance, and PD launch sheets."""
    model_dir = _make_tiny_checkpoint(tmp_path)
    bundle_a3 = _write_calibration_bundle(
        tmp_path / "bundles" / "a3" / "calibration_bundle.v1.json",
        sku="Ascend910_9392",
        soc_arch="A3",
        l0_families={"matmul": {"meas_p50_us": 95.0, "baseline_us": 100.0}},
    )

    # 1. Matching SKU -> user-calibrated-bundle + covered/fallback families + sim winner promotion
    out_match = tmp_path / "out_match"
    state_match = tmp_path / "state_match"
    s_match = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=2,
        num_nodes=1,
        stack="vllm-ascend",
        calibration_bundle=bundle_a3,
        max_model_len=256, max_num_seqs=4, force_local=True,
        prompt_tokens=128, output_tokens=16,
        out_dir=out_match,
        options=WorkflowRunOptions(state_dir=state_match, campaign_id="adv_cal_match"),
    )
    assert s_match.state is CampaignState.SUCCEEDED
    rep_match = json.loads((out_match / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_match["engine_tier"] == "phase_b_sim_causal"
    assert rep_match["provenance"] == "sim-builtin-baseline"
    assert rep_match["calibration_overlay"]["admitted"] is True
    assert rep_match["calibration_overlay"]["applied"] is False
    assert rep_match["calibration_overlay"]["bundle_sha256"] == json.loads(
        bundle_a3.read_bytes()
    )["bundle_sha256"]
    assert set(rep_match["calibration_overlay"]["covered_families"]) == {"matmul", "hccl"}
    assert "fia" in rep_match["calibration_overlay"]["baseline_fallback_families"]
    assert rep_match["calibration_overlay"]["cross_sku_overlay"] is False
    assert rep_match["sim_causal_ranking"]["feasible"] is True
    assert rep_match["recommended"]["tpot_ms"] == pytest.approx(
        rep_match["sim_causal_ranking"]["predicted"]["tpot_ms"]
    )
    assert rep_match["launch_sheets"]["vllm-ascend"]["codec_verified"] is True

    # 2. Mismatched SKU without --allow-cross-sku-overlay -> fail closed CalibrationSkuMismatchError (exit 2), 0 writes
    out_bad = tmp_path / "out_mismatch"
    state_bad = tmp_path / "state_mismatch"
    with pytest.raises(CalibrationSkuMismatchError) as mismatch_exc:
        run_model_advisor(
            model=model_dir,
            sku="Ascend950DT_9582",
            num_cards=2,
            num_nodes=1,
            calibration_bundle=bundle_a3,
            allow_cross_sku_overlay=False,
            out_dir=out_bad,
            options=WorkflowRunOptions(state_dir=state_bad, campaign_id="adv_cal_mismatch"),
        )
    assert mismatch_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert mismatch_exc.value.error_code == "CALIBRATION_SKU_MISMATCH"
    assert _snapshot_tree(state_bad) == {}
    assert _snapshot_tree(out_bad) == {}

    # 3. Mismatched SKU WITH allow_cross_sku_overlay=True -> user-calibrated-bundle-cross-sku-warning
    out_cross = tmp_path / "out_cross"
    state_cross = tmp_path / "state_cross"
    s_cross = run_model_advisor(
        model=model_dir,
        sku="Ascend950DT_9582",
        num_cards=2,
        num_nodes=1,
        calibration_bundle=bundle_a3,
        allow_cross_sku_overlay=True,
        max_model_len=256, max_num_seqs=4, force_local=True,
        prompt_tokens=128, output_tokens=16,
        out_dir=out_cross,
        options=WorkflowRunOptions(state_dir=state_cross, campaign_id="adv_cal_cross"),
    )
    assert s_cross.state is CampaignState.SUCCEEDED
    rep_cross = json.loads((out_cross / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_cross["engine_tier"] == "phase_b_sim_causal"
    assert rep_cross["provenance"] == "sim-builtin-baseline"
    assert rep_cross["calibration_overlay"]["cross_sku_overlay"] is True
    assert rep_cross["calibration_overlay"]["warnings"]

    # PD mode uses the selected stack adapter for all three artifacts.
    out_pd = tmp_path / "out_pd"
    state_pd = tmp_path / "state_pd"
    s_pd = run_model_advisor(
        model=_make_tiny_checkpoint(tmp_path, num_layers=2),
        sku="Ascend950DT_9582",
        num_cards=2,
        num_nodes=1,
        deployment_mode="pd_disaggregated",
        stack="vllm-ascend",
        max_model_len=256, max_num_seqs=4, force_local=True,
        prompt_tokens=128, output_tokens=16,
        out_dir=out_pd,
        options=WorkflowRunOptions(state_dir=state_pd, campaign_id="adv_pd_mode"),
    )
    assert s_pd.state is CampaignState.SUCCEEDED
    rep_pd = json.loads((out_pd / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_pd["deployment_mode"] == "pd_disaggregated"
    vllm_pd = rep_pd["launch_sheets"]["vllm-ascend"]
    assert vllm_pd["codec_verified"] is True
    assert "--deployment-mode pd_disaggregated" not in vllm_pd["script"]
    assert set(vllm_pd["artifacts"]) == {"launch_prefill.sh", "launch_decode.sh", "launch_proxy.sh"}


@pytest.mark.tier0
def test_uncalibrated_sku_cannot_produce_serving_plan(tmp_path: Path) -> None:
    model_dir = _make_tiny_checkpoint(tmp_path)
    blueprint = inspect_model_blueprint(model_dir)
    sku = resolve_sku_profile("engineering-sample", sku_memory_gb=32)
    for use_sim in (None, False, True):
        with pytest.raises(AdvisorUsageError) as exc:
            rank_parallel_strategies(blueprint, sku, num_cards=2, use_sim=use_sim)
        assert exc.value.error_code == "SIM_SKU_UNSUPPORTED"
        assert exc.value.exit_code is ExitCode.USAGE_ERROR


@pytest.mark.tier1
@pytest.mark.case_timeout(120)
def test_phase_b_resumability_zero_duplicate_and_calibration_invalidation(
    tmp_path: Path,
) -> None:
    """--resume skips all completed units (0 duplicate calls) and invalidates cleanly when calibration_bundle changes."""
    model_dir = _make_tiny_checkpoint(tmp_path)
    bundle_a = _write_calibration_bundle(
        tmp_path / "bundles" / "v1" / "calibration_bundle.v1.json",
        sku="Ascend910_9392",
        soc_arch="A3",
        l0_families={"matmul": {"meas_p50_us": 96.0, "baseline_us": 100.0}},
        stack_fingerprint="cal-v1-a3",
    )
    bundle_b = _write_calibration_bundle(
        tmp_path / "bundles" / "v2" / "calibration_bundle.v1.json",
        sku="Ascend910_9392",
        soc_arch="A3",
        l0_families={
            "matmul": {"meas_p50_us": 88.0, "baseline_us": 100.0},
            "mla": {"meas_p50_us": 42.0, "baseline_us": 45.0},
        },
        stack_fingerprint="cal-v2-a3",
    )

    # 1. Verify CampaignSpec idempotency keys: calibration_bundle changes invalidate u_hbm_and_rank & u_launch_sheets
    #    while keeping u_inspect_blueprint invariant!
    spec_a = build_model_advisor_campaign_spec(
        model=model_dir,
        sku="Ascend910_9392",
        calibration_bundle=bundle_a,
        deployment_mode="colocated",
    )
    spec_b = build_model_advisor_campaign_spec(
        model=model_dir,
        sku="Ascend910_9392",
        calibration_bundle=bundle_b,
        deployment_mode="colocated",
    )
    keys_a = {
        u.unit_id: compute_idempotency_key(
            spec_a.workflow_type, spec_a.schema_version, u.stage_id, spec_a.env_fingerprint_id, u.params
        )
        for u in spec_a.units
    }
    keys_b = {
        u.unit_id: compute_idempotency_key(
            spec_b.workflow_type, spec_b.schema_version, u.stage_id, spec_b.env_fingerprint_id, u.params
        )
        for u in spec_b.units
    }
    assert keys_a["u_inspect_blueprint"] == keys_b["u_inspect_blueprint"]
    assert keys_a["u_hbm_and_rank"] != keys_b["u_hbm_and_rank"]
    assert keys_a["u_launch_sheets"] != keys_b["u_launch_sheets"]

    state_dir = tmp_path / "campaigns_resume"
    out_dir = tmp_path / "out_resume"
    kernel = CampaignKernel(state_dir)

    s1 = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=2,
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        force_local=True,
        calibration_bundle=bundle_a,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="adv_pb_resume_01"),
        kernel=kernel,
    )
    assert s1.state is CampaignState.SUCCEEDED
    before = kernel.inspect("adv_pb_resume_01", include_attempts=True)
    assert {u["unit_id"]: u["attempt_count"] for u in before["units"]} == {
        "u_inspect_blueprint": 1, "u_hbm_and_rank": 1, "u_launch_sheets": 1,
    }
    (shard,) = model_dir.glob("*.safetensors")
    shard.rename(tmp_path / shard.name)

    # 3. Resume unmodified campaign -> exact 0 duplicate scans and 0 duplicate sim solves!
    s2 = resume_model_advisor(
        "adv_pb_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir),
        kernel=kernel,
    )
    assert s2.state is CampaignState.SUCCEEDED
    assert kernel.inspect("adv_pb_resume_01", include_attempts=True)["units"] == before["units"]

    # 4. --from-stage hbm_and_rank skips u_inspect_blueprint (0 duplicate scans) and re-runs ranking!
    s_from = resume_model_advisor(
        "adv_pb_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="hbm_and_rank"),
        kernel=kernel,
    )
    assert s_from.state is CampaignState.SUCCEEDED
    replayed = kernel.inspect("adv_pb_resume_01", include_attempts=True)
    assert {u["unit_id"]: u["attempt_count"] for u in replayed["units"]} == {
        "u_inspect_blueprint": 1, "u_hbm_and_rank": 2, "u_launch_sheets": 2,
    }
    assert replayed["units"][0]["artifacts"] == before["units"][0]["artifacts"]

    # 5. Passing a different calibration_bundle on --resume rejects stale cache reuse (CampaignSpecMismatchError)!
    with pytest.raises(CampaignSpecMismatchError):
        resume_model_advisor(
            "adv_pb_resume_01",
            calibration_bundle=bundle_b,
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
        )

    # 6. Mutating bundle_a contents in-place on disk ALSO invalidates the persisted campaign spec on --resume!
    _write_calibration_bundle(
        bundle_a,
        sku="Ascend910_9392",
        soc_arch="A3",
        l0_families={"matmul": {"meas_p50_us": 77.0, "baseline_us": 100.0}},
        stack_fingerprint="cal-v1-mutated-a3",
    )
    with pytest.raises(CampaignSpecMismatchError):
        resume_model_advisor(
            "adv_pb_resume_01",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
        )


@pytest.mark.tier1
def test_causal_infeasible_uses_one_unpinned_solve_and_skips_launch(
    tmp_path: Path,
    advisor_worker_at_ssh_boundary,
) -> None:
    from mindie_agent.offload.router import RemoteHostCandidate

    runner, requests = advisor_worker_at_ssh_boundary
    model_dir = _make_tiny_checkpoint(tmp_path)
    out_dir = tmp_path / "out_infeasible"
    summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=2,
        max_model_len=256,
        max_num_seqs=4,
        prompt_tokens=128,
        output_tokens=16,
        tpot_slo_ms=1e-6,
        target="solver",
        offload_machines=(RemoteHostCandidate("solver", "solver.example", cpu_cores=16, ram_gib=32, available_ram_gib=24.0),),
        offload_remote_runner=runner,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=tmp_path / "state", campaign_id="adv-tight-sla"),
    )
    assert summary.state is CampaignState.SUCCEEDED, CampaignKernel(tmp_path / "state").inspect(
        summary.campaign_id, unit_id="u_hbm_and_rank",
    )["units"][0]["last_error_message"]
    assert [host for host, _ in requests] == ["solver"]
    request = requests[0][1]["sim_kwargs"]
    assert "pinned_parallel" not in request
    assert request["tpot_slo_ms"] == 1e-6
    assert request["max_sequences_per_dp"] == 4

    report = json.loads((out_dir / "advisor_report.v1.json").read_bytes())
    assert report["engine_tier"] == "phase_b_sim_infeasible"
    assert report["domain_outcome"] == "infeasible"
    assert report["infeasible_receipt"]["reason"] == report["infeasible_reason"]
    assert report["feasible"] is False
    assert report["infeasible_reason"] == report["sim_causal_ranking"]["infeasible_reason"]
    assert report["recommended"] is None
    assert report["feasible_strategies"] == []
    assert report["launch_sheets"] == {}
    assert report["launch_skipped_reason"] == report["infeasible_reason"]
    assert not list(out_dir.glob("launch_*.sh"))


@pytest.mark.tier1
def test_advisor_sim_ranks_a_real_two_layer_pd_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.integrations.sim_adapter import rank_sim_advisor_strategies

    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    checkpoint = _make_tiny_checkpoint(tmp_path, num_layers=2)
    ranking = rank_sim_advisor_strategies(
        checkpoint / "config.json",
        sku="Ascend910_9392",
        deployment_mode="pd_disaggregated",
        num_devices=2, prompt_tokens=128, output_tokens=16,
        ttft_slo_ms=2000.0, tpot_slo_ms=50.0, mode="simulation",
        max_sequences_per_dp=4, granted_workers=1,
    )
    assert ranking["provenance"] == "sim-builtin-baseline"
    assert ranking["dev_zero_ctx_verified"] is True
    recommendation = ranking["solve"]["recommended_deployment"]
    assert recommendation["feasible"] is True, ranking["solve"].get("infeasible_receipt")
    assert recommendation["winner_mode"] == "pd_disaggregated"
    winner = recommendation["best_configuration"]
    assert winner["prefill_used_dies"] == winner["decode_used_dies"] == 1
    assert 0 < winner["ttft_ms"] <= 2000.0
    assert 0 < winner["effective_tpot_ms"] <= 50.0
    assert winner["e2e_tps_per_die"] > 0
    assert winner["handoff_bytes"] > 0
    assert ranking["launch_config"]["scripts"].keys() == {"prefill", "decode", "proxy"}


@pytest.mark.tier1
@pytest.mark.parametrize("num_nodes", [1, 2])
def test_pd_disaggregated_materializes_all_verified_artifacts(tmp_path: Path, num_nodes: int) -> None:
    model_dir = _make_tiny_checkpoint(tmp_path, num_layers=2)
    out = tmp_path / "out"
    summary = run_model_advisor(
        model=model_dir, sku="Ascend950DT_9582", num_cards=2, num_nodes=num_nodes,
        deployment_mode="pd_disaggregated", auto_calibration=False,
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        force_local=True, out_dir=out, options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.state is CampaignState.SUCCEEDED
    report = json.loads((out / "advisor_report.v1.json").read_bytes())
    sheet = report["launch_sheets"]["vllm-ascend"]
    assert sheet["launch_status"] == "template"
    assert sheet["codec_verified"] is True
    assert set(sheet["artifacts"]) == {"launch_prefill.sh", "launch_decode.sh", "launch_proxy.sh"}
    for name, script in sheet["artifacts"].items():
        assert (out / name).read_bytes() == script.encode()


def _write_full_overlay_bundle(
    bundle_dir: Path,
    *,
    sku: str = "Ascend910_9382",
    soc_arch: str = "A3",
) -> Path:
    """Write a complete calibration bundle with resource, fabric, and primitives overlay members."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    rsp_dir = bundle_dir / "sim_overlay"
    rsp_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = bundle_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    (curves_dir / "hccl_profile.json").write_text(
        json.dumps(
            {
                "schema": "mindie-calibrated-fabric-profile/3",
                "sku": sku,
                "status": "calibrated",
                "env_fingerprint_id": f"env-{sku.lower()}-full-overlay",
                "usable_for_link_override": True,
                "tiers": {"d2d_intra_node": {"operations": {"allreduce": {
                    "qualified": True, "timing_mode": "device_event", "beta_ns_per_byte": 1 / 168.5, "alpha_us": 5.2,
                }}}},
                "allreduce_effective_gbps": 168.5,
                "startup_us": 5.2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    prim_dir = rsp_dir / "primitives_overlay"
    prim_dir.mkdir(parents=True, exist_ok=True)
    from mindie_agent.contracts.calibration_custody import canonical_sha256
    from mindie_agent.sim.primitives.loader import default_primitives_dir

    primitives = default_primitives_dir()
    primitive_doc = json.loads((primitives / "manifest.json").read_bytes())
    table = primitive_doc["tables"]["Ascend910_9382"]
    name = table["file"]
    table_doc = json.loads((primitives / name).read_bytes())
    table_doc["cann_version"] = "9.2"
    table_doc.setdefault("provenance", {})
    table_doc["provenance"]["driver_version"] = "25.5.0"
    table_doc["provenance"]["env_fingerprint_id"] = f"env-{sku.lower()}-full-overlay"
    envelope = canonical_sha256({key: val for key, val in table_doc.items() if key != "envelope_sha256"})
    table_doc["envelope_sha256"] = envelope
    table_bytes = json.dumps(table_doc).encode("utf-8")
    (prim_dir / name).write_bytes(table_bytes)
    table["envelope_sha256"] = envelope
    if "cann_version" in table:
        table["cann_version"] = "9.2"
    if "sha256" in table:
        table["sha256"] = sha256(table_bytes).hexdigest()
    primitive_doc["tables"] = {"Ascend910_9382": table}
    (prim_dir / "manifest.json").write_text(json.dumps(primitive_doc), encoding="utf-8")
    (bundle_dir / "diff_report.md").write_text("Calibration run comparison", encoding="utf-8")
    (prim_dir / "matmul_fit.json").write_text(
        json.dumps({"family": "matmul", "scale": 1.15}, indent=2),
        encoding="utf-8",
    )

    doc = {
        "schema": "mindie-calibration-bundle/1",
        "privacy_verified": True,
        "bundle_version": 1,
        "bundle_tier": "phase_b_sim_aligned",
        "stack_fingerprint": "cal-full-overlay-vllm-cann9.2",
        "env_fingerprint_id": f"env-{sku.lower()}-full-overlay",
        "target_stack": {
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": "25.5.0",
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.2",
        },
        "empirical_summary": {
            "l0_families": {"matmul": {"meas_p50_us": 92.0, "baseline_us": 100.0, "qualified": 4}},
            "hccl_summary": {"allreduce_bw_gbps": 168.5},
        },
        "sim_alignment": {
            "present": True,
            "phase": "phase_b_sim_aligned",
            "covered_families": ["hccl", "matmul"],
            "baseline_fallback_families": ["gmm", "mla", "fia", "moe", "norm", "quant", "recurrent", "dma"],
            "overlay_refs": {
                "fabric_profile": "curves/hccl_profile.json",
                "primitives_overlay_dir": "sim_overlay/primitives_overlay",
            },
        },
    }
    manifest = bundle_dir / "calibration_bundle.v1.json"
    doc["artifacts"] = [
        {
            "path": file.relative_to(bundle_dir).as_posix(), "sha256": sha256(file.read_bytes()).hexdigest(),
            "qualified": True, "acquisition_status": "succeeded",
        }
        for file in sorted(bundle_dir.rglob("*"))
        if file.is_file() and file.name != "calibration_bundle.v1.json"
    ]
    doc["bundle_sha256"] = sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()
    manifest.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return manifest


@pytest.mark.tier1
def test_p1_5_remote_advisor_stages_all_calibration_bundle_overlays_and_rejects_invalid_members(
    tmp_path: Path,
    advisor_worker_at_ssh_boundary,
) -> None:
    """P1-5: Remote advisor validates and stages resource/fabric/primitives overlays into real bundle dir."""
    from mindie_agent.offload.api import OffloadDecision, OffloadPolicy, WorkloadTier

    runner, requests = advisor_worker_at_ssh_boundary
    model_dir = _make_tiny_checkpoint(tmp_path)
    bp = inspect_model_blueprint(model_dir)
    sku_prof = resolve_sku_profile("Ascend910_9382")

    bundle_dir = tmp_path / "full_bundle"
    manifest_path = _write_full_overlay_bundle(bundle_dir)

    decision = OffloadDecision(
        tier=WorkloadTier.T1,
        location="remote",
        target_host="worker-a",
        target_container=None,
        resolved_jobs=4,
        ram_clamped=False,
        remote_workdir="/dev/shm/mindie-sim-p15adv",
        use_subreaper_background=False,
        lease_injection=None,
        severity="ok",
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="workflow",
        command_name="model-advisor",
        target="worker-a",
        work_units=4,
    )

    ranked = rank_parallel_strategies(
        bp,
        sku_prof,
        num_cards=2, max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        calibration_bundle=manifest_path,
        use_sim=True,
        offload_decision=decision,
        offload_policy=policy,
        offload_remote_runner=runner,
    )
    assert ranked["engine_tier"] == "phase_b_sim_causal"
    assert ranked["provenance"] == "user-calibrated-bundle"
    [(host, request)] = requests
    assert host == "worker-a"
    assert request["calibration_bundle"] is None
    stage = request["calibration_bundle_stage"]
    assert stage["schema"] == "mindie-calibration-bundle-stage/1"
    assert set(stage["member_paths"]) == {
        "calibration_bundle.v1.json",
        "diff_report.md",
        "curves/hccl_profile.json",
        "sim_overlay/primitives_overlay/manifest.json",
        "sim_overlay/primitives_overlay/arch22_a3_9382.json",
        "sim_overlay/primitives_overlay/matmul_fit.json",
    }
    assert ranked["calibration_overlay"]["bundle_sha256"] == json.loads(manifest_path.read_bytes())["bundle_sha256"]
    assert ranked["calibration_overlay"]["applied"] is True
    assert request["sim_kwargs"]["granted_workers"] == 4

    # 2. Missing referenced overlay member is rejected cleanly (exit 2).
    missing_dir = tmp_path / "missing_overlay_bundle"
    missing_manifest = _write_full_overlay_bundle(missing_dir)
    (missing_dir / "sim_overlay" / "primitives_overlay" / "manifest.json").unlink()
    with pytest.raises(AdvisorUsageError) as missing_exc:
        rank_parallel_strategies(
            bp,
            sku_prof,
            num_cards=2, max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
            calibration_bundle=missing_manifest,
            use_sim=True,
            offload_decision=decision,
            offload_policy=policy,
            offload_remote_runner=runner,
        )
    assert missing_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert missing_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"

    # 3. Escaped overlay path (`../`) is rejected cleanly (exit 2).
    escaped_dir = tmp_path / "escaped_overlay_bundle"
    escaped_manifest = _write_full_overlay_bundle(escaped_dir)
    outside = tmp_path / "secret.json"
    outside.write_text("{}", encoding="utf-8")
    esc_doc = json.loads(escaped_manifest.read_text(encoding="utf-8"))
    esc_doc["sim_alignment"]["overlay_refs"]["fabric_profile"] = "../secret.json"
    from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256

    esc_doc["bundle_sha256"] = canonical_bundle_sha256(esc_doc)
    escaped_manifest.write_text(json.dumps(esc_doc), encoding="utf-8")
    with pytest.raises(AdvisorUsageError) as esc_exc:
        rank_parallel_strategies(
            bp,
            sku_prof,
            num_cards=2, max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
            calibration_bundle=escaped_manifest,
            use_sim=True,
            offload_decision=decision,
            offload_policy=policy,
            offload_remote_runner=runner,
        )
    assert esc_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert esc_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"

    # 4. Escaping symlink inside bundle is rejected cleanly (exit 2).
    sym_dir = tmp_path / "symlink_escape_bundle"
    sym_manifest = _write_full_overlay_bundle(sym_dir)
    fab_file = sym_dir / "curves" / "hccl_profile.json"
    fab_file.unlink()
    fab_file.symlink_to(outside)
    with pytest.raises(AdvisorUsageError) as sym_exc:
        rank_parallel_strategies(
            bp,
            sku_prof,
            num_cards=2, max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
            calibration_bundle=sym_manifest,
            use_sim=True,
            offload_decision=decision,
            offload_policy=policy,
            offload_remote_runner=runner,
        )
    assert sym_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert sym_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"


@pytest.mark.tier1
@pytest.mark.case_timeout(120)
def test_p2_5_advisor_wires_granted_workers_and_bounds_reporting_honestly(
    tmp_path: Path,
    advisor_worker_at_ssh_boundary,
) -> None:
    from mindie_agent.offload.api import OffloadDecision, OffloadPolicy, WorkloadTier
    from mindie_agent.offload.router import RemoteHostCandidate

    runner, requests = advisor_worker_at_ssh_boundary
    model_dir = _make_tiny_checkpoint(tmp_path)
    out_dir = tmp_path / "advisor"
    summary = run_model_advisor(
        model=model_dir, sku="Ascend910_9392", num_cards=2,
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        target="solver",
        offload_machines=(RemoteHostCandidate("solver", "solver.example", cpu_cores=16, ram_gib=64, available_ram_gib=48.0),),
        offload_remote_runner=runner,
        out_dir=out_dir, options=WorkflowRunOptions(state_dir=tmp_path / "state", workers=4),
    )
    assert summary.state is CampaignState.SUCCEEDED, CampaignKernel(tmp_path / "state").inspect(
        summary.campaign_id, unit_id="u_hbm_and_rank",
    )["units"][0]["last_error_message"]
    report = json.loads((out_dir / "advisor_report.v1.json").read_bytes())
    assert report["offload"]["resolved_jobs"] == report["offload"]["router_resolved_jobs"] == 4
    assert report["offload"]["granted_workers"] == requests[-1][1]["sim_kwargs"]["granted_workers"] == 4

    decision = OffloadDecision(
        tier=WorkloadTier.T1, location="remote", target_host="solver", target_container=None,
        resolved_jobs=64, ram_clamped=False, remote_workdir=None,
        use_subreaper_background=False, lease_injection=None, severity="ok",
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1, command_domain="workflow", command_name="model-advisor",
        target="solver", work_units=64,
    )
    ranked = rank_parallel_strategies(
        inspect_model_blueprint(model_dir), resolve_sku_profile("Ascend910_9392"),
        num_cards=2, max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        use_sim=True, offload_decision=decision, offload_policy=policy, offload_remote_runner=runner,
    )
    assert ranked["engine_tier"] == "phase_b_sim_causal"
    assert ranked["effective_sim_workers"] == requests[-1][1]["sim_kwargs"]["granted_workers"] == 32


@pytest.mark.tier1
@pytest.mark.case_timeout(180)
def test_p1_9_advisor_persists_placement_and_restores_or_overrides_on_resume(
    tmp_path: Path,
    advisor_worker_at_ssh_boundary,
) -> None:
    from mindie_agent.offload.router import LocalProbeSnapshot, RemoteHostCandidate

    runner, requests = advisor_worker_at_ssh_boundary
    model_dir = _make_tiny_checkpoint(tmp_path)
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "advisor"
    cid = "advisor-placement"
    kernel = CampaignKernel(state_dir)
    placement_inputs = {
        "local_probe": LocalProbeSnapshot(
            cpu_count=16, total_ram_gib=64, available_ram_gib=48,
            c11_accel_available=True, c11_accel_active=True,
        ),
        "offload_machines": tuple(
            RemoteHostCandidate(alias, f"{alias}.example", cpu_cores=32, ram_gib=64, available_ram_gib=48.0, c11_accel_cached=True)
            for alias in ("worker-a", "worker-b")
        ),
        "offload_remote_runner": runner,
    }
    first = run_model_advisor(
        model=model_dir, sku="Ascend910_9392", num_cards=2,
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        target="worker-a", out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid), **placement_inputs,
    )
    assert first.state is CampaignState.SUCCEEDED, CampaignKernel(state_dir).inspect(
        first.campaign_id, unit_id="u_hbm_and_rank",
    )["units"][0]["last_error_message"]
    assert {host for host, _ in requests} == {"worker-a"}
    campaign = kernel.inspect(cid)["campaign"]
    assert campaign["state"] == CampaignState.SUCCEEDED.value
    assert json.loads(campaign["spec_canonical_json"])["metadata"]["placement"] == {
        "mode": "remote", "target": "worker-a", "target_host": "worker-a", "force_local": False,
    }

    for flags, expected_host in (({}, "worker-a"), ({"target": "worker-b"}, "worker-b"), ({"force_local": True}, None)):
        requests.clear()
        resumed = resume_model_advisor(
            cid, options=WorkflowRunOptions(state_dir=state_dir, from_stage="hbm_and_rank"),
            **placement_inputs, **flags,
        )
        assert resumed.state is CampaignState.SUCCEEDED
        report = json.loads((out_dir / "advisor_report.v1.json").read_bytes())
        assert report["engine_tier"] == "phase_b_sim_causal"
        assert report["offload"]["target_host"] == expected_host
        if expected_host is None:
            assert requests == [] and report["offload"]["location"] == "local"
        else:
            assert {host for host, _ in requests} == {expected_host}
            assert report["offload"]["location"] == "remote"


@pytest.mark.tier1
def test_advisor_and_cpu_sizing_share_bundle_custody_and_coverage(tmp_path: Path) -> None:
    from mindie_agent.workflows.calibrate_stack import admit_calibration_bundle

    model = _make_tiny_checkpoint(tmp_path)
    bp = inspect_model_blueprint(model)
    sku = resolve_sku_profile("Ascend910_9392")
    path = _write_calibration_bundle(tmp_path / "bundle" / "calibration_bundle.v1.json", sku=sku.sku, soc_arch="A3")
    doc = json.loads(path.read_bytes())

    admitted = admit_calibration_bundle(path, target_sku=sku.sku, allow_cross_sku_overlay=False)
    ranked = rank_parallel_strategies(
        bp, sku, num_cards=2, max_model_len=256, max_num_seqs=4,
        use_sim=False, calibration_bundle=doc,
    )
    advisor_overlay = ranked["calibration_overlay"]
    for key in ("bundle_sha256", "bundle_sku", "target_sku", "covered_families", "baseline_fallback_families"):
        assert advisor_overlay[key] == admitted[key]
    assert advisor_overlay["applied"] is False

    for invalid_doc, code in (
        ({**doc, "bundle_sha256": "0" * 64}, "CALIBRATION_BUNDLE_INVALID"),
        ({**doc, "target_stack": {"sku": "unknown", "soc_arch": "A3", "driver_version": "25.5.0"}}, "CALIBRATION_SKU_UNSUPPORTED"),
    ):
        if code == "CALIBRATION_SKU_UNSUPPORTED":
            invalid_doc["bundle_sha256"] = canonical_bundle_sha256(invalid_doc)
        path.write_text(json.dumps(invalid_doc), encoding="utf-8")
        for bundle in (path, invalid_doc):
            for use_sim in (None, False, True):
                with pytest.raises(AdvisorUsageError) as rejected:
                    rank_parallel_strategies(
                        bp, sku, num_cards=2, use_sim=use_sim,
                        calibration_bundle=bundle, allow_cross_sku_overlay=True,
                    )
                assert rejected.value.error_code == code


@pytest.mark.tier1
@pytest.mark.parametrize("quant", ["w4a8c8", "w3a16", "int4", "fp8_blockwise"])
def test_advisor_rejects_weight_recipes_absent_from_sim_catalog(tmp_path: Path, quant: str) -> None:
    blueprint = inspect_model_blueprint(_make_tiny_checkpoint(tmp_path))
    with pytest.raises(AdvisorUsageError) as rejected:
        rank_parallel_strategies(
            blueprint, resolve_sku_profile("Ascend910_9392"), num_cards=2,
            quant=quant, kv_dtype="int8", use_sim=True,
        )
    assert rejected.value.error_code == "INVALID_QUANT_RECIPE"


@pytest.mark.tier1
@pytest.mark.parametrize("missing", ["recipe", "mla_geometry", "moe_top_k"])
def test_solver_request_requires_checkpoint_evidence(tmp_path: Path, missing: str) -> None:
    blueprint = inspect_model_blueprint(_make_tiny_checkpoint(tmp_path)).to_dict()
    if missing == "recipe":
        del blueprint["quantization"][missing]
    elif missing == "mla_geometry":
        blueprint["architecture"]["attention"]["mla"] = {"kv_lora_rank": 128}
    else:
        blueprint["architecture"]["moe"] = {"n_routed_experts": 16, "num_experts_per_tok": 0}
    with pytest.raises(AdvisorUsageError) as rejected:
        rank_parallel_strategies(blueprint, resolve_sku_profile("Ascend910_9392"), num_cards=2)
    assert rejected.value.error_code == "INVALID_MODEL_EVIDENCE"


@pytest.mark.tier1
@pytest.mark.parametrize("missing", ["dev_zero_ctx_verified", "stack_representable_only"])
def test_advisor_rejects_worker_result_without_required_attestations(
    tmp_path: Path, advisor_worker_at_ssh_boundary, missing: str,
) -> None:
    from dataclasses import replace

    from mindie_agent.offload.router import RemoteHostCandidate

    real_worker, requests = advisor_worker_at_ssh_boundary

    def drop_attestation(host: str, command: str, cwd: str | None, timeout: float) -> RemoteExecResult:
        response = real_worker(host, command, cwd, timeout)
        body = json.loads(response.stdout)
        assert body["ok"] is True, body
        assert body["result"].pop(missing) is True
        return replace(response, stdout=json.dumps(body))

    model = _make_tiny_checkpoint(tmp_path)
    kernel = CampaignKernel(tmp_path / "state")
    summary = run_model_advisor(
        model=model, sku="Ascend910_9392", num_cards=2, max_model_len=256, max_num_seqs=4,
        prompt_tokens=128, output_tokens=16, target="solver",
        offload_machines=(RemoteHostCandidate("solver", "solver.example", cpu_cores=16, ram_gib=32, available_ram_gib=24.0),),
        offload_remote_runner=drop_attestation, kernel=kernel, out_dir=tmp_path / "out",
    )
    assert [host for host, _ in requests] == ["solver"]
    rank = kernel.inspect(summary.campaign_id, unit_id="u_hbm_and_rank")["units"][0]
    assert rank["last_error_code"] == "SIM_ATTESTATION_MISSING", rank["last_error_message"]
    assert not list((tmp_path / "out").glob("launch_*.sh"))


@pytest.mark.tier1
def test_advisor_resume_rejects_sealed_spec_missing_resolved_sku(tmp_path: Path) -> None:
    from mindie_agent.core.sqlite import SqlitePolicy, open_database

    model = _make_tiny_checkpoint(tmp_path)
    kernel = CampaignKernel(tmp_path / "state")
    summary = run_model_advisor(
        model=model, sku="Ascend910_9392", num_cards=2, max_model_len=256, max_num_seqs=4,
        use_sim=False, auto_calibration=False, kernel=kernel,
    )
    assert summary.state is CampaignState.SUCCEEDED
    db = open_database(kernel.campaign_dir(summary.campaign_id) / "campaign.sqlite3", policy=SqlitePolicy(create=False))
    try:
        (raw_spec,) = db.execute("SELECT spec_canonical_json FROM campaigns").fetchone()
        spec = json.loads(raw_spec)
        del spec["metadata"]["resolved_sku"]
        altered = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        db.execute("UPDATE campaigns SET spec_canonical_json = ?, spec_sha256 = ?",
                   (altered, sha256(altered.encode()).hexdigest()))
        db.commit()
    finally:
        db.close()
    with pytest.raises(CampaignSpecMismatchError) as rejected:
        resume_model_advisor(summary.campaign_id, kernel=kernel)
    assert rejected.value.error_code == "CAMPAIGN_SPEC_INTEGRITY_ERROR"


@pytest.mark.tier1
@pytest.mark.parametrize("attestation", [None, "true", False])
def test_launch_codec_requires_true_verification(attestation: str | bool | None) -> None:
    from mindie_agent.workflows.model_advisor import render_launch_sheets

    with pytest.raises(AdvisorUsageError) as rejected:
        render_launch_sheets({"codec_verified": attestation})
    assert rejected.value.error_code == "SIM_LAUNCH_UNVERIFIED"


@pytest.mark.tier0
def test_rank_sim_advisor_strategies_rejects_unknown_stack() -> None:
    from mindie_agent.core.outcome import PreconditionError
    from mindie_agent.integrations import sim_adapter

    with pytest.raises(PreconditionError) as exc:
        sim_adapter.rank_sim_advisor_strategies(
            "qwen3-32b",
            sku="Ascend910B4-1",
            stack="bogus-typo-stack",
        )
    assert exc.value.error_code == "STACK_ADAPTER_UNSHIPPED"


@pytest.mark.tier1
@pytest.mark.case_timeout(120)
def test_sim_worker_timeout_marks_retryable_and_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout in the HBM and rank stage records a retryable failure and recovers on resume."""
    import io

    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.core.process import ProcessOutcome
    from mindie_agent.workflows import model_advisor as ma
    from mindie_agent.workflows.cli import main as workflow_cli_main
    from mindie_agent.workflows.kernel import inspect_campaign

    model = _make_tiny_checkpoint(tmp_path)
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "out"

    real_run_owned = ma.run_owned
    seen_timeouts: list[float] = []

    def _timeout_once(spec, *args, **kwargs):
        seen_timeouts.append(spec.deadline.remaining_s())
        if len(seen_timeouts) == 1:
            return ProcessOutcome(
                exit_code=-9,
                stdout=b"",
                stderr=b"timed out",
                stdout_truncated=False,
                stderr_truncated=False,
                timed_out=True,
                cancelled=False,
                elapsed_ms=10.0,
                outcome=OutcomeState.FAILED,
            )
        return real_run_owned(spec, *args, **kwargs)

    from mindie_agent.offload import router as offload_router

    monkeypatch.setattr(
        offload_router,
        "probe_local_environment",
        lambda *_a, **_k: offload_router.LocalProbeSnapshot(
            cpu_count=16,
            total_ram_gib=64,
            available_ram_gib=48,
            c11_accel_available=True,
            c11_accel_active=True,
        ),
    )
    monkeypatch.setattr(
        offload_router,
        "_route_local_with_ram_breaker",
        lambda policy, _probe, _cands, _rc, reasons, warnings: offload_router.OffloadDecision(
            tier=policy.tier,
            location="local",
            target_host=None,
            target_container=None,
            resolved_jobs=1,
            ram_clamped=False,
            remote_workdir=None,
            use_subreaper_background=False,
            lease_injection=None,
            severity="ok",
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        ),
    )
    monkeypatch.setattr(ma, "run_owned", _timeout_once)
    out_1, err_1 = io.StringIO(), io.StringIO()
    rc_1 = workflow_cli_main(
        [
            "model-advisor",
            "--model",
            str(model),
            "--sku",
            "Ascend910_9392",
            "--num-cards",
            "2",
            "--max-model-len",
            "256",
            "--max-num-seqs",
            "4",
            "--force-local",
            "--state-dir",
            str(state_dir),
            "--out",
            str(out_dir),
            "--json",
        ],
        stdout=out_1,
        stderr=err_1,
    )
    assert rc_1 == 3, f"out={out_1.getvalue()} err={err_1.getvalue()}"
    doc_1 = json.loads(out_1.getvalue())
    assert doc_1["retryable"] is True
    payload_1 = doc_1["payload"]
    assert payload_1["counts"]["failed_retryable"] == 1
    assert payload_1["counts"]["failed_terminal"] == 0
    cid = payload_1["campaign_id"]

    snap_1 = inspect_campaign(state_dir / cid, include_attempts=False)
    units_1 = {u["unit_id"]: u for u in snap_1["units"]}
    assert units_1["u_hbm_and_rank"]["state"] == "FAILED_RETRYABLE"
    assert units_1["u_hbm_and_rank"]["last_error_code"] == "SIM_WORKER_TIMEOUT"

    monkeypatch.setenv("MINDIE_WORKFLOW_SIM_TIMEOUT_S", "180")
    out_2, err_2 = io.StringIO(), io.StringIO()
    rc_2 = workflow_cli_main(
        [
            "resume",
            cid,
            "--retry-failed",
            "--state-dir",
            str(state_dir),
            "--json",
        ],
        stdout=out_2,
        stderr=err_2,
    )
    assert rc_2 == 0, f"out_2={out_2.getvalue()} err_2={err_2.getvalue()}"
    doc_2 = json.loads(out_2.getvalue())
    assert doc_2["payload"]["counts"]["succeeded"] == 3
    assert doc_2["payload"]["counts"]["failed_retryable"] == 0
    assert doc_2["payload"]["counts"]["failed_terminal"] == 0
    assert len(seen_timeouts) == 2
    assert seen_timeouts[1] > 120.0
    assert (out_dir / "advisor_report.v1.json").is_file()
