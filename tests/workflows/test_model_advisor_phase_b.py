# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for Workflow 4 (`model-advisor` Phase B) causal sim auto-upgrade.

[Role] Verifies strict ISO-03/04/05 isolation, DEV-ZERO-CTX enforcement, real Phase B
auto-upgrade via `sim_bridge.rank_sim_advisor_strategies` and `render_sim_launch_config`,
read-only `--calibration-bundle` / `--allow-cross-sku-overlay` provenance and SKU fail-closed
guards, analytical results for uncalibrated hardware, and resumability
with zero duplicate execution and calibration-bundle cache invalidation.
[Invariants]
- Strictly pure-CPU (`DEV-ZERO-CTX`), zero writes to `src/mindie_sim/_data/`, zero host pollution.
- Causal cases use tiny checkpoints and bounded CPU scenarios.
[Timeouts & Locks] Uses isolated `tmp_path` campaign directories only.
[Side-Effect Policy] Writes strictly under pytest `tmp_path`.
"""

from __future__ import annotations

import ast
import base64
import json
import shlex
import struct
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CalibrationSkuMismatchError,
    CampaignSpecMismatchError,
    CampaignState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import CampaignKernel, compute_idempotency_key
from mindie_agent.workflows.model_advisor import (
    ADVISOR_REPORT_SCHEMA,
    AdvisorUsageError,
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
        assert proc.exit_code == 0, proc.stderr.decode(errors="replace")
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
def test_phase_b_real_sim_auto_upgrade_and_zero_data_mutation(tmp_path: Path) -> None:
    """Real end-to-end Phase B auto-upgrade via `sim_bridge.rank_sim_advisor_strategies` (unmocked)."""
    data_before = _snapshot_tree(SIM_DATA_DIR)
    model_dir = _make_tiny_checkpoint(tmp_path)
    state_dir = tmp_path / "campaigns_real"
    out_dir = tmp_path / "out_real"

    summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910B4-1",
        num_cards=8,
        num_nodes=1,
        max_model_len=1024,
        max_num_seqs=16,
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
    assert report["sim_fallback_reason"] is None
    assert report["calibration_overlay"]["applied"] is False

    sim_rank = report["sim_causal_ranking"]
    assert sim_rank["feasible"] is True
    assert sim_rank["provenance"] == "sim-builtin-baseline"
    assert sim_rank["predicted"]["tpot_ms"] > 0.0
    assert sim_rank["predicted"]["ttft_ms"] > 0.0
    assert sim_rank["predicted"]["goodput_tps_per_die"] > 0.0
    assert 0.0 <= sim_rank["efficiency_4d"]["roofline_efficiency"] <= 1.0
    assert report["recommended"]["sim_causal"]["tpot_ms"] == pytest.approx(sim_rank["predicted"]["tpot_ms"])

    sheets = report["launch_sheets"]
    assert set(sheets.keys()) == {"vllm-ascend", "MindIE-LLM", "SGLang"}
    assert sheets["vllm-ascend"]["codec_verified"] is True
    assert "sim-builtin-baseline" in sheets["vllm-ascend"]["script"]
    assert "VLLM_USE_V1=1" in sheets["vllm-ascend"]["script"]
    assert "--tensor-parallel-size" in sheets["vllm-ascend"]["script"]
    assert "--max-model-len 1024" in sheets["vllm-ascend"]["script"]
    assert str(model_dir) in sheets["vllm-ascend"]["script"]
    assert "sim-builtin-baseline" in sheets["MindIE-LLM"]["script"]
    assert sheets["MindIE-LLM"]["config_json"]["_advisor_meta"]["provenance"] == "sim-builtin-baseline"
    assert "sim-builtin-baseline" in sheets["SGLang"]["script"]
    assert "--device npu" in sheets["SGLang"]["script"]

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
        num_cards=8,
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
    assert rep_match["recommended"]["sim_causal"]["tpot_ms"] == pytest.approx(
        rep_match["sim_causal_ranking"]["predicted"]["tpot_ms"]
    )
    assert "sim-builtin-baseline" in rep_match["launch_sheets"]["vllm-ascend"]["script"]
    assert rep_match["launch_sheets"]["vllm-ascend"]["codec_verified"] is True

    # 2. Mismatched SKU without --allow-cross-sku-overlay -> fail closed CalibrationSkuMismatchError (exit 2), 0 writes
    out_bad = tmp_path / "out_mismatch"
    state_bad = tmp_path / "state_mismatch"
    with pytest.raises(CalibrationSkuMismatchError) as mismatch_exc:
        run_model_advisor(
            model=model_dir,
            sku="Ascend950DT_9582",
            num_cards=8,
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
        num_cards=8,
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
    assert "sim-builtin-baseline" in rep_cross["launch_sheets"]["vllm-ascend"]["script"]

    # 4. PD-disaggregated mode renders codec-verified prefill+decode scripts with zero fake --deployment-mode flag
    out_pd = tmp_path / "out_pd"
    state_pd = tmp_path / "state_pd"
    s_pd = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=8,
        num_nodes=1,
        deployment_mode="pd_disaggregated",
        stack="mindie-llm",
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
    assert "prefill" in vllm_pd.get("scripts", {}) and "decode" in vllm_pd.get("scripts", {})


@pytest.mark.tier0
def test_uncalibrated_sku_requires_explicit_analytical_ranking(tmp_path: Path) -> None:
    model_dir = _make_tiny_checkpoint(tmp_path)
    blueprint = inspect_model_blueprint(model_dir)
    sku = resolve_sku_profile("engineering-sample", sku_memory_gb=32)
    ranked = rank_parallel_strategies(
        blueprint, sku, num_cards=2, max_model_len=256, max_num_seqs=4, use_sim=False,
    )
    assert ranked["engine_tier"] == "phase_a_analytical"
    assert ranked["recommended"]["hbm"]["feasible"] is True
    for use_sim in (None, True):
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
def test_p1_4_causal_infeasible_retries_unpinned_and_skips_launch(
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
    assert summary.state is CampaignState.SUCCEEDED
    assert [host for host, _ in requests] == ["solver", "solver"]
    first, retry = (request["sim_kwargs"] for _, request in requests)
    assert first["pinned_parallel"]["tp"] >= 1
    assert "pinned_parallel" not in retry
    assert first["tpot_slo_ms"] == retry["tpot_slo_ms"] == 1e-6

    report = json.loads((out_dir / "advisor_report.v1.json").read_bytes())
    assert report["engine_tier"] == "phase_b_sim_infeasible"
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
        max_sequences_per_dp=4, granted_workers=1, kv_pooling=False,
    )
    assert ranking["provenance"] == "sim-builtin-baseline"
    assert ranking["dev_zero_ctx_verified"] is True
    recommendation = ranking["solve"]["recommended_deployment"]
    assert recommendation["feasible"] is True
    assert recommendation["winner_mode"] == "pd_disaggregated"
    winner = recommendation["best_configuration"]
    assert winner["prefill_used_dies"] == winner["decode_used_dies"] == 1
    assert 0 < winner["ttft_ms"] <= 2000.0
    assert 0 < winner["effective_tpot_ms"] <= 50.0
    assert winner["e2e_tps_per_die"] > 0
    assert winner["kv_transfer_ms_per_request"] > 0
    assert ranking["launch_config"]["scripts"].keys() == {"prefill", "decode"}


@pytest.mark.tier1
def test_p1_5_pd_disaggregated_materializes_disjoint_runnable_pair_single_and_multinode(
    tmp_path: Path,
) -> None:
    """P1-5: PD launch emits disjoint ASCEND_RT_VISIBLE_DEVICES, distinct ports, and writes BOTH .sh files on disk."""
    import os
    import stat

    model_dir = _make_tiny_checkpoint(tmp_path, num_layers=2)

    def _export(script_text: str, name: str) -> str:
        prefix = f"export {name}="
        (line,) = (line for line in script_text.splitlines() if line.startswith(prefix))
        (value,) = shlex.split(line.removeprefix(prefix))
        return value

    def _extract_visible_devices(script_text: str) -> set[int]:
        return {int(device) for device in _export(script_text, "ASCEND_RT_VISIBLE_DEVICES").split(",")}

    def _launch_arg(script_text: str, flag: str) -> str:
        args = shlex.split(script_text.replace("\\\n", ""), comments=True)
        return args[args.index(flag) + 1]

    out_single = tmp_path / "out_pd_single"
    state_single = tmp_path / "state_pd_single"
    s_single = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=2,
        num_nodes=1,
        deployment_mode="pd_disaggregated",
        use_sim=False,
        auto_calibration=False,
        stack="vllm-ascend",
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        force_local=True,
        out_dir=out_single,
        options=WorkflowRunOptions(state_dir=state_single, campaign_id="adv_p1_5_single"),
    )
    assert s_single.state is CampaignState.SUCCEEDED
    p_path = out_single / "launch_vllm_ascend_prefill.sh"
    d_path = out_single / "launch_vllm_ascend_decode.sh"
    assert p_path.is_file(), "Prefill script MUST be materialized on disk"
    assert d_path.is_file(), "Decode script MUST be materialized on disk"
    if os.name != "nt":
        assert p_path.stat().st_mode & stat.S_IXUSR
        assert d_path.stat().st_mode & stat.S_IXUSR

    p_text = p_path.read_text(encoding="utf-8")
    d_text = d_path.read_text(encoding="utf-8")
    p_devs = _extract_visible_devices(p_text)
    d_devs = _extract_visible_devices(d_text)
    assert p_devs and d_devs and (p_devs | d_devs) <= {0, 1}
    assert p_devs.isdisjoint(d_devs), f"PD devices must be strictly disjoint: {p_devs} vs {d_devs}"

    assert _launch_arg(p_text, "--port") != _launch_arg(d_text, "--port")
    assert _export(p_text, "HCCL_IF_BASE_PORT") != _export(d_text, "HCCL_IF_BASE_PORT")
    p_kv = json.loads(_launch_arg(p_text, "--kv-transfer-config"))
    d_kv = json.loads(_launch_arg(d_text, "--kv-transfer-config"))
    assert p_kv["kv_role"] == "kv_producer"
    assert d_kv["kv_role"] == "kv_consumer"
    assert p_kv["kv_port"] != d_kv["kv_port"]

    rep_single = json.loads((out_single / "advisor_report.v1.json").read_text(encoding="utf-8"))
    vllm_s = rep_single["launch_sheets"]["vllm-ascend"]
    assert vllm_s["script_filenames"] == {
        "prefill": "launch_vllm_ascend_prefill.sh",
        "decode": "launch_vllm_ascend_decode.sh",
    }
    assert set(vllm_s["script_paths"].keys()) == {"prefill", "decode"}

    # 2. Multi-node PD (prefill node pool [0], decode node pool [1]).
    out_multi = tmp_path / "out_pd_multi"
    state_multi = tmp_path / "state_pd_multi"
    s_multi = run_model_advisor(
        model=model_dir,
        sku="Ascend910_9392",
        num_cards=2,
        num_nodes=2,
        deployment_mode="pd_disaggregated",
        use_sim=False,
        auto_calibration=False,
        stack="vllm-ascend",
        max_model_len=256, max_num_seqs=4, prompt_tokens=128, output_tokens=16,
        force_local=True,
        out_dir=out_multi,
        options=WorkflowRunOptions(state_dir=state_multi, campaign_id="adv_p1_5_multi"),
    )
    assert s_multi.state is CampaignState.SUCCEEDED
    mp_path = out_multi / "launch_vllm_ascend_prefill.sh"
    md_path = out_multi / "launch_vllm_ascend_decode.sh"
    assert mp_path.is_file() and md_path.is_file()
    mp_text = mp_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    assert _launch_arg(mp_text, "--port") != _launch_arg(md_text, "--port")
    assert _export(mp_text, "HCCL_IF_BASE_PORT") != _export(md_text, "HCCL_IF_BASE_PORT")
    rep_multi = json.loads((out_multi / "advisor_report.v1.json").read_text(encoding="utf-8"))
    pl = rep_multi["launch_sheets"]["vllm-ascend"]["pd_placement"]
    prefill_nodes = set(pl["prefill"]["node_ids"])
    decode_nodes = set(pl["decode"]["node_ids"])
    assert prefill_nodes and decode_nodes and prefill_nodes | decode_nodes == {0, 1}
    assert prefill_nodes.isdisjoint(decode_nodes)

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
                "tiers": {"intra_node": {"operations": {"allreduce": {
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
        out_dir=out_dir, options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.state is CampaignState.SUCCEEDED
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
    assert first.state is CampaignState.SUCCEEDED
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
    from mindie_agent.workflows.cli import _load_and_validate_calibration_bundle

    model = _make_tiny_checkpoint(tmp_path)
    bp = inspect_model_blueprint(model)
    sku = resolve_sku_profile("Ascend910_9392")
    path = _write_calibration_bundle(tmp_path / "bundle" / "calibration_bundle.v1.json", sku=sku.sku, soc_arch="A3")
    doc = json.loads(path.read_bytes())

    cli_overlay, _ = _load_and_validate_calibration_bundle(path, target_sku=sku.sku, allow_cross_sku_overlay=False)
    ranked = rank_parallel_strategies(bp, sku, num_cards=2, use_sim=False, calibration_bundle=doc)
    advisor_overlay = ranked["calibration_overlay"]
    for key in ("bundle_sha256", "bundle_sku", "target_sku", "covered_families", "baseline_fallback_families"):
        assert advisor_overlay[key] == cli_overlay[key]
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
@pytest.mark.parametrize("quant", ["w4a8c8", "w8a16", "int4", "fp8_blockwise"])
def test_advisor_rejects_weight_recipes_absent_from_sim_catalog(tmp_path: Path, quant: str) -> None:
    blueprint = inspect_model_blueprint(_make_tiny_checkpoint(tmp_path))
    with pytest.raises(AdvisorUsageError) as rejected:
        rank_parallel_strategies(
            blueprint, resolve_sku_profile("Ascend910_9392"), num_cards=2,
            quant=quant, kv_dtype="int8", use_sim=True,
        )
    assert rejected.value.error_code == "INVALID_QUANT_RECIPE"


@pytest.mark.tier1
@pytest.mark.parametrize("missing", ["recipe", "kv_dtype", "mla_geometry", "moe_top_k", "scale_parents"])
def test_hbm_budget_requires_checkpoint_evidence(tmp_path: Path, missing: str) -> None:
    from mindie_agent.workflows.model_advisor import compute_hbm_budget

    blueprint = inspect_model_blueprint(_make_tiny_checkpoint(tmp_path)).to_dict()
    sku = resolve_sku_profile("Ascend910_9392")
    assert compute_hbm_budget(blueprint, sku, tp=2, pp=1, ep=1, dp=1)["feasible"] is True

    if missing in {"recipe", "kv_dtype"}:
        del blueprint["quantization"][missing]
    elif missing == "mla_geometry":
        blueprint["architecture"]["attention"]["mla"] = {"kv_lora_rank": 128}
    elif missing == "moe_top_k":
        blueprint["architecture"]["moe"] = {"n_routed_experts": 16, "num_experts_per_tok": 0}
    else:
        blueprint["weight_accounting"]["by_category"]["quant_scales"] = {"bytes": 262144}
    with pytest.raises(AdvisorUsageError) as rejected:
        compute_hbm_budget(blueprint, sku, tp=2, pp=1, ep=1, dp=1)
    expected = "INVALID_SCALE_ATTRIBUTION" if missing == "scale_parents" else "INVALID_MODEL_EVIDENCE"
    assert rejected.value.error_code == expected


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
        assert body["ok"] is True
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
    assert rank["last_error_code"] == "SIM_ATTESTATION_MISSING"
    assert not list((tmp_path / "out").glob("launch_*.sh"))


@pytest.mark.tier1
def test_advisor_resume_rejects_sealed_spec_missing_resolved_sku(tmp_path: Path) -> None:
    from mindie_agent.core.sqlite import SqlitePolicy, open_database

    model = _make_tiny_checkpoint(tmp_path)
    kernel = CampaignKernel(tmp_path / "state")
    summary = run_model_advisor(
        model=model, sku="Ascend910_9392", num_cards=2, use_sim=False, auto_calibration=False, kernel=kernel,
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
@pytest.mark.parametrize("attestation", [None, "true"])
def test_launch_codec_missing_boolean_stays_unverified(tmp_path: Path, attestation: str | None) -> None:
    from mindie_agent.workflows.model_advisor import render_launch_sheets

    model = _make_tiny_checkpoint(tmp_path)
    blueprint = inspect_model_blueprint(model)
    sku = resolve_sku_profile("Ascend910_9392")
    ranked = rank_parallel_strategies(
        blueprint, sku, num_cards=2, prompt_tokens=128, output_tokens=16,
        max_model_len=256, max_num_seqs=4, use_sim=True,
    )
    launch = ranked["sim_launch_config"]
    assert launch["codec_verified"] is True
    if attestation is None:
        del launch["codec_verified"]
    else:
        launch["codec_verified"] = attestation

    sheets = render_launch_sheets(
        blueprint, sku, ranked["recommended"], model_path=str(model), max_model_len=256,
        max_num_seqs=4, sim_launch_config=launch,
    )
    assert sheets["vllm-ascend"]["codec_verified"] is False
    assert "--tensor-parallel-size" in sheets["vllm-ascend"]["script"]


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
    assert exc.value.error_code == "SIM_STACK_UNSUPPORTED"
