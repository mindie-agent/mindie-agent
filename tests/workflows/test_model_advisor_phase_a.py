# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for Workflow 4 (`model-advisor` Phase A) pure-CPU advisor."""

from __future__ import annotations

import ast
import builtins
import importlib.abc
import io
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    CampaignState,
    ModelBlueprint,
    WorkflowRunOptions,
    WorkflowType,
)
from mindie_agent.workflows.kernel import CampaignKernel
from mindie_agent.workflows.model_advisor import (
    MODEL_BLUEPRINT_SCHEMA,
    WORKFLOW_TYPE,
    AdvisorUsageError,
    build_model_advisor_campaign_spec,
    compute_hbm_budget,
    inspect_model_blueprint,
    rank_parallel_strategies,
    resolve_sku_profile,
    resume_model_advisor,
    run_model_advisor,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ADVISOR_PY = REPO_ROOT / "mindie_agent" / "workflows" / "model_advisor.py"


class _ForbiddenMlImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname in ("torch", "safetensors", "torch_npu") or fullname.startswith(
            ("torch.", "safetensors.", "torch_npu.")
        ):
            raise AssertionError(f"Forbidden ML import attempted: {fullname}")
        return None


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], int]],
) -> int:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * offset))
    return 8 + len(hbytes)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
    }


def _make_config_only_model(base: Path, name: str, config: dict[str, Any]) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return d


@pytest.mark.tier0
def test_model_advisor_zero_torch_safetensors_ast_and_runtime(tmp_path: Path) -> None:
    assert WORKFLOW_TYPE is WorkflowType.MODEL_ADVISOR
    assert MODEL_BLUEPRINT_SCHEMA == "mindie-model-blueprint/1"

    tree = ast.parse(MODEL_ADVISOR_PY.read_text(encoding="utf-8"), filename=str(MODEL_ADVISOR_PY))
    forbidden = {"torch", "torch_npu", "safetensors"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    blocker = _ForbiddenMlImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        model_dir = _make_config_only_model(
            tmp_path,
            "dense_tiny",
            {
                "model_type": "llama",
                "hidden_size": 2048,
                "intermediate_size": 5504,
                "num_hidden_layers": 16,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "vocab_size": 32000,
                "torch_dtype": "bfloat16",
            },
        )
        bp = inspect_model_blueprint(model_dir)
        assert isinstance(bp, ModelBlueprint)
        assert bp.schema_version == "mindie-model-blueprint/1"
        assert "torch" not in sys.modules
        assert "safetensors" not in sys.modules
        assert "torch_npu" not in sys.modules
    finally:
        sys.meta_path.remove(blocker)


@pytest.mark.tier0
def test_inspect_blueprint_dense_gqa_mla_moe_hybrid_and_quant_recipes(tmp_path: Path) -> None:
    # 1. Dense MHA (BF16)
    dense_dir = _make_config_only_model(
        tmp_path,
        "dense_mha",
        {
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 32000,
            "torch_dtype": "bfloat16",
        },
    )
    bp_dense = inspect_model_blueprint(dense_dir)
    assert bp_dense.architecture["architecture_family"] == "dense"
    assert bp_dense.provenance == "config-only-theoretical"
    assert bp_dense.weight_accounting["total_bytes"] > 10 * (1024**3)
    assert bp_dense.warnings

    # 2. GQA (FP16)
    gqa_dir = _make_config_only_model(
        tmp_path,
        "qwen_gqa",
        {
            "model_type": "qwen2",
            "hidden_size": 5120,
            "intermediate_size": 13824,
            "num_hidden_layers": 40,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "vocab_size": 152064,
            "torch_dtype": "float16",
        },
    )
    bp_gqa = inspect_model_blueprint(gqa_dir)
    assert bp_gqa.architecture["architecture_family"] == "gqa"
    assert bp_gqa.quantization["recipe"] == "FP16"

    # 3. MLA + MoE + shared experts (W4A8_DYNAMIC ModelSlim)
    mla_moe_dir = tmp_path / "ds_mla_moe_w4a8"
    mla_moe_dir.mkdir()
    (mla_moe_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": 7168,
                "intermediate_size": 18432,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 61,
                "first_k_dense_replace": 3,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "num_nextn_predict_layers": 1,
                "vocab_size": 129280,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (mla_moe_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W4A8_DYNAMIC"}),
        encoding="utf-8",
    )
    bp_mla = inspect_model_blueprint(mla_moe_dir)
    assert bp_mla.architecture["architecture_family"] == "mla_moe"
    assert bp_mla.architecture["attention"]["mla"]["kv_lora_rank"] == 512
    assert bp_mla.architecture["moe"]["n_routed_experts"] == 256
    assert bp_mla.architecture["moe"]["n_shared_experts"] == 1
    assert bp_mla.quantization["recipe"] == "W4A8_DYNAMIC"
    assert bp_mla.sim_config_projection["hf_config"]["kv_lora_rank"] == 512

    # 4. Hybrid-SSM / LinearAttn + MoE + unclassified tensor handling
    hybrid_dir = tmp_path / "hybrid_ssm_moe"
    hybrid_dir.mkdir()
    (hybrid_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_next",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "n_routed_experts": 64,
                "num_experts_per_tok": 4,
                "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 151936,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        hybrid_dir / "model.safetensors",
        {
            "model.layers.0.linear_attn.in_proj_qkvz.weight": ("BF16", [64, 32], 64 * 32 * 2),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("I8", [32, 32], 32 * 32),
            "model.layers.24.self_attn.q_proj.weight": ("BF16", [32, 32], 32 * 32 * 2),
            "model.mystery_adapter.weird_param": ("BF16", [16, 16], 16 * 16 * 2),
        },
    )
    bp_hybrid = inspect_model_blueprint(hybrid_dir)
    assert bp_hybrid.architecture["architecture_family"] == "hybrid_linear_moe"
    assert bp_hybrid.weight_accounting["by_category"]["unclassified"]["bytes"] == 16 * 16 * 2
    assert any("unclassified" in w.lower() for w in bp_hybrid.warnings)

    # Verify Hybrid-SSM recurrent state stays constant across context length (only 8 full-attn layers grow)
    sku_a3 = resolve_sku_profile("Ascend910_9392")
    cfg_only_hybrid = _make_config_only_model(
        tmp_path,
        "hybrid_cfg_only",
        json.loads((hybrid_dir / "config.json").read_text(encoding="utf-8")),
    )
    bp_hybrid_cfg = inspect_model_blueprint(cfg_only_hybrid)
    kv_4k = compute_hbm_budget(bp_hybrid_cfg, sku_a3, tp=4, pp=1, ep=1, dp=1, max_model_len=4096, max_num_seqs=16)
    kv_32k = compute_hbm_budget(bp_hybrid_cfg, sku_a3, tp=4, pp=1, ep=1, dp=1, max_model_len=32768, max_num_seqs=16)
    assert kv_32k["kv_cache_gib"] > kv_4k["kv_cache_gib"]
    assert kv_4k["ssm_state_gib"] == pytest.approx(kv_32k["ssm_state_gib"])

    # 5. AWQ & GPTQ W4A16 + W8A8
    for quant_name in ("awq", "gptq"):
        qdir = _make_config_only_model(
            tmp_path,
            f"model_{quant_name}",
            {
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32000,
                "quantization_config": {"quant_method": quant_name, "bits": 4, "group_size": 128},
            },
        )
        bp_q = inspect_model_blueprint(qdir)
        assert quant_name.upper() in bp_q.quantization["recipe"]
        assert bp_q.quantization["weight_bits"] == 4


@pytest.mark.tier0
def test_hbm_90_percent_filter_and_ascend910b4_32g_vs_64g_distinction(tmp_path: Path) -> None:
    """A ~28 GiB model must fail HBM<=0.90 on 1x Ascend910B4 (32G) but fit 1x Ascend910B4-1 (64G)."""
    # ~14B BF16 model (~26-28 GiB static weights)
    model_dir = _make_config_only_model(
        tmp_path,
        "model_14b_bf16",
        {
            "model_type": "qwen2",
            "hidden_size": 5120,
            "intermediate_size": 13824,
            "num_hidden_layers": 40,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "vocab_size": 152064,
            "torch_dtype": "bfloat16",
        },
    )
    bp = inspect_model_blueprint(model_dir)
    sku_32g = resolve_sku_profile("Ascend910B4")
    sku_64g = resolve_sku_profile("Ascend910B4-1")
    sku_override_64g = resolve_sku_profile("Ascend910B4", sku_memory_gb=64.0)

    b32 = compute_hbm_budget(bp, sku_32g, tp=1, pp=1, ep=1, dp=1, max_model_len=4096, max_num_seqs=16)
    b64 = compute_hbm_budget(bp, sku_64g, tp=1, pp=1, ep=1, dp=1, max_model_len=4096, max_num_seqs=16)
    b_ovr = compute_hbm_budget(
        bp, sku_override_64g, tp=1, pp=1, ep=1, dp=1, max_model_len=4096, max_num_seqs=16
    )

    assert b32["feasible"] is False
    assert b32["infeasible_reason"] == "hbm_exceeded"
    assert b32["hbm_utilization"] > 0.90
    assert b64["feasible"] is True
    assert b64["hbm_utilization"] <= 0.90
    assert b_ovr["feasible"] is True
    assert b_ovr["hbm_capacity_gib"] == pytest.approx(64.0)

    # GQA KV head replication: n_kv=8, TP=16 replicates KV heads so KV >= TP=8 KV per rank
    kv_tp8 = compute_hbm_budget(bp, sku_64g, tp=8, pp=1, ep=1, dp=1, max_model_len=8192, max_num_seqs=16)
    kv_tp16 = compute_hbm_budget(bp, sku_64g, tp=16, pp=1, ep=1, dp=1, max_model_len=8192, max_num_seqs=16)
    assert kv_tp16["kv_head_replicated"] is True
    assert kv_tp16["kv_cache_gib"] == pytest.approx(kv_tp8["kv_cache_gib"])


@pytest.mark.tier0
def test_run_model_advisor_launch_sheets_and_resumable_zero_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = _make_config_only_model(
        tmp_path,
        "qwen_32b_gqa",
        {
            "model_type": "qwen2",
            "hidden_size": 5120,
            "intermediate_size": 27648,
            "num_hidden_layers": 64,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "vocab_size": 152064,
            "torch_dtype": "bfloat16",
        },
    )
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "advisor_out"
    kernel = CampaignKernel(state_dir)

    # Dry-run performs 0 disk writes
    dry_summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910B4-1",
        num_cards=8,
        num_nodes=1,
        max_model_len=8192,
        max_num_seqs=32,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
        kernel=kernel,
    )
    assert dry_summary.dry_run is True
    assert dry_summary.exit_code is ExitCode.OK
    assert _snapshot_tree(state_dir) == {}
    assert _snapshot_tree(out_dir) == {}

    # Unrecognized SKU without --sku-memory-gb fails closed with ExitCode.USAGE_ERROR and 0 disk writes
    with pytest.raises(AdvisorUsageError) as bad_sku:
        run_model_advisor(
            model=model_dir,
            sku="UnknownFutureChip",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
        )
    assert bad_sku.value.exit_code is ExitCode.USAGE_ERROR
    assert _snapshot_tree(state_dir) == {}

    # Count blueprint scans to prove resume performs 0 duplicate executions
    scan_calls = 0
    import mindie_agent.workflows.model_advisor as ma_mod

    orig_inspect = ma_mod.inspect_model_blueprint

    def _counting_inspect(*args: Any, **kwargs: Any) -> ModelBlueprint:
        nonlocal scan_calls
        scan_calls += 1
        return orig_inspect(*args, **kwargs)

    monkeypatch.setattr(ma_mod, "inspect_model_blueprint", _counting_inspect)

    summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910B4-1",
        num_cards=8,
        num_nodes=1,
        max_model_len=8192,
        max_num_seqs=32,
        stack="vllm-ascend",
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="adv_test_01"),
        kernel=kernel,
        use_sim=False,
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    assert summary.workflow_type is WorkflowType.MODEL_ADVISOR
    assert scan_calls == 1

    # Verify advisor_report.v1.json (< 64 KiB), model_blueprint.v1.json, and all 3 launch sheets
    report_path = out_dir / "advisor_report.v1.json"
    blueprint_path = out_dir / "model_blueprint.v1.json"
    assert report_path.is_file()
    assert blueprint_path.is_file()
    assert report_path.stat().st_size < 64 * 1024

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["provenance"] == "analytical-hbm-roofline"
    assert report["engine_tier"] == "phase_a_analytical"
    assert report["hardware"]["sku"] == "Ascend910B4-1"
    assert report["hardware"]["hbm_capacity_gib"] == pytest.approx(64.0)
    assert report["recommended"] is not None
    assert report["recommended"]["hbm"]["feasible"] is True
    assert report["recommended"]["hbm"]["hbm_utilization"] <= 0.90

    sheets = report["launch_sheets"]
    assert set(sheets.keys()) == {"vllm-ascend", "MindIE-LLM", "SGLang"}
    assert "VLLM_USE_V1=1" in sheets["vllm-ascend"]["script"]
    assert "--tensor-parallel-size" in sheets["vllm-ascend"]["script"]
    assert "analytical-hbm-roofline" in sheets["vllm-ascend"]["script"]
    assert "MindIE-LLM" in sheets["MindIE-LLM"]["script"]
    assert "ModelDeployConfig" in sheets["MindIE-LLM"]["config_json"]
    assert "--device npu" in sheets["SGLang"]["script"]
    assert "--ep-size" not in sheets["SGLang"]["script"]  # dense model omits --ep-size

    assert (out_dir / "launch_vllm_ascend.sh").is_file()
    assert (out_dir / "launch_mindie_llm.sh").is_file()
    assert (out_dir / "launch_mindie_llm_config.json").is_file()
    assert (out_dir / "launch_sglang.sh").is_file()

    # Resume must hit cache on all 3 stages with exact 0 duplicate blueprint scans!
    resumed = resume_model_advisor(
        "adv_test_01",
        options=WorkflowRunOptions(state_dir=state_dir),
        kernel=kernel,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.exit_code is ExitCode.OK
    assert scan_calls == 1, f"Expected 0 duplicate scans on resume, got {scan_calls}"


@pytest.mark.tier1
def test_run_model_advisor_a5_moe_and_mocked_163_shard_ssh(tmp_path: Path) -> None:
    """Verify A5 MoE launch guards (no weight_nz_mode, EP rules) and mocked 163-shard SSH <200 KiB."""
    model_dir = tmp_path / "moe_163_remote"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 16,
                "first_k_dense_replace": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "q_lora_rank": 768,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 64,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "vocab_size": 129280,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8_DYNAMIC"}),
        encoding="utf-8",
    )
    bounds: dict[str, int] = {}
    weight_map: dict[str, str] = {}
    for idx in range(163):
        sname = f"model-{idx + 1:05d}-of-00163.safetensors"
        if idx < 2:
            tname = f"model.layers.{idx}.self_attn.kv_a_proj_with_mqa.weight"
            spec_t = ("BF16", [16, 16], 512)
        else:
            moe_layer = 2 + (idx - 2) % 14
            tname = f"model.layers.{moe_layer}.mlp.experts.{idx}.gate_proj.weight"
            spec_t = ("I8", [16, 16], 256)
        weight_map[tname] = sname
        bounds[str((model_dir / sname).resolve())] = _write_safetensors(
            model_dir / sname,
            {tname: spec_t},
        )
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )

    max_read: dict[str, int] = {}
    wire_sizes: list[int] = []
    real_open = builtins.open

    class _Tracker:
        def __init__(self, inner: io.RawIOBase, key: str) -> None:
            self._inner = inner
            self._key = key

        def fileno(self) -> int:
            return self._inner.fileno()

        def read(self, n: int = -1) -> bytes:
            b = self._inner.read(n)
            max_read[self._key] = max(max_read.get(self._key, 0), self._inner.tell())
            return b

        def close(self) -> None:
            self._inner.close()

        def __enter__(self) -> _Tracker:
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

    def _tracked_open(file: Any, mode: str = "r", buffering: int = -1, *a: Any, **kw: Any) -> Any:
        res = str(Path(file).resolve())
        fh = real_open(file, mode, buffering, *a, **kw)
        if "b" in mode and res in bounds:
            assert buffering == 0
            return _Tracker(fh, res)
        return fh

    def _ssh_runner(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "atlas-950-node"
        ns: dict[str, Any] = {"__builtins__": {**builtins.__dict__, "open": _tracked_open}}
        exec(compile(script, "<ssh_scan>", "exec"), ns)
        res = ns["run"](payload)
        wire_sizes.append(len(json.dumps(res, separators=(",", ":")).encode("utf-8")))
        return res

    state_dir = tmp_path / "campaigns_a5"
    out_dir = tmp_path / "out_a5"
    spec = build_model_advisor_campaign_spec(
        model=str(model_dir),
        host="atlas-950-node",
        sku="Ascend950DT_9582",
        num_cards=8,
        num_nodes=1,
        max_model_len=8192,
        max_num_seqs=32,
        out_dir=out_dir,
    )
    assert spec.workflow_type is WorkflowType.MODEL_ADVISOR
    assert len(spec.units) == 3

    summary = run_model_advisor(
        model=str(model_dir),
        host="atlas-950-node",
        sku="Ascend950DT_9582",
        num_cards=8,
        num_nodes=1,
        max_model_len=8192,
        max_num_seqs=32,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="adv_a5_ssh"),
        remote_runner=_ssh_runner,
        use_sim=False,
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert len(wire_sizes) == 1 and wire_sizes[0] < 200 * 1024
    for key, hdr_end in bounds.items():
        assert max_read[key] == hdr_end

    report = json.loads((out_dir / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert report["hardware"]["sku"] == "Ascend950DT_9582"
    assert report["hardware"]["hbm_capacity_gib"] == pytest.approx(96.0)
    # A5 must NEVER emit weight_nz_mode!
    vllm_script = report["launch_sheets"]["vllm-ascend"]["script"]
    assert "weight_nz_mode" not in vllm_script
    assert "enable_mlapo" in vllm_script
    # Resuming remote advisor performs 0 additional SSH RTTs!
    resumed = resume_model_advisor(
        "adv_a5_ssh",
        options=WorkflowRunOptions(state_dir=state_dir),
        remote_runner=_ssh_runner,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert len(wire_sizes) == 1


@pytest.mark.tier0
def test_multinode_cross_node_tp_affinity_and_a2_nz_mode_guard(tmp_path: Path) -> None:
    """Multi-node A2 ranks intra-node TP ahead of cross-node TP and emits weight_nz_mode on A2 W8A8."""
    model_dir = tmp_path / "moe_a2_w8a8"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 16,
                "first_k_dense_replace": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "n_routed_experts": 32,
                "num_experts_per_tok": 4,
                "n_shared_experts": 1,
                "vocab_size": 64000,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8_DYNAMIC"}),
        encoding="utf-8",
    )
    bp = inspect_model_blueprint(model_dir)
    sku_a2 = resolve_sku_profile("Ascend910B4-1")
    ranked = rank_parallel_strategies(
        bp,
        sku_a2,
        num_cards=4,
        num_nodes=2,
        max_model_len=4096,
        max_num_seqs=32,
        stack="vllm-ascend",
        use_sim=False,
    )
    assert ranked["recommended"] is not None
    assert ranked["recommended"]["cross_node_tp"] is False
    assert ranked["recommended"]["tp"] <= 4
    assert any(item["cross_node_tp"] is True for item in ranked["feasible_strategies"])

    out_dir = tmp_path / "out_a2"
    state_dir = tmp_path / "campaigns_a2"
    summary = run_model_advisor(
        model=model_dir,
        sku="Ascend910B4-1",
        num_cards=4,
        num_nodes=2,
        max_model_len=4096,
        max_num_seqs=32,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="adv_a2_multinode"),
        use_sim=False,
    )
    assert summary.state is CampaignState.SUCCEEDED
    report = json.loads((out_dir / "advisor_report.v1.json").read_text(encoding="utf-8"))
    vllm_script = report["launch_sheets"]["vllm-ascend"]["script"]
    assert "weight_nz_mode" in vllm_script
    assert "--quantization ascend" in vllm_script
    mindie_cfg = report["launch_sheets"]["MindIE-LLM"]["config_json"]
    assert mindie_cfg["BackendConfig"]["multiNodesInferEnabled"] is True

