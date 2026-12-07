# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Checkpoint evidence, hardware inventory, and advisor campaign persistence."""

from __future__ import annotations

import ast
import builtins
import importlib.abc
import io
import json
import struct
import sys
import tempfile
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
                "torch_dtype": "float16",
                "quantization_config": {"quant_method": quant_name, "bits": 4, "group_size": 128},
            },
        )
        bp_q = inspect_model_blueprint(qdir)
        assert quant_name.upper() in bp_q.quantization["recipe"]
        assert bp_q.quantization["weight_bits"] == 4


@pytest.mark.tier0
def test_sku_profiles_distinguish_physical_hbm_and_reject_advisor_overrides() -> None:
    sku_32g = resolve_sku_profile("Ascend910B4")
    sku_64g = resolve_sku_profile("Ascend910B4-1")
    assert sku_32g.hbm_capacity_gib == 32
    assert sku_64g.hbm_capacity_gib == 64

    bp = inspect_model_blueprint("qwen3-32b")
    with pytest.raises(AdvisorUsageError) as rejected:
        rank_parallel_strategies(bp, resolve_sku_profile("Ascend910B4", sku_memory_gb=64.0))
    assert rejected.value.error_code == "SIM_HBM_OVERRIDE_UNSUPPORTED"


@pytest.fixture
def short_worker_tempdir(isolate_host_environment, monkeypatch):
    if sys.platform != "linux":
        yield
        return
    with tempfile.TemporaryDirectory(prefix="mindie-adv-", dir="/tmp") as directory:
        monkeypatch.setenv("TMPDIR", directory)
        monkeypatch.setattr(tempfile, "tempdir", directory)
        yield


@pytest.mark.tier0
def test_run_model_advisor_launch_sheets_and_resumable_zero_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_worker_tempdir,
) -> None:
    model_dir = _make_config_only_model(
        tmp_path,
        "qwen_tiny_gqa",
        {
            "model_type": "qwen2",
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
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
        num_cards=2,
        num_nodes=1,
        max_model_len=256,
        max_num_seqs=4,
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

    from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
    from mindie_agent.offload import router

    route = router.route_workload

    def local_route(policy, **kwargs):
        kwargs["local_probe"] = router.LocalProbeSnapshot(cpu_count=4, total_ram_gib=64, available_ram_gib=48)

        def ram_checker(*, min_available_bytes):
            return LocalRamCheckResult(True, 48 * 1024**3, min_available_bytes, 64 * 1024**3, PlatformKind.LINUX)

        return route(policy, ram_checker=ram_checker, **kwargs)

    monkeypatch.setattr(router, "route_workload", local_route)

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
        num_cards=2,
        num_nodes=1,
        max_model_len=256,
        max_num_seqs=4,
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

    # Verify the report, blueprint, and sealed launch artifact.
    report_path = out_dir / "advisor_report.v1.json"
    blueprint_path = out_dir / "model_blueprint.v1.json"
    assert report_path.is_file()
    assert blueprint_path.is_file()
    assert report_path.stat().st_size < 64 * 1024

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["domain_outcome"] == "ok"
    assert report["serving_plan"]["schema"] == "mindie-sim.serving-plan/2"
    assert report["sim_causal_ranking"]["solve_mode"] == "modeling"
    assert report["hardware"]["hbm_capacity_gib"] == 64
    assert report["recommended"]["hbm"]["feasible"] is True

    sheets = report["launch_sheets"]
    assert set(sheets) == {"vllm-ascend"}
    sheet = sheets["vllm-ascend"]
    assert sheet["codec_verified"] is True
    assert (out_dir / "launch_colocated.sh").read_text() == sheet["artifacts"]["launch_colocated.sh"]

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
def test_inspect_advisor_moe_via_mocked_163_shard_ssh(tmp_path: Path) -> None:
    """Inspect a remote MoE checkpoint in one header-only round trip."""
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
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builtins, "open", _tracked_open)
            res = ns["run"](payload)
        wire_sizes.append(len(json.dumps(res, separators=(",", ":")).encode("utf-8")))
        return res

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

    blueprint = inspect_model_blueprint(str(model_dir), host="atlas-950-node", remote_runner=_ssh_runner)
    assert blueprint.architecture["moe"]["n_routed_experts"] > 0
    assert blueprint.source["host"] == "atlas-950-node"
    assert len(wire_sizes) == 1 and wire_sizes[0] < 200 * 1024
    for key, hdr_end in bounds.items():
        assert max_read[key] == hdr_end
