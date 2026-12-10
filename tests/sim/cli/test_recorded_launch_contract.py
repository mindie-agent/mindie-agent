# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recorded serving declarations resolve before case and launcher defaults."""

import json
import shutil
from pathlib import Path
from shlex import quote

import pytest
from mindie_agent.cli import main
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.catalog.checkpoint_reader import read_hf_quantization_config
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.cli import report
from mindie_agent.sim.cli.report import parse_script_for_report
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.schema.case import Software, validate_speculative_acceptance
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec

pytestmark = pytest.mark.tier0


def _checkpoint(tmp_path: Path) -> Path:
    root = tmp_path / "capture-identity-sentinel"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096,
        "intermediate_size": 12288, "num_hidden_layers": 2, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
        "max_position_embeddings": 32768, "torch_dtype": "bfloat16", "qkv_bias": False,
    }), encoding="utf-8")
    return root


@pytest.mark.parametrize("declared", [
    "--compilation-config " + quote(json.dumps({
        "level": 3, "cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 4],
        "splitting_ops": ["vllm.unified_attention"], "custom_ops": ["+rms_norm", "-silu_and_mul"],
        "pass_config": {"enable_qk_norm_rope_fusion": True},
    })),
    """--compilation-config.level=0 --compilation-config.mode=3 --compilation-config.cudagraph_mode PIECEWISE
    --compilation-config.cudagraph_capture_sizes='[1,4]'
    --compilation-config.splitting_ops='["vllm.unified_attention"]'
    --compilation-config.custom_ops='["+rms_norm","-silu_and_mul"]'
    --compilation-config.pass_config.enable_qk_norm_rope_fusion=true""".replace("\n", " "),
])
def test_compilation_dialects_roundtrip(tmp_path, declared):
    script = tmp_path / "launch.sh"
    script.write_text(f"vllm serve Qwen/Qwen3-8B {declared}\n", encoding="utf-8")
    info = parse_script_for_report(script)
    flags = info["flags"]
    original = flags["compilation_config"]
    assert flags["compilation_dialect"] == ("mode" if "mode" in original else "level")
    assert flags["compilation_mode"] == 3
    assert original["pass_config"] == {"enable_qk_norm_rope_fusion": True}
    assert original["custom_ops"] == ["+rms_norm", "-silu_and_mul"]
    runtime = Software.from_mapping({"compilation_config": original})
    assert runtime.piecewise_capture_keys == (1, 4)
    assert runtime.splitting_ops.value == ("vllm.unified_attention",)
    rewritten, _ = info["codec"].render_recorded_launch(info["ingress"])
    script.write_text(rewritten, encoding="utf-8")
    assert parse_script_for_report(script)["flags"]["compilation_config"] == original


@pytest.mark.parametrize("size_key", ["cudagraph_capture_sizes", "capture_sizes"])
def test_compilation_capture_size_aliases(size_key):
    runtime = Software.from_mapping({"compilation_config": {"cudagraph_mode": "PIECEWISE", size_key: [1, 4, 8]}})
    assert runtime.piecewise_capture_keys == (1, 4, 8)


def test_launch_roundtrip_parameterizes_private_values_and_keeps_dflash2(tmp_path):
    codec = VllmAscendLaunchCodec()
    arguments = (
        '--host backend.example --port 8002 --served-model-name public-api private-capture --api-key private-token '
        '--gpu-memory-utilization .85 --max-num-seqs 64 --max-model-len 4096 '
        """--distributed-executor-backend mp --limit-mm-per-prompt '{"image":0}'
        --profiler-config '{"profiler":"torch","torch_profiler_dir":"/var/private-profile","ignore_frontend":true}'
        --speculative-config '{"method":"dflash","num_speculative_tokens":4,"model":"/weights/checkpoint_dflash2"}'
        --future-option ignored""".replace("\n", " ")
    )
    source = (
        "python3 -m vllm.entrypoints.openai.api_server --model /weights/private-capture "
        + chr(92) + "\n" + arguments
    )
    ingress = codec.parse_launch_config(source)
    script, ledger = codec.render_recorded_launch(ingress)
    assert ': "${MODEL_DIR:?}"' in script
    assert 'vllm serve "$MODEL_DIR"' in script
    for private in ("private-capture", "backend.example", "private-token", "private-profile"):
        assert private not in script + repr(ingress)
    assert '"ignore_frontend":true' in script
    assert "--served-model-name public-api" in script
    for name, disposition in (("--host", "parameterized"), ("--future-option", "unsupported"),
                              ("--max-num-seqs", "preserved")):
        assert any(row["flag"] == name and row["disposition"] == disposition for row in ledger)
    reparsed = codec.parse_launch_config(script)
    assert dict(reparsed.raw_stack_flags)["requested_spec_method"] == "dflash2"
    assert dict(reparsed.runtime_limits)["max_num_seqs"] == 64
    if bash := shutil.which("bash"):
        result = run_owned(ProcessSpec((bash, "-n"), Deadline.from_timeout(10), stdin_bytes=script.encode()))
        assert result.exit_code == 0


def test_ascend_backend_requires_metadata_and_keeps_cache_fields_independent(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    script = tmp_path / "launcher"
    script.write_text(f"vllm serve {quote(str(checkpoint))} --quantization ascend", encoding="utf-8")
    unresolved = parse_script_for_report(script)
    assert unresolved["weight_quant"] is None
    assert unresolved["flags"]["checkpoint_quantization_unresolved"]
    (checkpoint / "quant_model_description.json").write_text(json.dumps({
        "model_quant_type": "W8A8", "kv_cache_type": "C8", "indexer_quant_type": "FP8_DYNAMIC",
        "model.layers.0.self_attn.q_proj.weight": "W8A8",
        "model.layers.0.self_attn.kv_cache_scale": "C8",
        "model.layers.0.self_attn.kv_cache_offset": "C8",
    }), encoding="utf-8")
    resolved = parse_script_for_report(script)
    assert resolved["weight_quant"] == "w8a8c8"
    assert resolved["cache_dtype"] == "int8"
    assert resolved["indexer_kv_dtype"] == "fp8_e4m3"
    assert resolved["flags"]["quantization_source"] == "checkpoint_metadata"
    assert resolved["flags"]["checkpoint_kv_scale_dtype"] == "fp32"
    assert resolved["flags"]["checkpoint_kv_offset_dtype"] == "int8"
    preset = quant_preset("w8a8c8")
    assert (preset.weight_format, preset.activation_format, preset.kv_dtype, preset.index_dtype) == (
        "int8", "int8", "int8", "bf16",
    )
    script.write_text("vllm serve Qwen/Qwen3-32B --quant w8a8c8", encoding="utf-8")
    assert parse_script_for_report(script)["cache_dtype"] == "int8"


def test_compose_w8a8c8_projects_int8_weights_and_kv():
    case = compose_case("qwen3-8b", "a3", tp=2, quant="w8a8c8", deployment_mode="colocated")
    assert case["model"]["weight_dtype"] == case["model"]["kv_dtype"] == "int8"


@pytest.mark.parametrize(("recipe", "kv_tag"), [("W8A8", ""), ("W8A8C8", "C8")])
def test_ascend_hf_config_null_kv_cache_type(recipe, kv_tag):
    checkpoint = read_hf_quantization_config({
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "ascend", "model_quant_type": recipe, "kv_cache_type": None},
    }, checkpoint_id="example/checkpoint")
    assert checkpoint.cache_rule.kv_tag == kv_tag


def test_checkpoint_verification_requires_complete_compatible_inventory(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    codec = VllmAscendLaunchCodec()
    text = f"vllm serve {quote(str(checkpoint))}"
    assert not codec.parse_launch_config(text).checkpoint.value.weight_inventory_verified
    shard = "model-00001-of-00002.safetensors"
    missing_shard = "model-00002-of-00002.safetensors"
    index = checkpoint / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a.weight": shard, "b.weight": missing_shard}}), encoding="utf-8")
    header = json.dumps({"a.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (checkpoint / shard).write_bytes(len(header).to_bytes(8, "little") + header + b"00")
    assert not codec.parse_launch_config(text).checkpoint.value.weight_inventory_verified
    second_header = json.dumps({"b.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (checkpoint / missing_shard).write_bytes(len(second_header).to_bytes(8, "little") + second_header + b"00")
    evidence = codec.parse_launch_config(text).checkpoint.value
    assert evidence.weight_inventory_verified
    assert evidence.source == "local_inventory"
    assert "capture-identity-sentinel" not in repr(evidence)
    assert not codec.parse_launch_config(text + " --quantization ascend").checkpoint.value.weight_inventory_verified


@pytest.mark.parametrize(("proposals", "acceptance"), [(0, 1.5), (1, 0.9), (1, float("inf")), (1, float("nan"))])
def test_speculative_acceptance_uses_committed_tokens(proposals, acceptance):
    with pytest.raises(ModelingError, match="invalid_mtp_acceptance_length"):
        validate_speculative_acceptance(proposals, acceptance)
    assert validate_speculative_acceptance(1, 1.5) == 1.5


def test_zero_proposals_strip_recorded_draft_configuration():
    codec = VllmAscendLaunchCodec()
    ingress = codec.parse_launch_config(
        """vllm serve Qwen/Qwen3-8B --speculative-config '{"method":"eagle3","num_speculative_tokens":0}'"""
    )
    script, ledger = codec.render_recorded_launch(ingress)
    assert "--speculative-config" not in script
    assert ledger[0]["reason"] == "Zero proposals disable the draft"


@pytest.mark.parametrize(("stack", "source", "format_name", "public_fact"), [
    ("mindie-service", 'export WORLD_SIZE=16\nexport NPU_MEMORY_FRACTION=0.96\n'
     '/vendor/bin/mindieservice_daemon\n', "bash", "WORLD_SIZE"),
    ("mindie-service", '{"ServerConfig":{"port":1025},"BackendConfig":{"ModelDeployConfig":'
     '{"ModelConfig":[{"modelName":"llama","modelWeightPath":"/secret/model","worldSize":4}]}}}',
     "service_config", "worldSize"),
    ("sglang", 'TP=2\npython3 -m sglang.launch_server --model-path "$UNKNOWN_MODEL" --tp-size "$TP" '
     '--host backend.example --port 30002', "bash", "UNKNOWN_MODEL"),
    ("sglang", 'kind: Deployment\ncommand: ["python3", "-m", "sglang.launch_server"]\n'
     'args: ["--model-path", "Qwen/Qwen3-8B", "--port", "30000"]\n', "kubernetes", "Qwen/Qwen3-8B"),
])
def test_vendor_report_is_static_inspection(tmp_path, capsys, stack, source, format_name, public_fact):
    launcher = tmp_path / "launch"
    launcher.write_text(source, encoding="utf-8")
    assert main(("sim", "report", "--from-script", str(launcher), "--stdout-only", "--json")) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)["payload"]
    assert result["stack_id"] == stack
    assert result["status"] == "inspection_only"
    assert result["launch_audit"]["source_format"] == format_name
    assert result["launch_audit"]["capability"] == "stack_execution_binding_unavailable"
    assert public_fact in captured.out
    assert "backend.example" not in captured.out and "/secret/model" not in captured.out
    assert "feasible" not in result


@pytest.mark.parametrize(("stack", "source", "source_format", "declared"), [
    ("sglang", "python3 -m sglang.launch_server", "bash", {}),
    ("sglang", 'kind: Deployment\ncommand: ["sglang", "serve"]\nargs: ["--port", "30000"]\n',
     "kubernetes", {"--port": "30000"}),
    ("mindie-service", "ServerConfig:\n  port: 1025\n", "service_config", {"port": "1025"}),
])
def test_vendor_report_reads_minimal_launch_sources(tmp_path, stack, source, source_format, declared):
    launcher = tmp_path / "launch"
    launcher.write_text(source, encoding="utf-8")
    audit = parse_script_for_report(launcher)["vendor_audit"]
    assert audit["stack_id"] == stack
    assert audit["source_format"] == source_format
    assert audit["declared"] == declared


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize("mode", ("simulation", "modeling"))
def test_report_recorded_eager_only_applies_to_before(tmp_path, monkeypatch, capsys, mode):
    launcher = tmp_path / "launch.sh"
    checkpoint = _checkpoint(tmp_path)
    launcher.write_text(f"vllm serve {quote(str(checkpoint))} --tp 2 --enforce-eager", encoding="utf-8")
    evaluate = report.evaluate_origin
    runtimes = []
    coverage = []

    def capture_runtime(raw_case, *, request, **kwargs):
        if request.phase == "prefill":
            assert kwargs["target_synthesis"] is (mode == "modeling")
        runtimes.append((request.phase, raw_case["runtime"]["graph_capture_mode"]))
        receipt = evaluate(raw_case, request=request, **kwargs)
        if result := receipt.bundle.effective_config.get("tiered_optimization_coverage"):
            coverage.append((request.phase, result["status"], result["realized_evals"], result["unresolved_candidates"]))
        return receipt

    monkeypatch.setattr(report, "evaluate_origin", capture_runtime)
    code = main((
        "sim", "report", "--admission-mode", "uncertified_structural_probe", "--from-script", str(launcher), "--hardware", "a5", "--mode", mode,
        "--deployment-mode", "colocated", "--tp", "2", "--dp", "1", "--concurrency", "4",
        "--prompt-tokens", "128", "--output-tokens", "16", "--tpot-ms", "50", "--ttft-ms", "5000",
        "--stdout-only", "--json",
    ))
    result = json.loads(capsys.readouterr().out)
    assert code == 0, (coverage, result.get("error_code"))
    assert result.get("error_code") != "SIM_BUDGET_EXHAUSTED"
    before, tuned, after, *prefill_after = runtimes
    assert before == ("decode", "none")
    assert tuned[0] == after[0] == "decode"
    assert tuned[1] != "none" and after[1] != "none"
    assert prefill_after and all(phase == "prefill" and mode != "none" for phase, mode in prefill_after)


@pytest.mark.case_timeout(90)
def test_report_active_sequences_and_zero_draft_are_independent_of_queue_cap(tmp_path, capsys):
    checkpoint = _checkpoint(tmp_path)
    script = tmp_path / "launcher"
    script.write_text(
        f"vllm serve {quote(str(checkpoint))} --max-num-seqs 64 --max-model-len 1024 "
        "--compilation-config '{\"level\":3,\"cudagraph_mode\":\"NONE\"}'",
        encoding="utf-8",
    )
    assert main((
        "sim", "report", "--admission-mode", "uncertified_structural_probe", "--from-script", str(script), "--hardware", "a5",
        "--deployment-mode", "colocated", "--dp", "1", "--tp", "1", "--concurrency", "4",
        "--prompt-tokens", "128", "--output-tokens", "16", "--tpot-ms", "50", "--mode", "simulation",
        "--spec-method", "eagle3", "--spec-tokens", "0", "--kv-cache-dtype", "bf16", "--stdout-only", "--json",
    )) == 0
    result = json.loads(capsys.readouterr().out)["payload"]
    audit = result["launch_audit"]
    assert audit["active_sequences"] == 4
    assert audit["sequences_per_replica"] == {"before": 4, "tuned": 4, "after": 4}
    assert audit["launch_status"] == "template"
    assert audit["speculative"]["requested_method"] == "eagle3"
    assert audit["speculative"]["effective_method"] is None
    assert result["speculative_tokens"] == 0
    assert result["kv_cache_dtype"] == "bf16"
