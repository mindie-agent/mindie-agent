# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive zero-execution tests for the unified 6-in-1 ``from_launch()`` SSOT."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    RuntimeEnv,
    SimDiagnosticError,
    from_launch,
    is_set,
)
from mindie_agent.sim.spec.launch import (
    UNCONSUMED_DISPOSITION_IGNORED,
    UNCONSUMED_DISPOSITION_WARNING,
    unconsumed_disposition,
)
from scripts.dev import (
    audit_sim_pairs,
    audit_stage_e_launch_parity,
    glm53_flash_ordered_oracle,
    kimi_k31_ordered_oracle,
)

_ROOT = Path(__file__).resolve().parents[3]


def test_multiline_serve_sh_exports_continuations_json_and_dotted_flags(tmp_path: Path) -> None:
    script = """#!/usr/bin/env bash
set -euo pipefail
MODEL_PATH="/models/deepseek-v3"
TP_SIZE=8
: "${MODEL_PATH:?MODEL_PATH is required}"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_ALGO="level0:NA;level1:H-D_R"
export HCCL_BUFFSIZE=256
export HCCL_BUFFSIZE_EP=512
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_INTRA_PCIE_ENABLE=0
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"
export VLLM_PP_LAYER_PARTITION="15,16,15,15"
export VLLM_USE_V1=1
export HCCL_IF_BASE_PORT=61000
export HCCL_IF_IP=192.0.2.1
export OMP_NUM_THREADS=16
export ASCEND_LAUNCH_BLOCKING=1
export CUSTOM_UNMODELED_ENV=42
export VLLM_API_KEY="placeholder-vllm-key"

vllm serve "${MODEL_PATH}" \\
  --tensor-parallel-size "${TP_SIZE:-4}" \\
  --data-parallel-size 2 \\
  --enable-expert-parallel \\
  --quantization w8a8_dynamic \\
  --kv-cache-dtype c8 \\
  --indexer-kv-dtype fp8 \\
  --max-model-len 32K \\
  --max-num-seqs 128 \\
  --max-num-batched-tokens 8192 \\
  --block-size 128 \\
  --enable-chunked-prefill \\
  --async-scheduling \\
  --no-enable-prefix-caching \\
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 4, 16]}' \\
  --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": true}, "multistream_overlap_shared_expert": true, "finegrained_tp_config": {"lmhead_tensor_parallel_size": 4}, "enable_shared_expert_dp": true, "mystery_add_knob": 7}' \\
  --additional-config.enable_flashcomm1=true \\
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3}' \\
  --hf-overrides '{"num_hidden_layers": 61, "mystery_hf_knob": "x"}' \\
  --kv-transfer-config '{"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}' \\
  --attention-config '{"backend": "ASCEND_MLA"}' \\
  --host 192.0.2.1 \\
  --port 8080 \\
  --api-key "placeholder-api-key" \\
  --gpu-memory-utilization 0.92 \\
  --eplb-config '{"window_size": 1000}' \\
  --unknown-experimental-knob foo
"""
    serve_sh = tmp_path / "serve.sh"
    serve_sh.write_text(script, encoding="utf-8")

    spec_from_path, receipt_from_path = from_launch(serve_sh, hardware="Ascend910_9362")
    spec_from_str, receipt_from_str = from_launch(str(serve_sh), hardware="Ascend910_9362")
    assert spec_from_path.spec_digest == spec_from_str.spec_digest
    assert len(receipt_from_path.unconsumed_flags) == len(receipt_from_str.unconsumed_flags)

    spec = spec_from_path
    assert spec.model == "/models/deepseek-v3"
    assert spec.hardware == HardwareTarget(sku="Ascend910_9362", num_devices=16)
    assert spec.parallel.tp == 8
    assert spec.parallel.dp == 2
    assert spec.parallel.ep == 16
    assert spec.parallel.pp_layer_partition == (15, 16, 15, 15)
    assert spec.parallel.shared_expert_dp is True
    assert is_set(spec.parallel.scoped_tp)
    assert dict(spec.parallel.scoped_tp) == {"lmhead_tensor_parallel_size": 4}
    assert spec.env.hccl_op_expansion_mode == "AIV"
    assert is_set(spec.env.hccl_algorithms)
    assert dict(spec.env.hccl_algorithms) == {"level0": "na", "level1": "h-d_r"}
    assert spec.env.hccl_buffsize_mib == 256
    assert spec.env.hccl_buffsize_ep_mib == 512
    assert spec.env.hccl_intra_roce_enable is True
    assert spec.env.hccl_intra_pcie_enable is False
    assert spec.env.task_queue_level == 2
    assert is_set(spec.env.allocator_settings)
    assert dict(spec.env.allocator_settings) == {
        "expandable_segments": "True",
        "max_split_size_mb": "512",
    }
    assert spec.opt.quant == "w8a8_dynamic"
    assert spec.opt.kv_cache_dtype == "int8"
    assert spec.opt.indexer_kv_dtype == "fp8_e4m3"
    assert spec.opt.graph_capture == "full_decode_only"
    assert spec.opt.npugraph_ex is True
    assert spec.opt.multistream_shared_expert is True
    assert spec.opt.flashcomm1 is True
    assert spec.speculation.method == "mtp"
    assert spec.speculation.proposal_tokens == 3
    assert spec.workload.max_model_len == 32768
    assert spec.workload.max_num_seqs == 128
    assert spec.workload.max_num_batched_tokens == 8192
    assert spec.workload.block_size == 128
    assert spec.workload.chunked_prefill is True
    assert spec.workload.async_scheduling is True
    assert spec.workload.prefix_cache is False
    assert spec.workload.role == "pd_decode"
    assert spec.workload.pd_kv_transfer == "MooncakeConnector"
    assert spec.expert.layers == 61

    by_flag = {entry.flag: entry for entry in receipt_from_path.unconsumed_flags}
    # Operational / routing -> ignored_no_timing_effect + redaction
    for ignored_flag in (
        "--host", "--port", "--api-key", "--gpu-memory-utilization",
        "VLLM_USE_V1", "HCCL_IF_BASE_PORT", "HCCL_IF_IP", "OMP_NUM_THREADS", "VLLM_API_KEY",
    ):
        assert ignored_flag in by_flag, ignored_flag
        assert unconsumed_disposition(by_flag[ignored_flag]) == UNCONSUMED_DISPOSITION_IGNORED
        assert by_flag[ignored_flag].reason.startswith("[ignored_no_timing_effect]")
    assert by_flag["--api-key"].raw_value == "[REDACTED]"
    assert by_flag["VLLM_API_KEY"].raw_value == "[REDACTED]"
    assert by_flag["HCCL_IF_IP"].raw_value == "[REDACTED]"

    # Unknown / unsupported -> unmodeled_warning + surfaced in receipt.warnings
    for warned_flag in (
        "--eplb-config", "--unknown-experimental-knob", "ASCEND_LAUNCH_BLOCKING",
        "CUSTOM_UNMODELED_ENV", "additional_config.mystery_add_knob",
        "hf_overrides.mystery_hf_knob", "attention_config.backend",
    ):
        assert warned_flag in by_flag, warned_flag
        assert unconsumed_disposition(by_flag[warned_flag]) == UNCONSUMED_DISPOSITION_WARNING
        assert by_flag[warned_flag].reason.startswith("[unmodeled_warning]")
        assert any(warned_flag in warning for warning in receipt_from_path.warnings), warned_flag
    assert receipt_from_path.has_unconsumed_unknowns is True


def test_docker_ray_and_heredoc_config_wrappers() -> None:
    docker_script = """
docker run --rm --net=host \\
  -e HCCL_OP_EXPANSION_MODE=4 \\
  -e TASK_QUEUE_ENABLE=1 \\
  quay.io/vllm/vllm-ascend:v0.14.0rc1 \\
  vllm serve qwen3-32b -tp 4 --enforce-eager
"""
    spec_docker, receipt_docker = from_launch(docker_script, hardware="Ascend910_9362")
    assert spec_docker.model == "qwen3-32b"
    assert spec_docker.parallel.tp == 4
    assert spec_docker.env.hccl_op_expansion_mode == "AIV"
    assert spec_docker.env.task_queue_level == 1
    assert spec_docker.opt.graph_capture == "eager"
    assert any(n.rule_id == "LAUNCH_ENFORCE_EAGER" for n in receipt_docker.normalizations)

    ray_heredoc_script = """
cat > serve_cfg.yaml <<'EOF'
model: qwen3-32b
tensor_parallel_size: 4
quantization: w8a8_dynamic
EOF
ray job submit --address http://127.0.0.1:8265 -- \\
  python3 -m vllm.entrypoints.openai.api_server --config serve_cfg.yaml --max-num-seqs 64
"""
    spec_ray, _ = from_launch(ray_heredoc_script, hardware="ascend-910b-a3-9362")
    assert spec_ray.model == "qwen3-32b"
    assert spec_ray.parallel.tp == 4
    assert spec_ray.opt.quant == "w8a8_dynamic"
    assert spec_ray.workload.max_num_seqs == 64


def test_sglang_and_mindie_service_dialects() -> None:
    sglang_argv = [
        "python3", "-m", "sglang.launch_server",
        "--model-path", "deepseek-v3",
        "--tp-size", "8",
        "--dp-size", "2",
        "--ep-size", "16",
        "--context-length", "16384",
        "--chunked-prefill-size", "4096",
        "--disable-cuda-graph",
        "--disable-radix-cache",
        "--speculative-algorithm", "eagle3",
        "--speculative-num-draft-tokens", "4",
        "--speculative-draft-model-path", "deepseek-v3-eagle3",
    ]
    spec_sg, receipt_sg = from_launch(sglang_argv, hardware="ascend-910b-a3-9362")
    assert spec_sg.model == "deepseek-v3"
    assert spec_sg.env.stack == "sglang"
    assert spec_sg.parallel.tp == 8
    assert spec_sg.parallel.dp == 2
    assert spec_sg.parallel.ep == 16
    assert spec_sg.workload.max_model_len == 16384
    assert spec_sg.workload.max_num_batched_tokens == 4096
    assert spec_sg.workload.prefix_cache is False
    assert spec_sg.opt.graph_capture == "eager"
    assert spec_sg.speculation.method == "eagle3"
    assert spec_sg.speculation.proposal_tokens == 4
    assert spec_sg.speculation.draft_model == "deepseek-v3-eagle3"
    assert any(n.rule_id == "LAUNCH_SGLANG_DISABLE_CUDAGRAPH" for n in receipt_sg.normalizations)

    mindie_cfg = {
        "ServerConfig": {"ipAddress": "127.0.0.1", "port": 1025},
        "BackendConfig": {
            "npuDeviceIds": [[0, 1, 2, 3]],
            "ModelDeployConfig": {
                "maxSeqLen": 8192,
                "ModelConfig": [{
                    "modelName": "qwen3-32b",
                    "worldSize": 4,
                    "tp": 4,
                    "dp": 1,
                    "quantType": "w8a8",
                }],
            },
            "ScheduleConfig": {
                "maxBatchSize": 64,
                "maxPrefillTokens": 4096,
                "cacheBlockSize": 128,
                "supportSelectBatch": True,
            },
        },
    }
    spec_mi, receipt_mi = from_launch(json.dumps(mindie_cfg), hardware="Ascend910_9362")
    assert spec_mi.model == "qwen3-32b"
    assert spec_mi.env.stack == "mindie_service"
    assert spec_mi.parallel.tp == 4
    assert spec_mi.parallel.dp == 1
    assert spec_mi.opt.quant == "w8a8"
    assert spec_mi.workload.max_model_len == 8192
    assert spec_mi.workload.max_num_seqs == 64
    assert spec_mi.workload.max_num_batched_tokens == 4096
    assert spec_mi.workload.block_size == 128
    assert spec_mi.hardware.num_devices == 4
    mi_by_flag = {e.flag: e for e in receipt_mi.unconsumed_flags}
    assert unconsumed_disposition(mi_by_flag["ScheduleConfig.supportSelectBatch"]) == UNCONSUMED_DISPOSITION_IGNORED


def test_json_nulls_yaml_k8s_and_non_pd_kv_offload() -> None:
    # JSON text with null fields must not fail parse_json_mapping
    json_payload: dict[str, object] = {
        "model": "qwen3-32b",
        "tensor_parallel_size": 4,
        "speculative_config": None,
        "additional_config": None,
        "kv_transfer_config": {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
    }
    json_src = json.dumps(json_payload)
    spec_j, receipt_j = from_launch(json_src, hardware="Ascend910_9362")
    assert spec_j.model == "qwen3-32b"
    assert spec_j.parallel.tp == 4
    assert spec_j.workload.role != "pd_disaggregated"
    assert any(n.rule_id == "LAUNCH_NON_PD_KV_CONNECTOR" for n in receipt_j.normalizations)

    k8s_yaml = """---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: qwen3-serve
spec:
  template:
    spec:
      containers:
        - name: vllm
          command: ["vllm", "serve", "qwen3-32b"]
          args: ["--tensor-parallel-size", "4", "--quantization", "bf16"]
"""
    spec_k8s, _ = from_launch(k8s_yaml, hardware="ascend-910b-a3-9362")
    assert spec_k8s.model == "qwen3-32b"
    assert spec_k8s.parallel.tp == 4
    assert spec_k8s.opt.quant == "bf16"


def test_profiler_capture_meta_and_precedence() -> None:
    capture_meta = {
        "hw_sku": "ascend-950dt-a5",
        "devices": [0, 1, 2, 3],
        "cann_version": "9.0.0.beta1",
        "stack_pin": "vllm-ascend@v0.14.0rc1",
        "scaling_receipt": {"scaled_layers": 4},
        "sweep_point": {"prompt_tokens": 2048, "max_tokens": 64, "concurrency": 16},
        "effective_runtime_config": {
            "serve_argv": [
                "vllm", "serve", "/staged/glm-5.3-flash",
                "-tp", "2", "-dp", "2", "-ep", "4",
                "--quantization", "w8a8_mxfp8",
                "--compilation-config", '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
            ],
            "env": {"HCCL_OP_EXPANSION_MODE": "6", "TASK_QUEUE_ENABLE": "2"},
            "hccl_comm_config": {"hcclOpExpansionMode": "AIV"},
        },
        "speculative_config": None,
    }
    spec, _ = from_launch(
        capture_meta,
        env={"TASK_QUEUE_ENABLE": "1"},
        overrides={"model": "glm-5.3-flash", "parallel.tp": 4},
        admission_tier="structural_probe",
    )
    assert spec.model == "glm-5.3-flash"
    assert spec.hardware.sku == "ascend-950dt-a5"
    assert spec.hardware.num_devices == 4
    assert spec.parallel.tp == 4  # explicit override wins over capture_meta
    assert spec.parallel.dp == 2
    assert spec.parallel.ep == 4
    assert spec.env.cann_version == "9.0.0.beta1"
    assert spec.env.stack_pin == "vllm-ascend@v0.14.0rc1"
    assert spec.env.hccl_op_expansion_mode == "AIV"  # hccl_comm_config applied after env
    assert spec.env.task_queue_level == 1  # explicit caller env wins
    assert spec.workload.prompt_tokens == 2048
    assert spec.workload.output_tokens == 64
    assert spec.workload.concurrency == 16
    assert spec.expert.layers == 4
    assert spec.admission_tier == "structural_probe"

    explicit_env = RuntimeEnv(stack="vllm-ascend", cann_version="8.5.0", task_queue_level=2)
    spec_env, _ = from_launch(["vllm", "serve", "qwen3-32b"], hardware="ascend-910b-a3-9362", env=explicit_env)
    assert spec_env.env == explicit_env


@pytest.mark.parametrize(
    "payload_template",
    [
        "vllm serve $(touch {sentinel}) --tp 4",
        "vllm serve `touch {sentinel}` --tp 4",
        "vllm serve qwen3-32b && touch {sentinel}",
        "vllm serve qwen3-32b || touch {sentinel}",
        "vllm serve qwen3-32b | touch {sentinel}",
        "vllm serve qwen3-32b; touch {sentinel}",
        "vllm serve qwen3-32b > {sentinel}",
        "vllm serve qwen3-32b & touch {sentinel}",
        'eval "touch {sentinel}"',
        'bash -c "touch {sentinel}"',
        'python3 -c "import pathlib; pathlib.Path(\'{sentinel}\').touch()"',
        "if true; then touch {sentinel}; fi",
        "export X=$(touch {sentinel})\nvllm serve qwen3-32b",
        "model: &a qwen3-32b\nalias_ref: *a\n",
        "model: {{{{ 7 * 7 }}}}\n",
    ],
)
def test_zero_execution_firewall_rejects_shell_injection_and_bombs(
    tmp_path: Path, payload_template: str,
) -> None:
    sentinel = tmp_path / "pwned_sentinel"
    payload = payload_template.format(sentinel=sentinel)
    with pytest.raises(SimDiagnosticError) as exc_info:
        from_launch(payload, hardware="ascend-910b-a3-9362")
    assert exc_info.value.code == "SIM_LAUNCH_DYNAMIC_SHELL_FORBIDDEN"
    assert not sentinel.exists()


def test_from_launch_resolves_end_to_end_and_dev_scripts_have_zero_legacy_imports() -> None:
    spec, receipt = from_launch(
        "export HCCL_OP_EXPANSION_MODE=AIV\nvllm serve qwen3-32b --tensor-parallel-size 4 --quantization bf16",
        hardware="Ascend910_9362",
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, launch_receipt=receipt)
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=2048))
    assert step.scenario.spec.spec_digest == spec.spec_digest
    assert step.scenario.spec.parallel.tp == 4

    forbidden_prefixes = (
        "mindie_agent.sim.compose",
        "mindie_agent.sim.public",
        "mindie_agent.sim.schema.case",
        "mindie_agent.sim.schema.step",
    )
    for mod in (
        glm53_flash_ordered_oracle,
        kimi_k31_ordered_oracle,
        audit_sim_pairs,
        audit_stage_e_launch_parity,
    ):
        assert mod.__file__ is not None
        tree = ast.parse(Path(mod.__file__).read_bytes())
        found_from_launch = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), f"{mod.__name__} imports {node.module}"
                if node.module.startswith("mindie_agent.sim.spec") and any(
                    a.name == "from_launch" for a in node.names
                ):
                    found_from_launch = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f"{mod.__name__} imports {alias.name}"
        assert found_from_launch, f"{mod.__name__} must import from_launch"


def test_real_serve_sh_remote_path_ascend_quant_end_to_end(tmp_path: Path) -> None:
    """Real serve.sh (missing remote path + --served-model-name + --quantization ascend + unknown flag)
    runs end-to-end through from_launch -> sim.predict -> sim.explain -> sim.compare, plus local
    quant_model_description.json and basename-only catalog resolution.
    """
    from mindie_agent import sim

    serve_sh = tmp_path / "serve.sh"
    serve_sh.write_text(
        """#!/usr/bin/env bash
export HCCL_OP_EXPANSION_MODE=AIV
vllm serve /models/Qwen3.6-35B-A3B \\
  --served-model-name qwen3.6-35b-a3b \\
  --tensor-parallel-size 2 \\
  --quantization ascend \\
  --max-model-len 8192 \\
  --mystery-serve-knob 42
""",
        encoding="utf-8",
    )
    spec, receipt = from_launch(
        serve_sh,
        hardware="Ascend910_9362",
        overrides={"expert.layers": 4},
        admission_tier="structural_probe",
    )
    assert spec.model == "qwen3.6-35b-a3b"
    assert not is_set(spec.opt.quant)
    norm_rules = {n.rule_id for n in receipt.normalizations}
    assert "LAUNCH_MODEL_SERVED_NAME_FALLBACK" in norm_rules
    assert "LAUNCH_ASCEND_QUANT_BACKEND_DEFAULT" in norm_rules
    assert any(u.flag == "--mystery-serve-knob" for u in receipt.unconsumed_flags)

    scenario = resolve_scenario(spec, launch_receipt=receipt)
    assert scenario.model_spec.name == "qwen3.6-35b-a3b"
    step = resolve_step(scenario, DecodeRequest(bs=2, ctx=512))
    pred = sim.predict(step)
    assert pred.span_ns > 0
    report = sim.explain(pred)
    assert report.rendered
    comparison = sim.compare(
        pred,
        interventions=[sim.intervene.config("eager_graph", {"opt.graph_capture": "eager"})],
    )
    assert len(comparison.counterfactual_arms) == 1

    # Basename-only missing remote path (no --served-model-name) resolves via catalog basename.
    spec_bn, rcpt_bn = from_launch(
        "vllm serve /remote/cluster/Qwen3.6-35B-A3B --tensor-parallel-size 2 --quantization ascend",
        hardware="Ascend910_9362",
        admission_tier="structural_probe",
    )
    scen_bn = resolve_scenario(spec_bn, launch_receipt=rcpt_bn)
    assert scen_bn.model_spec.name == "qwen3.6-35b-a3b"
    assert any(n.rule_id == "RESOLVE_MODEL_PATH_CATALOG_MATCH" for n in scen_bn.receipt.normalizations)

    # Local model directory with quant_model_description.json resolves --quantization ascend to real recipe.
    local_dir = tmp_path / "Qwen3.6-35B-A3B"
    local_dir.mkdir()
    (local_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8_DYNAMIC", "kv_cache_type": "C8"}),
        encoding="utf-8",
    )
    spec_local, rcpt_local = from_launch(
        f"vllm serve {local_dir} --tensor-parallel-size 2 --quantization ascend",
        hardware="Ascend910_9362",
        admission_tier="structural_probe",
    )
    assert spec_local.opt.quant == "w8a8_dynamic"
    assert spec_local.opt.kv_cache_dtype == "int8"
    assert any(n.rule_id == "LAUNCH_ASCEND_QUANT_DESCRIPTION" for n in rcpt_local.normalizations)

    # Direct SimulationSpec(opt=OptimizationSpec(quant="ascend")) without local dir never throws unknown preset.
    direct_scen = resolve_scenario(
        sim.SimulationSpec(
            model="qwen3.6-35b-a3b",
            hardware=HardwareTarget(sku="Ascend910_9362", num_devices=2),
            parallel=sim.ParallelSpec(tp=2),
            opt=sim.OptimizationSpec(quant="ascend"),
            admission_tier="structural_probe",
        )
    )
    assert direct_scen.quant.quant_method != "ascend"
    assert any(n.rule_id == "RESOLVE_ASCEND_QUANT_BACKEND_DEFAULT" for n in direct_scen.receipt.normalizations)

    # Local checkpoint with quant_model_description.json (and no inline native dtype) resolves quant="auto"/"ascend".
    auto_dir = tmp_path / "Qwen3-auto"
    auto_dir.mkdir()
    (auto_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "torch_dtype": "bfloat16",
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 32768,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": True,
        }),
        encoding="utf-8",
    )
    (auto_dir / "quant_model_description.json").write_text(
        json.dumps({
            "model_quant_type": "W8A8_DYNAMIC",
            "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
        }),
        encoding="utf-8",
    )
    for req_q in ("auto", "ascend"):
        auto_scen = resolve_scenario(
            sim.SimulationSpec(
                model=str(auto_dir),
                hardware=HardwareTarget(sku="Ascend910_9362", num_devices=2),
                parallel=sim.ParallelSpec(tp=2),
                opt=sim.OptimizationSpec(quant=req_q),
                admission_tier="structural_probe",
            )
        )
        # Stack projection groups dynamic INT8 under w8a8. The original
        # ModelSlim tag remains on the checkpoint even for explicit ascend.
        assert auto_scen.quant.quant_method == "w8a8"
        assert auto_scen.model_spec.quant.present and auto_scen.model_spec.quant.value.name == "W8A8_DYNAMIC"
        assert any(n.rule_id == "RESOLVE_ASCEND_QUANT_DESCRIPTION" for n in auto_scen.receipt.normalizations)


def test_launch_spec_method_aliases_record_normalizations() -> None:
    for alias in ("qwen3_5_mtp", "deepseek_mtp"):
        spec_cfg, rcpt_cfg = from_launch(
            ["vllm", "serve", "deepseek-v3", "--speculative-config", f'{{"method":"{alias}","num_speculative_tokens":2}}'],
            hardware="Ascend910_9362",
        )
        assert spec_cfg.speculation.method == "mtp"
        assert spec_cfg.speculation.proposal_tokens == 2
        assert any(
            n.rule_id == "LAUNCH_SPEC_METHOD_ALIAS" and n.requested_value == alias and n.effective_value == "mtp"
            for n in rcpt_cfg.normalizations
        )

        spec_flag, rcpt_flag = from_launch(
            ["vllm", "serve", "deepseek-v3", "--spec-method", alias],
            hardware="Ascend910_9362",
        )
        assert spec_flag.speculation.method == "mtp"
        assert any(n.rule_id == "LAUNCH_SPEC_METHOD_ALIAS" and n.requested_value == alias for n in rcpt_flag.normalizations)

        spec_env, rcpt_env = from_launch(
            ["vllm", "serve", "deepseek-v3"],
            hardware="Ascend910_9362",
            env={"SPEC_METHOD": alias},
        )
        assert spec_env.speculation.method == "mtp"
        assert any(n.rule_id == "LAUNCH_SPEC_METHOD_ALIAS" and n.requested_value == alias for n in rcpt_env.normalizations)


def test_launch_structured_quant_inline_hf_and_capture_super_kernel_mix_placement() -> None:
    from mindie_agent.sim.spec import UNSET

    qwen4_hf = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
    }
    quant_payload = {
        "name": "W8A8_MXFP8+W4A8_MXFP",
        "weight_format": "fp8_e4m3",
        "activation_format": "fp8_e4m3",
        "expert_weight_format": "mxfp4",
        "float_exclusions": ["lm_head", "attn.q_proj", "mla.kv_a_proj"],
        "category_overrides": {"moe_ffn.gate_up": {"weight_format": "mxfp4"}},
    }
    capture_meta = {
        "model": qwen4_hf,
        "quant": quant_payload,
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
        "enable_static_kernel": True,
        "mix_placement": True,
        "parallel": {"tp": 8, "ep": 8},
    }
    spec, rcpt = from_launch(capture_meta, hardware="Ascend950DT_9582")
    assert spec.model == "qwen4_exp"
    assert spec.model_config is not UNSET
    assert spec.model_config.name == "qwen4_exp"
    assert spec.model_config.to_dict()["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert spec.opt.quant == "mxfp8_mxfp4"
    assert spec.opt.quant_spec is not UNSET
    assert spec.opt.quant_spec.exclusions == ("lm_head", "attn.q_proj", "mla.kv_a_proj")
    assert len(spec.opt.quant_spec.category_overrides) == 1
    assert spec.opt.cudagraph_capture_sizes == (1, 2, 4, 8, 16)
    assert spec.opt.enable_super_kernel is True
    assert spec.opt.mix_placement is True
    assert any(n.rule_id == "LAUNCH_SUPER_KERNEL_ALIAS" for n in rcpt.normalizations)

    # CLI compilation-config + additional-config path preserves the same fields.
    spec_cli, _ = from_launch(
        [
            "vllm", "serve", "deepseek-v3",
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8]}',
            "--additional-config", '{"ascend_compilation_config":{"enable_super_kernel":true},"mix_placement":true}',
        ],
        hardware="Ascend910_9362",
    )
    assert spec_cli.opt.cudagraph_capture_sizes == (1, 4, 8)
    assert spec_cli.opt.enable_super_kernel is True
    assert spec_cli.opt.mix_placement is True

