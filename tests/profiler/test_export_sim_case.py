# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for the profiler's production Sim case export."""

import json
from dataclasses import replace

import pytest
from mindie_agent.cli import main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.integrations import profiler_adapter
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import _case_json, export_sim_case
from mindie_agent.profiler.sim_export.sim_bridge_catalog import (
    _compact,
    _packaged_model_lookup,
    resolve_sim_model_key,
)
from mindie_agent.profiler.sim_export.sim_bridge_observed import _model_declaration
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CATALOG_MODEL_KEYS
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "run_meta.json"
    path.write_text(json.dumps({
        "graph_mode": "eager",
        "parallelism": dict.fromkeys(("tp", "dp", "ep", "pp", "cp", "pcp"), 1),
        "workload": {
            "batch_size": 1, "seq_len": 128, "decode_steps": 8,
            "prefix_len": 0, "phase": "decode",
        },
        "runtime": {
            "max_num_seqs": 1,
            "max_num_batched_tokens": 512,
            "max_model_len": 4096,
            "kv_block_size": 128,
            "enable_chunked_prefill": False,
        },
    }), encoding="utf-8")
    return path


def test_profiler_catalog_exposes_all_builtin_models():
    catalog = profiler_adapter.model_catalog()
    assert set(catalog["catalog_keys"]) == set(CATALOG_MODEL_KEYS)
    assert set(catalog["catalog_keys"]) | set(catalog["preset_keys"]) == set(BUILTIN_MODEL_KEYS)

    packaged = _packaged_model_lookup()
    # These four geometries are Python catalog entries without a packaged
    # JSON config or a default checkpoint. The injected service covers all four.
    code_only = {"kimi-linear-48b-a3b", "llama2-7b-hf", "mixtral-8x7b", "qwen3-8b"}
    assert {key for key in CATALOG_MODEL_KEYS if packaged.get(_compact(key)) != key} == code_only
    assert _compact("qwen3-14b") not in packaged

    with use_sim_export_services(profiler_adapter._sim_export_services()):
        assert {key: resolve_sim_model_key(key) for key in BUILTIN_MODEL_KEYS} == {
            key: key for key in BUILTIN_MODEL_KEYS
        }


@pytest.mark.parametrize("chip", tuple(profiles()))
@pytest.mark.parametrize("model", ("qwen3-8b", "qwen3-32b"))
def test_cli_exports_production_case(capture, capsys, model, chip):
    assert main([
        "profiler", "export-sim-case", str(capture), "--model", model, "--chip", chip,
    ]) == 0
    result = capsys.readouterr()
    case = json.loads(result.out)
    assert set(case) == {"machine", "model", "runtime", "workload", "slo"}
    assert case["machine"]["sku"] == chip
    assert case["model"]["name"] == model
    assert case["workload"]["requests"][0]["prompt_tokens"] == 128
    assert "diagnostic_mode" not in case["runtime"]["metadata"]


def test_cli_rejects_unknown_model(capture, capsys):
    assert main([
        "profiler", "export-sim-case", str(capture),
        "--model", "qwen3-14b", "--chip", "Ascend910B4",
    ]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "unsupported or unrecognized model 'qwen3-14b'" in result.err


@pytest.mark.parametrize("use_validator", (True, False), ids=("canonical-parser", "structure-export"))
def test_cli_validates_precomposed_case(capture, capsys, use_validator):
    args = ["profiler", "export-sim-case", str(capture)]

    assert main([
        *args, "--model", "qwen3-8b", "--chip", "Ascend910B4", "--hccl-expansion-mode", "aiv",
    ]) == 0
    case = json.loads(capsys.readouterr().out)
    services = profiler_adapter._sim_export_services()
    if not use_validator:
        services = replace(services, validate_case=None)
    with use_sim_export_services(services):
        assert export_sim_case(case) == case
        case["runtime"]["unexpected_field"] = 1
        with pytest.raises(ProfilerUsageError, match="invalid simulation case:.*unexpected_field"):
            export_sim_case(case)
    capture.write_text(json.dumps(case), encoding="utf-8")
    assert main(args) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "invalid simulation case:" in result.err
    assert "unexpected_field" in result.err



@pytest.mark.parametrize("flags", [[], ["--diagnostic"]])
def test_missing_geometry_is_reported_without_writing_a_case(capture, capsys, flags):
    metadata = json.loads(capture.read_text(encoding="utf-8"))
    metadata["workload"] = {"phase": "decode", "prefix_len": 0}
    capture.write_text(json.dumps(metadata), encoding="utf-8")
    output = capture.with_name("case.json")

    assert main(["profiler", "export-sim-case", str(capture), "-o", str(output), *flags]) == 2

    error = json.loads(capsys.readouterr().err)
    assert error["export_status"] == "incomplete"
    assert error["missing_fields"] == [
        "machine.hardware", "workload.batch_size", "workload.seq_len", "workload.decode_steps", "model.missing",
    ]
    assert error["override_flags"] == {
        "machine.hardware": "--hardware", "workload.batch_size": "--batch",
        "workload.seq_len": "--prompt-len", "workload.decode_steps": "--output-len", "model.missing": "--model",
    }
    assert not output.exists()


def test_stock_export_binds_vllm_server_defaults_without_synthetic_arrivals(tmp_path, capsys):
    csv_path = tmp_path / "kernel_details_eager_capture.csv"
    csv_path.write_text(
        'Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Input Shapes\n'
        '0,aclnnEmbedding_GatherV2AiCore_GatherV2,GatherV2,AI_VECTOR_CORE,42,6.5,"151936,4096;2;1"\n',
        encoding="utf-8",
    )
    (tmp_path / "capture_manifest.json").write_text(json.dumps([csv_path.name]), encoding="utf-8")
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "hardware_sku": "Ascend910B4",
        "serve_argv": ["vllm", "serve", "Qwen/Qwen3-8B", "--enforce-eager",
                       "--no-enable-prefix-caching", "--max-model-len", "4096"],
        "profiled_requests": [
            {"request_id": "profile-0", "usage": {"prompt_tokens": 407, "completion_tokens": 32}},
            {"request_id": "profile-1", "usage": {"prompt_tokens": 511, "completion_tokens": 32}},
        ],
    }), encoding="utf-8")

    assert main(["profiler", "export-sim-case", str(tmp_path)]) == 0
    case = json.loads(capsys.readouterr().out)
    assert case["workload"]["requests"] == [
        {"request_id": "profile-0", "prompt_tokens": 407, "output_tokens": 32, "prefix_tokens": 0},
        {"request_id": "profile-1", "prompt_tokens": 511, "output_tokens": 32, "prefix_tokens": 0},
    ]
    runtime = case["runtime"]
    expected = {
        "max_num_seqs": 256, "max_num_batched_tokens": 2048,
        "kv_block_size": 128, "enable_chunked_prefill": True,
    }
    assert {key: runtime[key] for key in expected} == expected
    assert runtime["parallel"]["cp"] == 1
    metadata = runtime["metadata"]
    assert metadata["trace_geometry"]["active_step_tokens"] == 2
    assert metadata["profiler_provenance"]["runtime_origins"] == {
        **dict.fromkeys((*expected, "kv_cache_dtype", "parallel.cp", "sequence_parallel"), {"source": "stack_default"}),
        "enable_prefix_caching": {"source": "launch_script:--no-enable-prefix-caching"},
    }



def _prefill_capture(tmp_path):
    source = tmp_path / "kernel_details.csv"
    source.write_text(
        'Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Input Shapes\n'
        '0,aclnnPromptFlashAttention_bsh,PromptFlashAttention,AI_CORE,42,6.5,'
        '"2,256,512;2,256,256;2,256,256"\n',
        encoding="utf-8",
    )
    return source, {
        "hardware_sku": "Ascend910B4", "output_len": 1,
        "serve_argv": ["vllm", "serve", "qwen3-8b", "--enforce-eager",
                       "--no-enable-prefix-caching", "--max-model-len", "4096"],
    }


@pytest.mark.parametrize("marked", ["archive", "result", "selected", "selected_result", "other"])
def test_only_admitted_measurements_can_supply_production_geometry(tmp_path, capsys, marked):
    source, base = _prefill_capture(tmp_path)
    selected = {**base, "kernel_csv": source.name, "status": "ok", "result": {}}
    other = {**base, "kernel_csv": "kernel_details_other.csv", "status": "ok"}
    archive = {"result": {}, "subcaptures": [selected, other]}
    declarations = {
        "archive": archive, "result": archive["result"], "selected": selected,
        "selected_result": selected["result"], "other": other,
    }
    declarations[marked]["runtime"] = {"admission": {"production_prediction": False}}
    (tmp_path / "capture_meta.json").write_text(json.dumps(archive), encoding="utf-8")
    output = tmp_path / "exported.json"
    rc = main(["profiler", "export-sim-case", str(source), "--output", str(output)])
    if marked == "other":
        assert rc == 0
        assert parse_case(json.loads(output.read_text(encoding="utf-8"))).runtime.admission.production_prediction
    else:
        assert rc == 2
        assert "diagnostic_case_not_production" in capsys.readouterr().err
        assert not output.exists()


def test_prefill_query_and_kv_shapes_supply_geometry(tmp_path, capsys):
    _, capture = _prefill_capture(tmp_path)
    (tmp_path / "capture_meta.json").write_text(json.dumps(capture), encoding="utf-8")

    assert main(["profiler", "export-sim-case", str(tmp_path)]) == 0
    case = json.loads(capsys.readouterr().out)
    requests = case["workload"]["requests"]
    assert [(item["prompt_tokens"], item["output_tokens"]) for item in requests] == [(256, 1), (256, 1)]
    trace = case["runtime"]["metadata"]["trace_geometry"]
    assert trace == {"active_step_tokens": 512, "batch_size": 2, "kv_seq_len": 256,
                     "phase": "prefill", "query_tokens": 256, "seq_len": 256}


# This exercises two full DP replicas through the prediction CLI, including
# the first compilation, just like the other export/predict round trips.
@pytest.mark.case_timeout(60)
def test_archived_unrouted_dp_and_explicit_flashcomm1(tmp_path, capsys):
    path = tmp_path / "capture_meta.json"
    launch = [
        "vllm", "serve", "Qwen/Qwen3-8B", "--enforce-eager", "--max-model-len", "4096",
        "--tensor-parallel-size", "2", "--data-parallel-size", "2",
        "--additional-config", '{"enable_flashcomm1":true}',
    ]
    path.write_text(json.dumps({
        "hardware_sku": "Ascend950DT_9582", "profiled_phase": "decode",
        "serve_argv": launch,
        "profiled_requests": [
            {"request_id": f"request-{index}", "usage": {"prompt_tokens": 128, "completion_tokens": 8}}
            for index in range(2)
        ],
    }))
    assert main(["profiler", "export-sim-case", str(tmp_path)]) == 0
    case = json.loads(capsys.readouterr().out)
    runtime = case["runtime"]
    metadata = runtime["metadata"]
    assert metadata["production_prediction"] is True
    step = metadata["profile_step"]
    assert step["selection_basis"] == "declared_scenario"
    assert step["replica_assignment_basis"] == "declared_balanced"
    assert step["replica_assignment"] == {"request-0": 0, "request-1": 1}
    assert step["phase"] == "decode"
    assert (step["query_tokens"], step["context_tokens"]) == (1, 128)
    assert [request["request_id"] for request in case["workload"]["requests"]] == ["request-0", "request-1"]
    assert metadata["sp"] is True
    assert runtime["kernels"]["sequence_parallel"]["implementation"] == "stack_sequence_parallel"
    assert metadata["profiler_provenance"]["runtime_origins"]["sequence_parallel"] == {
        "source": "launch_script:additional_config.enable_flashcomm1",
    }
    exported = tmp_path / "case.json"
    exported.write_text(json.dumps(case), encoding="utf-8")
    mode = runtime["admission"]["stage_e_admission_mode"]
    assert mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value
    assert main(["sim", "predict-step", str(exported), "--admission-mode", mode, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["payload"]
    assert result["domain_outcome"] == "ok"
    assert result["step_request"]["selection_basis"] == "declared_scenario"
    assert result["request"]["sequences"] == [1, 1]


def test_kv_auto_exports_native_bf16_row_scatter_descriptors(tmp_path, capsys):
    (tmp_path / "kernel_details.csv").write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),"
        "Input Shapes,Input Data Types,Output Shapes\n"
        '0,ScatterNdUpdate,ScatterNdUpdate,AI_VECTOR_CORE,10,1,"64,512;1,1;1,512",'
        'DT_BF16;INT32;DT_BF16,"64,512"\n'
        "0,SparseFlashMla,SparseFlashMla,AI_CORE,12,1,,,\n",
    )
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "hardware_sku": "Ascend950DT_9582", "profiled_phase": "decode",
        "serve_argv": ["vllm", "serve", "glm-5.3", "--kv-cache-dtype", "auto", "--max-model-len", "1024",
                       "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'],
        "profiled_requests": [{"usage": {"prompt_tokens": 128, "completion_tokens": 8}}],
    }))
    assert main(["profiler", "export-sim-case", str(tmp_path)]) == 0
    payload = capsys.readouterr().out
    assert len(payload.encode("utf-8")) < 30_720
    case = json.loads(payload)
    quant = parse_case(case).model.quant
    assert quant.present
    assert case["model"]["kv_dtype"] == quant.value.kv_dtype == "bf16"
    metadata = case["runtime"]["metadata"]
    assert metadata["trace_geometry"]["kv_cache_write"] == "bf16_row_scatter"
    assert metadata["execution_policy"]["automatic_optional_fusions"] is False
    assert metadata["profile_step"]["context_tokens"] == 128


@pytest.mark.parametrize(("hccl", "effective"), [("HOST", "HOST"), ("AI_CPU", "AI_CPU"), ("AIV", "AIV")])
def test_export_preserves_decode_graph_and_explicit_hccl(capture, capsys, hccl, effective):
    metadata = json.loads(capture.read_text(encoding="utf-8"))
    metadata.update(
        graph_mode="full_decode",
        serve_argv=["vllm", "serve", "Qwen/Qwen3-8B", "--compilation-config",
                    '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8]}'],
        features={"prefix_cache": True},
    )
    capture.write_text(json.dumps(metadata), encoding="utf-8")
    assert main([
        "profiler", "export-sim-case", str(capture), "--model", "qwen3-8b", "--chip", "a3",
        "--graph-mode", "full_decode_only", "--hccl-expansion-mode", hccl,
    ]) == 0
    payload = capsys.readouterr().out
    assert len(payload.encode("utf-8")) < 30_720
    wire = json.loads(payload)
    case = parse_case(wire)
    runtime = wire["runtime"]
    options = runtime["metadata"]["single_spine"]["contract_inputs"]["requested_options"]
    assert runtime["metadata"]["execution_mode"] == "full_decode_only"
    assert runtime["graph_capture_keys"] == [1, 4, 8]
    assert runtime["compilation_config"]["cudagraph_capture_sizes"] == [1, 4, 8]
    assert case.runtime.supports_full_decode_capture is True
    assert case.runtime.supports_full_prefill_capture is False
    assert options["enable_prefix_caching"] is True
    assert runtime["metadata"]["profiler_provenance"]["runtime_origins"]["enable_prefix_caching"] == {
        "source": "capture:features.prefix_cache",
    }
    request = StepRequest(
        phase="decode", context=128, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    env = CanonicalOriginSpine(case).resolve_environment(request)
    assert env.hardware.runtime_env.present
    assert env.hardware.runtime_env.value.hccl_op_expansion_mode == effective
    scenario, _, _ = resolve_step_contracts(case, request)
    assert scenario.digest() == env.scenario_digest
    assert dict(scenario.stack_options.collective_policy)["process_env_mode"] == effective


@pytest.mark.parametrize("mode", ["HOST", "AI_CPU"])
def test_export_rejects_unmodeled_a3_collective_control(capture, capsys, mode):
    metadata = json.loads(capture.read_text(encoding="utf-8"))
    metadata["parallelism"]["tp"] = 2
    capture.write_text(json.dumps(metadata), encoding="utf-8")
    assert main([
        "profiler", "export-sim-case", str(capture), "--model", "qwen3-8b", "--chip", "a3",
        "--hccl-expansion-mode", mode,
    ]) == 2
    output = capsys.readouterr()
    assert "hccl_expansion_mode_unmodeled" in output.err
    assert f"cannot schedule {mode} control" in output.err


def test_arrival_rate_replay_requires_every_arrival(capture, capsys):
    metadata = json.loads(capture.read_text(encoding="utf-8"))
    metadata["workload"]["timing_basis"] = "arrival_rate"
    metadata["workload"]["requests"] = [
        {"request_id": "first", "prompt_tokens": 128, "output_tokens": 8, "prefix_tokens": 0, "arrival_ms": 2},
        {"request_id": "second", "prompt_tokens": 128, "output_tokens": 8, "prefix_tokens": 0},
    ]
    capture.write_text(json.dumps(metadata), encoding="utf-8")

    assert main(["profiler", "export-sim-case", str(capture), "--hardware", "Ascend910B4",
                 "--model", "qwen3-8b"]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["export_status"] == "incomplete"
    assert error["missing_fields"] == ["workload.requests[1].arrival_ms"]



def test_request_and_launch_logs_are_capture_evidence(tmp_path, capsys):
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "hardware_sku": "Ascend910B4", "profiled_phase": "decode",
    }), encoding="utf-8")
    (tmp_path / "launch.log").write_text(
        "launch: vllm serve qwen3-8b --enforce-eager --max-model-len 4096\n", encoding="utf-8",
    )
    (tmp_path / "requests.jsonl").write_text(json.dumps({
        "request_id": "observed-0", "usage": {"prompt_tokens": 719, "completion_tokens": 7},
    }) + "\n", encoding="utf-8")

    assert main(["profiler", "export-sim-case", str(tmp_path)]) == 0
    case = json.loads(capsys.readouterr().out)
    assert case["workload"]["requests"] == [
        {"request_id": "observed-0", "prompt_tokens": 719, "output_tokens": 7},
    ]
    assert case["runtime"]["metadata"]["profile_step"]["context_tokens"] == 719
    assert case["runtime"]["max_model_len"] == 4096


def test_checkpoint_depth_comes_from_nested_configuration(tmp_path):
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _extract_facts

    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "model": "Kimi-K2.5-16L",
        "hardware_sku": "Ascend910_9362",
        "serve_argv": ["vllm", "serve", "Kimi-K2.5-16L", "--enforce-eager",
                       "--tensor-parallel-size", "2", "--data-parallel-size", "4",
                       "--enable-expert-parallel", "--max-model-len", "4096"],
    }), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "kimi_k25", "num_hidden_layers": 61,
        "text_config": {
            "hidden_size": 7168, "num_attention_heads": 64, "num_hidden_layers": 16,
            "intermediate_size": 18432, "vocab_size": 163840, "n_routed_experts": 384,
            "num_experts_per_tok": 8,
        },
    }), encoding="utf-8")
    from mindie_agent.profiler.sim_export.sim_bridge import _load_input

    with use_sim_export_services(profiler_adapter._sim_export_services()):
        facts = _extract_facts(_load_input(tmp_path), {})
        overridden = _extract_facts(_load_input(tmp_path), {"tp": 1})

    assert facts["model"] == "kimi-k2.5"
    assert facts["structural"]["layers"] == 16
    assert facts["parallel"]["ep"] == 8
    assert overridden["parallel"]["ep"] == 4
    assert facts["parallel_origins"]["ep"] == "launch_script:tp*dp*pcp"


def test_oversized_capture_keeps_draft_geometry_and_measured_totals():
    case = compose_case("qwen3.8-27b", "Ascend950DT_9582", layers=4, prompt_tokens=256, output_tokens=16)
    original = parse_case(case)
    declaration = _model_declaration("qwen3.8-27b", case["model"], declared_quant=None)
    assert original.model.auxiliary.present
    assert original.model.auxiliary.value.mtp.present
    assert original.model.auxiliary.value.mtp.value.layer_plans
    assert len(json.dumps(declaration["auxiliary"])) < len(json.dumps(case["model"]["auxiliary"]))
    case["model"] = declaration
    case["machine"] = {"backend": "ascend", "sku": "Ascend950DT_9582", "num_devices": 1}
    metadata = case["runtime"]["metadata"]
    metadata["capture_model_config"] = {"text_config": {"diagnostic_label": "x" * 30_720}}
    metadata["observed_profile"] = {"step_time_ms": 1.5, "top_operators": [{"name": "MatMul"}]}
    payload = _case_json(case)
    exported = json.loads(payload)
    assert len(payload.encode("utf-8")) < 30_720
    assert set(exported) == {"machine", "model", "runtime", "slo", "workload"}
    assert parse_case(exported).model.auxiliary == original.model.auxiliary
    assert exported["runtime"]["metadata"]["observed_profile"]["step_time_ms"] == 1.5
    assert "capture_model_config" in metadata
