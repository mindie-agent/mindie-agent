# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the shared ABI wire across native observations, requests and predictions."""

import pytest
from mindie_agent.contracts.abi_derivation import derive_captured_abi_invocation
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.digest import canonical_sha256
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import export_native_observations, export_sim_case
from mindie_agent.profiler.sim_export.sim_bridge_observed import _native_timing_path
from mindie_agent.profiler.sim_export.sim_native_bridge import (
    _native_prediction_request_fields,
    native_prediction_requests,
    predict_native_requests,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.sim.agent import read_profiler_case
from mindie_agent.sim.schema.step import ProfileStepEvidence, resolve_step_request


@pytest.fixture
def abi_row():
    return {
        "op_type": "MatMulV3",
        "name": "aclnnMatmul_MatMulV3Common_MatMulV3",
        "task_type": "AI_CORE",
        "input_shapes": "8,16;32,16",
        "input_dtypes": "DT_BF16;DT_BF16",
        "input_formats": "ND;ND",
        "output_shapes": "8,32",
        "output_dtypes": "DT_BF16",
        "output_formats": "ND",
    }


@pytest.fixture
def abi_spec(abi_row) -> AbiInvocationSpec:
    return derive_captured_abi_invocation(**abi_row, source_origin="captured_csv")


@pytest.mark.tier0
@pytest.mark.parametrize("precomputed", [True, False])
def test_native_request_and_prediction_propagate_abi(abi_row, abi_spec, precomputed):
    expected = abi_spec.to_compact_dict()
    observation = {
        "request_id": "request:matmul",
        "occurrence": {"start_ns": 500, "end_ns": 1500},
        "timing": {"window_id": "window:matmul", "duration_ns": 1000},
    }
    if precomputed:
        observation["abi_invocation"] = expected
    else:
        observation["row"] = {**abi_row, "duration_ns": 1000}
    repeated = {**observation, "timing": {"window_id": "window:matmul", "duration_ns": 2000}}

    report = native_prediction_requests([observation, repeated])
    assert report["counts"] == {"requests": 1, "observations": 2}
    request, = report["requests"]
    assert request["request_id"] == observation["request_id"]
    assert request["window_id"] == "window:matmul"
    assert request["abi_invocation"] == expected
    assert _native_timing_path(request, "request") is None
    assert _native_prediction_request_fields(request)["abi_invocation"] == expected
    prediction, = predict_native_requests(report)["predictions"]
    assert prediction["abi_invocation"] == expected


@pytest.mark.tier0
def test_native_request_rejects_timing_in_abi_invocation(abi_spec):
    abi_invocation = abi_spec.to_compact_dict()
    abi_invocation["inputs"][0]["duration_ns"] = 1000
    leaked = {"request_id": "request:matmul", "abi_invocation": abi_invocation}
    with pytest.raises(
        ProfilerUsageError, match=r"request\.abi_invocation\.inputs\[0\]\.duration_ns",
    ):
        native_prediction_requests([leaked])
    prediction, = predict_native_requests([leaked])["predictions"]
    assert prediction["reason"] == "t12_request_contains_timing:request.abi_invocation.inputs[0].duration_ns"
    assert "abi_invocation" not in prediction


@pytest.mark.tier1
def test_native_csv_observation_attaches_abi_outside_request_identity(tmp_path, abi_spec):
    capture = tmp_path / "kernel_details.csv"
    capture.write_text(
        "Device_id,Task ID,Stream ID,Name,Type,Accelerator Core,Start Time(us),"
        "Duration(us),Input Shapes,Input Data Types,Input Formats,Output Shapes,"
        "Output Data Types,Output Formats\n"
        '2,12,21,aclnnMatmul_MatMulV3Common_MatMulV3,MatMulV3,AI_CORE,100,10,'
        '"8,16;32,16",DT_BF16;DT_BF16,ND;ND,"8,32",DT_BF16,ND\n',
        encoding="utf-8",
    )
    exported = export_native_observations(capture)
    observation, = exported["observations"]
    assert "row" not in observation
    assert observation["abi_invocation"] == abi_spec.to_compact_dict()
    assert _native_timing_path(observation["abi_invocation"], "abi_invocation") is None
    identity = observation["request_identity"]
    assert "abi_invocation" not in identity
    assert observation["request_id"] == "request:" + canonical_sha256(identity)[:24]

    legacy = {key: value for key, value in observation.items() if key != "abi_invocation"}
    requests = native_prediction_requests(exported)
    assert native_prediction_requests({**exported, "observations": [legacy]}) == requests


@pytest.mark.tier0
@use_sim_export_services(_sim_export_services())
def test_a3_case_export_requires_explicit_route_b_fields():
    capture = {
        "hardware": "a3-8p",
        "graph_mode": "eager",
        "model_name": "custom-inline",
        "model_config": {
            "model_type": "qwen3",
            "torch_dtype": "bfloat16",
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_hidden_layers": 2,
            "intermediate_size": 3072,
            "vocab_size": 1024,
        },
        "parallelism": {"tp": 4, "dp": 2, "ep": 1, "pp": 1, "cp": 1, "pcp": 1},
        "workload": {
            "batch_size": 2, "seq_len": 128, "decode_steps": 8,
            "phase": "decode", "prefix_len": 0,
        },
        "runtime": {
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "max_model_len": 4096,
            "kv_block_size": 128,
            "enable_chunked_prefill": False,
        },
    }
    case = export_sim_case(capture)
    assert set(case) == {"machine", "model", "workload", "runtime", "slo"}
    assert case["machine"]["topology_preset"] == "a3_8p"
    assert case["runtime"]["graph_capture_mode"] == "none"
    assert case["runtime"]["parallel"]["tp"] == 4
    assert case["runtime"]["parallel"]["cp"] == case["runtime"]["parallel"]["pcp"] == 1
    assert [request["prefix_tokens"] for request in case["workload"]["requests"]] == [0, 0]
    parsed = read_profiler_case(case)
    assert parsed.runtime.profiler_provenance.present
    assert not parsed.runtime.profiler_provenance.value.profile_step_geometry.present

    requests = [
        dict(request_id=f"captured-{index}", arrival_ms=0, prompt_tokens=128,
             output_tokens=8, prefix_tokens=0)
        for index in range(2)
    ]
    per_request_capture = {**capture, "workload": {**capture["workload"], "requests": requests}}
    with pytest.raises(ProfilerUsageError, match=r"runtime\.profiler_provenance\.profile_step\.replica_assignment"):
        export_sim_case(per_request_capture)
    requests[0]["replica"], requests[1]["dp_rank"] = 1, 0
    parsed_per_req = read_profiler_case(export_sim_case(per_request_capture))
    assert parsed_per_req.runtime.profiler_provenance.present
    step_geom = parsed_per_req.runtime.profiler_provenance.value.profile_step_geometry
    assert step_geom.present and len(step_geom.value.steps) == 1
    assert {
        entry.request_id: entry.replica for entry in step_geom.value.steps[0].replica_assignment
    } == {"captured-0": 1, "captured-1": 0}

    restored = resolve_step_request(
        parsed_per_req, evidence=ProfileStepEvidence.from_software(parsed_per_req.runtime),
    )
    assert [(rank, tuple(v.request_id for v in views)) for rank, views in restored.request.requests_by_replica] == [
        (0, ("captured-1",)), (1, ("captured-0",)),
    ]
    assert restored.request.context == 128
    assert restored.request.tokens == 1

    del capture["graph_mode"], capture["parallelism"]["cp"], capture["parallelism"]["pcp"]
    del capture["workload"]["prefix_len"]
    with pytest.raises(ProfilerUsageError, match="sim_case_incomplete:") as error:
        export_sim_case(capture)
    assert set(error.value.gaps) == {
        "runtime.graph_capture_mode", "runtime.parallel.cp",
        "runtime.parallel.pcp", "workload.prefix_len",
    }
