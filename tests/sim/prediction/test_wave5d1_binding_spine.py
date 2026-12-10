# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify declaration carriers, replica rebinding, and native call projection."""

from copy import deepcopy
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.prediction.body_defaults import (
    TargetGraphSet,
    TargetOperators,
    consume_target_declaration,
    effective_body_declaration,
)
from mindie_agent.sim.prediction.body_evaluation import body_forward, predict_body
from mindie_agent.sim.prediction.call_builders import build_native_call
from mindie_agent.sim.prediction.native_binding import (
    NATIVE_CALL_METADATA_KEY,
    NativeCallBinding,
    project_native_call,
)
from mindie_agent.sim.prediction.operator_analysis import ModelGraphSet, physical_id, target_graphs
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.json_wire import plain_json_object
from tests.sim._support.operator_cases import declared_case

pytestmark = pytest.mark.tier0


def test_rank_slice_carries_resolved_kernel_declaration() -> None:
    case = parse_case(declared_case())
    effective, selection = effective_body_declaration(case, "decode")
    assert selection["gqa_tiles"] is None
    assert "programs" not in case.runtime.kernels
    op, = build_native_call({"api": symbols.Matmul, "shape": (4, 8, 16)}).ops
    graphs = TargetGraphSet({0: (op,), 1: (op,)}, kernels=effective.runtime.kernels,
                            selection=selection)
    rank_ops = graphs[1]
    assert isinstance(rank_ops, TargetOperators)
    assert rank_ops[0] is op
    sliced = rank_ops[:1]
    assert sliced is not rank_ops
    assert sliced.effective_kernels is graphs.effective_kernels
    assert sliced.default_selection is graphs.default_selection
    copied = deepcopy(sliced)
    assert copied == sliced
    assert copied.effective_kernels == sliced.effective_kernels
    assert consume_target_declaration(case, copied).runtime.kernels == effective.runtime.kernels

    with pytest.raises(ValueError, match="body_target_kernel_declarations_differ_between_ranks"):
        consume_target_declaration(case, {0: rank_ops, 1: (op,)})


def test_caller_gdn_policy_inherits_only_the_matching_store_helper() -> None:
    case = parse_case(declared_case())
    decode = {"phases": ["decode"]}
    prefill = {"phases": ["prefill"]}
    store = {"bytes_per_element": 2, "resource": "scalar_store_issue"}
    source = "ascend_gdn_decode"
    carried = {
        "cases": [
            {"domain": decode, "binding": {
                "implementation": source,
                "options": {"gating_beta_store": store, "recurrent_implementation": "arch35_fp32"},
            }},
        ],
        "otherwise": "analytical",
    }
    pinned = {
        "cases": [
            {"domain": prefill, "binding": source},
            {"domain": decode, "binding": source},
        ],
        "otherwise": {"implementation": source, "options": {"gating_beta_store": {}}},
    }
    graphs = TargetGraphSet({0: ()}, kernels={"lowerings": {"gdn_decode": carried}},
                            selection={})
    case = replace(case, runtime=replace(case.runtime, kernels={"lowerings": {"gdn_decode": pinned}}))
    expected = {
        "cases": [
            {"domain": prefill, "binding": source},
            {"domain": decode, "binding": {
                "implementation": source, "options": {"gating_beta_store": store},
            }},
        ],
        "otherwise": pinned["otherwise"],
    }
    resolved = consume_target_declaration(case, graphs)
    assert case.runtime.kernels["lowerings"] == {"gdn_decode": pinned}
    assert resolved.runtime.kernels["lowerings"] == {"gdn_decode": expected}
    assert graphs.effective_kernels["lowerings"] == {"gdn_decode": carried}


def test_model_graph_programs_rebind_request_ownership_for_reused_replicas() -> None:
    case = parse_case(api.compose_case("glm-5.3-flash", "Ascend910_9362", options={
        "quant": "w8a8", "layers": 4, "dp": 2, "tp": 1, "ep": 2, "pp": 1,
        "prompt_tokens": 4, "output_tokens": 2, "concurrency": 2,
    }))
    case = replace(case, runtime=replace(case.runtime, routing={}))
    graphs = target_graphs(case, phase="decode", tokens=1, context=4,
                           sequences=(1, 1), layer_limit=1, apply_body_defaults=False)
    assert isinstance(graphs, ModelGraphSet)
    assert tuple(graphs.programs) == (0, 1)
    assert graphs.programs._seeds[0] is graphs.programs._seeds[1]
    for replica, ops in graphs.items():
        attached = graphs.program(replica)
        assert attached is graphs.program(replica)
        assert attached.work.ops == ops
        assert {request for op in ops for request in op.requests} == {f"analysis{replica}:0"}
    assert [physical_id(op) for op in graphs[0]] == [physical_id(op) for op in graphs[1]]


def test_native_call_metadata_round_trip_uses_the_final_binding() -> None:
    call = build_native_call({
        "api": symbols.MatmulV2,
        "tensors": {"x": {"shape": [4, 16]}, "weight": {"shape": [16, 8]}},
    })
    op, = call.ops
    binding = project_native_call(op)
    assert binding is not None
    assert binding.symbol == symbols.MatmulV2
    assert op.local_shape == (4, 8, 16)
    entries = binding.to_metadata()
    assert NativeCallBinding.from_metadata(dict(entries)) == binding
    assert NativeCallBinding.from_metadata(((NATIVE_CALL_METADATA_KEY, {}), *entries)) == binding


def test_body_forward_reports_integer_replica_rows() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend910_9362", options={
        "quant": "w8a8", "layers": 1, "prompt_tokens": 4, "output_tokens": 2, "concurrency": 2,
    })
    report = body_forward(case, tokens=2, context=4, sequences=[2])
    geometry = report["geometry"]
    assert geometry["valid_query_tokens_by_replica"] == {0: 4}
    assert geometry["graph_query_tokens_by_replica"] == {0: 4}
    assert geometry["padded_query_tokens_by_replica"] == {0: 4}
    assert report["body_forward_ms"] == report["duration_ms"] > 0


def test_native_mixed_attention_layout_keeps_the_abi_spelling() -> None:
    op, = build_native_call({
        "api": symbols.FlashAttentionScore,
        "attrs": {"input_layout": "BNSD_NBSD"},
        "tensors": {
            "query": (2, 4, 3, 128),
            "key": (2, 4, 3, 128),
            "value": (2, 4, 3, 128),
        },
    }).ops
    view = op.execution.attention.attention_tensor_view.value
    assert view.query_layout.value == "BNSD"
    assert view.output.value.shape.value == (4, 2, 3, 128)
    binding = project_native_call(op)
    assert binding is not None
    assert binding.typed["layout"] == "BNSD_NBSD"
    assert binding.typed["attrs"]["query_layout"] == "BNSD_NBSD"
    assert binding.typed["attrs"]["kv_layout"] == "BNSD_NBSD"


def test_disaggregated_body_keeps_each_pool_report() -> None:
    admission_mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = api.compose_case("qwen3-8b", "a5", options={
        "layers": 1, "prompt_tokens": 4, "output_tokens": 2, "admission_mode": admission_mode,
    })
    declaration = {
        **plain_json_object(case.to_dict()),
        "pools": {"prefill": {"slo": {"ttft_ms": 100}}, "decode": {"slo": {"tpot_ms": 100}}},
    }
    report = predict_body(
        declaration, scope="body", phase="decode", tokens=1, context=4, sequences=1,
        primitives=None, recipes=None, lower=None, event_limit=0,
        primitive_table=None, resource_fusion=False, admission_mode=admission_mode,
    )
    assert report["deployment"] == "disaggregated"
    assert set(report["pools"]) == {"prefill", "decode"}
    for name, pool in report["pools"].items():
        assert report["body_forward_ms"][name] == pool["duration_ms"] > 0
