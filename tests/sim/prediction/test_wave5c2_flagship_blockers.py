# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Flagship decode contracts for index scales, draft exits, collectives, and capture."""
from __future__ import annotations

import pytest
from mindie_agent.contracts.reconciliation import execution_slice_for_capture_mode
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_DEEPSEEK = "deepseek-v4.1-flash"
_CAPTURE_MODE = "decode_only_graph_capture"

# Full 40L 8/16-rank DeepSeek-V4.1-Flash decode runs exact per-port live L2 residency (Wave 5D1 INV-L2-IDENTITY).
pytestmark = pytest.mark.case_timeout(150)


def test_fp8_index_keeps_exponent_scale_format_and_byte_storage() -> None:
    case = api.compose_case(_DEEPSEEK, _A5, options={
        "admission_mode": _PROBE,
        "quant": "fp8", "dp": 8, "tp": 1, "ep": 8, "pp": 1, "prompt_tokens": 4096,
        "output_tokens": 32, "concurrency": 8, "graph_capture_mode": _CAPTURE_MODE,
    })
    request = StepRequest("decode", 1, 4096, 8, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(request, environment=spine.resolve_environment(request))
    quantizers = [
        op for ops in invocation.graphs.values() for op in ops
        if (representation := op.execution.attention.cache_representation).present
        and representation.value.region == "index_k"
        and representation.value.scale_dtype.text_or("") == "uint8"
        and op.recipe == "index_query_quantize"
    ]
    assert quantizers
    assert all(op.quant.scale_format.value == "fp8_e8m0" for op in quantizers)


def test_a5_fp8_decode_binds_grouped_output_and_packed_indexer() -> None:
    case = api.compose_case(_DEEPSEEK, _A5, options={
        "admission_mode": _PROBE,
        "quant": "fp8", "dp": 8, "tp": 1, "ep": 8, "pp": 1,
        "prompt_tokens": 4096, "output_tokens": 32, "concurrency": 8, "graph_capture_mode": _CAPTURE_MODE,
    })
    evaluation = api.evaluate_step(case, StepRequest("decode", 1, 4096, 8, scope="model", admission_mode=_PROBE))
    assert isinstance(evaluation, OriginStepEvaluation)
    for _, ops in evaluation.physical_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in ops}
        grouped = by_id["s0.l0.grouped_output_a"]
        assert grouped.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
        assert tuple(port.dtype for port in grouped.input_ports) == ("bf16", "bf16")
        for op_id, symbol in (
            ("index_store", "_write_mxfp4_indexer_cache_kernel"),
            ("index_query_quantize", "_quantize_mxfp4_indexer_kernel"),
            ("index_quant_lightning", "vllm_ascend::quant_lightning_indexer"),
        ):
            assert by_id[f"s0.l2.{op_id}"].abi_binding.aclnn_symbol == symbol
        folded = by_id["s0.l24.index_quant_sparse_lightning"]
        assert folded.abi_binding.aclnn_symbol == "vllm_ascend::quant_sparse_lightning_indexer"
        assert any(port.port_name == "index_scales" for port in folded.input_ports)


@pytest.mark.parametrize(("model", "quant"), [("glm-5.3-flash", "w8a8"), ("deepseek-v3.2", "w4a8")])
def test_tp2_mtp_feature_projection_is_replicated(model: str, quant: str) -> None:
    case = api.compose_case(model, _A3, options={
        "admission_mode": _PROBE,
        "layers": 16, "quant": quant, "dp": 1, "tp": 2, "ep": 2, "pp": 1,
        "prompt_tokens": 512, "output_tokens": 32, "concurrency": 2,
        "spec_method": "mtp", "mtp_proposal_tokens": 3, "graph_capture_mode": _CAPTURE_MODE,
    })
    request = StepRequest("decode", 4, 512, 2, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(request, environment=spine.resolve_environment(request))
    hidden = case.model.auxiliary.value.mtp.value.hidden_size
    for ops in invocation.graphs.values():
        features = [op for op in ops if op.recipe == "draft_features"]
        assert {op.op_id for op in features} == {f"draft{step}.features" for step in range(3)}
        assert all(op.local_shape[1:] == (hidden, 2 * hidden) for op in features)
        assert not any(op.recipe == "draft_features_gather" for op in ops)


def test_dspark_markov_logits_satisfy_published_exit_obligations() -> None:
    options = {
        "quant": "w8a8", "dp": 4, "tp": 4, "ep": 16, "pp": 1, "prompt_tokens": 256,
        "output_tokens": 32, "concurrency": 8, "graph_capture_mode": _CAPTURE_MODE,
        "mtp_proposal_tokens": 7, "mtp_acceptance_length": 4.0, "enable_force_eplb": True,
    }
    with pytest.raises(ModelingError, match=r"speculative_tokens_exceed_companion_limit:mtp:k=7>max=3"):
        api.compose_case(_DEEPSEEK, _A3, options={"admission_mode": _PROBE, **options, "spec_method": "mtp"})

    case = api.compose_case(_DEEPSEEK, _A3, options={"admission_mode": _PROBE, **options, "spec_method": "dspark"})
    request = StepRequest("decode", 8, 256, 8, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    graph = spine.resolve_invocation(request, environment=spine.resolve_environment(request)).logical_graph
    proposals = [entry for entry in graph.published_outputs if entry[3] == "proposals"]
    assert len(proposals) == case.runtime.parallel.dp
    for (replica, owner), port, _, _, shape in proposals:
        nodes = dict(graph.nodes_by_rank)[replica]
        node = next(node for node in nodes if node.op_id == owner)
        output = next(output for output in node.logical_outputs if output.name == port)
        assert output.dtype == "bf16"
        assert shape == output.shape == (request.sequences, case.model.vocab_size)


def test_engram_tp_reconstructs_embeddings_from_rank_shards() -> None:
    case = api.compose_case(_DEEPSEEK, _A3, options={
        "admission_mode": _PROBE,
        "quant": "w8a8", "dp": 4, "tp": 4, "ep": 16, "pp": 1, "prompt_tokens": 512,
        "output_tokens": 32, "concurrency": 16, "graph_capture_mode": _CAPTURE_MODE,
        "enable_force_eplb": True,
    })
    evaluation = api.evaluate_step(case, StepRequest("decode", 1, 512, 16, scope="model", admission_mode=_PROBE))
    assert isinstance(evaluation, OriginStepEvaluation)
    gathers = [
        op for _, ops in evaluation.physical_plan.kernels_by_rank for op in ops
        if op.logical_attrs.source_recipe.text_or("") == "catalog_engram_tp_gather"
    ]
    assert gathers
    for op in gathers:
        assert op.abi_binding.aclnn_symbol == "HcclAllGather"
        (shard,), (assembled,) = op.input_ports, op.output_ports
        rows, width = shard.logical_shape
        assert assembled.logical_shape == (rows * case.runtime.parallel.tp, width)


def test_msa_topk_binds_fp32_values_and_int64_indices() -> None:
    case = api.compose_case("minimax-m3", _A3, options={
        "admission_mode": _PROBE,
        "language_model_only": True,
        "layers": 16, "quant": "w8a8", "dp": 2, "tp": 2, "ep": 4, "pp": 1,
        "prompt_tokens": 512, "output_tokens": 32, "concurrency": 4, "graph_capture_mode": "piecewise",
    })
    evaluation = api.evaluate_step(case, StepRequest("decode", 1, 512, 4, scope="model", admission_mode=_PROBE))
    assert isinstance(evaluation, OriginStepEvaluation)
    ops = tuple(op for _, rank_ops in evaluation.physical_plan.kernels_by_rank for op in rank_ops)
    topk = [op for op in ops if op.occurrence_key[-1].endswith(".index_topk")]
    assert topk
    for op in topk:
        assert op.abi_binding.aclnn_symbol == "aclnnTopk"
        assert tuple(port.dtype for port in op.output_ports) == ("fp32", "int64")
        casts = [candidate for candidate in ops if candidate.occurrence_key[:3] == op.occurrence_key[:3]
                 and candidate.occurrence_key[-1] == op.occurrence_key[-1] + "_indices_cast"]
        assert len(casts) == 1
        assert casts[0].input_ports[0].dtype == "int64"
        assert casts[0].output_ports[0].dtype == "int32"


@pytest.mark.parametrize(("graph_mode", "max_num_seqs", "expected"), [
    (_CAPTURE_MODE, None, "aclgraph_full_decode"),
    ("none", None, "eager"),
    (_CAPTURE_MODE, 4, "eager"),
])
def test_kda_decode_capture_replays_only_admitted_batches(
    graph_mode: str, max_num_seqs: int | None, expected: str,
) -> None:
    case = api.compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE,
        "layers": 16, "quant": "w8a8", "dp": 1, "tp": 8, "ep": 8, "pp": 1,
        "prompt_tokens": 512, "output_tokens": 48, "concurrency": 8, "graph_capture_mode": graph_mode,
        "max_num_seqs": max_num_seqs,
    })
    evaluation = api.evaluate_step(case, StepRequest("decode", 1, 512, 8, scope="model", admission_mode=_PROBE))
    assert isinstance(evaluation, OriginStepEvaluation)
    receipt = evaluation.evaluated_origin
    plan = api.project_expected_step_plan(receipt, evaluation.physical_plan, rank=0, scope="model")
    assert execution_slice_for_capture_mode(plan.capture_mode) == expected
    feature = next(entry for entry in receipt.feature_receipt.value.entries
                   if entry.feature_id == "aclgraph_decode_capture")
    assert feature.executed == (expected == "aclgraph_full_decode")
    scans = [kernel for kernel in receipt.kernels if kernel.family == "recurrent_scan"]
    assert scans
    assert all(execution_slice_for_capture_mode(kernel.capture_lineage.value.capture.effective_capture_mode)
               == expected for kernel in scans)
