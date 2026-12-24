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

from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import execution_slice_for_capture_mode
from mindie_agent.sim.frontend.driver import (
    admit_and_compile_step,
    build_logical_graph,
    compile_logical_step,
)
from mindie_agent.sim.hub.evaluator import lower_physical_kernel
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.reconciliation.projection import project_expected_step_plan
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, VerifyRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    GraphCaptureMode,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_DEEPSEEK = "deepseek-v4.1-flash"
_CAPTURE_MODE: GraphCaptureMode = "full_decode_only"

# Full 40L 8/16-rank DeepSeek-V4.1-Flash decode runs exact per-port live L2 residency
# (70-146s local / >150s under A3 farm concurrency).
pytestmark = pytest.mark.case_timeout(300)


def test_fp8_index_keeps_exponent_scale_format_and_byte_storage() -> None:
    spec = SimulationSpec(
        model=_DEEPSEEK,
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=8, tp=1, ep=8, pp=1),
        opt=OptimizationSpec(quant="fp8", graph_capture=_CAPTURE_MODE),
        workload=WorkloadSpec(prompt_tokens=4096, output_tokens=32, concurrency=8),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    built = build_logical_graph(resolve_step(scenario, DecodeRequest(bs=8, ctx=4096)))
    quantizers = [
        op for _, ops in built.nodes_by_rank for op in ops
        if (representation := op.execution.attention.cache_representation).present
        and representation.value.region == "index_k"
        and representation.value.scale_dtype.text_or("") == "uint8"
        and op.semantic_kind == "quantize"
        and op.op_id.endswith(".index_query_quantize")
    ]
    assert quantizers
    assert all(op.quant.scale_format.value == "fp8_e8m0" for op in quantizers)


@pytest.mark.parametrize("context", [4096, 131072])
def test_mx_sparse_indexer_limits_scoring_but_preserves_history(context: int) -> None:
    spec = SimulationSpec(
        model=_DEEPSEEK,
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=8, tp=1, ep=8, pp=1),
        opt=OptimizationSpec(quant="fp8", graph_capture=_CAPTURE_MODE),
        workload=WorkloadSpec(prompt_tokens=context, output_tokens=32, concurrency=8),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    built = build_logical_graph(resolve_step(scenario, DecodeRequest(bs=8, ctx=context)))
    nodes = {node.op_id: node for node in built.nodes_by_rank[0][1]}
    plans = built.deployment.contract.model.layer_plans
    source = nodes["s0.l20.indexer"].execution.kernels.value.sparse_indexer.value
    assert source.scanned_rows == context + 1
    for layer in (24, 28, 32, 36):
        plan = plans[layer]
        node = nodes[f"s0.l{layer}.indexer"]
        scan = node.execution.kernels.value.sparse_indexer.value
        limit = plan.candidate_topk_blocks * plan.candidate_block_size
        assert scan.request_spans == source.request_spans
        assert scan.scanned_rows == min(source.scanned_rows, limit)
        assert scan.visible_pairs() == scan.query_tokens * min(context + 1, limit)
        assert scan.topk_items == plan.index_topk
        assert node.port_geometries == nodes["s0.l20.indexer"].port_geometries


# Full 40L 8-rank v4.1 FP8 decode compiles all 40 layers (index_source_layer_ids reaches L36)
# and verifies L0/L2/L24 bindings + L24 leaf lowering, while end-to-end replay runs on a 4L
# prefix so A5 FP8 128x128 K-group pipelines stay well inside A3 -n 64 timeout budgets.
@pytest.mark.case_timeout(450)
def test_a5_fp8_decode_binds_grouped_output_and_packed_indexer() -> None:
    spec = SimulationSpec(
        model=_DEEPSEEK,
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=8, tp=1, ep=8, pp=1),
        opt=OptimizationSpec(quant="fp8", graph_capture=_CAPTURE_MODE),
        workload=WorkloadSpec(prompt_tokens=4096, output_tokens=32, concurrency=8),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=8, ctx=4096)))
    spine = CanonicalOriginSpine(compiled.build_result.deployment)
    physical_plan = compiled.physical_plan
    physical_plan.validate_executable_abis()
    assert physical_plan.verify_work_conservation().value.is_clean
    by_replica = dict(compiled.build_result.step.requests_by_replica)
    for rank, ops in physical_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in ops}
        grouped = by_id["s0.l0.wo_a"]
        assert grouped.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
        assert tuple(port.dtype for port in grouped.input_ports) == ("bf16", "bf16")
        for op_id, symbol in (
            ("index_cache_store", "_write_mxfp4_indexer_cache_kernel"),
            ("index_query_quantize", "_quantize_mxfp4_indexer_kernel"),
            ("indexer", "vllm_ascend::quant_lightning_indexer"),
        ):
            assert by_id[f"s0.l2.{op_id}"].abi_binding.aclnn_symbol == symbol
        folded = by_id["s0.l24.indexer"]
        assert folded.abi_binding.aclnn_symbol == "vllm_ascend::quant_sparse_lightning_indexer"
        assert any(port.port_name == "index_scales" for port in folded.input_ports)
        fold = by_id["s0.l20.index_cache_fold"]
        fold_work = lower_physical_kernel(fold, physical_plan.hardware_env, spine.leaf_registry).source.total_work
        assert fold.abi_binding.aclnn_symbol == "_fold_indexer_rows"
        rows = sum(view.q_len for view in by_replica[rank])
        assert (fold_work.mte2_aiv_bytes, fold_work.mte3_bytes) == (rows * (2 * 4 + 64 + 4), rows * (64 + 4))
        inputs = {p.port_name: p for p in folded.input_ports}
        assert inputs["folded_cache"].producer_op_id == fold.occurrence_key[-1]
        assert inputs["folded_cache"].logical_shape[-1] == 8 * (64 + 4)
        candidates = {p.port_name: p for p in by_id["s0.l20.indexer"].output_ports}
        for name in ("candidate_block_indices", "candidate_block_length"):
            assert (inputs[name].producer_op_id, inputs[name].producer_port_name) == ("s0.l20.indexer", name)
            assert inputs[name].logical_shape == candidates[name].logical_shape
        slots, keys, scales = fold.input_ports
        with pytest.raises(ModelingError, match="fold_indexer_plane_source_mismatch"):
            replace(fold, input_ports=(slots, keys, replace(scales, producer_op_id="s0.l2.index_cache_store")))
    l24_folded = next(
        op for op in physical_plan.kernels_by_rank[0][1]
        if op.occurrence_key[-1] == "s0.l24.indexer"
    )
    assert lower_physical_kernel(l24_folded, physical_plan.hardware_env, spine.leaf_registry).source.total_work.hbm_read_bytes > 0

    replay_spec = SimulationSpec(
        model=_DEEPSEEK,
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=8, tp=1, ep=8, pp=1),
        opt=OptimizationSpec(quant="fp8", graph_capture=_CAPTURE_MODE),
        workload=WorkloadSpec(prompt_tokens=4096, output_tokens=32, concurrency=8),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    replay_scenario = resolve_scenario(replay_spec, enforce_production_admission=False)
    evaluation = admit_and_compile_step(resolve_step(replay_scenario, DecodeRequest(bs=8, ctx=4096)))
    assert evaluation.evaluated_origin.present
    for _, ops in evaluation.physical_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in ops}
        assert by_id["s0.l0.wo_a"].abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
        assert by_id["s0.l2.indexer"].abi_binding.aclnn_symbol == "vllm_ascend::quant_lightning_indexer"


@pytest.mark.parametrize(("model", "quant"), [("glm-5.3-flash", "w8a8"), ("deepseek-v3.2", "w4a8")])
def test_tp2_mtp_feature_projection_is_replicated(model: str, quant: str) -> None:
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=_A3, num_devices=2),
        parallel=ParallelSpec(dp=1, tp=2, ep=2, pp=1),
        opt=OptimizationSpec(quant=quant, graph_capture=_CAPTURE_MODE),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=32, concurrency=2),
        expert=ExpertOverrides(layers=16),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    built = build_logical_graph(resolve_step(scenario, VerifyRequest(bs=2, ctx=512, proposal_tokens=3)))
    case = built.deployment.as_case()
    hidden = case.model.auxiliary.value.mtp.value.hidden_size
    for _, ops in built.nodes_by_rank:
        features = [op for op in ops if op.op_id.endswith(".eh_proj")]
        assert {op.op_id for op in features} == {f"draft{step}.eh_proj" for step in range(3)}
        assert all(
            op.logical_attrs.matrix_geometry.present
            and (op.logical_attrs.matrix_geometry.value.n, op.logical_attrs.matrix_geometry.value.k) == (hidden, 2 * hidden)
            for op in features
        )
        assert not any(op.op_id.endswith((".features_gather", ".eh_proj_gather")) for op in ops)


def test_dspark_markov_logits_satisfy_published_exit_obligations() -> None:
    def _make_spec(method: str) -> SimulationSpec:
        return SimulationSpec(
            model=_DEEPSEEK,
            hardware=HardwareTarget(sku=_A3, num_devices=16),
            parallel=ParallelSpec(dp=4, tp=4, ep=16, pp=1),
            opt=OptimizationSpec(quant="w8a8", graph_capture=_CAPTURE_MODE, force_eplb=True),
            speculation=SpeculationSpec(method=method, proposal_tokens=7, acceptance_length=4.0),
            workload=WorkloadSpec(prompt_tokens=256, output_tokens=32, concurrency=8),
            admission_tier="structural_probe",
        )

    with pytest.raises(ModelingError, match=r"speculative_tokens_exceed_companion_limit:mtp:k=7>max=3"):
        mtp_scenario = resolve_scenario(_make_spec("mtp"), enforce_production_admission=False)
        compile_logical_step(resolve_step(mtp_scenario, VerifyRequest(bs=8, ctx=256, proposal_tokens=7)))

    scenario = resolve_scenario(_make_spec("dspark"), enforce_production_admission=False)
    compiled = compile_logical_step(
        resolve_step(scenario, VerifyRequest(bs=8 // scenario.parallel.dp, ctx=256, proposal_tokens=7))
    )
    case = compiled.build_result.deployment.as_case()
    graph = compiled.verified_program.graph
    proposals = [entry for entry in graph.published_outputs if entry[3] == "proposals"]
    assert len(proposals) == case.runtime.parallel.dp
    for (replica, owner), port, _, _, shape in proposals:
        nodes = dict(graph.nodes_by_rank)[replica]
        node = next(node for node in nodes if node.op_id == owner)
        output = next(output for output in node.logical_outputs if output.name == port)
        assert output.dtype == "bf16"
        assert shape == output.shape == (8 // case.runtime.parallel.dp, case.model.vocab_size)


def test_engram_tp_reconstructs_embeddings_from_rank_shards() -> None:
    spec = SimulationSpec(
        model=_DEEPSEEK,
        hardware=HardwareTarget(sku=_A3, num_devices=16),
        parallel=ParallelSpec(dp=4, tp=4, ep=16, pp=1),
        opt=OptimizationSpec(quant="w8a8", graph_capture=_CAPTURE_MODE, force_eplb=True),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=32, concurrency=16),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    evaluation = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=16, ctx=512)))
    case = evaluation.build_result.deployment.as_case()
    assert evaluation.evaluated_origin.present
    gathers = [
        op for _, ops in evaluation.physical_plan.kernels_by_rank for op in ops
        if op.family == "allgather" and ".engram_broadcast_t" in op.occurrence_key[-1]
    ]
    assert gathers
    for op in gathers:
        assert op.abi_binding.aclnn_symbol == "HcclAllGather"
        (shard,), (assembled,) = op.input_ports, op.output_ports
        rows, width = shard.logical_shape
        assert assembled.logical_shape == (rows * case.runtime.parallel.tp, width)


def test_msa_topk_binds_fp32_values_and_int64_indices() -> None:
    spec = SimulationSpec(
        model="minimax-m3",
        hardware=HardwareTarget(sku=_A3, num_devices=4),
        parallel=ParallelSpec(dp=2, tp=2, ep=4, pp=1),
        opt=OptimizationSpec(quant="w8a8", graph_capture="piecewise"),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=32, concurrency=4),
        expert=ExpertOverrides(layers=16, language_model_only=True),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    evaluation = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=512)))
    assert evaluation.evaluated_origin.present
    ops = tuple(op for _, rank_ops in evaluation.physical_plan.kernels_by_rank for op in rank_ops)
    scores = [op for op in ops if op.occurrence_key[-1].endswith(".index_scores")]
    assert scores
    for op in scores:
        assert op.abi_binding.aclnn_symbol == "aclnnMsaIndexScore"
        assert tuple(port.dtype for port in op.output_ports) == ("int32",)


@pytest.mark.parametrize(("graph_mode", "max_num_seqs", "expected"), [
    (_CAPTURE_MODE, None, "aclgraph_full_decode"),
    ("eager", None, "eager"),
    (_CAPTURE_MODE, 4, "eager"),
])
def test_kda_decode_capture_replays_only_admitted_batches(
    graph_mode: GraphCaptureMode, max_num_seqs: int | None, expected: str,
) -> None:
    spec = SimulationSpec(
        model="glm-5.3-flash",
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=1, tp=8, ep=8, pp=1),
        opt=OptimizationSpec(quant="w8a8", graph_capture=graph_mode),
        workload=WorkloadSpec(
            prompt_tokens=512, output_tokens=48, concurrency=8,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=16),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    evaluation = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=8, ctx=512)))
    assert evaluation.evaluated_origin.present
    receipt = evaluation.evaluated_origin.value
    plan = project_expected_step_plan(receipt, evaluation.physical_plan, rank=0, scope="model")
    assert execution_slice_for_capture_mode(plan.capture_mode) == expected
    feature = next(entry for entry in receipt.feature_receipt.value.entries
                   if entry.feature_id == "aclgraph_decode_capture")
    assert feature.executed == (expected == "aclgraph_full_decode")
    scans = [kernel for kernel in receipt.kernels if kernel.family in {"recurrent_scan", "kda"}]
    assert scans
    assert all(execution_slice_for_capture_mode(kernel.capture_lineage.value.capture.effective_capture_mode)
               == expected for kernel in scans)
