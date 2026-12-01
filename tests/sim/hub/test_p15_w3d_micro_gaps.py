# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regressions for concrete leaf dispatch, launch accounting, and typed geometry."""

from dataclasses import replace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.evaluator import _memory, _typed_replay
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import _kernel_spec, compile_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import DispatchEnvelopeSpec
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import SpeculativeContract
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import StepRequest


def _case(model="qwen3-32b", **parallel):
    return compose_case(model, "A3", layers=1, prompt_tokens=16, output_tokens=2, **parallel)


def _compile(case, request=None, **options):
    spine = CanonicalOriginSpine(case, **options)
    step = request or StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, env)
    return spine, env, graph, spine.compile_physical_plan(graph, env.hardware)


@pytest.fixture(scope="module")
def compiled():
    return _compile(_case(tp=2))


def _spec(compiled, family, shape, *, phase="decode", feature_plan=None, graph=None, **metadata):
    _, _, base_graph, plan = compiled
    abi = plan.kernels_by_rank[0][1][0].abi_binding
    op = OpSpec(family, family, phase, 0, 0, (), shape, shape, shape, shape, dtype="bf16")
    return _kernel_spec(op, metadata, graph or base_graph, abi, (), feature_plan=feature_plan)


def test_launch_environment_controls_collectives_and_memory():
    case = _case(tp=2)
    case["runtime"]["metadata"]["env_vars"] = {
        "HCCL_OP_EXPANSION_MODE": "HOST", "HCCL_BUFFSIZE": "31", "HCCL_BUFFSIZE_EP": "47",
        "HCCL_ALGO": "AllReduce:ring", "TASK_QUEUE_ENABLE": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False,max_split_size_mb:128",
    }
    spine, env, _, plan = _compile(case)
    runtime = env.hardware.runtime_env
    assert (runtime.hccl_op_expansion_mode, runtime.hccl_op_expansion_origin, runtime.task_queue_level) == (
        "HOST", "env_explicit", 1,
    )
    assert runtime.effective_buffsize_bytes("ep") == 47 * 1024**2
    assert runtime.allocator_conf.max_split_size_mb == 128
    assert runtime.allocator_conf.expandable_segments is False
    modes = {op.abi_binding.hccl_expansion_mode for _, ops in plan.kernels_by_rank for op in ops if op.hccl_group}
    assert modes == {"HOST"}
    assert {op.spec.algorithm for _, ops in plan.kernels_by_rank for op in ops if op.family == "allreduce"} == {"ring"}
    assert spine.evaluate(plan, "model").memory.comm_buffer_bytes == 2 * 31 * 1024**2


def test_varlen_conv_and_compact_recover_verify(compiled):
    _, env, graph, _ = compiled
    conv = _spec(compiled, "causal_conv", (11, 128), phase="prefill", seq_lengths=(8, 3))
    assert conv.causal_conv.seq_lengths == conv.lengths == (8, 3)
    graph = replace(graph, speculative=SpeculativeContract("mtp", 2, 1.0))
    features = replace(env.feature_plan, speculative=replace(
        env.feature_plan.speculative, method="mtp", num_speculative_tokens=2, recover_ssm_enabled=True,
    ))
    verify = _spec(compiled, "recurrent_scan", (3, 8, 64), graph=graph, feature_plan=features,
                   recover_ssm_stage="verify_compact_record", hq=2, hk=2, hv=8, dk=64, dv=128)
    assert verify.variant == "recover_ssm_verify"
    assert verify.speculative.recover_ssm_enabled
    assert (verify.gdn.hq, verify.gdn.hk, verify.gdn.hv, verify.gdn.dk, verify.gdn.dv) == (2, 2, 8, 64, 128)


def test_alltoallv_preserves_direction_with_identical_rank_totals(compiled):
    forward = ((0, 32, 0, 0), (0, 0, 32, 0), (0, 0, 0, 32), (32, 0, 0, 0))
    specs = tuple(_spec(compiled, "alltoallv", (4, 16), group_axis="ep", payload_bytes=128, peer_traffic={
        "kind": "matrix", "payload_bytes": forward, "direction": direction,
    }, send_counts=(32,) * 4, recv_counts=(32,) * 4) for direction in ("forward", "transpose"))
    assert specs[0].payload_matrix_bytes == forward
    assert specs[1].payload_matrix_bytes == tuple(zip(*forward, strict=True))
    assert specs[0].payload_bytes == specs[1].payload_bytes == 128
    assert specs[0].send_counts == specs[1].recv_counts == (32,) * 4
    assert specs[0] != specs[1]


def test_group_lists_and_int8_scale_packing_are_part_of_matrix_identity(compiled):
    grouped = tuple(_spec(compiled, "grouped_moe", (96, 64, 128), grouped={"group_list": offsets})
                    for offsets in ((0, 96), (24, 96)))
    assert tuple(spec.grouped.group_list for spec in grouped) == ((0, 96), (24, 96))
    assert tuple(spec.grouped.group_rows for spec in grouped) == ((0, 96), (24, 72))
    matrix = tuple(_spec(compiled, "matrix", (96, 64, 128), weight_dtype="int8", scale_packing=mode,
                         packed_scale_format="fp32") for mode in ("per_channel", "per_token"))
    assert tuple(spec.activation_scale_pack for spec in matrix) == ("per_channel", "per_token")
    assert matrix[0].weight_scale_format == matrix[1].weight_scale_format == "fp32"
    assert matrix[0] != matrix[1]


def test_paged_mla_and_sharedkv_preserve_physical_cache_geometry(compiled):
    paged = tuple(_spec(compiled, "paged_mla", (1, 8, 8, 576), page_size=8,
                        selected_tokens=8, bank_page_map=(pages,), query_page_counts=(len(pages),))
                  for pages in ((0,), tuple(range(8))))
    assert paged[0].paged.selected_tokens == paged[1].paged.selected_tokens == 8
    assert tuple(spec.paged.page_touches for spec in paged) == ((1,), (8,))
    assert paged[1].paged.bank_page_map == (tuple(range(8)),)
    assert paged[0].paged != paged[1].paged
    shared = _spec(compiled, "sharedkv", (1, 32, 8, 512), sharedkv={"cmp_ratio": 4.5, "topk": 32})
    assert shared.sharedkv.cmp_ratio == 4.5


def test_diffusion_feature_config_controls_graph_and_leaf():
    case = compose_case("hunyuan-video-dit", "Ascend950DT_9582", tp=1, layers=1, num_devices=1)
    features = DiffusionFeatureConfig(infer_steps=3, sparse_attention_op="block_sparse",
                                      sparse_attention_block_size=16, sparse_attention_keep_blocks=2)
    spine, _, _, plan = _compile(case, StepRequest("denoise_step", tokens=32, scope="model"),
                                  feature_options=FeatureRequestOptions(diffusion=features))
    graph = spine._physical[plan.physical_plan_sha256].rewritten.target_graphs
    assert graph.plan.computed_steps == (0, 1, 2)
    assert graph.plan.sparse_keep_blocks == 2
    attention, = (op.spec for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "diffusion")
    assert attention.features == features
    assert attention.variant == "block_sparse"
    assert (attention.sparse_attn.block_q, attention.sparse_attn.active_block_count) == (16, 36)


@pytest.mark.parametrize("sequences", (1, 2))
def test_deepseek_dcp_decode_lowers_indexer_geometry(sequences):
    _, _, _, plan = _compile(_case("deepseek-v3.2", tp=2, dcp=2),
                             StepRequest("decode", context=4096, scope="model", sequences=sequences))
    indexer, = (op.spec for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "sparse_indexer")
    assert (indexer.scanned_rows, indexer.index_heads, indexer.index_dim, indexer.topk_items) == (2049, 64, 128, 2048)
    assert indexer.fused_topk
    assert indexer.request_spans == ((1, 4097),) * sequences


def test_symmetric_buffer_billed_once_per_group_rank(compiled):
    spine, env, graph, base_plan = compiled
    step = spine._physical[base_plan.physical_plan_sha256]
    entry, = step.rewritten.executable
    buffers = iter((
        ("mc2_protocol", ("symmetric_recv_buffer_bytes", 4096)),
        ("mc2_protocol", ("symmetric_recv_buffer_bytes", 8192)),
        ("grouped_gemm", ("megamoe_geometry", {"symmetric_recv_buffer_bytes": 8192, "tokens": 1, "hidden": 512})),
    ))
    ops = []
    for op in entry.ops:
        if op.family == "allreduce":
            family, buffer = next(buffers)
            op = replace(op, family=family, metadata=(*op.metadata, buffer))
        ops.append(op)
    rewritten = replace(step.rewritten, executable=(replace(entry, ops=tuple(ops)),))
    plan = compile_plan(graph, rewritten, step.case, env.hardware, env.stack_policy, env.abi_snapshot,
                        DefaultAbiCapabilityResolver(), resource_fusion=True, rewrite_names=(), feature_plan=env.feature_plan)
    assert tuple((buf.rank, buf.layout.physical_bytes) for buf in plan.persistent_buffers) == ((0, 8192), (1, 8192))
    assert "megamoe_fused" in {op.spec.variant for _, kernels in plan.kernels_by_rank for op in kernels
                               if op.spec.kind == "moe_dispatch"}
    result = _memory(step.case, graph, plan, rewritten.request_views)
    baseline = _memory(step.case, graph, base_plan, rewritten.request_views)
    assert all(die.persistent_buffers.megamoe_symbuf_bytes == 8192 for die in result.ledger.dies)
    assert result.persistent_buffers_bytes == baseline.persistent_buffers_bytes + 8192
    assert result.total_used_bytes == baseline.total_used_bytes + 8192


class _Leaf:
    def build_program(self, op, hw):
        capture = CaptureEligibility(True, op.capture_mode, "device_kernel", requires_mutable_task_update=True)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, op.abi_binding.implementation_id, op.abi_binding.aclnn_symbol,
            "AIV", capture, TheoreticalLowerBound(0, 0, 0),
        )
        work = ResourceWorkTerms(aiv_ops=dict(hw.vector_peaks_tflops)["vector"] * 5e6)
        return LeafExecutionProgram(op.occurrence_key, op.family, op.abi_binding.implementation_id, "dag", work,
                                    lineage, op.stream_overlap, stages=(LeafStageSpec("vector", work),))


def test_canonical_registry_dispatches_aliases_in_mixed_replay():
    registry = DefaultLeafFamilyRegistry((LeafKernelDescriptor(
        "vector", frozenset({"vector_norm"}), frozenset({"rmsnorm_composite", "add_rmsnorm_quant_composite"}), _Leaf(),
    ),))
    case = _case(tp=2)
    case["runtime"]["submission"] = {"kernel_launch_ms": 0.002, "graph_replay_ms": 0.001}
    spine, _, _, plan = _compile(case, leaf_registry=registry)
    result = spine.evaluate(plan, "model")
    assert {op.family for op in result.kernels if op.traffic_basis == "executed_leaf"} == {"rmsnorm", "add_rmsnorm_quant"}
    assert result.summary.host_dispatch_work_us == pytest.approx(1)
    assert result.summary.exposed_host_bubble_us == pytest.approx(1)
    assert result.step_capture_summary.capture_mode == "aclgraph_full"
    assert result.step_capture_summary.capture_bucket == 1
    assert result.step_capture_summary.graph_replay_count == 1


def test_collective_and_native_mla_bind_to_registered_owners(compiled):
    spine, _, _, plan = compiled
    collective = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "allreduce")
    prolog = _spec(compiled, "native_fusion", (2, 8, 576), prolog_v4_geometry={
        "tokens": 2, "num_heads": 8, "hidden_size": 7168, "q_lora_rank": 1536, "kv_lora_rank": 512,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "weight_quant_mode": 2, "cache_mode": "PA_BSND",
    })
    assert (prolog.variant, prolog.query_tokens, prolog.prolog.hidden_size) == ("mla_prolog", 2, 7168)
    storage = replace(collective, family="native_fusion", spec=prolog,
                      abi_binding=replace(collective.abi_binding, implementation_id="mla_prolog_composite"))
    registry = DefaultLeafFamilyRegistry((
        LeafKernelDescriptor("collectives", frozenset({"collective"}),
                             frozenset({collective.abi_binding.implementation_id}), _Leaf()),
        LeafKernelDescriptor("mla_prolog", frozenset({"attention"}), frozenset({"mla_prolog_composite"}), _Leaf()),
    ))
    assert spine.lower_kernel(collective, plan.hardware_env, registry).source.family == "collectives"
    assert spine.lower_kernel(storage, plan.hardware_env, registry).source.family == "mla_prolog"


@pytest.mark.parametrize(("mode", "host_work", "bubble", "replays", "updates"), (
    ("eager", 4, 5, 0, 0), ("aclgraph_full", 1, 1, 1, 2), ("aclgraph_piecewise", 1, 1, 1, 2),
))
def test_typed_replay_overlaps_host_dispatch_and_batches_graph_launches(compiled, mode, host_work, bubble, replays, updates):
    _, _, _, plan = compiled
    rank, base = plan.kernels_by_rank[0]
    vector, = (op for op in base if op.occurrence_key[-1] == "s0.l0.norm1")
    ops = tuple(replace(vector, occurrence_key=(0, 0, rank, f"v{i}"), capture_mode=mode, data_deps=(),
                        control_deps=(), stream_overlap=StreamOverlapContract(0, "compute_main")) for i in range(2))
    envelope = DispatchEnvelopeSpec(40, 20, False, 0.001, 0, 0, 0, 0, 0, 0, 0,
                                    host_submit_ms=0.003, host_submit_burst_ms=0.001,
                                    aiv_first_issue_ms=0.002, npugraph_issue_ms=0.0005,
                                    graph_task_update_ms=0.00025)
    hw = replace(plan.hardware_env, primitive_binding=replace(plan.hardware_env.primitive_binding, dispatch_envelope=envelope))
    registry = DefaultLeafFamilyRegistry((LeafKernelDescriptor(
        "vector", frozenset({"vector_norm"}), frozenset({"rmsnorm_composite"}), _Leaf(),
    ),))
    spine = CanonicalOriginSpine(_case(tp=2), leaf_registry=registry)
    replay = _typed_replay(replace(plan, hardware_env=hw, kernels_by_rank=((rank, ops),)), ops, spine.lower_kernel)
    assert replay.host_dispatch_work_us == pytest.approx(host_work)
    assert replay.exposed_host_bubble_us == pytest.approx(bubble)
    assert replay.duration_us == pytest.approx(10 + bubble)
    assert replay.capture.graph_replay_count == replays
    assert replay.capture.mutable_task_updates == updates
    assert replay.capture.graph_task_update_us == pytest.approx(updates * .25)
