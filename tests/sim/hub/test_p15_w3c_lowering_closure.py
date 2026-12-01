# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production lowering and incremental replay regressions for the W3c spine."""

from dataclasses import replace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import _memory, _typed_replay
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import _kernel_spec
from mindie_agent.sim.hub.roofline import _vector_time
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.logical_graph import SpeculativeContract
from mindie_agent.sim.ir.physical_plan import PersistentBufferSpec, PhysicalTensorLayout
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView


def _pipeline(registry=None):
    case = compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    return spine, graph, spine.compile_physical_plan(graph, environment.hardware)


@pytest.fixture(scope="module")
def pipeline():
    return _pipeline()


def _spec(graph, pipeline, family, shape, *, phase="decode", recipe="", **metadata):
    _, _, plan = pipeline
    abi = plan.kernels_by_rank[0][1][0].abi_binding
    op = OpSpec(family, family, phase, 0, 0, (), shape, shape, shape, shape, dtype="bf16", recipe=recipe)
    return _kernel_spec(op, metadata, graph, abi, ())


def test_attention_page_witness_absorption_and_sharedkv_scratch(pipeline):
    _, graph, _ = pipeline
    dense = _spec(graph, pipeline, "attention", (2, 512, 8, 128), causal=False, window_size=96)
    assert (dense.causal, dense.window_size) == (False, 96)
    clustered, scattered = (
        _spec(graph, pipeline, "paged_mla", (1, 2, 8, 576), kv_lora_rank=512, page_size=4,
              kv_row_bytes=576, selected_tokens=2, block_table=((0, 3),), selection_lists=(addresses,))
        for addresses in ((0, 576), (0, 3 * 4 * 576))
    )
    assert clustered.paged.selected_tokens == scattered.paged.selected_tokens == 2
    assert clustered.paged.block_table == scattered.paged.block_table == ((0, 3),)
    assert (clustered.paged.page_touches, scattered.paged.page_touches) == ((1,), (2,))
    mla = _spec(graph, pipeline, "mla", (2, 128, 8, 192, 128), phase="prefill", kv_lora_rank=512,
                mla_attention_mode="unabsorbed_prefill", lse_write_bytes=64)
    assert mla.variant == "mla_prefill"
    assert (mla.mla.kv_lora_rank, mla.mla.absorbed, mla.mla.chunked_history_load, mla.mla.lse_merge_enabled) == (
        512, False, True, True)
    shared = _spec(graph, pipeline, "attention", (4, 128, 8, 512), sharedkv_attention_geometry={
        "branch": "SCFA", "query": 4, "context": 128, "window": 64, "topk": 32, "heads": 8, "width": 512,
    }, sharedkv_source_options={"scratch_policy": "resident"})
    assert shared.variant == "sharedkv"
    assert (shared.sharedkv.prefix_tokens, shared.sharedkv.suffix_tokens, shared.sharedkv.scratch_policy) == (64, 32, "resident")


def test_matrix_epilogue_geometry_and_rotary_slice(pipeline):
    _, graph, _ = pipeline
    matrix = _spec(graph, pipeline, "matrix", (120, 256, 512), matrix_tiling={"split_k": 4, "tile": (32, 64, 128)})
    assert (matrix.split_k, matrix.tile_m, matrix.tile_n, matrix.tile_k) == (4, 32, 64, 128)
    grouped = _spec(graph, pipeline, "grouped_moe", (120, 256, 512), matrix_group_rows=(24, 96),
                    weight_dtype="mxfp4", weight_layout="ND", grouped={"enable_dbo": True, "base_m": 32,
                    "base_n": 64, "dbo_cohort_rows": (24, 96)},
                    mx_quant={"epilogue_activation": "swiglu", "epilogue_quant_dtype": "mxfp8"})
    assert grouped.variant == "dual_batch_moe"
    assert (grouped.grouped.base_m, grouped.grouped.base_n, grouped.grouped.dbo_cohort_rows) == (32, 64, (24, 96))
    assert grouped.mx_quant.epilogue_activation == "swiglu"
    assert grouped.mx_quant.epilogue_scale_plane == "e8m0_block1x32"
    mx = _spec(graph, pipeline, "mx_quant_matrix", (128, 128, 64), weight_dtype="mxfp4", layout_b="ND")
    assert (mx.variant, mx.layout_b, mx.mx_quant.weight_scale_group_size) == ("mxfp4_gemm", "ND", 32)
    rotary = _spec(graph, pipeline, "rotary", (2, 8, 512), rotary_dim=64,
                   partial_inplace=True, interleaved=True, coefficient_dtype="bf16")
    assert rotary.variant == "inplace_partial_rotary_mul"
    assert (rotary.rotary.rotary_width, rotary.rotary.head_dim, rotary.rotary.coefficient_dtype) == (64, 512, "bf16")
    assert rotary.rotary.interleaved


def test_recurrent_sequence_slots_and_distinct_state_dtypes(pipeline):
    _, graph, _ = pipeline
    quant = graph.checkpoint_quant
    graph = replace(graph, checkpoint_quant=replace(quant, cache_state_abi=replace(
        quant.cache_state_abi, mamba_conv_state_dtype="bf16", mamba_ssm_state_dtype="fp32")),
        speculative=SpeculativeContract("mtp", 2, 1.0, mrv2_aligned_ssm_copy=True))
    conv = _spec(graph, pipeline, "causal_conv1d_fn", (11, 512), phase="prefill", lengths=(8, 3),
                 channels=512, taps=4, cache_indices=(2, 7), has_initial_state=(True, False),
                 history_shape=(32, 3, 512))
    assert conv.variant == "causal_conv_prefill"
    assert (conv.lengths, conv.cache_indices, conv.has_initial_state) == ((8, 3), (2, 7), (True, False))
    assert (conv.state_dtype, conv.causal_conv.state_rows, conv.causal_conv.kernel_width) == ("bf16", 32, 4)
    gdn = _spec(graph, pipeline, "linear_attention", (11, 8, 64), phase="prefill", sequence_lengths=(8, 3),
                hq=2, hk=2, hv=8, dk=64, dv=128, chunk_size=32)
    assert (gdn.variant, gdn.state_dtype, gdn.gdn.dv, gdn.lengths) == ("gdn_prefill_chunk32", "fp32", 128, (8, 3))
    kda = _spec(graph, pipeline, "kda", (2, 8, 64), kda_recurrent_params={
        "lengths": (1, 1), "heads": 8, "key_heads": 4, "dk": 64, "dv": 96, "wy_cube_verify": True,
    })
    assert (kda.variant, kda.kda.key_heads, kda.kda.dv, kda.kda.wy_cube_verify) == ("kda_recurrent_decode", 4, 96, True)
    recover = _spec(graph, pipeline, "recover_ssm", (2, 512), phase="verify", max_num_seqs=32, mamba_block_size=64)
    assert (recover.variant, recover.recover_ssm.max_num_seqs, recover.recover_ssm.align_mode) == (
        "recover_ssm_verify", 32, "mrv2_aligned")


def test_router_transport_witness_and_protocol_geometry(pipeline):
    _, graph, _ = pipeline
    graph = replace(graph, parallel=replace(graph.parallel, ep=2))
    routing = {"basis": "explicit_token_routing_integer", "expert_rows": (2, 0, 1, 1), "tokens": 2,
               "local_expert_rows": (2, 0), "rank_expert_rows": ((2, 0), (1, 1)),
               "topk_ids": ((0, 2), (0, 3)), "source_owners": (0, 0),
               "expert_placement": ((0, 0), (0, 1), (1, 0), (1, 1))}
    router = _spec(graph, pipeline, "topk", (2, 2), recipe="moe_gating_topk", num_experts=4, top_k=2,
                   norm_type=2, groups=2, renorm=True, routed_scaling_factor=2.5)
    assert (router.variant, router.norm_type, router.group_count, router.renormalize) == (
        "moe_gating_topk", "sqrtsoftplus", 2, True)
    dispatch, combine = (
        _spec(graph, pipeline, "mc2_protocol", (2, 512), source_token_mask=routing,
              mc2_phase={"kind": kind, "width": 512, "source_tokens": 2, "intermediate_size": 1792},
              combine_dtype="fp16", symmetric_recv_buffer_bytes=8192, top_k=2)
        for kind in ("dispatch", "combine")
    )
    assert (dispatch.variant, combine.variant, combine.stage) == ("mc2_dispatch", "mc2_combine", "combine")
    assert (combine.intermediate_size, combine.combine_dtype, combine.symmetric_recv_buffer_bytes) == (1792, "fp16", 8192)
    assert dispatch.routing.ordered_routes == combine.routing.ordered_routes
    assert tuple((route.destination_rank, route.destination_slot) for route in combine.routing.ordered_routes) == (
        (0, 0), (1, 0), (0, 1), (1, 1))
    collective = _spec(graph, pipeline, "allreduce", (2, 512), group_axis="etp", comm_dtype="fp16",
                       transport_options={"chunk_bytes": 128, "hop_startup_us": 2.0, "max_physical_chunks": 16},
                       collective_protocol={"algorithm": "ring"})
    assert (collective.comm_axis, collective.algorithm, collective.dtype) == ("etp", "ring", "fp16")
    assert (collective.chunk_bytes, collective.hop_startup_us, collective.max_physical_chunks) == (128, 2.0, 16)


def test_sparse_indexer_hyper_connections_and_diffusion(pipeline):
    _, graph, _ = pipeline
    indexer = _spec(graph, pipeline, "sparse_indexer", (11, 128), indexer_contract={
        "query_tokens": 11, "scanned_rows": 4096, "index_heads": 32, "index_dim": 128,
        "topk_items": 256, "fused_topk": True, "request_spans": ((8, 4096), (3, 77)),
    })
    assert (indexer.scanned_rows, indexer.index_heads, indexer.index_dim, indexer.topk_items) == (4096, 32, 128, 256)
    assert indexer.fused_topk and indexer.request_spans == ((8, 4096), (3, 77))
    mhc = _spec(graph, pipeline, "hyper_connections", (11, 4, 512), recipe="hc_pre_sinkhorn",
                hc_geometry={"n_mix": 24, "sinkhorn_iters": 20, "aux_cores": 2})
    assert (mhc.variant, mhc.tokens, mhc.mhc.hc_mult, mhc.mhc.n_mix, mhc.mhc.sinkhorn_iters) == (
        "mhc_sinkhorn", 11, 4, 24, 20)
    attnres = _spec(graph, pipeline, "attn_res_prefix", (11, 512), capacity=8, valid_history=6, token_stride=17)
    assert (attnres.attn_res.capacity, attnres.attn_res.valid_history, attnres.attn_res.token_stride) == (8, 6, 17)
    sparse = _spec(graph, pipeline, "diffusion", (2, 8, 64, 128), recipe="eagle_qbsa", kv_dtype="fp8_e4m3",
                   block_shape=(16, 32), active_block_pairs=7, block_pairs=16, sparsity_ratio=.5)
    assert (sparse.sparse_attn.num_heads, sparse.sparse_attn.block_k, sparse.sparse_attn.active_block_count) == (8, 32, 7)
    norm = _spec(graph, pipeline, "norm_rope_concat", (2, 64, 8, 128), encoder_q_shape=(2, 32, 8, 128),
                 rope_axes=(16, 32, 32), concat_order=1)
    assert (norm.norm_rope.encoder_seq_len, norm.norm_rope.rope_axes, norm.norm_rope.concat_order) == (
        32, (16, 32, 32), "encoder_first")
    block = _spec(graph, pipeline, "eagle_ffn", (128, 512), intermediate_size=1536, activation="silu")
    assert (block.block.tokens, block.block.intermediate_size, block.block.activation) == (128, 1536, "silu")


def test_precision_vector_rates_and_sealed_template_views():
    hw = resolve_hardware_env("Ascend950DT_9582")
    table = load_primitives(hw.canonical_sku)
    peaks = dict(hw.vector_peaks_tflops)
    assert peaks["fp16"] == 2 * peaks["fp32"]
    assert hw.rate_overlay.envelope_sha256 == table.canonical_envelope_sha256()
    assert hw.tilelang_calibration.envelope_sha256 == table.envelope_sha256
    assert hw.tilelang_calibration.ub_ceiling_bytes(uses_simt=True) > 0
    rates = dict(hw.microarch.pipe_rates_per_s)
    work = ResourceWorkTerms(aiv_ops=10**12, aiv_ops_by_dtype=(
        ("fp32", peaks["fp32"] * 2e6), ("fp16", peaks["fp16"] * 3e6), ("bf16", peaks["vector"] * 1e6)),
        extended=(PipeWorkTerm("mte1", rates["mte1"] * 10e-6, "bytes"),))
    assert _vector_time(hw, work) == pytest.approx(6)
    assert _vector_time(hw, ResourceWorkTerms(aiv_ops=peaks["vector"] * 4e6)) == pytest.approx(4)
    disabled = resolve_hardware_env("Ascend950DT_9582", mode="disabled")
    assert disabled.rate_overlay is None and disabled.tilelang_calibration is None


def test_capacity_bills_the_same_backing_once(pipeline):
    spine, graph, plan = pipeline
    execution = spine._physical[plan.physical_plan_sha256]
    memory = spine.evaluate(plan, "model").memory
    cpu = memory.ledger.bottleneck_die
    assert memory.comm_buffer_bytes == cpu.persistent_buffers.hccl_comm_buffer_bytes
    assert memory.total_used_bytes == cpu.total_used_bytes
    layout = PhysicalTensorLayout("checkpoint", (512,), (512,), "ND", "fp32", 2048, 2048)
    buffer = PersistentBufferSpec("checkpoint", "gdn_prefill_checkpoint_workspace", cpu.die_id, layout)
    result = _memory(execution.case, graph, replace(plan, persistent_buffers=(buffer, buffer)),
                     execution.rewritten.request_views)
    assert result.ledger.bottleneck_die.persistent_buffers.gdn_prefill_checkpoint_workspace_bytes == 2048
    assert result.total_used_bytes == memory.total_used_bytes + 2048


class _VectorLeaf:
    def build_program(self, op, hw):
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV", CaptureEligibility(False, "eager", "device_kernel"), TheoreticalLowerBound(0, 0, 0),
        )
        work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp16", dict(hw.vector_peaks_tflops)["fp16"] * 5e6),))
        return LeafExecutionProgram(op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
                                    op.stream_overlap, stages=(LeafStageSpec("vector", work),))


def test_mixed_replay_uses_executed_leaf_work_and_shared_precedence():
    registry = DefaultLeafFamilyRegistry((LeafKernelDescriptor(
        "rmsnorm", frozenset({"vector_norm"}), frozenset({"rmsnorm_composite"}), _VectorLeaf(), frozenset(),
    ),))
    spine, _, plan = _pipeline(registry)
    result = spine.evaluate(plan, "model")
    by_id = {receipt.occurrence_key[-1]: receipt for receipt in result.kernels}
    n1, qkv_q, qkv = (by_id[f"s0.l0.{name}"] for name in ("norm1", "qkv.quantize", "qkv"))
    assert (n1.traffic_basis, qkv_q.traffic_basis, qkv.traffic_basis) == (
        "executed_leaf", "legacy_declared", "legacy_declared",
    )
    assert n1.l_star_us == pytest.approx(5)
    assert qkv_q.start_us == pytest.approx(n1.start_us + n1.duration_us)
    assert qkv.start_us == pytest.approx(qkv_q.start_us + qkv_q.duration_us)
    assert result.summary.l_star_step_us <= result.summary.step_span_us
    assert all(item.l_star_us <= item.duration_us + 1e-6 for item in result.kernels)


def test_typed_collective_uses_directed_transport_cut(pipeline, monkeypatch):
    spine, _, plan = pipeline
    execution = spine._physical[plan.physical_plan_sha256]
    kernel = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1] == "embedding_allreduce")
    kernel = replace(kernel, data_deps=(), control_deps=())
    plan = replace(plan, kernels_by_rank=((kernel.occurrence_key[2], (kernel,)),))
    directed_us = 52.0
    monkeypatch.setattr("mindie_agent.sim.hub.evaluator.occurrence_transport_bound_ms",
                        lambda **kwargs: (directed_us / 1000, 0.0, None, {}))

    def lower(op, hw):
        leaf = _VectorLeaf().build_program(op, hw)
        work = ResourceWorkTerms(hccl_bytes=op.declared_work.hccl_bytes)
        leaf = replace(leaf, total_work=work, stages=(LeafStageSpec("link", work),))
        return lower_leaf_program(leaf, hw)

    replay = _typed_replay(plan, (kernel,), lower, case=execution.case, rewritten=execution.rewritten)
    receipt, = replay.kernels
    assert receipt.l_star_us == pytest.approx(directed_us)
    assert receipt.link_util == pytest.approx(1)
    assert receipt.bound_type == "link"


def test_compilation_request_grid_and_ep_disabled_expert_tp():
    runtime = Software.from_mapping({"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY",
                                    "decode_cudagraph_capture_request_sizes": [6, 3, 6]}})
    assert runtime.decode_cudagraph_capture_request_sizes == (3, 6)
    requests = tuple(RequestView(str(i), 1, 32, True, "decode") for i in range(4))
    assert GraphPolicy().select(requests, runtime) == (6, "full")
    assert ParallelSpec.from_mapping({"tp": 8, "ep": 1, "etp": 2}).etp == 2
    assert ParallelSpec.from_mapping({"tp": 8, "ep": 1, "mlp_tp": 4}).etp == 4
