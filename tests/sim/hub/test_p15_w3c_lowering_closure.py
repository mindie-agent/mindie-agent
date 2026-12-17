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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.subgraph_obligations import project_subgraph_demand
from mindie_agent.sim.hub.evaluator import _directed_cuts, build_typed_replay
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.kernel_spec import build_kernel_spec
from mindie_agent.sim.hub.roofline import _vector_time
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    RoutingRealizationContract,
    StreamOverlapContract,
    TheoreticalLowerBound,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    AttnResParams,
    CausalConvParams,
    CollectiveKernelSpec,
    DiffusionBlockParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    DiffusionSparseAttnParams,
    GroupedMatrixParams,
    HyperConnKernelSpec,
    MhcParams,
    MoeDispatchKernelSpec,
    MxQuantEpilogueParams,
    PagedAttentionParams,
    RecurrentKernelSpec,
    RotaryParams,
    SharedKvParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SpeculativeContract, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpMoeContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    MatrixTilingDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.physical_plan import PersistentBufferSpec, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity.ledger import project_memory_capacity
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import RuntimeStackContext, Software
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _pipeline(registry=None):
    case = compose_case("qwen3-32b", "A3", admission_mode=_PROBE, tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(
        parse_case(case), leaf_registry=Slot.of(registry) if registry is not None else EMPTY_SLOT,
    )
    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    environment = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=environment)
    graph = invocation.logical_graph
    compiled = spine.compile_invocation(invocation.program, invocation)
    return spine, graph, compiled.physical_plan, compiled


@pytest.fixture(scope="module")
def pipeline():
    return _pipeline()


def _spec(graph, pipeline, family, shape, *, phase="decode", recipe="", runtime=EMPTY_SLOT, **declarations):
    _, _, plan, _ = pipeline
    abi = plan.kernels_by_rank[0][1][0].abi_binding
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 2)
    mat_geo = Slot.of(LogicalMatrixGeometry(*shape)) if (len(shape) == 3 and family in {"matrix", "grouped_moe", "mx_quant_matrix"}) else EMPTY_SLOT
    attrs = LogicalOpAttributes(matrix_geometry=mat_geo)
    if recipe:
        execution = declarations.get("execution", OpExecutionContract())
        declarations["execution"] = replace(
            execution,
            lowering=replace(execution.lowering, implementation=Slot.of(recipe)) if not execution.lowering.implementation.present else execution.lowering,
        )
    node = LogicalOpNode(
        family, family, 0, phase, (tensor,), (tensor,), (), (), family, logical_attrs=attrs, **declarations,
    )
    return build_kernel_spec(node, graph, abi, (), runtime)


def _native_attention(symbol, **geometry):
    return OpExecutionContract(attention=OpAttentionContract(attention_contract=Slot.of(
        NativeAttentionContract(SymbolName(symbol), AttentionKernelSpec(**geometry)),
    )))


def _kernel_geometry(**geometry):
    return OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(**geometry)))


def test_attention_page_witness_absorption_and_sharedkv_scratch(pipeline):
    _, graph, _, _ = pipeline
    dense = _spec(graph, pipeline, "attention", (2, 512, 8, 128), execution=_native_attention(
        "FusedInferAttentionScore", causal=False, window_size=96,
    ))
    assert (dense.causal, dense.window_size) == (False, 96)
    clustered, scattered = (
        _spec(graph, pipeline, "paged_mla", (1, 2, 8, 576), execution=_native_attention(
            "PagedMLA", variant="paged_mla", paged=Slot.of(PagedAttentionParams(
                page_size=4, selected_tokens=Slot.of(2), block_table=((0, 3),),
                selection_lists=(addresses,), page_touches=(len({address // (4 * 576) for address in addresses}),),
            )),
        ))
        for addresses in ((0, 576), (0, 3 * 4 * 576))
    )
    clustered_pages, scattered_pages = clustered.paged.value, scattered.paged.value
    assert clustered_pages.selected_tokens.value == scattered_pages.selected_tokens.value == 2
    assert clustered_pages.block_table == scattered_pages.block_table == ((0, 3),)
    assert (clustered_pages.page_touches, scattered_pages.page_touches) == ((1,), (2,))
    mla = _spec(graph, pipeline, "mla", (2, 128, 8, 192, 128), phase="prefill", execution=OpExecutionContract(
        attention=OpAttentionContract(kv_lora_rank=Slot.of(512), unabsorbed_mla_prefill=Slot.of(True)),
        kernels=Slot.of(KernelExecutionDeclarations(lse_write_bytes=Slot.of(64.0))),
    ))
    assert mla.variant == "mla_prefill"
    mla_params = mla.mla.value
    assert (mla_params.kv_lora_rank, mla_params.absorbed, mla_params.chunked_history_load, mla_params.lse_merge_enabled) == (
        512, False, True, True)
    shared = _spec(graph, pipeline, "sharedkv", (4, 128, 8, 512), execution=_native_attention(
        "SharedKV", variant="sharedkv", sharedkv=Slot.of(SharedKvParams(64, 32, 4, scratch_policy="resident")),
    ))
    assert shared.variant == "sharedkv"
    shared_params = shared.sharedkv.value
    assert (shared_params.prefix_tokens, shared_params.suffix_tokens, shared_params.scratch_policy) == (64, 32, "resident")


def test_matrix_epilogue_geometry_and_rotary_slice(pipeline):
    _, graph, _, _ = pipeline
    matrix = _spec(graph, pipeline, "matrix", (120, 256, 512), execution=OpExecutionContract(
        matrix=Slot.of(MatrixExecutionDeclaration(tiling=Slot.of(
            MatrixTilingDeclaration(split_k=Slot.of(4), tile_shape=Slot.of((32, 64, 128))),
        ))),
    ))
    assert (matrix.split_k, matrix.tile_m, matrix.tile_n, matrix.tile_k) == (4, 32, 64, 128)
    mx_quant = OpQuantContract(weight_dtype=Slot.of(DTypeCode.MXFP4), weight_layout=Slot.of("ND"))
    grouped = _spec(graph, pipeline, "grouped_moe", (120, 256, 512), quant=mx_quant, execution=OpExecutionContract(
        matrix=Slot.of(MatrixExecutionDeclaration(
            grouped=Slot.of(GroupedMatrixParams(
                group_rows=(24, 96), dual_batch_overlap=True, base_m=32, base_n=64, dbo_cohort_rows=(24, 96),
            )),
            mx_quant=Slot.of(MxQuantEpilogueParams(
                epilogue_activation="swiglu", epilogue_quant_dtype=DTypeCode.MXFP8, epilogue_scale_plane="e8m0_block1x32",
            )),
        )),
    ))
    assert grouped.variant == "dual_batch_moe"
    group = grouped.grouped.value
    assert (group.base_m, group.base_n, group.dbo_cohort_rows) == (32, 64, (24, 96))
    assert grouped.mx_quant.value.epilogue_activation == "swiglu"
    assert grouped.mx_quant.value.epilogue_scale_plane == "e8m0_block1x32"
    mx = _spec(graph, pipeline, "mx_quant_matrix", (128, 128, 64), quant=mx_quant)
    assert (mx.variant, mx.layout_b, mx.mx_quant.value.weight_scale_group_size) == ("mxfp4_gemm", "ND", 32)
    rotary = _spec(graph, pipeline, "rotary", (2, 8, 512), execution=OpExecutionContract(
        attention=OpAttentionContract(rope_parameters=Slot.of(RotaryParams(
            64, 64, 8, 512, coefficient_dtype=DTypeCode.BF16, partial_inplace=True, interleaved=True,
        ))),
    ))
    assert rotary.variant == "inplace_partial_rotary_mul"
    rotary_params = rotary.rotary.value
    assert (rotary_params.rotary_width, rotary_params.head_dim, rotary_params.coefficient_dtype) == (64, 512, "bf16")
    assert rotary_params.interleaved


def test_recurrent_sequence_slots_and_distinct_state_dtypes(pipeline):
    spine, graph, _, _ = pipeline
    quant = graph.checkpoint_quant
    graph = replace(graph, checkpoint_quant=replace(quant, cache_state_abi=replace(
        quant.cache_state_abi, mamba_conv_state_dtype=DTypeCode.BF16, mamba_ssm_state_dtype=DTypeCode.FP32)),
        speculative=SpeculativeContract("mtp", 2, 1.0, mrv2_aligned_ssm_copy=True))
    conv = _spec(graph, pipeline, "causal_conv1d_fn", (11, 512), phase="prefill", execution=_kernel_geometry(
        recurrent=Slot.of(RecurrentKernelSpec(
            variant="causal_conv_prefill", lengths=(8, 3), state_dtype=DTypeCode.BF16,
            cache_indices=(Slot.of(2), Slot.of(7)), has_initial_state=(True, False),
            causal_conv=Slot.of(CausalConvParams(512, 4, "varlen", state_rows=32, seq_lengths=(8, 3))),
        )),
    ))
    assert conv.variant == "causal_conv_prefill"
    assert (conv.lengths, conv.cache_indices, conv.has_initial_state) == ((8, 3), (Slot.of(2), Slot.of(7)), (True, False))
    assert (conv.state_dtype, conv.causal_conv.value.state_rows, conv.causal_conv.value.kernel_width) == ("bf16", 32, 4)
    gdn = _spec(graph, pipeline, "linear_attention", (11, 8, 64), phase="prefill", execution=OpExecutionContract(
        attention=OpAttentionContract(heads=Slot.of(8), sequence_tokens=(8, 3)),
        recurrent=OpRecurrentContract(dk=Slot.of(64), dv=Slot.of(128), chunk=Slot.of(32)),
        kernels=Slot.of(KernelExecutionDeclarations(key_heads=Slot.of(2))),
    ))
    assert (gdn.variant, gdn.state_dtype, gdn.gdn.value.dv, gdn.lengths) == ("gdn_prefill_chunk32", "fp32", 128, (8, 3))
    kda = _spec(graph, pipeline, "kda", (2, 8, 64), execution=OpExecutionContract(
        attention=OpAttentionContract(heads=Slot.of(8), sequence_tokens=(1, 1)),
        recurrent=OpRecurrentContract(dk=Slot.of(64), dv=Slot.of(96), wy_cube_speculative_verify=Slot.of(True)),
        kernels=Slot.of(KernelExecutionDeclarations(key_heads=Slot.of(4))),
    ))
    kda_params = kda.kda.value
    assert (kda.variant, kda_params.key_heads, kda_params.dv, kda_params.wy_cube_verify) == ("kda_recurrent_decode", 4, 96, True)
    case = replace(spine.case, runtime=replace(spine.case.runtime, max_num_seqs=32))
    recover = _spec(graph, pipeline, "recover_ssm", (2, 512), phase="verify", runtime=Slot.of(case.runtime))
    assert (recover.variant, recover.recover_ssm.value.max_num_seqs, recover.recover_ssm.value.align_mode) == (
        "recover_ssm_verify", 32, "mrv2_aligned")


def test_router_transport_witness_and_protocol_geometry(pipeline):
    _, graph, _, _ = pipeline
    physical_ranks = tuple(rank for group in graph.parallel.rank_table for rank in group)
    graph = replace(graph, parallel=replace(graph.parallel, ep=2, expert_tp=1, expert_dp=1, rank_table=(physical_ranks,)))
    routing = RoutingRealizationContract(
        "test", "balanced", 2, 4, 4, 0, 2, 4, 2, 2, (2, 0), 1, 2, 2, 1,
        ordered_routes=tuple(TokenRouteWitness(0, token, choice, choice, token, token * 2 + choice)
                             for token in range(2) for choice in range(2)),
        valid_tokens=2,
    )
    router = _spec(graph, pipeline, "topk", (2, 2), recipe="moe_gating_topk", execution=OpExecutionContract(
        moe=OpMoeContract(num_experts=Slot.of(4), top_k=Slot.of(2), score_function=Slot.of("sqrtsoftplus"),
                          groups=Slot.of(2), renorm=Slot.of(True), routed_scaling_factor=Slot.of(2.5)),
    ))
    assert (router.variant, router.norm_type, router.group_count, router.renormalize) == (
        "moe_gating_topk", "sqrtsoftplus", 2, True)
    dispatch, combine = (
        _spec(graph, pipeline, "mc2_protocol", (2, 512), execution=OpExecutionContract(
            moe=OpMoeContract(routing_realization=Slot.of(routing)),
            transport=Slot.of(TransportExecutionDeclaration(moe_dispatch=Slot.of(MoeDispatchKernelSpec(
                variant=variant, stage=kind, hidden_size=512, tokens=2, intermediate_size=1792,
                combine_dtype=DTypeCode.FP16, symmetric_recv_buffer_bytes=8192, top_k=2,
            )))),
        ))
        for kind, variant in (("dispatch", "mc2_dispatch"), ("combine", "mc2_combine"))
    )
    assert (dispatch.variant, combine.variant, combine.stage) == ("mc2_dispatch", "mc2_combine", "combine")
    assert (combine.intermediate_size, combine.combine_dtype, combine.symmetric_recv_buffer_bytes) == (1792, "fp16", 8192)
    ordered_routes = combine.routing.value.ordered_routes
    assert dispatch.routing.value.ordered_routes == ordered_routes
    assert tuple((route.destination_rank, route.destination_slot) for route in ordered_routes) == (
        (0, 0), (1, 0), (0, 1), (1, 1))
    collective = _spec(graph, pipeline, "allreduce", (2, 512),
                       sharding=OpShardingContract(group_axis=Slot.of(AxisName("etp"))),
                       quant=OpQuantContract(comm_dtype=Slot.of(DTypeCode.FP16)),
                       execution=OpExecutionContract(transport=Slot.of(TransportExecutionDeclaration(
                           collective=Slot.of(CollectiveExecutionDeclaration(protocol=Slot.of(CollectiveKernelSpec(
                               algorithm="ring", chunk_bytes=128, hop_startup_us=2.0, max_physical_chunks=16,
                           )))),
                       ))))
    assert (collective.comm_axis, collective.algorithm, collective.dtype) == ("etp", "ring", "fp16")
    assert (collective.chunk_bytes, collective.hop_startup_us, collective.max_physical_chunks) == (128, 2.0, 16)


def test_sparse_indexer_hyper_connections_and_diffusion(pipeline):
    _, graph, _, _ = pipeline
    indexer = _spec(graph, pipeline, "sparse_indexer", (11, 128), execution=_kernel_geometry(
        sparse_indexer=Slot.of(SparseIndexerKernelSpec(
            query_tokens=11, scanned_rows=4096, index_heads=32, index_dim=128,
            topk_items=256, fused_topk=True, request_spans=((8, 4096), (3, 77)),
        )),
    ))
    assert (indexer.scanned_rows, indexer.index_heads, indexer.index_dim, indexer.topk_items) == (4096, 32, 128, 256)
    assert indexer.fused_topk and indexer.request_spans == ((8, 4096), (3, 77))
    mhc = _spec(graph, pipeline, "hyper_connections", (11, 4, 512), recipe="hc_pre_sinkhorn", execution=_kernel_geometry(
        hyper_connection=Slot.of(HyperConnKernelSpec(
            variant="mhc_sinkhorn", tokens=11, hidden_size=512, mhc=Slot.of(MhcParams(4, 24, 20, aux_cores=2)),
        )),
    ))
    mhc_params = mhc.mhc.value
    assert (mhc.variant, mhc.tokens, mhc_params.hc_mult, mhc_params.n_mix, mhc_params.sinkhorn_iters) == (
        "mhc_sinkhorn", 11, 4, 24, 20)
    attnres = _spec(graph, pipeline, "attn_res_prefix", (11, 512), execution=_kernel_geometry(
        hyper_connection=Slot.of(HyperConnKernelSpec(
            variant="attn_res_prefix", tokens=11, hidden_size=512, attn_res=Slot.of(AttnResParams(8, 6, 17)),
        )),
    ))
    prefix = attnres.attn_res.value
    assert (prefix.capacity, prefix.valid_history, prefix.token_stride) == (8, 6, 17)
    sparse = _spec(graph, pipeline, "diffusion", (2, 8, 64, 128), recipe="eagle_qbsa", execution=_kernel_geometry(
        diffusion=Slot.of(DiffusionKernelSpec(variant="eagle_qbsa", sparse_attn=Slot.of(
            DiffusionSparseAttnParams(2, 8, 128, 64, 64, 16, 32, .5, 7, 16, kv_dtype=DTypeCode.FP8_E4M3),
        ))),
    ))
    sparse_params = sparse.sparse_attn.value
    assert (sparse_params.num_heads, sparse_params.block_k, sparse_params.active_block_count) == (8, 32, 7)
    norm = _spec(graph, pipeline, "norm_rope_concat", (2, 64, 8, 128), execution=_kernel_geometry(
        diffusion=Slot.of(DiffusionKernelSpec(variant="norm_rope_concat", norm_rope=Slot.of(
            DiffusionNormRopeParams(2, 8, 128, 64, 32, concat_order="encoder_first", rope_axes=(16, 32, 32)),
        ))),
    ))
    norm_params = norm.norm_rope.value
    assert (norm_params.encoder_seq_len, norm_params.rope_axes, norm_params.concat_order) == (
        32, (16, 32, 32), "encoder_first")
    block = _spec(graph, pipeline, "eagle_ffn", (128, 512), execution=_kernel_geometry(
        diffusion=Slot.of(DiffusionKernelSpec(variant="eagle_ffn", block=Slot.of(
            DiffusionBlockParams(128, 512, 1536, activation="silu"),
        )))),
    )
    block_params = block.block.value
    assert (block_params.tokens, block_params.intermediate_size, block_params.activation) == (128, 1536, "silu")


def test_precision_vector_rates_and_sealed_template_views():
    hw = resolve_hardware_env("Ascend950DT_9582")
    table = load_primitives(hw.canonical_sku)
    peaks = dict(hw.vector_peaks_tflops)
    assert peaks["fp16"] == 2 * peaks["fp32"]
    assert hw.rate_overlay.value.envelope_sha256 == table.canonical_envelope_sha256()
    assert hw.tilelang_calibration.value.envelope_sha256 == table.envelope_sha256
    assert hw.tilelang_calibration.value.ub_ceiling_bytes(uses_simt=True) > 0
    rates = dict(hw.microarch.value.pipe_rates_per_s)
    work = ResourceWorkTerms(aiv_ops=10**12, aiv_ops_by_dtype=(
        ("fp32", peaks["fp32"] * 2e6), ("fp16", peaks["fp16"] * 3e6), ("bf16", peaks["bf16"] * 1e6)),
        extended=(PipeWorkTerm("mte1", rates["mte1"] * 10e-6, "bytes"),))
    assert _vector_time(hw, work) == pytest.approx(6)
    assert _vector_time(hw, ResourceWorkTerms(aiv_ops=peaks["vector"] * 4e6)) == pytest.approx(4)
    disabled = resolve_hardware_env("Ascend950DT_9582", mode="disabled")
    assert not disabled.rate_overlay.present and not disabled.tilelang_calibration.present


def test_capacity_bills_the_same_backing_once():
    spine, graph, plan, execution = _pipeline()
    memory = spine.evaluate(plan, "model").memory
    cpu = memory.ledger.value.bottleneck_die
    assert memory.comm_buffer_bytes == cpu.persistent_buffers.hccl_comm_buffer_bytes
    assert memory.total_used_bytes == cpu.total_used_bytes
    layout = PhysicalTensorLayout("checkpoint", (512,), (512,), "ND", DTypeCode.FP32, 2048, 2048)
    buffer = PersistentBufferSpec("checkpoint", "gdn_prefill_checkpoint_workspace", cpu.die_id, layout)
    replay = build_typed_replay(plan, tuple(op for _, ops in plan.kernels_by_rank for op in ops), spine.lower_kernel,
                           primitive_table=spine._replay_primitive_table(plan))
    resident = CanonicalOriginSpine.Memory(execution.case).resident_memory_ledger(
        graph, replace(plan, persistent_buffers=(*plan.persistent_buffers, buffer, buffer)), plan.request_views,
        scheduled_by_die=dict(replay.scheduled_by_die),
    )
    result = project_memory_capacity(resident)
    assert result.ledger.value.bottleneck_die.persistent_buffers.gdn_prefill_checkpoint_workspace_bytes == 2048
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
                                    op.stream_overlap.value, stages=(LeafStageSpec("vector", work),))


def test_typed_replay_uses_executed_leaf_work_and_shared_precedence(pipeline):
    spine, _, plan, _ = pipeline
    rank, kernels = plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[-1]: op for op in kernels}
    norm = by_id["s0.l0.norm1"]
    ops = (
        replace(norm, data_deps=(), control_deps=()),
        replace(by_id["embedding_allreduce"], data_deps=("s0.l0.norm1",), control_deps=()),
        replace(by_id["lm_head"], data_deps=("embedding_allreduce",), control_deps=()),
    )
    ops = tuple(replace(op, capture_mode="aclgraph_full", stream_overlap=Slot.of(StreamOverlapContract(0, "compute_main")),
                        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel"))) for op in ops)

    def lower(op, hw):
        if op.occurrence_key[-1] == "s0.l0.norm1":
            return lower_leaf_program(_VectorLeaf().build_program(op, hw).bind_vector_service(dict(hw.vector_peaks_tflops)), hw)
        return spine.lower_kernel(op, hw)

    retained = ((rank, ops),)
    demand = project_subgraph_demand(plan.subgraph_demand, plan.kernels_by_rank, retained)
    result = build_typed_replay(replace(plan, kernels_by_rank=retained, subgraph_demand=demand), ops, lower)
    n1, collective, matrix = result.kernels
    assert (n1.traffic_basis, collective.traffic_basis, matrix.traffic_basis) == ("executed_leaf",) * 3
    assert n1.l_star_us == pytest.approx(5)
    # The host replays the captured graph once. Each task on the same
    # stream still needs a STARS issue after its input becomes ready.
    issue_us = plan.hardware_env.dispatch_envelope.value.graph_task_issue_ms * 1000
    assert issue_us > 0
    assert collective.start_us == pytest.approx(n1.start_us + n1.duration_us + issue_us)
    assert matrix.start_us == pytest.approx(collective.start_us + collective.duration_us + issue_us)
    assert result.critical_path_us <= result.duration_us
    assert all(item.l_star_us <= item.duration_us + 1e-6 for item in result.kernels)


def test_typed_collective_uses_directed_transport_cut(pipeline):
    _, _, plan, execution = pipeline
    kernel = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1] == "embedding_allreduce")
    kernel = replace(kernel, data_deps=(), control_deps=())
    retained = ((kernel.occurrence_key[2], (kernel,)),)
    demand = project_subgraph_demand(plan.subgraph_demand, plan.kernels_by_rank, retained)
    plan = replace(plan, kernels_by_rank=retained, subgraph_demand=demand)
    directed_us = 52.0
    transport = next(op for op in execution.logical_nodes[0][1] if op.op_id == "embedding_allreduce")
    link_bytes = derive_node_link_bytes(transport)
    rate = link_bytes / (directed_us / 1000)
    intra_package, *other_links = execution.case.machine.links
    link = replace(intra_package, capacity_bytes_per_ms=rate, peak_capacity_bytes_per_ms=Slot.of(rate))
    case = replace(execution.case, machine=replace(execution.case.machine, links=(link, *other_links)))

    def lower(op, hw):
        leaf = _VectorLeaf().build_program(op, hw)
        work = ResourceWorkTerms(hccl_bytes=link_bytes)
        leaf = replace(leaf, total_work=work, stages=(LeafStageSpec("link", work),))
        return lower_leaf_program(leaf, hw)

    key = kernel.occurrence_key[0], kernel.occurrence_key[-1]
    cuts = _directed_cuts(
        Slot.of(CanonicalOriginSpine.Topology(case.machine, case.runtime.parallel)), execution.logical_nodes, (key,),
    )
    plan = replace(plan, directed_wire_cuts_us=tuple(cuts.items()))
    replay = build_typed_replay(plan, (kernel,), lower)
    receipt, = replay.kernels
    assert receipt.l_star_us == pytest.approx(directed_us)
    assert receipt.link_util * receipt.duration_us == pytest.approx(directed_us)
    assert receipt.bound_type == "link"
    assert receipt.implementation_id == kernel.abi_binding.implementation_id
    assert receipt.abi_invocation.present
    assert dict(replay.scheduled_by_die)[kernel.occurrence_key[2]][0].leaf.total_work.hccl_bytes > 0


def test_compilation_request_grid_and_ep_disabled_expert_tp():
    runtime = Software(
        graph_capture_mode="full",
        decode_cudagraph_capture_request_sizes=(3, 6),
        stack_context=RuntimeStackContext(captured_execution_mode="DECODE_ONLY_GRAPH_CAPTURE"),
    )
    assert runtime.decode_cudagraph_capture_request_sizes == (3, 6)
    assert runtime.supports_full_decode_capture and not runtime.supports_full_prefill_capture
    requests = tuple(RequestView.create(str(i), 1, 32, True, "decode") for i in range(4))
    assert GraphPolicy().select(requests, runtime) == (6, "full")
    assert ParallelSpec.from_mapping({"tp": 8, "ep": 1, "etp": 2}).etp == 2
    assert ParallelSpec.from_mapping({"tp": 8, "ep": 1, "expert_tp": 4}).etp == 4
