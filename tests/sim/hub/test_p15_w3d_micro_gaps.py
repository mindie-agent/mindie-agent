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
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import build_typed_replay, evaluate_plan, leaf_occurrence
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.kernel_spec import build_kernel_spec
from mindie_agent.sim.hub.lowering.seal import symmetric_receive_buffers
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import DispatchEnvelopeSpec, DTypeCode, op_enums
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    NativePeerProtocolSpec,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MlaPrologParams,
    MoeDispatchKernelSpec,
    PagedAttentionParams,
    SharedKvParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SpeculativeContract, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    FusedExpertTransportGeometry,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PeerTrafficRow,
)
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
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity.ledger import project_memory_capacity
from mindie_agent.sim.prediction.program.stages import NativeProgram
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _case(model="qwen3-32b", **parallel):
    return compose_case(model, "A3", admission_mode=_PROBE, layers=1, prompt_tokens=16, output_tokens=2, **parallel)


def _compile(case, request=None, **options):
    spine = CanonicalOriginSpine(parse_case(case), **options)
    step = request or StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    env = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=env)
    graph = invocation.logical_graph
    compiled = spine.compile_invocation(invocation.program, invocation)
    return spine, env, graph, compiled.physical_plan, compiled


@pytest.fixture(scope="module")
def compiled():
    return _compile(_case(tp=2))


def _spec(compiled, family, shape, *, phase="decode", feature_plan=None, graph=None, **declarations):
    _, _, base_graph, plan, _ = compiled
    abi = plan.kernels_by_rank[0][1][0].abi_binding
    if "link_bytes" in declarations:
        link_bytes = float(declarations.pop("link_bytes"))
        sharding = declarations.get("sharding", OpShardingContract())
        declarations["sharding"] = replace(sharding, wire_bytes=Slot.of(link_bytes))
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 2)
    mat_geo = Slot.of(LogicalMatrixGeometry(*shape)) if (len(shape) == 3 and family in {"matrix", "grouped_moe", "mx_quant_matrix"}) else EMPTY_SLOT
    node = LogicalOpNode(
        family, family, 0, phase, (tensor,), (tensor,), (), (), family,
        logical_attrs=LogicalOpAttributes(matrix_geometry=mat_geo), **declarations,
    )
    return build_kernel_spec(node, graph or base_graph, abi, (), feature_plan=Slot.of(feature_plan) if feature_plan is not None else EMPTY_SLOT)


def test_launch_environment_controls_collectives_and_memory():
    case = _case(tp=2)
    env_decl = replace(
        case.runtime.environment_declaration,
        expansion_mode="HOST",
        hccl_buffsize_mib=31,
        configured_hccl_buffsize_mib=Slot.of(31),
        hccl_buffsize_ep_mib=Slot.of(47),
        hccl_algorithms=Slot.of("AllReduce:ring"),
        hccl_algo_overrides=(("AllReduce", "ring"),),
        task_queue_level=1,
        allocator_settings="expandable_segments:False,max_split_size_mb:128",
    )
    case = replace(case, runtime=replace(case.runtime, environment=Slot.of(env_decl)))
    spine, env, _, plan, _ = _compile(case)
    runtime = env.hardware.runtime_env.value
    assert (runtime.hccl_op_expansion_mode, runtime.hccl_op_expansion_origin, runtime.task_queue_level) == (
        "HOST", "env_explicit", 1,
    )
    assert runtime.effective_buffsize_bytes("ep") == 47 * 1024**2
    assert runtime.allocator_conf.max_split_size_mb.value == 128
    assert runtime.allocator_conf.expandable_segments is False
    modes = {op.abi_binding.hccl_expansion_mode.value for _, ops in plan.kernels_by_rank for op in ops if op.hccl_group.present}
    assert modes == {"HOST"}
    assert {op.spec.algorithm for _, ops in plan.kernels_by_rank for op in ops if op.family == "allreduce"} == {"ring"}
    assert spine.evaluate(plan, "model").memory.comm_buffer_bytes == 2 * 31 * 1024**2


def test_varlen_conv_and_compact_recover_verify(compiled):
    _, env, graph, _, _ = compiled
    conv = _spec(compiled, "causal_conv", (11, 128), phase="prefill", execution=OpExecutionContract(
        attention=OpAttentionContract(sequence_tokens=(8, 3)),
    ))
    assert conv.causal_conv.value.seq_lengths == conv.lengths == (8, 3)
    graph = replace(graph, speculative=SpeculativeContract("mtp", 2, 1.0))
    features = replace(env.feature_plan, speculative=replace(
        env.feature_plan.speculative, method="mtp", num_speculative_tokens=2, recover_ssm_enabled=True,
    ))
    verify = _spec(compiled, "recurrent_scan", (3, 8, 64), graph=graph, feature_plan=features,
                   execution=OpExecutionContract(
                       attention=OpAttentionContract(heads=Slot.of(8)),
                       recurrent=OpRecurrentContract(operation=Slot.of("verify_compact_record"),
                                                     recover_ssm=Slot.of(True), dk=Slot.of(64), dv=Slot.of(128)),
                       kernels=Slot.of(KernelExecutionDeclarations(key_heads=Slot.of(2))),
                   ))
    assert verify.variant == "recover_ssm_verify"
    assert verify.speculative.value.recover_ssm_enabled
    gdn = verify.gdn.value
    assert (gdn.hq, gdn.hk, gdn.hv, gdn.dk, gdn.dv) == (2, 2, 8, 64, 128)


def test_alltoallv_preserves_direction_with_identical_rank_totals(compiled):
    forward = ((0, 32, 0, 0), (0, 0, 32, 0), (0, 0, 0, 32), (32, 0, 0, 0))
    specs = tuple(_spec(
        compiled, "alltoallv", (4, 16), link_bytes=128,
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), peer_traffic=Slot.of(PeerTraffic(
            rows=tuple(PeerTrafficRow(rank, row) for rank, row in enumerate(forward)),
            model=Slot.of("matrix"), direction=direction,
        ))),
        execution=OpExecutionContract(transport=Slot.of(TransportExecutionDeclaration(
            collective=Slot.of(CollectiveExecutionDeclaration(
                send_split_sizes=Slot.of((32,) * 4), recv_split_sizes=Slot.of((32,) * 4),
            )),
        ))),
    ) for direction in ("forward", "transpose"))
    assert specs[0].payload_matrix_bytes == forward
    assert specs[1].payload_matrix_bytes == tuple(zip(*forward, strict=True))
    assert specs[0].payload_bytes == specs[1].payload_bytes == 128
    assert specs[0].send_counts == specs[1].recv_counts == (32,) * 4
    assert specs[0] != specs[1]


def test_group_lists_and_int8_scale_packing_are_part_of_matrix_identity(compiled):
    grouped = tuple(_spec(compiled, "grouped_moe", (96, 64, 128), execution=OpExecutionContract(
                        matrix=Slot.of(MatrixExecutionDeclaration(group_list_values=Slot.of(offsets))),
                    ))
                    for offsets in ((0, 96), (24, 96)))
    assert tuple(spec.grouped.value.group_list for spec in grouped) == ((0, 96), (24, 96))
    assert tuple(spec.grouped.value.group_rows for spec in grouped) == ((0, 96), (24, 72))
    matrix = tuple(
        _spec(
            compiled, "matrix", (96, 64, 128),
            quant=OpQuantContract(
                linear_method=Slot.of("w8a8"),
                input_format=Slot.of(DTypeCode.BF16),
                input_dtype=Slot.of(DTypeCode.BF16),
                weight_format=Slot.of(DTypeCode.INT8),
                weight_dtype=Slot.of(DTypeCode.INT8),
                weight_scale_format=Slot.of(DTypeCode.FP32),
                scale_granularity=Slot.of(op_enums.parse_scale_granularity(mode)),
            ),
        )
        for mode in ("per_channel", "per_token")
    )
    assert tuple(spec.activation_scale_pack for spec in matrix) == ("per_channel", "per_token")
    assert matrix[0].weight_scale_format == matrix[1].weight_scale_format == "fp32"
    assert matrix[0] != matrix[1]


def test_paged_mla_and_sharedkv_preserve_physical_cache_geometry(compiled):
    paged = tuple(_spec(
        compiled, "paged_mla", (1, 8, 8, 576),
        execution=OpExecutionContract(attention=OpAttentionContract(attention_contract=Slot.of(
            NativeAttentionContract(SymbolName("PagedMLA"), AttentionKernelSpec(
                variant="paged_mla", paged=Slot.of(PagedAttentionParams(
                    page_size=8, selected_tokens=Slot.of(8), bank_page_map=(pages,),
                    page_touches=(len(pages),), page_counts=(len(pages),),
                )),
            )),
        ))),
    ) for pages in ((0,), tuple(range(8))))
    assert tuple(spec.paged.value.selected_tokens.value for spec in paged) == (8, 8)
    assert tuple(spec.paged.value.page_touches for spec in paged) == ((1,), (8,))
    assert paged[1].paged.value.bank_page_map == (tuple(range(8)),)
    assert paged[0].paged != paged[1].paged
    shared = _spec(compiled, "sharedkv", (1, 32, 8, 512), execution=OpExecutionContract(
        attention=OpAttentionContract(attention_contract=Slot.of(NativeAttentionContract(
            SymbolName("SharedKV"), AttentionKernelSpec(
                variant="sharedkv", sharedkv=Slot.of(SharedKvParams(0, 32, 1, cmp_ratio=4.5)),
            ),
        ))),
    ))
    assert shared.sharedkv.value.cmp_ratio == 4.5


def _rewritten_graph(case, request, **options):
    spine = CanonicalOriginSpine(parse_case(case), **options)
    env = spine.resolve_environment(request)
    source = spine.resolve_invocation(request, environment=env)
    graph = source.logical_graph
    rewritten = spine._prediction.rewrite.rewrite_step_graphs_logical(
        source.base, dict(graph.nodes_by_rank), resource_fusion=False,
        request_views=source.request_views,
    )
    return env, graph, rewritten


def test_diffusion_feature_config_controls_graph_and_leaf():
    case = compose_case("hunyuan-video-dit", "Ascend950DT_9582", runtime_stack="diffusion-native", admission_mode=_PROBE, tp=1, layers=1, num_devices=1)
    features = DiffusionFeatureConfig(infer_steps=3, sparse_attention_op="block_sparse",
                                      sparse_attention_block_size=16, sparse_attention_keep_blocks=2)
    request = StepRequest("denoise_step", admission_mode=_PROBE, tokens=32, scope="model")
    spine = CanonicalOriginSpine(
        parse_case(case), feature_options=Slot.of(FeatureRequestOptions(diffusion=Override.of(features))),
    )
    source = spine.resolve_invocation(request, environment=spine.resolve_environment(request))
    logical = source.logical_graph
    plan = spine.compile_invocation(source.program, source).physical_plan
    from mindie_agent.sim.frontend.diffusion import plan_denoiser_schedule
    from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
    from mindie_agent.sim.resolve.deployment import Deployment

    base = source.base
    step = case_request_to_resolved_step(base.case, base.request.step.value)
    schedule = plan_denoiser_schedule(step, Deployment(base.scenario_contract.value, base.case.runtime))
    assert schedule.computed_steps == (0, 1, 2)
    assert schedule.sparse_keep_blocks == 2
    op, = (op for _, nodes in logical.nodes_by_rank for op in nodes
           if op.execution.kernels.present and op.execution.kernels.value.block_shape.present)
    attention, = (k.spec for _, kernels in plan.kernels_by_rank for k in kernels if k.occurrence_key[-1] == op.op_id)
    assert attention.features.value == features
    assert attention.variant == "block_sparse"
    assert (attention.sparse_attn.value.block_q, attention.sparse_attn.value.active_block_count) == (16, 36)


@pytest.mark.parametrize("sequences", (1, 2))
@pytest.mark.parametrize(("pin", "sharded", "scan"), [
    ("rc1", False, 4097), ("rc1", True, 4097),
    ("nightly", False, 4097), ("nightly", True, 2049),
])
def test_deepseek_dcp_decode_lowers_indexer_geometry(sequences, pin, sharded, scan, compiled):
    env, graph, rewritten = _rewritten_graph(_case("deepseek-v3.2", tp=2, dcp=2, stack_pin=pin, sfa_dcp_sharded_indexer=sharded),
                                            StepRequest("decode", admission_mode=_PROBE, context=4096, scope="model", sequences=sequences))
    abi = compiled[3].kernels_by_rank[0][1][0].abi_binding
    op, = (op for _, nodes in rewritten.executable_nodes for op in nodes if op.semantic_kind == "indexer")
    requests = next(iter(rewritten.request_views.values()))
    indexer = build_kernel_spec(op, graph, abi, (), requests=requests, feature_plan=Slot.of(env.feature_plan))
    merges = [
        node.execution.kernels.value.dcp_lse_merge.value
        for _, nodes in graph.nodes_by_rank for node in nodes
        if node.execution.kernels.present and node.execution.kernels.value.dcp_lse_merge.present
    ]
    assert len(merges) == 1
    assert (merges[0].partitions, merges[0].heads) == (2, 64)
    nodes = dict(graph.nodes_by_rank)[0]
    attention, = (n for n in nodes if n.semantic_kind == "mla")
    assert [p.shape for p in attention.logical_outputs] == [(sequences, 128, 512), (sequences, 128), (sequences, 128)]
    pack, = (n for n in nodes if n.execution.lowering.native_kind.present
             and n.execution.lowering.native_kind.value.value in {"_pack_t1_peer", "_pack_token_peer"})
    assert pack.input_producers == (
        (0, attention.op_id, "output"), (1, attention.op_id, "softmax_max"), (2, attention.op_id, "softmax_sum"),
    )
    assert pack.logical_outputs[0].shape == (2, sequences * 64 * (512 // 2 + 1))
    assert (indexer.scanned_rows, indexer.index_heads, indexer.index_dim, indexer.topk_items) == (scan, 64, 128, 2048)
    assert indexer.fused_topk
    assert indexer.request_spans == ((1, 4097),) * sequences


def test_symmetric_buffer_billed_once_per_group_rank(compiled):
    spine, env, graph, base_plan, step = compiled
    kernel = next(op for _, ops in base_plan.kernels_by_rank for op in ops if op.family == "allreduce")
    nodes = next(nodes for _, nodes in step.logical_nodes)
    base = next(op for op in nodes if op.op_id == kernel.occurrence_key[-1])
    buffers = (
        ("mc2_protocol", "mc2_dispatch", 4096),
        ("mc2_protocol", "mc2_dispatch", 8192),
        ("grouped_gemm", "megamoe_fused", 8192),
    )
    kernels = []
    for family, variant, buffer_bytes in buffers:
        execution = base.execution
        op = replace(base, semantic_kind=family, execution=replace(
            execution,
            moe=OpMoeContract(megamoe_geometry=Slot.of(FusedExpertTransportGeometry()) if variant == "megamoe_fused" else EMPTY_SLOT),
            transport=Slot.of(TransportExecutionDeclaration(moe_dispatch=Slot.of(MoeDispatchKernelSpec(
                variant=variant, symmetric_recv_buffer_bytes=buffer_bytes, tokens=1, hidden_size=512,
            )))),
        ))
        if variant == "megamoe_fused":
            with pytest.raises(ModelingError, match="^megamoe_compute_abi_required:"):
                build_kernel_spec(op, graph, kernel.abi_binding, (), Slot.of(step.case.runtime),
                             feature_plan=Slot.of(env.feature_plan), comm_group=kernel.hccl_group)
            spec = replace(op.execution.transport.value.moe_dispatch.value, stage="fused_dispatch_ffn_combine")
            family = "megamoe"
        else:
            spec = build_kernel_spec(op, graph, kernel.abi_binding, (), Slot.of(step.case.runtime),
                                feature_plan=Slot.of(env.feature_plan), comm_group=kernel.hccl_group)
        kernels.append(replace(kernel, family=family, spec=spec))
    persistent = symmetric_receive_buffers({kernel.occurrence_key[2]: kernels})
    assert tuple((buf.rank, buf.layout.physical_bytes) for buf in persistent) == ((0, 8192), (1, 8192))
    assert "megamoe_fused" in {op.spec.variant for op in kernels if op.spec.kind == "moe_dispatch"}
    plan = replace(base_plan, persistent_buffers=persistent)
    result = project_memory_capacity(CanonicalOriginSpine.Memory(step.case).resident_memory_ledger(graph, plan, base_plan.request_views))
    baseline = project_memory_capacity(CanonicalOriginSpine.Memory(step.case).resident_memory_ledger(graph, base_plan, base_plan.request_views))
    assert all(die.persistent_buffers.megamoe_symbuf_bytes == 8192 for die in result.ledger.value.dies)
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
                                    lineage, op.stream_overlap.value, stages=(LeafStageSpec("vector", work),))


def test_canonical_registry_rejects_unregistered_occurrences_before_lowering():
    _, _, _, plan, _ = _compile(_case(tp=2))
    embedding = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "embedding")
    default_registry = DefaultLeafFamilyRegistry()
    registry = DefaultLeafFamilyRegistry((default_registry.lookup(leaf_occurrence(embedding, default_registry)),))

    def unexpected_lower(op, hw):
        pytest.fail(f"admission must complete before lowering {op.occurrence_key}")

    with pytest.raises(ModelingError, match="leaf_implementation_unregistered.*embedding_allreduce.*allreduce"):
        evaluate_plan(plan, "model", registry=registry, lower=unexpected_lower)


def test_embedding_without_a_sealed_abi_fails_closed():
    case = compose_case("qwen3-32b", "Ascend950DT_9581", admission_mode=_PROBE, tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(parse_case(case))
    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    env = spine.resolve_environment(request)
    env = replace(env, abi_snapshot=replace(env.abi_snapshot, available_symbols=frozenset()))
    invocation = spine.resolve_invocation(request, environment=env)
    with pytest.raises(
        UnmodeledCapabilityError,
        match="executable_abi_unavailable:embedding:embedding:.*symbol_unavailable:aclnnEmbedding",
    ):
        spine.compile_physical_plan(invocation.program, invocation)


def test_collective_and_native_mla_bind_to_registered_owners(compiled):
    spine, _, _, plan, _ = compiled
    collective = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "allreduce")
    prolog = _spec(compiled, "native_fusion", (2, 8, 576), execution=OpExecutionContract(
        attention=OpAttentionContract(attention_contract=Slot.of(NativeAttentionContract(
            SymbolName("aclnnMlaPrologV3WeightNz"), AttentionKernelSpec(
                variant="mla_prolog", query_tokens=2, num_q_heads=8,
                prolog=Slot.of(MlaPrologParams(7168, 1536, 512, 128, 64, weight_quant_mode=2)),
            ),
        ))),
    ))
    assert (prolog.variant, prolog.query_tokens, prolog.prolog.value.hidden_size) == ("mla_prolog", 2, 7168)
    storage = replace(collective, family="native_fusion", spec=prolog,
                      abi_binding=replace(collective.abi_binding, implementation_id="ascend_mla_prolog_v3", aclnn_symbol="aclnnMlaPrologV3WeightNz"))
    registry = DefaultLeafFamilyRegistry((
        LeafKernelDescriptor("collectives", frozenset({"collective"}),
                             frozenset({collective.abi_binding.implementation_id}), _Leaf()),
        LeafKernelDescriptor("mla_prolog", frozenset({"attention"}), frozenset({"ascend_mla_prolog_v3"}), _Leaf()),
    ))
    assert spine.lower_kernel(collective, plan.hardware_env, Slot.of(registry)).source.family == "collectives"
    assert spine.lower_kernel(storage, plan.hardware_env, Slot.of(registry)).source.family == "mla_prolog"


@pytest.mark.parametrize(("mode", "host_work", "bubble", "replays", "updates"), (
    ("eager", 4, 7, 0, 0), ("aclgraph_full", 1, 0.75, 1, 2), ("aclgraph_piecewise", 1, 0.75, 1, 2),
))
def test_typed_replay_overlaps_host_dispatch_and_batches_graph_launches(compiled, mode, host_work, bubble, replays, updates):
    _, _, _, plan, _ = compiled
    rank, base = plan.kernels_by_rank[0]
    vector, = (op for op in base if op.occurrence_key[-1] == "s0.l0.norm1")
    ops = tuple(replace(vector, occurrence_key=(0, 0, rank, f"v{i}"), capture_mode=mode, data_deps=(),
                        control_deps=(), stream_overlap=Slot.of(StreamOverlapContract(0, "compute_main"))) for i in range(2))
    envelope = DispatchEnvelopeSpec(40, 20, False, 0.001, 0, 0, 0, 0, 0, 0, 0,
                                    host_submit_ms=0.003, host_submit_burst_ms=0.001,
                                    aiv_first_issue_ms=0.002, npugraph_issue_ms=0.0005,
                                    graph_task_update_ms=0.00025)
    # This synthetic leaf sizes work at the nominal vector rate for a 5 µs service time.
    hw = replace(plan.hardware_env, rate_overlay=Slot(),
                 primitive_binding=replace(plan.hardware_env.primitive_binding, dispatch_envelope=Slot.of(envelope)))
    registry = DefaultLeafFamilyRegistry((LeafKernelDescriptor(
        "vector", frozenset({"vector_norm"}), frozenset({"torch_npu.npu_rms_norm"}), _Leaf(),
    ),))
    spine = CanonicalOriginSpine(parse_case(_case(tp=2)), leaf_registry=Slot.of(registry))
    probe_plan = seal_kernel_probe(replace(plan, hardware_env=hw, kernels_by_rank=((rank, ops),),
                                          replay_context=EMPTY_SLOT))
    replay = build_typed_replay(probe_plan, ops, spine.lower_kernel)
    assert replay.host_dispatch_work_us == pytest.approx(host_work)
    assert replay.exposed_host_bubble_us == pytest.approx(bubble)
    assert replay.duration_us == pytest.approx(10 + bubble)
    assert replay.capture.graph_replay_count == replays
    assert replay.capture.mutable_task_updates == updates
    assert replay.capture.graph_task_update_us == pytest.approx(updates * .25)


def test_replay_moves_reused_versioned_port_reads_from_hbm_to_l2(compiled):
    _, _, _, plan, _ = compiled
    rank, base = plan.kernels_by_rank[0]
    vector = next(op for op in base if op.family == "rmsnorm")
    width = 1024
    port = TensorPortContract("x", "ND", DTypeCode.UINT8, (width,), (width,), width, width,
                              producer_op_id="analysis_input", producer_port_name="output")
    ops = tuple(replace(vector, occurrence_key=(0, 0, rank, f"reader{i}"), data_deps=(), control_deps=(),
                        spec=VectorNormKernelSpec(variant="tensor_move", rows=1, width=width),
                        input_ports=(port,),
                        stream_overlap=Slot.of(StreamOverlapContract(0, "compute_main"))) for i in range(2))

    def lower(op, hw):
        source = _Leaf().build_program(op, hw)
        access = DirectionalHbmAccess(rank, "read", width, width, 0, width, hw.microarch.value.l2_sector_bytes,
                                      width, "mte2_aiv")
        source = replace(source, total_work=ResourceWorkTerms(hbm_read_bytes=width),
                         stages=(LeafStageSpec("read", hbm_accesses=(access,), stage_role=StageRole.DMA_READ),),
                         memory_delta=MemoryFootprintDelta(hbm_read_bytes=width, l2_miss_bytes=width))
        return lower_leaf_program(source, hw)

    plan = replace(plan, kernels_by_rank=((rank, ops),))
    hw = resolve_hardware_env("Ascend910_9382")
    replay = build_typed_replay(replace(plan, hardware_env=hw), ops, lower)
    cold, warm = replay.kernels
    assert (cold.hbm_read_bytes, cold.l2_hit_bytes, cold.l2_miss_bytes.value) == (width, 0, width)
    assert (warm.hbm_read_bytes, warm.l2_hit_bytes, warm.l2_miss_bytes.value) == (0, width, 0)
    arch = hw.microarch.value
    arch = replace(
        arch,
        pipe_rate_entries=tuple(entry for entry in arch.pipe_rate_entries if entry.pipe.value != "l2"),
        pipe_rate_scope_entries=tuple(entry for entry in arch.pipe_rate_scope_entries if entry.pipe.value != "l2"),
    )
    disabled = replace(hw, microarch=Slot.of(arch), rate_overlay=Slot(), primitive_binding=replace(hw.primitive_binding, mode="disabled"))
    with pytest.raises(ModelingError, match="l2_service_rate_required.*reader1"):
        build_typed_replay(replace(plan, hardware_env=disabled), ops, lower)


def test_consumer_waits_for_native_cohort_publication(compiled, monkeypatch):
    _, _, _, plan, _ = compiled
    original = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "rmsnorm")
    signal = StreamEventHandle("peer-published", "peer0", 0, "compute_main")
    wait = StreamWaitHandle(signal.event_id, 1, "compute_main")

    def occurrence(replica, rank, name, stream, overlap):
        return replace(original, occurrence_key=(replica, 0, rank, name), capture_mode="eager",
                       data_deps=(), control_deps=(), stream_id=stream, stream_overlap=Slot.of(overlap))

    peer0 = occurrence(0, 0, "peer0", 0, StreamOverlapContract(0, "compute_main", signal_events=(signal,)))
    peer1 = occurrence(1, 1, "peer1", 0, StreamOverlapContract(0, "compute_main"))
    consumer = occurrence(0, 0, "consumer", 1, StreamOverlapContract(1, "compute_main", wait_events=(wait,)))
    plan = replace(plan, kernels_by_rank=((0, (peer0, consumer)), (1, (peer1,))))

    def lower(op, hw):
        source = _Leaf().build_program(op, hw)
        leaf = lower_leaf_program(source, hw)
        if op.occurrence_key[-1].startswith("peer"):
            protocol = NativePeerProtocolSpec("hccl_collective", (0, 1), op.occurrence_key[2], 64, 1)
            source = replace(source, execution_kind="native_peer", native_peer=Slot.of(protocol))
            return lower_leaf_program(source, hw, bind_native_peer=lambda _source, _hw: NativeProgram(leaf.program, ()))
        return leaf

    def launch(engine, members, **kwargs):
        assert len(members) == 2
        dependencies = tuple(member["ready"] for member in members)
        return {"parents": {
            member["name"]: engine.submit(member["name"], after=dependencies, latency=0.01) for member in members
        }}

    monkeypatch.setattr("mindie_agent.sim.hub.evaluator.launch_native_cohort", launch)
    replay = build_typed_replay(plan, (peer0, consumer, peer1), lower)
    producer, downstream, remote = replay.kernels
    assert producer.duration_us >= 10
    assert remote.duration_us >= 10
    assert downstream.start_us >= producer.start_us + producer.duration_us
    edge, = replay.stream_sync_edges
    assert (edge.src_occurrence_key, edge.dst_occurrence_key) == (producer.occurrence_key, downstream.occurrence_key)
    assert edge.src_ts_ns == producer.end_ns <= edge.dst_ts_ns
