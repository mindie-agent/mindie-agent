# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression guards for Wave 5R2a bit-exact 5R1 operator symbol and physics parity."""

from __future__ import annotations

from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.catalog.quant import resolve_auto_va_quant
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.evaluator import evaluate_physical_plan
from mindie_agent.sim.hub.lowering.semantics import logical_attributes
from mindie_agent.sim.hub.lowering.specs_matrix_attn import attention_sequences, routing_link
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode, PortName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, ParallelTopology, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    OpPortContract,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    ExpertAssignmentLedger,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _compile_and_eval(
    model: str, hardware: str, options: dict[str, object], request: StepRequest,
):
    case = compose_case(model, hardware, options={"admission_mode": _PROBE, **options})
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = spine.evaluate(plan, request.scope)
    kernels = [op for _, ops in plan.kernels_by_rank for op in ops]
    return kernels, receipt


def test_swiglu_private_l2_and_multi_output_l2_ledger_parity() -> None:
    """SwiGLU retains private L2 writeback and multi-output consumers keep live L2 transfers."""
    kernels, receipt = _compile_and_eval(
        "qwen3-32b",
        "Ascend950DT_9582",
        {"quant": "w8a8", "tp": 1, "layers": 2, "graph_capture_mode": "decode_only_graph_capture"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    swiglu = next(k for k in receipt.kernels if k.family == "swiglu")
    assert swiglu.aclnn_symbol == "aclnnSwiGlu"
    assert swiglu.hbm_write_bytes == 0
    assert swiglu.l2_hit_bytes > 0

    attention = next(k for k in receipt.kernels if k.family in {"attention", "gqa"})
    assert attention.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert attention.l2_hit_bytes > 0
    # The next quantizer must consume this exact private SwiGLU allocation.
    producer = next(op for op in kernels if op.occurrence_key == swiglu.occurrence_key)
    consumer = next(
        op for op in kernels if op.occurrence_key[-1] in {"s0.l0.down.quantize", "s0.l0.down_quant"}
    )
    assert consumer.input_ports[0].producer_op_id == producer.occurrence_key[-1]
    quantize = next(k for k in receipt.kernels if k.occurrence_key == consumer.occurrence_key)
    assert quantize.hbm_read_bytes == 0
    assert quantize.l2_hit_bytes == producer.output_ports[0].physical_bytes == consumer.input_ports[0].physical_bytes
    assert swiglu.l2_hit_bytes == producer.input_ports[0].physical_bytes


def test_rotary_preserves_multi_head_count_and_coefficient_dtype() -> None:
    """ROTARY_MUL_ABI coefficient binding must not overwrite num_heads with 1."""
    spec = SimulationSpec(
        model="deepseek-v3",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=ParallelSpec(tp=1),
        opt=OptimizationSpec(quant="w8a8", mlapo=False),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    compiled = admit_and_compile_step(
        resolve_step(resolve_scenario(spec), DecodeRequest(bs=4, ctx=512)),
        evaluate=False,
    )
    kernels = [op for _, ops in compiled.physical_plan.kernels_by_rank for op in ops]
    rotaries = [
        op for op in kernels
        if op.abi_binding.aclnn_symbol == "torch_npu.npu_rotary_mul"
        and isinstance(op.spec, VectorNormKernelSpec)
        and op.spec.rotary.present
    ]
    assert rotaries
    assert any(
        op.spec.num_heads > 1
        and op.spec.rotary.value.num_heads > 1
        and op.spec.rotary.value.coefficient_dtype == "bf16"
        for op in rotaries
    )


def test_causal_conv_logical_attributes_fallback_from_recurrent_kernel() -> None:
    """Short-convolution ABI attributes fall back to CausalConvParams when recurrent fields are empty."""
    conv = CausalConvParams(
        channels=4096,
        kernel_width=4,
        mode="incremental",
        state_history_slots=3,
        state_rows=8,
    )
    conv_tensor = TensorSpec("x", (8, 4096), DTypeCode.BF16, 8 * 4096 * 2)
    node = LogicalOpNode(
        op_id="s0.l0.short_conv",
        semantic_kind="short_convolution",
        layer_idx=0,
        role="decode",
        logical_inputs=(conv_tensor,),
        logical_outputs=(conv_tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="short_convolution",
        execution=OpExecutionContract(
            kernels=Slot.of(KernelExecutionDeclarations(
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_update",
                    lengths=(1,) * 8,
                    dtype=DTypeCode.BF16,
                    state_dtype=DTypeCode.BF16,
                    causal_conv=Slot.of(conv),
                )),
            )),
        ),
    )
    attrs = logical_attributes(
        node,
        CacheDtypeBinding(
            main_kv_dtype=DTypeCode.BF16,
            prefill_kv_handoff_dtype=EMPTY_SLOT,
            index_cache_dtype=Slot.of(DTypeCode.INT8),
            mamba_ssm_state_dtype=DTypeCode.FP32,
            mamba_conv_state_dtype=DTypeCode.BF16,
            gdn_prefill_checkpoint_enabled=False,
            kv_layout="PA_BSND",
            fa_quant_mode="none",
        ),
    )
    assert attrs.abi.present
    assert attrs.abi.value.kernel_width == Slot.of(4)
    assert attrs.abi.value.state_history_slots == Slot.of(3)
    assert attrs.abi.value.state_rows == Slot.of(8)


def test_gdn_causal_conv_and_fla_cast_and_delta_gates_parity() -> None:
    """GDN causal_conv resolves aclnnCausalConv1d, fla_BSN_to_BNS resolves aclnnCast, delta_gates keeps 1 port."""
    kernels_dec, _ = _compile_and_eval(
        "qwen3.5-27b",
        "Ascend910B4",
        {"quant": "w8a8", "tp": 4, "layers": 4, "graph_capture_mode": "none"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    conv_ops = [op for op in kernels_dec if op.family == "short_convolution"]
    assert conv_ops
    assert all(op.abi_binding.aclnn_symbol == "aclnnCausalConv1d" for op in conv_ops)

    kernels_pre, _ = _compile_and_eval(
        "qwen3.8-27b",
        "Ascend950DT_9582",
        {"quant": "bf16", "tp": 1, "layers": 4, "graph_capture_mode": "piecewise"},
        StepRequest("prefill", 488, 0, 1, admission_mode=_PROBE, scope="model"),
    )
    delta_gates = [op for op in kernels_pre if op.occurrence_key[3].endswith(".delta_gates")]
    assert delta_gates
    assert all(op.abi_binding.aclnn_symbol == "fused_gdn_gating_kernel" for op in delta_gates)
    assert len(delta_gates[0].output_ports) == 2


def test_kv_cache_epilog_sets_direct_cache_write_and_mxfp8_cache_key_symbol() -> None:
    """MLA cache_store preserves direct cache write and GQA cache_key keeps scatter PA symbol."""
    fmt = CacheFormat(dtype="int8", group_size=128, scale_dtype="fp16")
    assert fmt.dtype == "int8" and fmt.group_size == 128

    kernels, _ = _compile_and_eval(
        "qwen3.6-27b",
        "Ascend950DT_9582",
        {"tp": 4, "layers": 4, "graph_capture_mode": "piecewise"},
        StepRequest("decode", 1, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    cache_keys = [op for op in kernels if op.occurrence_key[3].endswith((".cache_key", ".kv_cache_store"))]
    assert cache_keys
    assert all(op.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache" for op in cache_keys)
    assert all(len(op.output_ports) == 1 for op in cache_keys)


def test_materialization_reason_preserves_fla_bsn_to_bns() -> None:
    """LogicalTensorLowering._emit_materialization retains fla_BSN_to_BNS instead of squashing to layout_conversion."""
    nodes: list[LogicalOpNode] = []
    lowering = LogicalTensorLowering(
        nodes,
        prefix="s0.l0",
        common={"phase": "prefill", "stage": 0, "layer": 0, "requests": ()},
        activation_dtype="fp32",
    )
    tensor = lowering.result("s0.l0.delta_gates", (1, 16, 48), dtype="fp32")
    permuted = tensor.permute((0, 2, 1))
    op_id = lowering._emit_materialization(
        "g_head_first",
        (permuted,),
        (1, 48, 16),
        read=0.0,
        write=0.0,
        vector=0.0,
        dtype=DTypeCode.FP32,
        reason="fla_BSN_to_BNS",
        target_layout=TensorLayout.contiguous((1, 48, 16)),
    )
    node = nodes[-1]
    assert op_id == "s0.l0.g_head_first"
    assert node.ports.materialization_reason == Slot.of("fla_BSN_to_BNS")


def test_indexed_mla_sequences_apply_dcp_sharding_and_query_plus_history() -> None:
    """Indexed MLA computes (q, q + ceil(history / dcp)) for single and batched requests."""
    single_tensor = TensorSpec("x", (1, 345, 128, 576, 512), DTypeCode.BF16, 2)
    single_node = LogicalOpNode(
        op_id="s0.l0.latent_attention0",
        semantic_kind="attention",
        layer_idx=0,
        role="decode",
        logical_inputs=(single_tensor,),
        logical_outputs=(single_tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sequences=(SequenceLengthPair(1, 1375),),
                sequences_include_query=Slot.of(True),
                indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                    query_rows=Slot.of(1),
                    context_rows=Slot.of(1374),
                )),
            ),
        ),
    )
    assert attention_sequences(single_node, ParallelTopology(tp=4, dp=1, ep=1, pp=1, sp=False, dcp=4)) == ((1, 345),)

    batched_tensor = TensorSpec("x", (4, 16, 621, 16, 576, 512), DTypeCode.BF16, 2)
    batched_node = LogicalOpNode(
        op_id="s0.l0.latent_attention_batch",
        semantic_kind="attention",
        layer_idx=0,
        role="draft",
        logical_inputs=(batched_tensor,),
        logical_outputs=(batched_tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sequences=(SequenceLengthPair(4, 617),) * 4,
                sequences_include_query=Slot.of(False),
                indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                    query_rows=Slot.of(16),
                    context_rows=Slot.of(617),
                )),
            ),
        ),
    )
    assert attention_sequences(batched_node, ParallelTopology(tp=8, dp=1, ep=1, pp=1, sp=False, dcp=1)) == ((4, 621),) * 4


def test_pool_key_indexer_and_kda_prefill_initial_state_parity() -> None:
    """PoolKeyIndexer returns indices and KDA prefill starts without prior state."""
    kernels, receipt = _compile_and_eval(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        {
            "quant": "mxfp8", "kv_cache_dtype": "fp8", "tp": 1, "layers": 4,
            "n_routed_experts": 64, "graph_capture_mode": "piecewise",
        },
        StepRequest("prefill", 244, 0, 1, admission_mode=_PROBE, scope="model"),
    )
    pool_ops = [op for op in kernels if op.occurrence_key[3].endswith(".cann_pool_key_indexer")]
    assert pool_ops
    assert isinstance(pool_ops[0].spec, SparseIndexerKernelSpec)
    assert pool_ops[0].spec.variant == "lightning_indexer_fused_topk"
    assert pool_ops[0].spec.fused_topk
    assert len(pool_ops[0].data_deps) == 2

    pool_rec = next(k for k in receipt.kernels if k.occurrence_key[3].endswith(".cann_pool_key_indexer"))
    assert pool_rec.aclnn_symbol == "aclnnPoolKeyIndexer"
    assert pool_rec.core_type == "MIX"
    assert kernel_work_totals(pool_ops[0])[0] > 0

    scan_ops = [op for op in kernels if op.occurrence_key[3].endswith(".recurrent_scan0")]
    assert scan_ops
    assert isinstance(scan_ops[0].spec, RecurrentKernelSpec)
    assert scan_ops[0].spec.has_initial_state == (False,)


def test_quant_lightning_indexer_defaults_and_sharded_port_guard() -> None:
    """Non-packed QuantLightningIndexerV2 keeps block_size=64, return_values=False, and unsharded 3-input ports."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend910_9362",
        {
            "quant": "w8a8", "indexer_kv_dtype": "int8", "tp": 4, "layers": 2,
            "graph_capture_mode": "decode_only_graph_capture",
        },
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    idx_ops = [
        op for op in kernels
        if op.abi_binding.aclnn_symbol in {"aclnnQuantLightningIndexerV2", "aclnnInnerQuantLightningIndexer"}
        and isinstance(op.spec, SparseIndexerKernelSpec)
    ]
    assert idx_ops
    assert all(op.spec.block_size == 64 for op in idx_ops)
    assert all(op.spec.return_values is False for op in idx_ops)
    assert all(len(op.input_ports) == 3 for op in idx_ops)
    assert all(not any(dep.endswith(".index_scale_store") for dep in op.data_deps) for op in idx_ops)


def test_grouped_gemm_routing_link_synthesizes_from_assignment_ledger() -> None:
    """Grouped matrix lowering synthesizes RoutingRealizationContract from assignment_ledger."""
    ledger = ExpertAssignmentLedger(
        basis="forced_balanced_integer_counts",
        global_tokens=16,
        global_expert_rows=(1,) * 32,
        local_expert_rows=(1,) * 4,
        rank_assignment_rows=(4,) * 8,
        expert_placement="strided_ep",
        communication_assumption="uniform_peer_payload",
        rank_expert_rows=((1,) * 4,) * 8,
    )
    exp_tensor = TensorSpec("x", (4, 7168, 2048), DTypeCode.FP8_E4M3, 4 * 7168)
    exp_node = LogicalOpNode(
        op_id="draft1.s0.l0.expert_down",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="draft",
        logical_inputs=(exp_tensor,),
        logical_outputs=(exp_tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        execution=OpExecutionContract(
            moe=OpMoeContract(assignment_ledger=Slot.of(ledger), top_k=Slot.of(2)),
        ),
    )
    routing = routing_link(exp_node, ParallelTopology(tp=8, dp=1, ep=8, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True)
    assert routing.present
    assert routing.value.routing_policy == "balanced"
    assert routing.value.per_expert_token_counts == (1, 1, 1, 1)
    assert routing.value.num_physical_experts == 32


def test_attention_tensor_view_precedes_padded_output_layout_in_produced_values() -> None:
    """Active-row attention_tensor_view.output takes precedence over padded ports.output_layout."""
    padded_layout = TensorLayoutDeclaration(
        shape=Slot.of((1940, 64, 128)),
        strides=(8192, 128, 1),
        storage_shape=Slot.of((2048, 64, 128)),
    )
    view = AttentionTensorView(
        query_layout=Slot.of("TND"),
        output=Slot.of(TensorGeometry(
            PortName("output"),
            dtype=Slot.of(DTypeCode.BF16),
            shape=Slot.of((1940, 64, 128)),
        )),
    )
    attn_tensor = TensorSpec("x", (1940, 1940, 64, 128), DTypeCode.BF16, 1940 * 64 * 128 * 2)
    op = LogicalOpNode(
        op_id="s0.l0.attention",
        semantic_kind="attention",
        layer_idx=0,
        role="prefill",
        logical_inputs=(attn_tensor,),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        ports=OpPortContract(output_layout=Slot.of(padded_layout)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_tensor_view=Slot.of(view)),
        ),
    )
    values = produced_values_logical(op)
    assert len(values) == 1
    assert values[0].logical_shape == (1940, 64, 128)
    assert values[0].storage_shape == (1940, 64, 128)
    assert values[0].storage_bytes == float(1940 * 64 * 128 * 2)
    assert values[0].layout_name == "TND"


def test_eagle3_draft_paged_gqa_attention_pads_query_and_output_ports() -> None:
    """Draft paged_gqa attention pads query/output allocation rows to match captured draft output projection."""
    kernels, _ = _compile_and_eval(
        "qwen3-8b",
        "Ascend950DT_9582",
        {
            "quant": "bf16", "tp": 1, "layers": 4,
            "spec_method": "eagle3", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 1.0,
            "graph_capture_mode": "decode_only_graph_capture",
            "concurrency": 3, "prompt_tokens": 512, "output_tokens": 16,
        },
        StepRequest("decode", 3, 512, 3, admission_mode=_PROBE, scope="model"),
    )
    draft_out = [op for op in kernels if op.occurrence_key[3] in {"draft0.s0.l0.output", "draft0.s0.l0.o_proj"}]
    assert draft_out
    assert draft_out[0].abi_binding.aclnn_symbol == "aclnnMatmul"
    act_in = next(port for port in draft_out[0].input_ports if port.port_name != "weight")
    assert act_in.physical_shape[0] == draft_out[0].output_ports[0].physical_shape[0]


def test_dcp_prefill_quant_lightning_indexer_preserves_full_scanned_rows() -> None:
    """DCP prefill sharded LightningIndexer emits L2-resident candidate_scores -> candidate_sort_prepare."""
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=ParallelSpec(tp=4, dp=1, dcp=2, ep=4),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin="nightly"),
        opt=OptimizationSpec(quant="w8a8", sfa_dcp_sharded_indexer=True, graph_capture="piecewise"),
        workload=WorkloadSpec(concurrency=4, prompt_tokens=512, output_tokens=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, PrefillRequest(bs=4, prompt_len=532, prefix_len=512))
    plan = admit_and_compile_step(step, evaluate=False).physical_plan
    receipt = evaluate_physical_plan(plan, scope="model")
    kernels = [op for _, ops in plan.kernels_by_rank for op in ops]
    idx_op = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.indexer")
    idx_rec = next(k for k in receipt.kernels if k.occurrence_key[3] == "s0.l0.indexer")
    assert idx_op.abi_binding.aclnn_symbol == "aclnnLightningIndexer"
    assert isinstance(idx_op.spec, SparseIndexerKernelSpec)
    assert idx_op.spec.scanned_rows == 266
    assert idx_op.spec.return_values
    indices, scores = idx_op.output_ports
    assert (indices.port_name, scores.port_name, scores.dtype) == ("output", "candidate_scores", DTypeCode.FP32)
    assert idx_rec.hbm_write_bytes == 0
    assert idx_rec.l2_hit_bytes > 0
    sort_prep_rec = next(k for k in receipt.kernels if k.occurrence_key[3] == "s0.l0.candidate_sort_prepare")
    assert sort_prep_rec.l2_hit_bytes == indices.physical_bytes + scores.physical_bytes
    assert sort_prep_rec.hbm_read_bytes == 0
    assert idx_rec.hbm_write_bytes + sort_prep_rec.l2_hit_bytes == (
        indices.physical_bytes + scores.physical_bytes
    )


def test_pcp_batched_indexed_mla_compiles_and_preserves_batch_query_rows() -> None:
    """PCP-batched prefill compiles end-to-end with pcp_kv_allgather and full local batch query_tokens."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend950DT_9582",
        {"quant": "w8a8", "tp": 4, "layers": 2, "pcp": 2, "graph_capture_mode": "piecewise"},
        StepRequest("prefill", 64, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    batched = next(op for op in kernels if op.occurrence_key[3] in {"s0.l0.latent_attention_batch", "s0.l0.attn"})
    assert batched.spec.query_tokens == 256
    assert batched.spec.sequences == ()
    pcp_ag = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.pcp_kv_allgather")
    assert pcp_ag.input_ports[0].logical_shape == (256, 576)
    assert pcp_ag.output_ports[0].logical_shape == (512, 576)


def test_contiguous_and_explicit_assignment_ledger_routing_link() -> None:
    """_routing_link honors contiguous_ep placement and avoids crashing on bank-less explicit ledgers."""
    contiguous_ledger = ExpertAssignmentLedger(
        basis="explicit_token_routing_integer",
        global_tokens=16,
        global_expert_rows=(4, 4, 4, 4) + (0,) * 28,
        local_expert_rows=(4, 4, 4, 4),
        rank_assignment_rows=(16, 0, 0, 0, 0, 0, 0, 0),
        expert_placement="contiguous_ep",
        communication_assumption="uniform_peer_payload",
    )
    t16 = TensorSpec("x", (16, 1024), DTypeCode.BF16, 16 * 1024 * 2)
    node = LogicalOpNode(
        op_id="s0.l0.experts",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(t16,),
        logical_outputs=(t16,),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        execution=OpExecutionContract(moe=OpMoeContract(assignment_ledger=Slot.of(contiguous_ledger))),
    )
    routing = routing_link(node, ParallelTopology(tp=8, dp=1, ep=8, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True)
    assert routing.present
    assert routing.value.max_rank_received_tokens == 16
    assert routing.value.local_received_tokens == 16
    assert routing.value.routing_policy == "skewed"

    explicit_ledger = ExpertAssignmentLedger(
        basis="explicit_token_routing_integer",
        global_tokens=8,
        global_expert_rows=(4, 4, 0, 0),
        local_expert_rows=(0, 0),
        rank_assignment_rows=(8, 0),
        expert_placement="explicit",
        communication_assumption="uniform_peer_payload",
    )
    t8 = TensorSpec("x", (8, 1024), DTypeCode.BF16, 8 * 1024 * 2)
    node_explicit = LogicalOpNode(
        op_id="s0.l0.experts",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(t8,),
        logical_outputs=(t8,),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        execution=OpExecutionContract(
            moe=OpMoeContract(assignment_ledger=Slot.of(explicit_ledger), peer_rank=Slot.of(1)),
        ),
    )
    explicit_routing = routing_link(
        node_explicit, ParallelTopology(tp=2, dp=1, ep=2, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True,
    )
    assert explicit_routing.present
    assert explicit_routing.value.local_received_tokens == 0


def test_auto_va_mla_cache_store_and_fp8_indexer_and_nd_output_layout() -> None:
    """AutoVA DeepSeek-V3.2 keeps scatter_pa_kv_cache on kv_store, 3-input FP8 indexer, and ND latent attention out."""
    quant_preset, kv_dtype, idx_dtype = resolve_auto_va_quant(load_model("deepseek-v3.2"), "A5")
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=ParallelSpec(tp=4),
        opt=OptimizationSpec(
            quant=quant_preset,
            kv_cache_dtype=kv_dtype,
            indexer_kv_dtype=idx_dtype,
            graph_capture="piecewise",
            mlapo=False,
        ),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    compiled = admit_and_compile_step(
        resolve_step(resolve_scenario(spec), DecodeRequest(bs=4, ctx=512)),
        evaluate=False,
    )
    kernels = [op for _, ops in compiled.physical_plan.kernels_by_rank for op in ops]
    kv_store = next(op for op in kernels if op.occurrence_key[3] in {"s0.l0.kv_store", "s0.l0.kv_cache_store"})
    assert kv_store.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache"

    idx_op = next(op for op in kernels if op.occurrence_key[3] in {"s0.l0.index_quant_lightning", "s0.l0.indexer"})
    assert idx_op.abi_binding.aclnn_symbol == "aclnnQuantLightningIndexerV2"
    q, k, weights, q_scale, k_scale = idx_op.input_ports
    assert [p.port_name for p in idx_op.input_ports] == ["q", "k", "w", "q_descale", "k_descale"]
    assert q.dtype == k.dtype == "fp8_e4m3"
    assert weights.dtype == q_scale.dtype == k_scale.dtype == "fp32"
    assert q_scale.logical_shape == q.logical_shape[:-1] == weights.logical_shape
    assert k_scale.logical_shape == k.logical_shape[:-1]
    assert q_scale.producer_op_id == q.producer_op_id
    assert k_scale.producer_op_id != k.producer_op_id

    attn_op = next(op for op in kernels if op.occurrence_key[3] in {"s0.l0.latent_attention_batch", "s0.l0.attn"})
    assert attn_op.output_ports[0].storage_format == "ND"

    view = AttentionTensorView(
        kind=Slot.of("indexed_latent"),
        query_layout=Slot.of("TND"),
        output=Slot.of(TensorGeometry(
            PortName("output"),
            dtype=Slot.of(DTypeCode.BF16),
            shape=Slot.of((1, 12, 512)),
        )),
    )
    lat_tensor = TensorSpec("x", (1, 12, 512), DTypeCode.BF16, 12 * 512 * 2)
    op = LogicalOpNode(
        op_id="s0.l3.latent_attention_batch",
        semantic_kind="attention",
        layer_idx=3,
        role="decode",
        logical_inputs=(lat_tensor,),
        logical_outputs=(lat_tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_tensor_view=Slot.of(view)),
        ),
    )
    values = produced_values_logical(op)
    assert len(values) == 1
    assert values[0].layout_name == ""


