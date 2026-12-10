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

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.hub.lowering import (
    _attention_sequences,
    _logical_attributes,
    _routing_link,
)
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode, PortName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import ParallelTopology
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
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import kv_cache_epilog
from mindie_agent.sim.prediction.tensors import TensorLowering
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.public import api
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _compile_and_eval(
    model: str, hardware: str, options: dict[str, object], request: StepRequest,
):
    case = api.compose_case(model, hardware, options={"admission_mode": _PROBE, **options})
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = spine.evaluate(plan, request.scope)
    kernels = [op for _, ops in plan.kernels_by_rank for op in ops]
    return kernels, receipt


def test_swiglu_private_l2_and_multi_output_l2_ledger_parity() -> None:
    """SwiGLU retains private L2 writeback and multi-output consumers keep live L2 transfers."""
    _, receipt = _compile_and_eval(
        "qwen3-32b",
        "Ascend950DT_9582",
        {"quant": "w8a8", "tp": 1, "layers": 2, "graph_capture_mode": "decode_only_graph_capture"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    swiglu = next(k for k in receipt.kernels if k.family == "swiglu")
    assert swiglu.aclnn_symbol == "aclnnSwiGlu"
    assert swiglu.hbm_write_bytes == 0
    assert swiglu.l2_hit_bytes > 0

    attention = next(k for k in receipt.kernels if k.family == "attention")
    assert attention.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert attention.l2_hit_bytes > 0
    # Wave 5D1 tracks exact port residency, reducing the step's HBM read and write cut.
    assert abs(receipt.summary.l_star_step_us - 605.77648128) < 1e-4


def test_rotary_preserves_multi_head_count_and_coefficient_dtype() -> None:
    """ROTARY_MUL_ABI coefficient binding must not overwrite num_heads with 1."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend910B4",
        {"quant": "w8a8", "tp": 4, "layers": 2, "graph_capture_mode": "decode_only_graph_capture"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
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
    op = OpSpec(
        op_id="s0.l0.short_conv",
        deps=(),
        recipe="ascend_causal_conv1d_update",
        family="short_convolution",
        semantic_shape=(8, 4096),
        local_shape=(8, 4096),
        padded_shape=(8, 4096),
        launch_shape=(8, 4096),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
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
    attrs = _logical_attributes(
        op,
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
    g_head_first = [op for op in kernels_pre if op.occurrence_key[3].endswith(".g_head_first")]
    assert g_head_first
    assert all(op.abi_binding.aclnn_symbol == "aclnnCast" for op in g_head_first)
    delta_gates = [op for op in kernels_pre if op.occurrence_key[3].endswith(".delta_gates")]
    assert delta_gates
    assert len(delta_gates[0].output_ports) == 1


def test_kv_cache_epilog_sets_direct_cache_write_and_mxfp8_cache_key_symbol() -> None:
    """kv_cache_epilog preserves direct_cache_write and GQA cache_key never flips to aclnnKvCompressEpilog."""
    base = OpSpec(
        op_id="s0.l0.kv_store",
        deps=(),
        recipe="kv_store",
        family="cache_store",
        semantic_shape=(4, 512),
        local_shape=(4, 512),
        padded_shape=(4, 512),
        launch_shape=(4, 512),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
    )
    fmt = CacheFormat(dtype="int8", group_size=128, scale_dtype="fp16")
    epilog = kv_cache_epilog(base, fmt, "mla_latent", native=True)
    assert epilog.execution.attention.direct_cache_write == Slot.of(True)

    kernels, _ = _compile_and_eval(
        "qwen3.6-27b",
        "Ascend950DT_9582",
        {"tp": 4, "layers": 4, "graph_capture_mode": "piecewise"},
        StepRequest("decode", 1, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    cache_keys = [op for op in kernels if op.occurrence_key[3].endswith(".cache_key")]
    assert cache_keys
    assert all(op.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache" for op in cache_keys)
    assert all(len(op.output_ports) == 1 for op in cache_keys)


def test_materialization_reason_preserves_fla_bsn_to_bns() -> None:
    """TensorLowering.contiguous retains fla_BSN_to_BNS instead of squashing to layout_conversion."""

    class _StubBuilder:
        prefix = "s0.l0"
        ops: list[OpSpec]
        common: dict[str, object]

        def __init__(self) -> None:
            self.ops = []
            self.common = {"phase": "prefill", "stage": 0, "layer": 0, "requests": ()}

        def add(self, op: OpSpec) -> str:
            self.ops.append(op)
            return op.op_id

    builder = _StubBuilder()
    lowering = TensorLowering(builder)
    tensor = lowering.result("s0.l0.delta_gates", (1, 16, 48), dtype="fp32")
    lowering.contiguous(tensor.permute((0, 2, 1)), "g_head_first", reason="fla_BSN_to_BNS")
    assert len(builder.ops) == 1
    assert builder.ops[0].ports.materialization_reason == Slot.of("fla_BSN_to_BNS")


def test_indexed_mla_sequences_apply_dcp_sharding_and_query_plus_history() -> None:
    """Indexed MLA computes (q, q + ceil(history / dcp)) for single and batched requests."""
    single_op = OpSpec(
        op_id="s0.l0.latent_attention0",
        deps=(),
        recipe="latent_attention0",
        family="attention",
        semantic_shape=(1, 1375, 128, 576, 512),
        local_shape=(1, 345, 128, 576, 512),
        padded_shape=(1, 345, 128, 576, 512),
        launch_shape=(1, 345, 128, 576, 512),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sequences=(SequenceLengthPair(1, 1375),),
                indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                    query_rows=Slot.of(1),
                    context_rows=Slot.of(1374),
                )),
            ),
        ),
    )
    assert _attention_sequences(single_op, ParallelTopology(tp=4, dp=1, ep=1, pp=1, sp=False, dcp=4)) == ((1, 345),)

    batched_op = OpSpec(
        op_id="s0.l0.latent_attention_batch",
        deps=(),
        recipe="latent_attention_batch",
        family="attention",
        semantic_shape=(4, 16, 621, 16, 576, 512),
        local_shape=(4, 16, 621, 16, 576, 512),
        padded_shape=(4, 16, 621, 16, 576, 512),
        launch_shape=(4, 16, 621, 16, 576, 512),
        dtype="bf16",
        phase="draft",
        stage=0,
        layer=0,
        requests=(),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sequences=(SequenceLengthPair(4, 617),) * 4,
                indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                    query_rows=Slot.of(16),
                    context_rows=Slot.of(617),
                )),
            ),
        ),
    )
    assert _attention_sequences(batched_op, ParallelTopology(tp=8, dp=1, ep=1, pp=1, sp=False, dcp=1)) == ((4, 621),) * 4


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
    assert pool_ops[0].declared_work.total_aic_flops > 0

    scan_ops = [op for op in kernels if op.occurrence_key[3].endswith(".recurrent_scan0")]
    assert scan_ops
    assert isinstance(scan_ops[0].spec, RecurrentKernelSpec)
    assert scan_ops[0].spec.has_initial_state == (False,)


def test_quant_lightning_indexer_defaults_and_sharded_port_guard() -> None:
    """Non-packed QuantLightningIndexerV2 keeps block_size=64, return_values=False, and unsharded 3-input ports."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend910B4",
        {"quant": "w8a8", "tp": 4, "layers": 2, "graph_capture_mode": "decode_only_graph_capture"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    idx_ops = [
        op for op in kernels
        if op.abi_binding.aclnn_symbol == "aclnnQuantLightningIndexerV2"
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
    op = OpSpec(
        op_id="draft1.s0.l0.expert_down",
        deps=(),
        recipe="balanced_grouped_down",
        family="grouped_gemm",
        semantic_shape=(4, 7168, 2048),
        local_shape=(4, 7168, 2048),
        padded_shape=(4, 7168, 2048),
        launch_shape=(4, 7168, 2048),
        dtype="fp8_e4m3",
        phase="draft",
        stage=0,
        layer=0,
        requests=(),
        execution=OpExecutionContract(
            moe=OpMoeContract(assignment_ledger=Slot.of(ledger), top_k=Slot.of(2)),
        ),
    )
    routing = _routing_link(op, ParallelTopology(tp=8, dp=1, ep=8, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True)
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
    op = OpSpec(
        op_id="s0.l0.attention",
        deps=(),
        recipe="flash_attention_prefill",
        family="attention",
        semantic_shape=(1940, 1940, 64, 128),
        local_shape=(1940, 1940, 64, 128),
        padded_shape=(1940, 1940, 64, 128),
        launch_shape=(1940, 1940, 64, 128),
        dtype="bf16",
        phase="prefill",
        stage=0,
        layer=0,
        requests=(),
        ports=OpPortContract(output_layout=Slot.of(padded_layout)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_tensor_view=Slot.of(view)),
        ),
    )
    values = produced_values(op)
    assert len(values) == 1
    assert values[0]["logical_shape"] == [1940, 64, 128]
    assert values[0]["storage_shape"] == [1940, 64, 128]
    assert values[0]["storage_bytes"] == float(1940 * 64 * 128 * 2)
    assert values[0]["layout_name"] == "TND"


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
    draft_out = [op for op in kernels if op.occurrence_key[3] == "draft0.s0.l0.output"]
    assert draft_out
    assert draft_out[0].abi_binding.aclnn_symbol == "aclnnMatmul"
    assert draft_out[0].input_ports[0].physical_shape[0] == draft_out[0].output_ports[0].physical_shape[0]


def test_dcp_prefill_quant_lightning_indexer_preserves_full_scanned_rows() -> None:
    """DCP prefill QuantLightningIndexerV2 keeps full scanned_rows (5R1 parity) instead of decode chunk sharding."""
    kernels, receipt = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend950DT_9582",
        {"quant": "w8a8", "tp": 4, "layers": 2, "dcp": 2, "graph_capture_mode": "piecewise"},
        StepRequest("prefill", 20, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    idx_op = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.index_quant_lightning")
    idx_rec = next(k for k in receipt.kernels if k.occurrence_key[3] == "s0.l0.index_quant_lightning")
    cast = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.index_weights_fp16")
    assert cast.output_ports[0].logical_shape == (80, 64)
    assert cast.declared_work.total_aiv_ops == 80 * 64
    assert isinstance(idx_op.spec, SparseIndexerKernelSpec)
    assert idx_op.spec.scanned_rows == 532
    assert idx_op.spec.return_values
    indices, scores = idx_op.output_ports
    assert (indices.port_name, scores.port_name, scores.dtype) == ("sparse_indices", "candidate_scores", "bf16")
    score_spill = 4 * sum(range(513, 533)) * 4
    assert idx_rec.hbm_read_bytes == 948304 + score_spill
    assert idx_rec.hbm_write_bytes == score_spill
    assert idx_rec.l2_hit_bytes == 0
    sort_prep_rec = next(k for k in receipt.kernels if k.occurrence_key[3] == "s0.l0.candidate_sort_prepare")
    assert sort_prep_rec.l2_hit_bytes == indices.physical_bytes + scores.physical_bytes
    assert sort_prep_rec.hbm_read_bytes == 0
    assert idx_rec.hbm_write_bytes + sort_prep_rec.l2_hit_bytes == (
        indices.physical_bytes + scores.physical_bytes + score_spill
    )


def test_pcp_batched_indexed_mla_compiles_and_preserves_batch_query_rows() -> None:
    """PCP-batched prefill compiles end-to-end (including pcp_hidden_restore) with full batch query_tokens."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend950DT_9582",
        {"quant": "w8a8", "tp": 4, "layers": 2, "pcp": 2, "graph_capture_mode": "piecewise"},
        StepRequest("prefill", 64, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    batched = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.latent_attention_batch")
    assert batched.spec.query_tokens == 128
    assert batched.spec.sequences == ()
    restore = [op for op in kernels if op.occurrence_key[3].endswith("pcp_hidden_restore")]
    assert restore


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
    op = OpSpec(
        op_id="s0.l0.experts",
        deps=(),
        recipe="grouped_matmul",
        family="grouped_gemm",
        semantic_shape=(16, 1024),
        local_shape=(16, 1024),
        padded_shape=(16, 1024),
        launch_shape=(16, 1024),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        execution=OpExecutionContract(moe=OpMoeContract(assignment_ledger=Slot.of(contiguous_ledger))),
    )
    routing = _routing_link(op, ParallelTopology(tp=8, dp=1, ep=8, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True)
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
    op_explicit = OpSpec(
        op_id="s0.l0.experts",
        deps=(),
        recipe="grouped_matmul",
        family="grouped_gemm",
        semantic_shape=(8, 1024),
        local_shape=(8, 1024),
        padded_shape=(8, 1024),
        launch_shape=(8, 1024),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        execution=OpExecutionContract(
            moe=OpMoeContract(assignment_ledger=Slot.of(explicit_ledger), peer_rank=Slot.of(1)),
        ),
    )
    explicit_routing = _routing_link(
        op_explicit, ParallelTopology(tp=2, dp=1, ep=2, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True,
    )
    assert explicit_routing.present
    assert explicit_routing.value.local_received_tokens == 0


def test_auto_va_mla_cache_store_and_fp8_indexer_and_nd_output_layout() -> None:
    """AutoVA DeepSeek-V3.2 keeps scatter_pa_kv_cache on kv_store, 3-input FP8 indexer, and ND latent attention out."""
    kernels, _ = _compile_and_eval(
        "deepseek-v3.2",
        "Ascend950DT_9582",
        {"quant": "auto_va", "tp": 4, "layers": 2, "graph_capture_mode": "piecewise"},
        StepRequest("decode", 4, 512, 4, admission_mode=_PROBE, scope="model"),
    )
    kv_store = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.kv_store")
    assert kv_store.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache"

    idx_op = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.index_quant_lightning")
    assert idx_op.abi_binding.aclnn_symbol == "aclnnQuantLightningIndexerV2"
    assert len(idx_op.input_ports) == 3

    attn_op = next(op for op in kernels if op.occurrence_key[3] == "s0.l0.latent_attention_batch")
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
    op = OpSpec(
        op_id="s0.l3.latent_attention_batch",
        deps=(),
        recipe="paired_mla_attention_analytic",
        family="attention",
        semantic_shape=(1, 12, 512),
        local_shape=(1, 12, 512),
        padded_shape=(1, 12, 512),
        launch_shape=(1, 12, 512),
        dtype="bf16",
        phase="decode",
        stage=0,
        layer=3,
        requests=(),
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_tensor_view=Slot.of(view)),
        ),
    )
    values = produced_values(op)
    assert len(values) == 1
    assert values[0].get("layout_name", "") == ""


