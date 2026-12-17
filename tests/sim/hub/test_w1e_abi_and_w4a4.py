# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-1 tests for W4A4 LAOS, W8A16, and exact ABI closure."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _support.clean_step import build_clean_spec
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import (
    AbiQueryKey,
    OperandPortSig,
    default_abi_registry,
)
from mindie_agent.sim.catalog.model_validation import validate_plane1_executable_model
from mindie_agent.sim.catalog.ops import _gemm_logical, precision_abi_for_gemm
from mindie_agent.sim.catalog.quant import lookup_quant_recipe
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    SourceLogicalAbi,
)
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    SimulationAdmissionMode,
    StepRequest,
    evaluate_physical_plan,
)
from mindie_agent.sim.ir.bindings import AxisName, DTypeCode, ModelingError
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpAttributes,
    LogicalOpNode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
)
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_SKU = "Ascend950DT_9582"


def _out_port(role: str, dtype: str, shape: tuple[int, ...], layout: str = "ND") -> OperandPortSig:
    return OperandPortSig.create(role, dtype, layout, False, shape, "none", (), "none", ())


def _logical_op(op_id: str, semantic_kind: str, logical_attrs: LogicalOpAttributes) -> LogicalOpNode:
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=semantic_kind,
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="",
        logical_attrs=logical_attrs,
    )


def _query(
    *,
    soc_arch: str,
    abi_id: str,
    operands: tuple[OperandPortSig, ...],
    outputs: tuple[OperandPortSig, ...],
    graph_motif: str = "none",
    mla_variant: str = "none",
) -> AbiQueryKey:
    sku_id = "ascend950dt_9582" if soc_arch == "A5" else "ascend910_9362"
    return AbiQueryKey.create(
        soc_arch, sku_id, abi_id, graph_motif, "target", "none", "shipping",
        operands, outputs, "local", 1, "none", 1, "none", "none", "none", (),
        False, False, 0, 0, 0, 0, 0, mla_variant, False, 1, "bf16", False, 1,
        False, frozenset(), "cann-9.3.0+vllm-ascend@0c99d3fc",
    )


def _resolve_abi(inv, op: LogicalOpNode, abi_query: Slot[AbiQueryKey] = EMPTY_SLOT):
    resolver = DefaultAbiCapabilityResolver()
    return resolver.resolve_abi(
        logical_op=op,
        hw=inv.environment.hardware,
        cann_abi_snapshot=inv.environment.abi_snapshot,
        stack_policy=inv.environment.stack_policy,
        quant_binding=inv.environment.checkpoint_quant.layer_bindings[0],
        requested_layout="ND",
        abi_query=abi_query,
    )


def _compile_and_eval(
    model: str, hw: str, *, tokens: int, context: int, options: dict[str, object],
):
    # Resolve the declared recipe once. The resolved mixed-precision name is
    # a description of the component formats, not a selectable recipe.
    spec = build_clean_spec(model, hw, options=options, admission_mode=_PROBE)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    plan = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=tokens, ctx=context))).physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    evaluate_physical_plan(plan)
    return plan


def test_w4a4_laos_end_to_end_and_int4_conservation() -> None:
    """W4A4 LAOS materializes int4 activations, binds QuantMatmulV5, and conserves compute/scales."""
    plan = _compile_and_eval(
        "qwen3-32b",
        _A3_9382,
        tokens=1,
        context=4108,
        options={
            "tp": 4, "dp": 1, "pp": 1, "ep": 1,
            "quant": "w4a4_dynamic", "kv_cache_dtype": "bf16",
            "layers": 4, "enable_flashcomm1": True, "sp": False,
            "stack_version": "v0.34.0rc1@f76408ca",
            "graph_capture_mode": "full_decode_only",
            "prompt_tokens": 4096, "output_tokens": 24, "concurrency": 1,
            "max_model_len": 8192, "max_num_seqs": 16, "max_num_batched_tokens": 4096,
        },
    )
    _, kernels = plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[3]: op for op in kernels}
    assert by_id["s0.l0.qkv_quant"].abi_binding.aclnn_symbol == "torch_npu.npu_dynamic_quant"
    assert by_id["s0.l0.qkv"].input_ports[0].producer_op_id == "s0.l0.qkv_quant"
    assert by_id["s0.l0.qkv"].abi_binding.aclnn_symbol == cann_symbols.QuantMatmulV5
    assert by_id["s0.l0.qkv"].input_ports[0].dtype == DTypeCode.INT8
    assert by_id["s0.l0.qkv"].output_ports[0].dtype == DTypeCode.BF16
    assert by_id["s0.l0.gate_up_quant"].abi_binding.aclnn_symbol == "torch_npu.npu_dynamic_quant"
    assert by_id["s0.l0.gate_up"].input_ports[0].producer_op_id == "s0.l0.gate_up_quant"
    assert by_id["s0.l0.gate_up"].abi_binding.aclnn_symbol == cann_symbols.QuantMatmulV5
    payload_port = by_id["s0.l0.gate_up"].input_ports[0]
    assert payload_port.dtype == DTypeCode.INT4
    assert payload_port.scale_plane == "per_token_fp32"
    assert by_id["s0.l0.gate_up"].output_ports[0].dtype == DTypeCode.FP16
    assert by_id["s0.l0.gate_up.output_cast"].output_ports[0].dtype == DTypeCode.BF16
    assert by_id["s0.l0.down"].input_ports[0].dtype == DTypeCode.INT8
    assert by_id["s0.l0.down"].output_ports[0].dtype == DTypeCode.BF16


def test_w4a4_laos_rejects_unmaterialized_bf16_activation() -> None:
    """Fail-closed: w4a4_laos still refuses bf16 activation input without int4 materialization."""
    case = compose_case("qwen3-32b", _A3_9382, tp=4, quant="w4a4_dynamic", layers=2)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    op = _logical_op(
        "s0.l0.qkv",
        "matrix",
        LogicalOpAttributes(
            weight_dtype=Slot.of(DTypeCode.INT4),
            abi=Slot.of(SourceLogicalAbi(linear_method=Slot.of("w4a4_laos"))),
        ),
    )
    query = _query(
        soc_arch="A3",
        abi_id="matrix",
        operands=(
            OperandPortSig.create("x1", "bf16", "ND", False, (1, 5120), "dense", (), "none", ()),
            OperandPortSig.create("x2", "int4", "ND", False, (5120, 2560), "per_channel_int4", (), "fp32", (2560,)),
        ),
        outputs=(_out_port("y", "bf16", (1, 2560)),),
    )
    with pytest.raises(UnmodeledCapabilityError, match="w4a4_activation_materialization_required"):
        _resolve_abi(inv, op, Slot.of(query))


def test_dflash_keeps_multimodal_qkv_fusion_on_the_verify_model() -> None:
    """Only multimodal Qwen verification has the packed Q, gate, K, V layout."""
    spec = SimulationSpec(
        model="qwen3.8-27b",
        hardware=HardwareTarget(sku=_A3_SKU, num_devices=2),
        parallel=ParallelSpec(tp=2, dp=1, pp=1, ep=1),
        env=RuntimeEnv(stack_pin="nightly-main@a28bbccfd"),
        opt=OptimizationSpec(quant="bf16", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        speculation=SpeculationSpec(method="dflash", proposal_tokens=3, acceptance_length=2.5, recover_ssm=False),
        workload=WorkloadSpec(
            prompt_tokens=512,
            output_tokens=32,
            concurrency=4,
            max_model_len=4096,
            max_num_seqs=16,
            max_num_batched_tokens=2048,
        ),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    compiled = compile_logical_step(
        resolve_step(resolve_scenario(spec, enforce_production_admission=False), VerifyRequest(bs=4, ctx=528, proposal_tokens=3)),
    )
    plan = compiled.physical_plan
    evaluate_physical_plan(plan)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    # patch_qwen3_5.py:128-157 predicates the fused call on mrope_section.
    # Qwen3 DFlash has plain Q/K rotations and a separate V slice.
    nodes_by_rank = dict(compiled.verified_program.graph.nodes_by_rank)
    assert nodes_by_rank and {r for r, _ in plan.kernels_by_rank} == set(nodes_by_rank)
    for rank, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        rotations = [n for n in nodes_by_rank[rank] if n.semantic_kind == "rotary"]
        verify, = (n for n in rotations if n.role == "verify")
        fused = by_id[verify.op_id]
        assert fused.abi_binding.aclnn_symbol == "split_qkv_rmsnorm_mrope_kernel"
        assert fused.input_ports[0].logical_shape == (16, (2 * 12 + 2 * 2) * 256)
        assert [(p.port_name, p.logical_shape) for p in fused.output_ports] == [
            ("query", (16, 12, 256)), ("key", (16, 2, 256)), ("value", (16, 2, 256)),
        ]
        drafts = [n for n in rotations if n.role == "draft"]
        assert [n.layer_idx for n in drafts] == list(range(5))
        for node in drafts:
            rope = by_id[node.op_id]
            assert rope.abi_binding.aclnn_symbol != fused.abi_binding.aclnn_symbol
            q, k = rope.input_ports
            assert [p.logical_shape for p in (q, k)] == [(16, 10, 256), (16, 2, 256)]
            assert node.data_deps == (q.producer_op_id, k.producer_op_id)
            norm_nodes = tuple(next(n for n in nodes_by_rank[rank] if n.op_id == p.producer_op_id) for p in (q, k))
            q_view, k_view = (norm.ports.affine_realizations[0].source.value for norm in norm_nodes)
            assert (q_view.base_offset_bits, k_view.base_offset_bits) == (0, 10 * 256 * 16)
            assert q_view.stride_bits == k_view.stride_bits == (14 * 256 * 16, 256 * 16, 16)
            packed, = norm_nodes[0].data_deps
            assert norm_nodes[1].data_deps == (packed,)
            assert by_id[packed].output_ports[0].logical_shape == (16, (10 + 2 * 2) * 256)
            for p in (q, k):
                norm = by_id[p.producer_op_id]
                assert norm.family == "rmsnorm" and p.producer_port_name == "output"
                source, = by_id[norm.input_ports[0].producer_op_id].input_ports
                assert source.producer_op_id == packed
                assert (source.logical_shape, source.physical_shape) == (p.logical_shape, (16, 3584))
            assert [(p.port_name, p.logical_shape) for p in rope.output_ports] == [
                ("q_embed", q.logical_shape), ("k_embed", k.logical_shape),
            ]
            attention, = (op for op in kernels if op.spec.kind == "attention"
                          and op.input_ports[0].producer_op_id == node.op_id)
            assert [(p.producer_op_id, p.producer_port_name) for p in attention.input_ports[:2]] == [
                (node.op_id, "q_embed"), (node.op_id, "k_embed"),
            ]
            value, = by_id[attention.input_ports[2].producer_op_id].input_ports
            assert (value.producer_op_id, value.logical_shape) == (packed, (16, 2, 256))


def test_gemma4_a3_router_softmax_and_int64_gather() -> None:
    """A3 binds Gemma-4 router softmax and GatherElementsV2 int64 indices cleanly."""
    plan = _compile_and_eval(
        "gemma-4-26b-a4b",
        _A3_SKU,
        tokens=4,
        context=512,
        options={
            "tp": 2, "dp": 1, "pp": 1, "ep": 2,
            "quant": "bf16", "kv_cache_dtype": "bf16", "layers": 4,
            "stack_version": "nightly-main@a28bbccfd",
            "graph_capture_mode": "full_decode_only",
            "prompt_tokens": 512, "output_tokens": 16, "concurrency": 4,
            "max_model_len": 4096, "max_num_seqs": 16, "max_num_batched_tokens": 2048,
        },
    )
    _, kernels = plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[3]: op for op in kernels}
    assert by_id["s0.l0.router_softmax"].abi_binding.aclnn_symbol == cann_symbols.Softmax
    assert by_id["s0.l0.router_gather_weights"].abi_binding.aclnn_symbol == cann_symbols.Gather


def test_pp2_cache_transfer_binds_hccl_send_and_rejects_non_pp() -> None:
    """PP2 cache_transfer/topk_transfer binds HcclSend while non-PP axis stays rejected."""
    plan = _compile_and_eval(
        "deepseek-v4.1-flash",
        _A3_SKU,
        tokens=4,
        context=512,
        options={
            "tp": 1, "dp": 1, "pp": 2, "ep": 1,
            "quant": "bf16", "kv_cache_dtype": "bf16", "layers": 8,
        },
    )
    transfer_ops = [
        op for _, rks in plan.kernels_by_rank for op in rks
        if op.occurrence_key[3].endswith(".topk_transfer")
    ]
    transfer, = transfer_ops
    ops = {k.occurrence_key[-1]: k for _, kernels in plan.kernels_by_rank for k in kernels}
    lengths = ops["s1.l4.topk_lengths_transfer"]
    prepared = "s0.l2.prepare_indexer_indices"
    assert ops[prepared].data_deps == ("s0.l2.indexer",)
    for send, width in ((transfer, 512), (lengths, 1)):
        assert send.family == "pp_p2p"
        assert (send.abi_binding.abi_id, send.abi_binding.aclnn_symbol) == ("hcom_send_", "HcclSend")
        assert send.data_deps == (prepared,)
        assert send.spec.kind == "collective" and send.spec.comm_axis == "pp" and send.spec.collective == "send"
        assert send.hccl_group.value.ranks == (0, 1)
        assert send.spec.dtype == DTypeCode.INT32
        assert send.spec.payload_bytes == 4 * width * 4
        for tensor in (*send.input_ports, *send.output_ports):
            assert tensor.logical_shape == (4, width) and tensor.dtype == DTypeCode.INT32
    assert prepared in ops["s0.l3.attn"].data_deps
    for layer in range(4, 8):
        readers = ops[f"s1.l{layer}.attn"].data_deps
        assert transfer.occurrence_key[-1] in readers and "s0.l2.indexer" not in readers

    case = compose_case("deepseek-v4.1-flash", _A3_SKU, tp=2, pp=1, layers=4, quant="bf16", kv_cache_dtype="bf16")
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    bad_op = _logical_op(
        "s0.l0.bad_transfer",
        "cache_transfer",
        LogicalOpAttributes(group_axis=Slot.of(AxisName("tp"))),
    )
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        _resolve_abi(inv, bad_op)


def test_w8a16_policy_per_channel_abi_and_w4a16_remains_rejected() -> None:
    """W8A16 resolves per-channel int8 WeightQuantBatchMatmulV2 on A3/A5; W4A16 & bad scales fail closed."""
    w8a16_spec = replace(
        lookup_quant_recipe("w8a16").matches[0].spec,
        source=(("quant_method", "ascend"), ("recipe_source", "explicit_preset")),
    )
    pabi = precision_abi_for_gemm(w8a16_spec, "attn.qkv")
    assert pabi.linear_method == "w8a16"
    assert pabi.weight_dtype == "int8"
    assert pabi.weight_block == ()

    # W4A16 groupwise dequantization work stays intact in catalog/ops.py.
    w4a16_spec = lookup_quant_recipe("w4a16").matches[0].spec
    w4a16_node = _gemm_logical(
        op_id="s0.l0.w4a16_qkv", deps=(), stage=0, layer=0, requests=("r0",),
        m=4, n=256, k=512, quant=w4a16_spec, category="attn.qkv", phase="decode",
    )
    assert w4a16_node.quant.dequant == Slot.of("groupwise_fused")
    assert (
        w4a16_node.quant.dequant_ops_per_weight.value * w4a16_node.quant.dequant_weight_elements.value
        > 0
    )

    # Plane-1 still rejects w4a16.
    base_case = compose_case("qwen3-0.6b", _A3_SKU, tp=1, quant="bf16")
    w4a16_model = replace(base_case.model, quantization="w4a16", quant=Slot.of(w4a16_spec))
    with pytest.raises(
        ModelingError,
        match="model_quant_method_unsupported:w4a16|model_effective_quant_unsupported:w4a16",
    ):
        validate_plane1_executable_model(w4a16_model)

    # WeightQuantBatchMatmulV2 registry validates exact per-channel int8 scale shape and preserves int4 guards.
    registry = default_abi_registry()
    for arch in ("A3", "A5"):
        good_int8 = _query(
            soc_arch=arch,
            abi_id=cann_symbols.WeightQuantBatchMatmulV2,
            graph_motif="weight_quant_batch_matmul_v2",
            operands=(
                OperandPortSig.create("x", "bf16", "ND", False, (4, 1024), "dense", (), "none", ()),
                OperandPortSig.create(
                    "weight", "int8", "ND", True, (4096, 1024),
                    "antiquant_per_channel", (), "bf16", (4096,),
                ),
                OperandPortSig.create("antiquant_scale", "bf16", "ND", False, (4096,), "dense", (), "none", ()),
            ),
            outputs=(_out_port("y", "bf16", (4, 4096)),),
        )
        assert registry.verify(good_int8).status == "admitted_shipping"
        scale = good_int8.operands[2]
        for offset, accepted in ((replace(scale, role="antiquant_offset"), True),
                                 (replace(scale, role="antiquant_offset", shape=(1024,)), False)):
            with_offset = replace(good_int8, operands=(*good_int8.operands, offset))
            assert (registry.verify(with_offset).status == "admitted_shipping") == accepted

        bad_scale_int8 = replace(
            good_int8,
            operands=(
                good_int8.operands[0],
                good_int8.operands[1],
                OperandPortSig.create("antiquant_scale", "bf16", "ND", False, (4095,), "dense", (), "none", ()),
            ),
        )
        assert registry.verify(bad_scale_int8).status != "admitted_shipping"

        bad_int4_unaligned = _query(
            soc_arch=arch,
            abi_id=cann_symbols.WeightQuantBatchMatmulV2,
            graph_motif="weight_quant_batch_matmul_v2",
            operands=(
                OperandPortSig.create("x", "bf16", "ND", False, (4, 130), "dense", (), "none", ()),
                OperandPortSig.create(
                    "weight", "int4", "ND", True, (256, 130),
                    "antiquant_per_group", (1, 128), "bf16", (2, 256),
                ),
                OperandPortSig.create("antiquant_scale", "bf16", "ND", False, (2, 256), "dense", (), "none", ()),
            ),
            outputs=(_out_port("y", "bf16", (4, 256)),),
        )
        assert registry.verify(bad_int4_unaligned).status != "admitted_shipping"


def test_kda_a3_nd_and_gate_up_flat_residual_end_to_end() -> None:
    """A3 KDA ND output and l0/l1 AddRmsNormDynamicQuant flat 1D residual compile and evaluate."""
    _compile_and_eval(
        "kimi-k3",
        _A3_SKU,
        tokens=4,
        context=512,
        options={
            "tp": 2, "dp": 1, "pp": 1, "dcp": 2, "ep": 2,
            "quant": "bf16", "kv_cache_dtype": "bf16", "layers": 4,
            "stack_version": "nightly-main@a28bbccfd",
            "graph_capture_mode": "full_decode_only",
            "enable_flashcomm1": False, "sp": False, "enable_force_eplb": False,
        },
    )
    _compile_and_eval(
        "qwen3.8-27b",
        _A3_SKU,
        tokens=16,
        context=512,
        options={
            "tp": 2, "dp": 1, "pp": 1, "ep": 1,
            "quant": "w8a8", "kv_cache_dtype": "bf16", "layers": 4,
            "stack_version": "nightly-main@a28bbccfd",
            "graph_capture_mode": "full_decode_only",
            "enable_flashcomm1": False, "sp": False, "enable_force_eplb": False,
        },
    )


def test_a5_mxfp8_index_scale_store_and_qli_v2_end_to_end() -> None:
    """A5 MXFP8 index_quant_lightning, QLIv2 INT8, and e8m0->uint8 index_scale_store evaluate cleanly."""
    plan = _compile_and_eval(
        "deepseek-v4-flash",
        _A5_SKU,
        tokens=1,
        context=4108,
        options={
            "tp": 4, "dp": 1, "pp": 1, "ep": 4,
            "quant": "w4a8_mxfp", "kv_cache_dtype": "bf16", "layers": 16,
            "n_routed_experts": 256, "num_experts_per_tok": 6,
            "stack_pin": "v0.34.0rc1@f76408ca",
            "graph_capture_mode": "full_decode_only",
            "enable_flashcomm1": False, "sp": False, "enable_force_eplb": True,
            "prompt_tokens": 4096, "output_tokens": 24, "concurrency": 1,
            "max_model_len": 131608, "max_num_seqs": 16, "max_num_batched_tokens": 8192,
        },
    )
    _, kernels = plan.kernels_by_rank[0]
    qli_ops = [
        op for op in kernels
        if op.family == "indexer"
        or "index_quant_lightning" in op.occurrence_key[3]
        or "quant_lightning_indexer" in op.occurrence_key[3]
    ]
    assert qli_ops
    assert any(
        op.abi_binding.aclnn_symbol in {
            cann_symbols.QuantLightningIndexerV2,
            cann_symbols.InnerQuantLightningIndexer,
            "aclnnVllmAscendQuantLightningIndexerV2",
            "VllmAscendQuantLightningIndexerV2",
        }
        for op in qli_ops
    )


def test_norm_and_fia_queries_reject_mismatched_shapes_and_dtypes() -> None:
    """Negative fail-closed: unaligned flat norm x1 and mixed-dtype FIA KV ports stay rejected."""
    case = compose_case("qwen3.8-27b", _A3_SKU, tp=2, quant="w8a8", layers=2)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 4, 256, 4, scope="model", admission_mode=_PROBE))

    bad_norm_op = _logical_op(
        "s0.l0.gate_up.quantize",
        "add_rmsnorm_quant",
        LogicalOpAttributes(hidden_size=Slot.of(5120)),
    )
    bad_norm_query = _query(
        soc_arch="A3",
        abi_id="add_rmsnorm_quant",
        operands=(
            OperandPortSig.create("x1", "bf16", "ND", False, (5121,), "dense", (), "none", ()),
            OperandPortSig.create("x2", "bf16", "ND", False, (4, 5120), "dense", (), "none", ()),
            OperandPortSig.create("gamma", "bf16", "ND", False, (5120,), "dense", (), "none", ()),
        ),
        outputs=(
            _out_port("y", "int8", (4, 5120)),
            _out_port("x_out", "bf16", (4, 5120)),
            _out_port("scale", "fp32", (4,)),
        ),
    )
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        _resolve_abi(inv, bad_norm_op, Slot.of(bad_norm_query))

    bad_fia_op = _logical_op(
        "s0.l0.latent_attention0",
        "mla",
        LogicalOpAttributes(program_kind=Slot.of("indexed_attention")),
    )
    bad_fia_query = _query(
        soc_arch="A3",
        abi_id="mla",
        operands=(
            OperandPortSig.create("query", "bf16", "ND", False, (4, 16, 512), "dense", (), "none", ()),
            OperandPortSig.create("kv_a", "bf16", "ND", False, (64, 512), "dense", (), "none", ()),
            OperandPortSig.create("kv_b", "fp16", "ND", False, (64, 512), "dense", (), "none", ()),
        ),
        outputs=(_out_port("out", "bf16", (4, 16, 512)),),
        mla_variant="latent_mla",
    )
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        _resolve_abi(inv, bad_fia_op, Slot.of(bad_fia_query))


def test_shared_topk_is_forwarded_once_per_adjacent_pipeline_stage() -> None:
    plan = _compile_and_eval(
        "deepseek-v4.1-flash", _A3_SKU, tokens=4, context=512,
        options={"tp": 1, "dp": 1, "pp": 4, "ep": 1, "layers": 8, "quant": "bf16", "kv_cache_dtype": "bf16"},
    )
    kernels = {k.occurrence_key[-1]: k for _, group in plan.kernels_by_rank for k in group}
    sends = sorted((k for k in kernels.values() if k.occurrence_key[-1].endswith(".topk_transfer")), key=lambda k: k.occurrence_key[1])
    assert [k.hccl_group.value.ranks for k in sends] == [(1, 2), (2, 3)]
    first, second = sends
    assert first.data_deps == ("s1.l2.prepare_indexer_indices",)
    assert kernels[first.data_deps[0]].data_deps == ("s1.l2.indexer",)
    assert second.data_deps == (first.occurrence_key[-1],)
    for send, stage in zip(sends, (2, 3), strict=True):
        assert send.family == "pp_p2p" and send.abi_binding.aclnn_symbol == "HcclSend"
        assert send.spec.kind == "collective" and send.spec.comm_axis == "pp"
        assert send.spec.payload_bytes == 4 * 512 * 4
        for layer in (2 * stage, 2 * stage + 1):
            assert send.occurrence_key[-1] in kernels[f"s{stage}.l{layer}.attn"].data_deps
