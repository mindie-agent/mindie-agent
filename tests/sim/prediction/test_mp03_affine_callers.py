# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Affine frontend contracts over registered serving models and MP-02 lowering."""

import os
import sys
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.catalog.cache_format import gqa_kv_formats
from mindie_agent.sim.catalog.ops import _vector_logical
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.catalog.qwen4_exp import _lower_ple_logical
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_execution_contracts import OpMoeContract
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
    sparse_attention_affine_port,
)
from mindie_agent.sim.prediction.frontend.gated_activation import (
    expand_a5_clipped_swiglu_chain_logical,
    gated_activation_logical,
    situ_eager_chain_logical,
    unfused_geglu_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _attention_tensor_view,
    _store_cache_logical,
    _typed_attention_view,
)
from mindie_agent.sim.prediction.frontend.moe_transport_builders import _MoeTokenPartition
from mindie_agent.sim.prediction.lowering import LogicalBuilder
from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.parallel import LinearShardingPlan, ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _model(name="qwen3-32b"):
    return compose_case(name, "a5", options={"admission_mode": _PROBE}).model


def _producer(name, shape, dtype):
    return _vector_logical(
        op_id=name, deps=(), stage=0, layer=0, requests=("req",), phase="decode", family="view",
        dtype=dtype, shape=shape,
    )


def test_gated_slices_keep_their_offsets_and_launch_multiplicity():
    source_bf16 = _producer("packed", (3, 16), "bf16")
    situ_plan = replace(
        _model().layer_plans[0], activation_situ_beta=4.0,
        activation_situ_linear_beta=Slot.of(25.0),
    )
    situation = situ_eager_chain_logical(
        plan=situ_plan, op_id="situ", deps=(source_bf16.op_id,), rows=3, width=8, dtype="bf16",
        stage=0, requests=("req",), phase="decode",
    )
    assert tuple(op.execution.lowering.native_implementation.value.native_kinds[0] for op in situation) == (
        "Cast", "Cast", "RealDiv", "Tanh", "Mul", "Sigmoid", "Mul",
        "RealDiv", "Tanh", "Mul", "Mul", "Cast",
    )
    programs = tuple(op.semantics.value for op in situation)
    assert all(isinstance(program, VectorSemantics) for program in programs)
    terms = tuple(program.terms[0] for program in programs)
    assert [
        (real.source.value.base_offset_bits, real.source.value.stride_bits)
        for op in situation
        for real in op.ports.affine_realizations
        if real.source.present
    ] == [(0, (256, 16)), (128, (256, 16))]
    assert [term.output_dtype for term in terms] == [*([DTypeCode.FP32] * 11), DTypeCode.BF16]
    assert terms[2].operands[-1] == 4.0
    assert terms[7].operands[-1] == 25.0
    assert situation[5].data_deps == (situation[0].op_id,)
    situ_prepared = _rank_inputs(0, (source_bf16, *situation))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in situ_prepared.affine.transfers.values()
    ] == [("Slice", 0, 48), ("Slice", 128, 48)]
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in situ_prepared.affine.verdicts.values())

    single_bf16 = _producer("packed", (1, 16), "bf16")
    single_situ = situ_eager_chain_logical(
        plan=situ_plan, op_id="situ_1row", deps=(single_bf16.op_id,), rows=1, width=8, dtype="bf16",
        stage=0, requests=("req",), phase="decode",
    )
    single_situ_prepared = _rank_inputs(0, (single_bf16, *single_situ))
    assert not single_situ_prepared.affine.transfers
    assert len(single_situ_prepared.affine.verdicts) == 2
    assert all(isinstance(v, AliasZeroCopyWitness) for v in single_situ_prepared.affine.verdicts.values())

    clipped_plan = replace(
        _model().layer_plans[0], ffn_activation="swigluoai",
        swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0,
    )
    for rows, src, expect_transfers, expect_witness in (
        (3, source_bf16, [("Slice", 0, 48), ("Slice", 128, 48)], MaterializeGlueOpWitness),
        (1, single_bf16, [], AliasZeroCopyWitness),
    ):
        base = gated_activation_logical(
            plan=clipped_plan, op_id=f"clip_{rows}", deps=(src.op_id,), rows=rows, width=8,
            dtype="bf16", stage=0, requests=("req",), phase="decode",
        )
        base = replace(base, execution=replace(base.execution, moe=OpMoeContract(ffn_category=Slot.of("dense"))))
        expanded = expand_a5_clipped_swiglu_chain_logical((base,))
        assert tuple(op.execution.lowering.native_implementation.value.native_kinds[0] for op in expanded) == (
            "ClipByValueV2", "ClipByValueV2", "Muls", "Sigmoid", "Mul", "Add", "Mul",
        )
        clip_prepared = _rank_inputs(0, (src, *expanded))
        assert [
            (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
            for transfer in clip_prepared.affine.transfers.values()
        ] == expect_transfers
        assert len(clip_prepared.affine.verdicts) == 2
        assert all(isinstance(v, expect_witness) for v in clip_prepared.affine.verdicts.values())

    source = _producer("packed", (3, 16), "fp32")
    geglu = unfused_geglu_logical(
        op_id="geglu", deps=(source.op_id,), rows=3, width=8, stage=0, layer=0,
        requests=("req",), dtype="fp32", phase="decode",
    )
    assert geglu[0].ports.affine_realizations[0].shared_temporary == "geglu.gate"
    assert geglu[1].ports.affine_realizations[0].shared_temporary == "geglu.up"
    geglu_prepared = _rank_inputs(0, (source, *geglu))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in geglu_prepared.affine.transfers.values()
    ] == [("Slice", 0, 96), ("Slice", 256, 96)]
    assert len(geglu_prepared.affine.verdicts) == 2
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in geglu_prepared.affine.verdicts.values())

    single_fp32 = _producer("packed", (1, 16), "fp32")
    single_geglu = unfused_geglu_logical(
        op_id="geglu_1row", deps=(single_fp32.op_id,), rows=1, width=8, stage=0, layer=0,
        requests=("req",), dtype="fp32", phase="decode",
    )
    single_geglu_prepared = _rank_inputs(0, (single_fp32, *single_geglu))
    assert not single_geglu_prepared.affine.transfers
    assert len(single_geglu_prepared.affine.verdicts) == 2
    assert all(isinstance(v, AliasZeroCopyWitness) for v in single_geglu_prepared.affine.verdicts.values())


def test_tensor_lowering_keeps_caller_destination_and_rank_copy_payloads():
    model = _model()
    source = _producer("source", (4, 8), "bf16")
    view = RequestView("req", 4, 0, True, "decode")
    builder = LogicalBuilder("caller", model.layer_plans[0], 0, (view,), model, "decode")
    builder.add_logical(source)
    tensors = LogicalTensorLowering(
        builder.nodes, prefix=builder.prefix, common=builder.common,
        activation_dtype=model.activation_dtype,
    )
    input_value = tensors.result(source.op_id, (4, 8), "bf16")
    packed = tensors.contiguous(input_value.permute((1, 0)), "transpose", reason="layout_conversion")
    result = tensors.copy_into(packed, TensorValue("", DTypeCode.BF16, packed.layout), "write")
    prepared = _rank_inputs(0, tuple(builder.nodes))
    destination = builder.nodes[-2]
    assert destination.semantic_kind == "barrier" and not destination.data_deps
    assert destination.op_id not in prepared.executable_edges
    transpose, copy = prepared.affine.transfers.values()
    assert (transpose.kind, copy.kind) == ("Transpose", "ViewCopy")
    assert copy.source.alloc_id == transpose.destination.alloc_id
    assert copy.destination.alloc_id == "caller.write.destination.destination"
    assert copy.destination_version == result.state_version.value == 1

    target = _producer("target", (8, 8), "bf16")
    builder.add_logical(target)
    allocation = tensors.result(target.op_id, (8, 8), "bf16")
    tensors.copy_into(input_value, allocation.narrow(0, 0, 4), "first_write")
    tensors.copy_into(input_value, allocation.narrow(0, 4, 4), "second_write")
    assert builder.nodes[-2].semantic_kind == "view"
    first, second = tuple(_rank_inputs(0, tuple(builder.nodes)).affine.transfers.values())[-2:]
    assert first.destination.alloc_id == second.destination.alloc_id == "target.output"
    assert (first.destination_version, second.destination_version) == (1, 2)
    assert second.destination.offset_bits == 512

    published = tensors.copy_into(packed, TensorValue("", DTypeCode.BF16, packed.layout, output="caller:y"), "publish")
    writer = builder.nodes[-1]
    prepared = _rank_inputs(0, tuple(builder.nodes))
    assert writer.ports.published_call_output.value.value == "y"
    assert writer.op_id == published.producer and writer.op_id in prepared.executable_edges
    assert writer.execution.lowering.resource_work.value.mte3_bytes == copy.destination.payload_bytes
    assert published.state_version.value == copy.destination_version
    assert all(transfer.consumer_op_id != writer.op_id for transfer in prepared.affine.transfers.values())

    partition = _MoeTokenPartition(4, 2, 2, "copy")
    shard = _producer("shard", (2, 8), "bf16")
    ops = partition.finalize_logical(
        prefix="moe", source=shard.op_id, width=8, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    copies = tuple(_rank_inputs(0, (shard, *ops)).affine.transfers.values())
    assert tuple(stage.kind for stage in copies) == ("TensorMove", "TensorMove")
    assert tuple(stage.source.offset_bits for stage in copies) == (0, 256)
    assert sum(stage.destination.payload_bytes for stage in copies) == 64


@pytest.mark.parametrize("port", ["key", "value", "key_rope", "query", "query_rope"])
def test_sfa_contiguity_is_resolved_per_caller_port_and_pin(port):
    layout = TensorLayout.contiguous((4, 8, 16)).permute((1, 0, 2))
    options = {"format_name": "ND", "dtype": "bf16"}
    builtin = sparse_attention_affine_port(symbols.SparseFlashAttention, "A3", port, layout,
                                            release="9.3", **options).value
    assert builtin.accepts_strided == (port in {"key", "value", "key_rope"})
    custom = "aclnnSparseFlashAttentionVllm"
    for pin in (StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY):
        declared = sparse_attention_affine_port(custom, "A5", port, layout, release=pin.value, **options).value
        assert not declared.accepts_strided
        assert declared.source.value.stride_bits == (256, 2048, 16)
    assert not sparse_attention_affine_port(custom, "A3", port, layout, release="", **options).present


def test_c8_decode_uses_versioned_five_dimensional_cache_views():
    case = compose_case("qwen3-32b", "a3", options={
        "admission_mode": _PROBE, "tp": 1, "layers": 1, "quant": "w8a8c8",
    })
    quant = quant_preset("w8a8c8")
    model = replace(case.model, kv_dtype="int8", quant=Slot.of(quant))
    layer = model.layer_plans[0]
    runtime = replace(case.runtime, kv_block_size=128)
    request = RequestView("req", 1, 128, True, "decode", state_version=7)
    fields = dict(_attention_tensor_view(
        (request,), layer.num_heads, layer.num_kv_heads, layer.head_dim, model, quant,
        ParallelSpec(), AttentionPolicy(kv_storage="paged"), runtime, plan=layer, phase="decode",
    ))
    attention = _typed_attention_view(fields["attention_tensor_view"])
    assert (attention.query_layout.value, attention.kv_layout.value) == ("BNSD", "PA_NZ")
    for operand in (attention.key.value, attention.value.value):
        layout = operand.layout.value
        assert layout.shape.value == (2, layer.num_kv_heads, layer.head_dim // 32, 128, 32)
        assert layout.storage_shape == layout.shape
        assert layout.format == "PA_NZ"
        assert operand.data_version.value == 8
    key_fmt, value_fmt, shared = gqa_kv_formats(model, plan=Slot.of(layer), phase="decode")
    ops = []
    _store_cache_logical(
        ops, prefix="gqa", deps=("key", "value"), rows=1, width=2 * layer.num_kv_heads * layer.head_dim,
        region="gqa_kv", stage=0, layer=layer.index, requests=("req",), phase="decode",
        model=model, views=(request,), kv_heads=layer.num_kv_heads, head_width=layer.head_dim,
        parallel=ParallelSpec(), quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
        shared_format=shared, plan=layer,
    )
    store, = ops
    assert store.execution.attention.kv_layout.value == "PA_NZ"
    assert store.ports.tensor_outputs[0].data_version == attention.key.value.data_version
    assert not store.ports.affine_realizations
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", context=128, admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    kernels = tuple(kernel for _, group in plan.kernels_by_rank for kernel in group)
    scatter, = (kernel for kernel in kernels if kernel.family == "cache_store")
    assert scatter.abi_binding.aclnn_symbol == symbols.ScatterPaKvCache
    assert not any(kernel.spec.kind == "vector_norm" and kernel.spec.affine_transfer.present
                   and kernel.spec.affine_transfer.value.consumer_op_id == scatter.occurrence_key[-1]
                   for kernel in kernels)


def test_local_tp_logits_wire_and_public_exit_conserve_work():
    case = compose_case("qwen3-30b-a3b", "a5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "graph_capture_mode": "none", "linear_sharding": LinearShardingPlan((("logits", 2),)),
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest(
        "decode", context=32, sequences=(2, 2), scope="model", admission_mode=_PROBE,
    ))
    assert {(source, port, shape) for source, _, _, port, shape in invocation.logical_graph.published_outputs} == {
        ((replica, "logits"), "logits", (2, case.model.vocab_size)) for replica in range(2)
    }
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        exchange, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "logits")
        assert exchange.output_ports[0].logical_shape == (2, case.model.vocab_size)
        assert exchange.abi_binding.aclnn_symbol == "HcclAlltoAll"
    for ops in invocation.logical_graphs.values():
        logits, = (op for op in ops if op.op_id == "logits")
        assert logits.ports.output_shape.value == (2, 2, case.model.vocab_size // 2)


def test_ple_transposes_prefill_and_leaves_unpinned_decode_unmodified():
    case = compose_case("qwen3.8-flash-next", "a5", options={"admission_mode": _PROBE, "tp": 1})
    layer = case.model.layer_plans[case.model.engram.value.tables[0].layer_id]
    for phase in ("prefill", "decode"):
        view = RequestView("req", 4, 0, True, phase)
        ops, exit_id = _lower_ple_logical(
            prefix="ple", plan=layer, stage=0, deps="residual", model=case.model,
            parallel=ParallelSpec(), quant=case.model.quant.value, mode=phase, padded_tokens=4,
            views=(view,), runtime=Slot.of(case.runtime),
        )
        conv = next(op for op in ops if op.op_id == exit_id)
        source = _producer("residual", (4, case.model.hidden_size), case.model.activation_dtype)
        transfers = _rank_inputs(0, (source, *ops)).affine.transfers.values()
        assert tuple(transfer.kind for transfer in transfers) == (("Transpose",) if phase == "prefill" else ())
        assert bool(conv.ports.affine_realizations) == (phase == "prefill")


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_affine_slice_permute_and_paged_scatter():
    program = """
import torch
import torch_npu

device = torch.device("npu", torch_npu.npu.current_device())
source = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
wire = source.to(device)
assert torch.equal(wire.permute(1, 0, 2).contiguous().view(3, 16).cpu(),
                   source.permute(1, 0, 2).reshape(3, 16))
destination = torch.zeros((2, 3, 8), device=device)
destination[:, :, 2:6].copy_(wire[:, :, :4].contiguous())
assert torch.equal(destination.cpu()[:, :, 2:6], source[:, :, :4])

payload = torch.ones((1, 2, 128), dtype=torch.int8, device=device)
parent = torch.zeros((1, 8, 128, 32), dtype=torch.int8, device=device)
value_parent = torch.zeros_like(parent)
key = parent.view(1, 2, 4, 128, 32)
value = value_parent.view_as(key)
slot = torch.zeros(1, dtype=torch.int32, device=device)
torch_npu.npu_scatter_pa_kv_cache(payload, payload, key, value, slot)
assert key.data_ptr() == parent.data_ptr() and value.data_ptr() == value_parent.data_ptr()
assert int(parent.cpu().sum()) == int(value_parent.cpu().sum()) == payload.numel()
"""
    outcome = run_owned(ProcessSpec((sys.executable, "-c", program), Deadline.from_timeout(45)))
    assert outcome.exit_code == 0, outcome.stderr.decode(errors="replace")


def test_b4_pred_graph_builder_and_tensors_pure_ssa():
    from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
    from mindie_agent.sim.ir.bindings import BitAffineIndexMap, PortName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import IntSpan, OpPortContract, PackedProjectionSlice
    from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
    from mindie_agent.sim.prediction.projections import (
        _attach_quant_signature_logical,
        _dense_affine_result_logical,
        _packed_slice_realization_logical,
        kda_nonmixed_affine_realizations_logical,
    )
    from mindie_agent.sim.prediction.tensors import affine_result
    from mindie_agent.sim.schema.operators import TensorPrecisionABI

    model = _model()
    plan = model.layer_plans[0]
    view = RequestView("req_ssa", 4, 8, True, "decode")
    b = LogicalBuilder("b4", plan, 0, (view,), model, "decode")
    assert "_nodes" not in vars(b)

    vec = b.vector_logical("act", (), 64, 2.0, dtype="bf16", shape=Slot.of((4, 16)))
    pview = b.parameter_view_logical("w", (16, 16), "bf16")
    tval = TensorValue(vec.op_id, DTypeCode.BF16, TensorLayout.contiguous((4, 16)))
    tview = b.tensor_view_logical("slice_v", tval)
    store = b.store_logical("kv_put", (vec.op_id,), 4, 64.0, "bf16", cache_kind="gqa")
    comm = b.communicate_logical("ar", (vec.op_id,), 1024.0, "allreduce", axis="tp")
    mat = b.matrix_logical("proj", (vec.op_id,), 4, 16, 16)
    work = b.work_logical("attn", (vec.op_id,), (4, 16), flops=512.0, vector=32.0, read=128.0, write=64.0)
    for node in (vec, pview, tview, store, comm, mat, work):
        assert isinstance(node, LogicalOpNode)
    assert vec.execution.lowering.resource_work.value.aiv_ops == 128.0
    assert comm.execution.lowering.resource_work.value.hccl_bytes == 1024.0
    assert mat.execution.lowering.resource_work.value.total_aic_flops > 0.0
    assert store.execution.attention.cache_kind.value == "gqa"
    assert work.execution.lowering.resource_work.value.total_hbm_bytes == 192.0

    # Pure SSA emit_vector appends directly onto LogicalBuilder.nodes with typed resource work.
    vec_id = b.emit_vector("emitted_vec", (), 32, 1.0, dtype="bf16")
    assert b.nodes[-1].op_id == vec_id and b.nodes[-1].execution.lowering.resource_work.value.aiv_ops == 32.0

    realization = AffinePortRealization(
        port_name="input",
        source=Slot.of(BitAffineIndexMap(domain_shape=(4, 16), stride_bits=(256, 16), base_offset_bits=0, elem_bits=16)),
        required_dtype=DTypeCode.BF16,
    )
    aff_node = affine_result(vec, realization)
    assert isinstance(aff_node, LogicalOpNode) and aff_node.ports.affine_realizations == (realization,)

    dense = _dense_affine_result_logical(vec, (4, 16), DTypeCode.BF16, realization)
    assert isinstance(dense, LogicalOpNode) and dense.ports.affine_realizations == (realization,)

    packed_geom = TensorGeometry(
        PortName("output"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 32)),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((4, 32)), strides=(32, 1), offset=0, storage_shape=Slot.of((4, 32)))),
    )
    packed_node = replace(
        vec,
        logical_outputs=(replace(vec.logical_outputs[0], shape=(4, 32)),),
        ports=OpPortContract(
            tensor_outputs=(packed_geom,),
            packed_projection_slices=(
                PackedProjectionSlice(PortName("q"), IntSpan(0, 4), IntSpan(0, 16)),
                PackedProjectionSlice(PortName("k"), IntSpan(0, 4), IntSpan(16, 32)),
            ),
        ),
    )
    sliced = _packed_slice_realization_logical(packed_node, ("q",), required_dtype=DTypeCode.BF16)
    assert sliced is not None and sliced[0].shape == (4, 16) and sliced[1] == DTypeCode.BF16

    abi = TensorPrecisionABI(
        linear_method="w8a8", input_dtype="int8", weight_dtype="int8", output_dtype="bf16",
        compute_dtype="int8", activation_quant_mode="dynamic_per_token",
    )
    quant_node = _attach_quant_signature_logical(mat, abi)
    assert isinstance(quant_node, LogicalOpNode)
    assert quant_node.quant.linear_method.value == "w8a8"
    assert quant_node.quant.precision_abi_signature.value == abi.abi_signature

    b_kda = LogicalBuilder("kda", plan, 0, (view,), model, "decode")
    q_id = b_kda.emit_vector("q", (), 32, 1.0, dtype="bf16", shape=Slot.of((4, 8)))
    k_id = b_kda.emit_vector("k", (), 32, 1.0, dtype="bf16", shape=Slot.of((4, 8)))
    v_id = b_kda.emit_vector("v", (), 32, 1.0, dtype="bf16", shape=Slot.of((4, 8)))
    g_id = b_kda.emit_vector("g", (), 32, 1.0, dtype="bf16", shape=Slot.of((4, 8)))
    beta_id = b_kda.emit_vector("beta", (), 16, 1.0, dtype="bf16", shape=Slot.of((4, 4)))
    _qkv, _gate, beta_out = kda_nonmixed_affine_realizations_logical(
        b_kda, b_kda.nodes, plan=plan, qkv=(q_id, k_id, v_id), gate=g_id, beta=beta_id,
        tokens=4, heads=4, decode=True, analytical_prefill=False,
        use_beta_sigmoid=False, recover=False, beta_ops=4,
    )
    sig_op = next(op for op in b_kda.nodes if op.op_id == beta_out)
    assert sig_op.semantic_kind == "sigmoid" and sig_op.logical_outputs[0].dtype == DTypeCode.FP32


def test_b4_pred_graph_traffic_prefix_results_mechanism_pure_ssa():
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan, PlannedRecipe, Work
    from mindie_agent.sim.prediction.memory_traffic import seal_model_traffic
    from mindie_agent.sim.prediction.prefix_reads import PrefixReadPlan, apply_prefix_read_plan
    from mindie_agent.sim.prediction.program.stages import KernelProgram
    from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding

    case = compose_case("qwen3-32b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    view = RequestView("req_m", 4, 32, True, "decode")
    b = LogicalBuilder("ssa", case.model.layer_plans[0], 0, (view,), case.model, "decode")

    emb = b.work_logical("emb", (), (4, 16), family="embedding", dtype="bf16", read=128.0, write=128.0)
    receipt = seal_model_traffic(((0, emb, 1),))
    assert receipt.active_weight_bytes >= 0.0 and len(receipt.ranks) == 1

    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", context=32, admission_mode=_PROBE))
    phys_plan = spine.compile_physical_plan(inv.program, inv)
    first_kernel = phys_plan.kernels_by_rank[0][1][0]
    phys_receipt = seal_model_traffic(((0, first_kernel, 1),))
    assert phys_receipt.active_weight_bytes >= 0.0 and len(phys_receipt.ranks) == 1

    kb_phys = resolve_operator_kernel_binding(
        first_kernel, family=first_kernel.family, implementation="", arch_family="A3",
    )
    assert kb_phys is not None and kb_phys.kernel_id
    barrier_node = b.work_logical("sync", (), (1,), family="barrier", dtype="bf16")
    kb_logical = resolve_operator_kernel_binding(
        barrier_node, family="barrier", implementation="", arch_family="A3",
    )
    assert kb_logical is not None and kb_logical.backend == "Logical"

    attn_node = b.work_logical("attn", (emb.op_id,), (4, 16), family="attention", dtype="bf16", read=4096.0, write=256.0)
    plan_pr = PrefixReadPlan(
        logical_query_bytes=4096.0, unique_hbm_bytes=1024.0, l2_to_core_bytes=2048.0,
        query_read_bytes=128.0, scale_read_bytes=0.0, write_bytes=256.0, workspace_bytes=0.0,
        reuse_mechanism="l2_prefix_reuse", read_reuse_applied=True,
    )
    updated_attn = apply_prefix_read_plan(attn_node, plan_pr)
    assert isinstance(updated_attn, LogicalOpNode)
    assert updated_attn.execution.attention.attention_traffic_plan.present
    assert updated_attn.execution.lowering.resource_work.value.total_hbm_bytes == 1024.0 + 256.0

    recipe = PlannedRecipe.from_logical(
        lambda node, geom: OperatorPlan(
            work=Work(matrix={"bf16": 2048.0}, resources={"vector": 64.0, "hbm": 512.0, "mte2": 256.0, "mte3": 128.0, "link": 32.0}),
            program=lambda ctx: KernelProgram(()),
        ),
    )
    prepared_node, _op_plan = recipe.prepare(emb, Geometry(compute_units=24))
    assert isinstance(prepared_node, LogicalOpNode)
    rw = prepared_node.execution.lowering.resource_work.value
    assert (rw.total_aic_flops, rw.aiv_ops, rw.total_hbm_bytes, rw.mte3_bytes, rw.hccl_bytes) == (2048.0, 64.0, 512.0, 128.0, 32.0)


def test_b4_pred_graph_capture_rewrite_and_analysis_pure_ssa():
    from mindie_agent.sim.ir.bindings import PortName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import (
        AttentionTensorView,
        MatrixEpilogueContract,
        PhysicalCaptureDeclaration,
    )
    from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
    from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract
    from mindie_agent.sim.ir.provenance import OpaqueProvenance, ProvenanceRecord
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.prediction.frontend.iteration import LogicalIterationWork
    from mindie_agent.sim.prediction.graph import GraphPolicy, annotate_geometry
    from mindie_agent.sim.prediction.graph_analysis import (
        _dominant_role,
        _graph_submission_order,
        _has_mixed_none_capture,
        _is_eager_moe_dispatch_logical,
        _is_routed_expert_node_logical,
        _validate_graph,
        rebind_analysis_requests_many,
    )
    from mindie_agent.sim.prediction.rewrite import (
        RewritePipeline,
        _nodes_replica_isomorphic,
        _rebind_native_fusion_replica_any,
    )
    from mindie_agent.sim.schema.workload import IterationPlan

    case = compose_case("qwen3-32b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    v0 = RequestView("req_0", 2, 16, True, "decode")
    v1 = RequestView("req_1", 2, 16, True, "decode")
    b = LogicalBuilder("g", case.model.layer_plans[0], 0, (v0,), case.model, "decode")

    # 1. graph.py: annotate_geometry scales epilogue aiv_ops + GraphPolicy.apply pure SSA
    gemm = b.work_logical("mm", (), (2, 8, 16), family="gemm", dtype="bf16", flops=1024.0, vector=32.0)
    gemm = replace(gemm, quant=replace(gemm.quant, matrix_epilogue=Slot.of(MatrixEpilogueContract(operations_per_output=2.0))))
    (scaled,) = annotate_geometry((gemm,), active_rows=2, physical_rows=4)
    assert isinstance(scaled, LogicalOpNode)
    assert scaled.execution.lowering.resource_work.value.aiv_ops == 64.0
    assert scaled.capture.value.graph_physical_query_rows.value == 4

    attn = b.work_logical("attn", (gemm.op_id,), (2, 16), family="attention", dtype="bf16", read=512.0)
    attn = replace(attn, execution=replace(attn.execution, attention=OpAttentionContract(
        attention_tensor_view=Slot.of(AttentionTensorView(kind=Slot.of("paged_gqa"), block_table=Slot.of(TensorGeometry(PortName("block_table"))))),
    )))
    applied_full = GraphPolicy().apply((gemm, attn), "full", case.runtime)
    assert all(n.capture.value.graph_captured.value for n in applied_full)
    assert applied_full[1].capture.value.requires_mutable_task_update.value is True
    applied_pw = GraphPolicy().apply((gemm, attn), "piecewise", case.runtime)
    assert applied_pw[0].capture.value.graph_captured.value is True
    assert applied_pw[1].capture.value.graph_captured.value is False

    # 2. rewrite.py: slotted isomorphism (0 semantic_projection), control_deps sensitivity, apply_logical
    gemm_r1 = replace(gemm, requests=("req_1",), provenance=OpaqueProvenance((ProvenanceRecord("replica", "1"),)))
    assert _nodes_replica_isomorphic(gemm, gemm_r1)
    assert not _nodes_replica_isomorphic(gemm, replace(gemm_r1, control_deps=("fence",)))
    rebound = _rebind_native_fusion_replica_any((gemm,), (scaled,), (gemm_r1,))
    assert rebound is not None and rebound[0].requests == ("req_1",)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", context=16, admission_mode=_PROBE))
    rewritten = RewritePipeline().apply_logical(inv.base)
    assert rewritten.logical_nodes and rewritten.executable_nodes
    first_node = rewritten.executable_nodes[0][1][0]
    seq_ctx = rewritten.sequence_context(0, first_node)
    assert isinstance(seq_ctx, dict) and seq_ctx["requests"] and seq_ctx["padded_tokens"] >= 1

    # 3. graph_analysis.py: pure SSA role, validation/topo with control_deps, rebind, MoE predicates
    assert _dominant_role(gemm) == "cube"
    comm_node = b.communicate_logical("comm", (gemm.op_id,), 256.0, "allreduce")
    assert _dominant_role(comm_node) == "communication"
    ctrl_consumer = replace(attn, data_deps=(), control_deps=(gemm.op_id,), stream="aux")
    _validate_graph((gemm, ctrl_consumer), ())
    ordered = _graph_submission_order((ctrl_consumer, gemm), {})
    assert tuple(n.op_id for n in ordered) == (gemm.op_id, ctrl_consumer.op_id)
    rebound_map = rebind_analysis_requests_many((gemm,), (v0,), {1: (v1,)})
    assert rebound_map[1][0].requests == ("req_1",)

    routed_ok = replace(gemm, semantic_kind="grouped_gemm", layer_idx=0)
    routed_neg = replace(routed_ok, layer_idx=-1)
    assert _is_routed_expert_node_logical(routed_ok) and not _is_routed_expert_node_logical(routed_neg)
    disp = replace(
        b.work_logical("expert_dispatch", (), (2, 16), family="alltoall"),
        role="prefill", execution=replace(gemm.execution, moe=OpMoeContract(ffn_role=Slot.of("expert_dispatch"))),
    )
    disp_ov = replace(disp, op_id="layer0.expert_dispatch_overlap")
    assert _is_eager_moe_dispatch_logical(disp) and not _is_eager_moe_dispatch_logical(disp_ov)
    cap_none = replace(gemm, capture=Slot.of(PhysicalCaptureDeclaration(graph_captured=Slot.of(True), graph_replay_scope=Slot.of("none"))))
    assert _has_mixed_none_capture(LogicalIterationWork((), IterationPlan((v0,)), 1, 2, 2, EMPTY_SLOT, "graph", "none"), (cap_none,))
    assert ResourceWorkTerms(aiv_ops=1.0).total_aiv_ops == 1.0


def test_b4_pred_graph_ast_purity_lock():
    import ast
    from pathlib import Path

    pred_dir = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction"
    owned = (
        "graph.py", "graph_analysis.py", "lowering.py", "mechanism.py", "memory_traffic.py",
        "prefix_reads.py", "projections.py", "results.py", "rewrite.py", "tensors.py",
    )
    rewrite_tree = ast.parse((pred_dir / "rewrite.py").read_text(encoding="utf-8"))
    for call in ast.walk(rewrite_tree):
        if isinstance(call, ast.Call):
            fn_name = call.func.attr if isinstance(call.func, ast.Attribute) else (call.func.id if isinstance(call.func, ast.Name) else "")
            assert fn_name != "semantic_projection", f"forbidden semantic_projection call at rewrite.py:{call.lineno}"

    for fname in ("lowering.py", "projections.py"):
        tree = ast.parse((pred_dir / fname).read_text(encoding="utf-8"))
        imported = {alias.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for alias in n.names}
        assert imported.isdisjoint({"vector_op", "cache_store_op", "comm_op"}), (fname, imported)

    deleted_dead = {"verify_operator", "ReplayExecutionPrograms", "plan_index_key_traffic"}
    for fname in owned:
        tree = ast.parse((pred_dir / fname).read_text(encoding="utf-8"))
        defs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assert defs.isdisjoint(deleted_dead), (fname, defs & deleted_dead)
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.endswith("_logical"):
                bad = [
                    (sub.lineno, sub.attr) for sub in ast.walk(fn)
                    if isinstance(sub, ast.Attribute) and sub.attr in {"recipe", "local_shape", "precision_abi"}
                ]
                assert not bad, (fname, fn.name, bad)

