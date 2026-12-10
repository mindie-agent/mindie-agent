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
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.catalog.qwen4_exp import lower_ple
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
    expand_a5_clipped_swiglu_chain,
    gated_activation,
    situ_eager_chain,
    unfused_geglu,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _attention_tensor_view,
    _store_cache,
    _typed_attention_view,
)
from mindie_agent.sim.prediction.frontend.moe_transport_builders import _MoeTokenPartition
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
from mindie_agent.sim.prediction.tensors import TensorLowering
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.parallel import LinearShardingPlan, ParallelSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _model(name="qwen3-32b"):
    return compose_case(name, "a5", options={"admission_mode": _PROBE}).model


def _producer(name, shape, dtype):
    return vector_op(
        op_id=name, deps=(), stage=0, layer=0, requests=("req",), phase="decode", family="view",
        recipe="affine_test_input", ops_per_element=0, elements=TensorLayout.contiguous(shape).elements,
        dtype=dtype, shape=Slot.of(shape),
    )


def test_gated_slices_keep_their_offsets_and_launch_multiplicity():
    source_bf16 = _producer("packed", (3, 16), "bf16")
    situ_plan = replace(
        _model().layer_plans[0], activation_situ_beta=4.0,
        activation_situ_linear_beta=Slot.of(25.0),
    )
    situation = situ_eager_chain(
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
    assert situation[5].deps == (situation[0].op_id,)
    situ_prepared = _rank_inputs(RankOps(0, (source_bf16, *situation)))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in situ_prepared.affine.transfers.values()
    ] == [("Slice", 0, 48), ("Slice", 128, 48)]
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in situ_prepared.affine.verdicts.values())

    single_bf16 = _producer("packed", (1, 16), "bf16")
    single_situ = situ_eager_chain(
        plan=situ_plan, op_id="situ_1row", deps=(single_bf16.op_id,), rows=1, width=8, dtype="bf16",
        stage=0, requests=("req",), phase="decode",
    )
    single_situ_prepared = _rank_inputs(RankOps(0, (single_bf16, *single_situ)))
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
        base = gated_activation(
            plan=clipped_plan, op_id=f"clip_{rows}", deps=(src.op_id,), rows=rows, width=8,
            dtype="bf16", stage=0, requests=("req",), phase="decode", recipe="swiglu",
        )
        base = replace(base, execution=replace(base.execution, moe=OpMoeContract(ffn_category=Slot.of("dense"))))
        expanded = expand_a5_clipped_swiglu_chain((base,))
        assert tuple(op.execution.lowering.native_implementation.value.native_kinds[0] for op in expanded) == (
            "ClipByValueV2", "ClipByValueV2", "Muls", "Sigmoid", "Mul", "Add", "Mul",
        )
        clip_prepared = _rank_inputs(RankOps(0, (src, *expanded)))
        assert [
            (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
            for transfer in clip_prepared.affine.transfers.values()
        ] == expect_transfers
        assert len(clip_prepared.affine.verdicts) == 2
        assert all(isinstance(v, expect_witness) for v in clip_prepared.affine.verdicts.values())

    source = _producer("packed", (3, 16), "fp32")
    geglu = unfused_geglu(
        op_id="geglu", deps=(source.op_id,), rows=3, width=8, stage=0, layer=0,
        requests=("req",), dtype="fp32", phase="decode",
    )
    assert geglu[0].ports.affine_realizations[0].shared_temporary == "geglu.gate"
    assert geglu[1].ports.affine_realizations[0].shared_temporary == "geglu.up"
    geglu_prepared = _rank_inputs(RankOps(0, (source, *geglu)))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in geglu_prepared.affine.transfers.values()
    ] == [("Slice", 0, 96), ("Slice", 256, 96)]
    assert len(geglu_prepared.affine.verdicts) == 2
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in geglu_prepared.affine.verdicts.values())

    single_fp32 = _producer("packed", (1, 16), "fp32")
    single_geglu = unfused_geglu(
        op_id="geglu_1row", deps=(single_fp32.op_id,), rows=1, width=8, stage=0, layer=0,
        requests=("req",), dtype="fp32", phase="decode",
    )
    single_geglu_prepared = _rank_inputs(RankOps(0, (single_fp32, *single_geglu)))
    assert not single_geglu_prepared.affine.transfers
    assert len(single_geglu_prepared.affine.verdicts) == 2
    assert all(isinstance(v, AliasZeroCopyWitness) for v in single_geglu_prepared.affine.verdicts.values())


def test_tensor_lowering_keeps_caller_destination_and_rank_copy_payloads():
    model = _model()
    source = _producer("source", (4, 8), "bf16")
    view = RequestView("req", 4, 0, True, "decode")
    builder = Builder("caller", model.layer_plans[0], 0, (view,), model, "decode")
    builder.add(source)
    tensors = TensorLowering(builder)
    input_value = tensors.result(source.op_id, (4, 8), "bf16")
    packed = tensors.contiguous(input_value.permute((1, 0)), "transpose", reason="layout_conversion")
    result = tensors.copy_into(packed, TensorValue("", DTypeCode.BF16, packed.layout), "write")
    prepared = _rank_inputs(RankOps(0, tuple(builder.ops)))
    destination = builder.ops[-2]
    assert destination.family == "barrier" and not destination.deps
    assert destination.op_id not in prepared.executable_edges
    transpose, copy = prepared.affine.transfers.values()
    assert (transpose.kind, copy.kind) == ("Transpose", "ViewCopy")
    assert copy.source.alloc_id == transpose.destination.alloc_id
    assert copy.destination.alloc_id == "caller.write.destination.destination"
    assert copy.destination_version == result.state_version.value == 1

    target = _producer("target", (8, 8), "bf16")
    builder.add(target)
    allocation = tensors.result(target.op_id, (8, 8), "bf16")
    tensors.copy_into(input_value, allocation.narrow(0, 0, 4), "first_write")
    tensors.copy_into(input_value, allocation.narrow(0, 4, 4), "second_write")
    assert builder.ops[-2].family == "view"
    first, second = tuple(_rank_inputs(RankOps(0, tuple(builder.ops))).affine.transfers.values())[-2:]
    assert first.destination.alloc_id == second.destination.alloc_id == "target.output"
    assert (first.destination_version, second.destination_version) == (1, 2)
    assert second.destination.offset_bits == 512

    published = tensors.copy_into(packed, TensorValue("", DTypeCode.BF16, packed.layout, output="caller:y"), "publish")
    writer = builder.ops[-1]
    prepared = _rank_inputs(RankOps(0, tuple(builder.ops)))
    assert writer.ports.published_call_output.value.value == "y"
    assert writer.op_id == published.producer and writer.op_id in prepared.executable_edges
    assert writer.mte3_bytes == copy.destination.payload_bytes
    assert published.state_version.value == copy.destination_version
    assert all(transfer.consumer_op_id != writer.op_id for transfer in prepared.affine.transfers.values())

    partition = _MoeTokenPartition(4, 2, 2, "copy")
    shard = _producer("shard", (2, 8), "bf16")
    ops = partition.finalize(prefix="moe", source=shard.op_id, width=8, stage=0, layer=0,
                             requests=("req",), phase="decode", dtype="bf16")
    copies = tuple(_rank_inputs(RankOps(0, (shard, *ops))).affine.transfers.values())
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
    _store_cache(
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
    for ops in invocation.graphs.values():
        logits, = (op for op in ops if op.op_id == "logits")
        assert logits.ports.output_shape.value == (2, 2, case.model.vocab_size // 2)


def test_ple_transposes_prefill_and_leaves_unpinned_decode_unmodified():
    case = compose_case("qwen3.8-flash-next", "a5", options={"admission_mode": _PROBE, "tp": 1})
    layer = case.model.layer_plans[case.model.engram.value.tables[0].layer_id]
    for phase in ("prefill", "decode"):
        view = RequestView("req", 4, 0, True, phase)
        ops, exit_id = lower_ple(
            prefix="ple", plan=layer, stage=0, deps="residual", model=case.model,
            parallel=ParallelSpec(), quant=case.model.quant.value, mode=phase, padded_tokens=4,
            views=(view,), runtime=Slot.of(case.runtime),
        )
        conv = next(op for op in ops if op.op_id == exit_id)
        source = _producer("residual", (4, case.model.hidden_size), case.model.activation_dtype)
        transfers = _rank_inputs(RankOps(0, (source, *ops))).affine.transfers.values()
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
