# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-artifact parity tests for DeepSeek-V4.1 attention, RoPE, router, scatter, and padding."""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PagedMlaPhysics
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
)

_A3 = "ascend910_9392"
_A5 = "ascend950dt_9582"
_DSV41 = "deepseek-v4.1-flash"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_LAYERS = 4
_PROMPT_TOKENS = 512
_OUTPUT_TOKENS = 8
_CONCURRENCY_EVEN = 2
_PADDED_ACTIVE_ROWS = 3
_PADDED_BUCKET_ROWS = 4
_ROPE_WIDTH = 64
_INDEX_HEADS = 32
_SCATTER_COORD_COLS = 2
_TTFT_SLO_MS = 2000


def _compose(model: str, sku: str, **overrides: object):
    options: dict[str, object] = {
        "layers": _LAYERS,
        "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _CONCURRENCY_EVEN,
        "admission_mode": _PROBE,
    }
    options.update(overrides)
    return compose_pred_case(model, sku, options=options)


def _op_suffix(node: LogicalOpNode) -> str:
    return node.op_id.rsplit(".", 1)[-1]


def _resolve_ops(
    case, *, phase: Literal["decode", "prefill"] = "decode", q_len: int = 1, concurrency: int = _CONCURRENCY_EVEN,
) -> tuple[LogicalOpNode, ...]:
    invocation = resolve_pred_invocation(
        case,
        StepRequest(phase, q_len, _PROMPT_TOKENS, concurrency, scope="body", admission_mode=_PROBE),
    )
    return invocation.logical_graph.nodes_by_rank[0][1]


def _partial_rotaries(ops: tuple[LogicalOpNode, ...]) -> list[LogicalOpNode]:
    return [
        op for op in ops if op.semantic_kind == "rotary" and op.execution.lowering.native_call.present
        and op.execution.lowering.native_call.value.abi_id == Slot.of(cann_symbols.InplacePartialRotaryMul)
    ]


def _bank_stores(ops: tuple[LogicalOpNode, ...]) -> list[LogicalOpNode]:
    stores = [
        (op, g.port.value) for op in ops for g in op.port_geometries
        if g.direction == "inout" and g.port.value in {"ori_kv", "cmp_kv"}
    ]
    # Layers 2 and 3 share the compressed bank owned by layer 2.
    assert [op.layer_idx for op, bank in stores if bank == "ori_kv"] == [0, 1, 2, 3]
    assert [op.layer_idx for op, bank in stores if bank == "cmp_kv"] == [2]
    return [op for op, _ in stores]


def test_d1_a3_partial_rotary_across_all_sites_and_pcp_prefill() -> None:
    case = _compose(_DSV41, _A3, quant="w8a8")
    ops = _resolve_ops(case)
    rotaries = _partial_rotaries(ops)
    recipes = {_op_suffix(op) for op in rotaries}
    assert {
        "q_rotary", "kv_rotary", "compress_rotary",
        "index_rotary", "index_query_rotary", "output_inverse_rotary",
    } <= recipes
    for op in rotaries:
        call = op.execution.lowering.native_call.value
        assert call.implementation == Slot.of("inplace_partial_rotary_mul")
        assert call.native_kinds == ("InplacePartialRotaryMul",)
        assert op.ports.native_tensor_view.value == call.inputs[0] == call.outputs[0]
        assert tuple(g.port.value for g in call.inputs) == ("input", "cos", "sin")
        assert all(g.shape.value == (_CONCURRENCY_EVEN, 1, 1, _ROPE_WIDTH) for g in call.inputs[1:])
        assert op.semantics.present and isinstance(op.semantics.value, RotaryPositionalSemantics)
        assert op.semantics.value.rope_variant == "interleaved_1d"
        if _op_suffix(op) == "index_rotary":
            assert len(op.logical_outputs[0].shape) == 2 and op.ports.native_tensor_view.present
    assert not any(_op_suffix(op) == "output_inverse_rotary_neg_sin" for op in ops)
    l1_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", layers=1, concurrency=1)
    l1_ops = _resolve_ops(l1_case, concurrency=1)
    assert _partial_rotaries(l1_ops)
    assert any(_op_suffix(op) == "output_inverse_rotary_neg_sin" for op in l1_ops)
    v4_case = _compose("deepseek-v4-flash-0731", _A5, quant="fp8", concurrency=1)
    assert _partial_rotaries(_resolve_ops(v4_case, concurrency=1))
    v32_case = _compose("deepseek-v3.2", _A5, quant="fp8", concurrency=1)
    assert not _partial_rotaries(_resolve_ops(v32_case, concurrency=1))

    pcp_case = _compose(
        _DSV41, _A3, quant="w8a8", pcp=2, tp=1, dp=1, ep=2, sp=False,
        concurrency=1, role="pd_prefill", ttft_slo_ms=_TTFT_SLO_MS,
    )
    pcp_ops = resolve_pred_invocation(
        pcp_case,
        StepRequest("prefill", _PROMPT_TOKENS, 0, 1, scope="model", admission_mode=_PROBE),
    ).logical_graph.nodes_by_rank[0][1]
    pcp_compress_rotaries = [op for op in pcp_ops if _op_suffix(op) == "compress_rotary"]
    assert pcp_compress_rotaries
    assert all(op in _partial_rotaries(pcp_ops) for op in pcp_compress_rotaries)


def test_d1_a5_emits_typed_neg_sin_before_output_inverse_rotary() -> None:
    case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", concurrency=_PADDED_ACTIVE_ROWS, graph_capture_mode="full",
    )
    ops = _resolve_ops(case, concurrency=_PADDED_ACTIVE_ROWS)
    neg_ops = [op for op in ops if _op_suffix(op) == "output_inverse_rotary_neg_sin"]
    assert [op.layer_idx for op in neg_ops] == list(range(_LAYERS))
    for neg in neg_ops:
        assert neg.semantic_kind == "elementwise"
        # dsa_v41 slices RoPE tables at swa.num_actual_tokens. The full
        # graph reserves the padded bucket independently of that slice.
        assert neg.capture.value.graph_active_query_rows == Slot.of(_PADDED_ACTIVE_ROWS)
        assert neg.capture.value.graph_physical_query_rows == Slot.of(_PADDED_BUCKET_ROWS)
        output, = neg.logical_outputs
        assert output.dtype == DTypeCode.FP32
        assert output.shape == (_PADDED_ACTIVE_ROWS, 1, 1, _ROPE_WIDTH)
        assert neg.semantics.present and isinstance(neg.semantics.value, VectorSemantics)
        assert len(neg.semantics.value.terms) == 1
        assert neg.semantics.value.terms[0].kind == "unary"
        assert neg.semantics.value.terms[0].operation == "neg"
        assert neg.execution.lowering.native_kind == Slot.of(SymbolName("Neg"))
        assert neg.execution.lowering.aclnn_symbol == Slot.of(SymbolName("aclnnNeg"))
        assert neg.execution.lowering.native_implementation.present
        assert neg.execution.lowering.native_implementation.value.abi_id == Slot.of("aclnnNeg")
        assert neg.data_deps == ()
        assert tuple(edge.predecessor.value for edge in neg.ports.control_edges.value_or(())) == neg.control_deps
        inv, = (
            op for op in _partial_rotaries(ops)
            if op.layer_idx == neg.layer_idx and _op_suffix(op) == "output_inverse_rotary"
        )
        assert neg.op_id in inv.data_deps and neg.op_id not in inv.control_deps
        sin, = (p for p in inv.ports.tensor_inputs if p.port == PortName("sin"))
        assert (sin.producer, sin.producer_port) == (Slot.of(NodeId(neg.op_id)), Slot.of(PortName(output.name)))
        assert (sin.dtype.value, sin.shape.value) == (DTypeCode.FP32, output.shape)
        assert (neg.op_id, output.name) in {(owner, port) for _, owner, port in inv.input_producers}


def test_d2_sqrtsoftplus_router_declares_moe_gating_topk_hash_variant() -> None:
    for sku, quant in ((_A3, "w8a8"), (_A5, "mxfp8_mxfp4")):
        case = _compose(_DSV41, sku, quant=quant)
        ops = _resolve_ops(case)
        routers = [op for op in ops if _op_suffix(op) == "moe_gating_topk"]
        assert len(routers) == _LAYERS
        for op in routers:
            assert op.execution.kernels.present and op.execution.kernels.value.routing.present
            routing = op.execution.kernels.value.routing.value
            assert routing.variant == "moe_gating_topk_hash"
            assert routing.norm_type == "sqrtsoftplus"
            assert routing.selection_mode == "score"
            assert op.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.MoeGatingTopKHash))
            call = op.execution.lowering.native_call.value
            assert call.native_kinds == ("MoeGatingTopKHash",)
            assert tuple(inp.port.value for inp in call.inputs) == ("x",)
            assert call.abi_id == Slot.of(cann_symbols.MoeGatingTopKHash)


@pytest.mark.parametrize(("tp", "expected_heads"), ((1, 64), (2, 32), (4, 16)))
@pytest.mark.parametrize(
    ("stack_version", "expected_kernel"),
    (
        (None, "SparseFlashMla"),
        (StackReleasePin.ASCEND_V0340RC1.value, "SparseFlashMla"),
        (StackReleasePin.ASCEND_NIGHTLY.value, "SparseFlashMlaVllm"),
    ),
)
def test_d3_a3_sparse_flash_mla_head_tiling_and_release_pin_dispatch(
    tp: int, expected_heads: int, stack_version: str | None, expected_kernel: str,
) -> None:
    extra: dict[str, object] = {"quant": "w8a8", "tp": tp, "ep": tp, "sp": False}
    if stack_version is not None:
        extra["stack_version"] = stack_version
    case = _compose(_DSV41, _A3, **extra)
    _, _, graph, plan = compile_pred_step(
        case, StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY_EVEN, scope="body", admission_mode=_PROBE),
    )
    attns = [op for op in graph.nodes_by_rank[0][1] if op.semantic_kind == "mla"]
    assert [op.layer_idx for op in attns] == list(range(_LAYERS))
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    hw = resolve_hardware_env(_A3)
    for op in attns:
        kernel = kernels[op.op_id]
        assert kernel.abi_binding.device_kernel_expansion == (expected_kernel,)
        assert kernel.abi_binding.aclnn_symbol == cann_symbols.SparseFlashMla
        assert op.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.SparseFlashMla))
        contract = op.execution.attention.attention_contract.value
        assert contract.abi.value == cann_symbols.SparseFlashMla
        ports = {inp.port.value: inp for inp in op.ports.tensor_inputs}
        assert ports["q"].producer.present and ports["k"].producer.present
        assert ports["q"].shape.value == (_CONCURRENCY_EVEN, expected_heads, 512)
        assert any(g.direction == "input" and g.port.value == "ori_kv" for g in op.port_geometries)
        geom = contract.geometry
        assert geom.num_q_heads == expected_heads
        assert geom.batch_size == len(op.requests) == _CONCURRENCY_EVEN
        assert geom.mla.present and geom.arithmetic_widths() == (512, 512)
        assert geom.mla.value.qk_rope_head_dim == 0
        assert geom.paged.value.cmp_ratio == (1 if op.layer_idx < 2 else 2)
        assert geom.kv_layout == "PA_BBND" and geom.kv_dtype == DTypeCode.BF16
        # The 128-token window is separate from the ratio-2 history bank.
        pairs = _CONCURRENCY_EVEN * (128 + (0 if op.layer_idx < 2 else _PROMPT_TOKENS // 2))
        assert geom.visible_pairs() == pairs
        if tp == 1 and stack_version is None:
            expected_flops = 2 * pairs * expected_heads * (512 + 512)
            assert PagedMlaPhysics().build_program(kernel, hw).total_work.total_aic_flops >= expected_flops
    for c2 in (attns[2], attns[3]):
        c2_ports = {inp.port.value: inp for inp in c2.ports.tensor_inputs}
        assert {"q", "k", "cmp_kv", "topk_indices"} <= set(c2_ports)
        assert c2_ports["topk_indices"].producer.present and c2_ports["cmp_kv"].producer.present


def test_d3_a5_mqsmla_kernel_dispatch_provider_gate_and_ngp_head_guard() -> None:
    dsl_case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", feature_track="proposed", tp=1, ep=1, installed_providers=["tilelang"],
    )
    assert "tilelang" in dsl_case.runtime.environment_declaration.packages.installed_providers
    no_tl_case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", feature_track="proposed", tp=1, ep=1, installed_providers=[],
    )
    assert "tilelang" not in no_tl_case.runtime.environment_declaration.packages.installed_providers
    no_tl = [op for op in _resolve_ops(no_tl_case) if op.semantic_kind == "mla"]
    assert len(no_tl) == _LAYERS
    assert all(op.execution.attention.attention_contract.value.abi.value == cann_symbols.MixedQuantSparseFlashMla for op in no_tl)
    _, _, graph, plan = compile_pred_step(
        dsl_case, StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY_EVEN, scope="body", admission_mode=_PROBE),
    )
    dsl_ops = graph.nodes_by_rank[0][1]
    mqsmla_ops = [op for op in dsl_ops if op.semantic_kind == "mla"]
    assert len(mqsmla_ops) == _LAYERS
    hw_a5 = resolve_hardware_env(_A5)
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    for store in _bank_stores(dsl_ops):
        bank, = (g.port.value for g in store.port_geometries if g.direction == "inout")
        assert store.execution.memory.cache_row_bytes.value == {"ori_kv": 544, "cmp_kv": 320}[bank]
    for op in mqsmla_ops:
        kernel = kernels[op.op_id]
        assert kernel.abi_binding.device_kernel_expansion == ("MqsmlaKernel",)
        assert op.execution.lowering.native_kind == Slot.of(SymbolName("tilelang_dsl.mixed_quant_sparse_flash_mla"))
        geom = op.execution.attention.attention_contract.value.geometry
        assert geom.mla.present and geom.arithmetic_widths() == (512, 512)
        assert geom.kv_layout == "PA_BBND" and geom.kv_dtype == DTypeCode.FP8_E4M3
        assert geom.paged.value.is_mqsmla_packed == (op.layer_idx >= 2)
        pairs = _CONCURRENCY_EVEN * (128 + (0 if op.layer_idx < 2 else _PROMPT_TOKENS // 2))
        assert geom.visible_pairs() == pairs and geom.num_q_heads == 64
        expected_flops = 2 * pairs * 64 * (512 + 512)
        assert PagedMlaPhysics().build_program(kernel, hw_a5).total_work.total_aic_flops >= expected_flops
    # PP=2 stage 1 preserves topk_transfer producer.
    pp2_case = _compose(_DSV41, _A3, quant="w8a8", layers=6, pp=2, tp=1, ep=1, sp=False)
    pp2_ops = resolve_pred_invocation(
        pp2_case,
        StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY_EVEN, scope="body", admission_mode=_PROBE),
    ).logical_graph.nodes_by_rank[0][1]
    s1_l3 = next(op for op in pp2_ops if op.stage == 1 and op.layer_idx == 3 and op.semantic_kind == "mla")
    s1_ports = {inp.port.value: inp.producer for inp in s1_l3.ports.tensor_inputs}
    assert s1_ports["topk_indices"] == Slot.of(NodeId("s1.l3.topk_transfer"))


@pytest.mark.parametrize(("sku", "quant", "tp", "sizes"), (
    (_A3, "w8a8", 1, (1024, 128, 2)),
    (_A3, "w8a8", 2, (1024, 128, 2)),
    (_A5, "fp8", 1, (320, 64, 4)),
))
@pytest.mark.parametrize(("context", "completed"), ((512, 0), (513, 2)))
def test_shared_pp_cache_uses_update_slots_and_imports_all_planes(
    sku: str, quant: str, tp: int, sizes: tuple[int, int, int], context: int, completed: int,
) -> None:
    """The PP payload is T rows per plane, independent of past KV and masked writes."""
    case = _compose(_DSV41, sku, quant=quant, layers=6, pp=2, tp=tp, ep=tp, sp=False)
    _, _, graph, plan = compile_pred_step(
        case, StepRequest("decode", 1, context, _CONCURRENCY_EVEN, scope="body", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    nodes = {op.op_id: op for op in graph.nodes_by_rank[0][1]}
    consumer = nodes["s1.l3.attn"]
    sources = {p.port.value: p.producer.value.value for p in consumer.ports.tensor_inputs if p.producer.present}
    assert sources["cmp_kv"] == "s1.l3.long_kv_2_import"
    assert sources["topk_indices"] == "s1.l3.topk_transfer"
    assert nodes["s0.l2.compressed_cache_store"].execution.attention.valid_store_rows == Slot.of(completed)
    send_bytes = {
        op.op_id: op.sharding.wire_bytes.value for op in nodes.values()
        if op.semantic_kind == "pp_p2p" and op.op_id.startswith("s1.l3.")
    }
    selects = {"topk": 512 * 4, "topk_lengths": 4}
    planes = dict(zip(("long_kv_2", "index_k_2", "index_scale_2"), sizes, strict=True))
    suffix = ".shard" if tp > 1 else ""
    assert send_bytes == {
        f"s1.l3.{name}_transfer{suffix}": _CONCURRENCY_EVEN * width // tp
        for name, width in (planes | selects).items()
    }
    for name in planes:
        imported = nodes[f"s1.l3.{name}_import"]
        assert imported.data_deps == (f"s1.l3.{name}_transfer",)
        assert imported.execution.attention.valid_store_rows == Slot.of(completed)
        assert imported.op_id in (*consumer.data_deps, *consumer.control_deps)
        assert imported.execution.lowering.native_kind == Slot.of(SymbolName("ScatterNdUpdateSk"))
    assert "s1.l3.topk_lengths_transfer" in (*consumer.data_deps, *consumer.control_deps)
    if sku == _A5:
        # Group scales are part of each physical row; window FP8 bank publishes logical (T, 512) FP8_E4M3 + 544B physical row.
        win_store = nodes["s0.l2.kv_cache_store"]
        win_payload, = win_store.logical_outputs
        assert win_payload.dtype == DTypeCode.FP8_E4M3 and win_payload.shape == (_CONCURRENCY_EVEN, 512)
        assert win_store.execution.memory.cache_row_bytes == Slot.of(544.0)
        cmp_store = nodes["s0.l2.compressed_cache_store"]
        cmp_payload, = cmp_store.logical_outputs
        assert cmp_payload.dtype == DTypeCode.UINT8 and cmp_payload.shape == (_CONCURRENCY_EVEN, 320)
        assert cmp_payload.logical_bytes == 320 * _CONCURRENCY_EVEN
    else:
        kernels = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
        for name, row_bytes in (("index_cache_store", 128), ("index_scale_store", 2)):
            scatter = kernels[f"s0.l2.{name}"]
            spec = scatter.spec
            assert spec.kind == "cache_commit" and spec.tokens == completed
            assert spec.slot_count == spec.index_input_rows == _CONCURRENCY_EVEN
            assert spec.tokens * spec.row_bytes == completed * row_bytes
            cache, slots, updates = scatter.input_ports
            assert slots.logical_shape == (_CONCURRENCY_EVEN, 2) and slots.dtype == DTypeCode.INT32
            for invalid in (
                replace(scatter, spec=replace(spec, tokens=_CONCURRENCY_EVEN - completed)),
                replace(scatter, input_ports=(cache, replace(slots, dtype=DTypeCode.INT64), updates)),
                replace(scatter, input_ports=(cache, replace(slots, logical_shape=(_CONCURRENCY_EVEN,)), updates)),
            ):
                with pytest.raises(ModelingError, match="index_cache_scatter"):
                    kernel_work_totals(invalid)


@pytest.mark.parametrize(("sku", "quant"), ((_A3, "w8a8"), (_A5, "fp8")))
@pytest.mark.case_timeout(60)
def test_candidate_block_selection_and_cache_are_local_after_pp_import(sku: str, quant: str) -> None:
    """A cut at L22 separates candidate production at L20 from filtering at L24."""
    case = _compose(_DSV41, sku, quant=quant, layers=33, pp=3, tp=1, ep=1, sp=False, concurrency=1)
    _, _, graph, plan = compile_pred_step(
        case, StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="body", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    nodes = {op.op_id: op for op in graph.nodes_by_rank[0][1]}
    ranks = {rank: {op.occurrence_key[-1]: op for op in ops} for rank, ops in plan.kernels_by_rank}
    source, consumer = ranks[1]["s1.l20.indexer"], ranks[2]["s2.l24.indexer"]
    outputs = {p.port_name: p for p in source.output_ports}
    inputs = {p.port_name: p for p in consumer.input_ports}
    for port, stem, shape in (
        ("candidate_block_indices", "candidates", (1, 1, 2048)),
        ("candidate_block_length", "candidate_lengths", (1, 1)),
    ):
        transfer, imported = f"s2.l22.{stem}_transfer", f"s2.l22.{stem}_import"
        assert nodes[transfer].input_producers == ((0, source.occurrence_key[-1], port),)
        assert nodes[imported].data_deps == (transfer,)
        assert inputs[port].producer_op_id == imported
        assert inputs[port].logical_shape == outputs[port].logical_shape == shape
    if sku == _A5:
        fold = ranks[2]["s2.l22.index_cache_fold"]
        assert inputs["folded_cache"].producer_op_id == fold.occurrence_key[-1]
        slots, key, scale = fold.input_ports
        assert key.producer_op_id == "s2.l22.index_k_20_import" and key.physical_bytes == 64
        assert scale.producer_op_id == "s2.l22.index_scale_20_import" and scale.physical_bytes == 4
        with pytest.raises(ModelingError, match="fold_indexer_plane_source_mismatch"):
            replace(fold, input_ports=(slots, key, replace(scale, producer_op_id=key.producer_op_id)))
    else:
        assert consumer.abi_binding.abi_verification_basis == "caller_unverified"
        assert consumer.abi_binding.aclnn_symbol == "aclnnVllmAscendQuantLightningIndexerV2"
        assert inputs["k"].producer_op_id == "s2.l22.index_k_20_import"
        assert inputs["k_descale"].producer_op_id == "s2.l22.index_scale_20_import"
        assert inputs["q"].scale_bytes == inputs["k"].scale_bytes == 0
        assert inputs["q_descale"].physical_bytes == 2 * _INDEX_HEADS
        assert inputs["k_descale"].physical_bytes == 2 * (_PROMPT_TOKENS + 1)


def test_d4_three_way_window_compressed_cache_scatter_and_epilog_v2() -> None:
    # 1. A3 BF16 window_compressed -> ScatterNdUpdateSk (int32 [T, 2] indices).
    a3_case = _compose(_DSV41, _A3, quant="w8a8")
    a3_stores = _bank_stores(_resolve_ops(a3_case))
    assert len(a3_stores) == _LAYERS + 1
    for op in a3_stores:
        assert op.semantic_kind == "cache_store"
        assert op.execution.lowering.native_kind == Slot.of(SymbolName("ScatterNdUpdateSk"))
        call = op.execution.lowering.native_implementation.value
        assert call.abi_id == Slot.of("_C_ascend.npu_scatter_nd_update_sk")
        assert call.inputs[1].dtype == Slot.of(DTypeCode.INT32)
        assert call.inputs[1].shape.value[1] == _SCATTER_COORD_COLS

    # 2. A5 BF16 window_compressed -> native ScatterNdUpdate (int64 [T, 2]), no DSL/tilelang, keeps v41_rotary.
    for bf16_opts in ({"quant": "w8a8", "kv_cache_dtype": "bf16"}, {"quant": "bf16"}):
        a5_bf16_case = _compose(_DSV41, _A5, feature_track="proposed", tp=1, ep=1, **bf16_opts)
        assert "tilelang" not in a5_bf16_case.runtime.environment_declaration.packages.installed_providers
        bf16_ops = _resolve_ops(a5_bf16_case)
        assert _partial_rotaries(bf16_ops)
        bf16_attn = [op for op in bf16_ops if op.semantic_kind == "mla"]
        assert len(bf16_attn) == _LAYERS
        assert all(op.execution.attention.attention_contract.value.abi.value == cann_symbols.SparseFlashMla for op in bf16_attn)
        a5_bf16_stores = _bank_stores(bf16_ops)
        assert len(a5_bf16_stores) == _LAYERS + 1
        for op in a5_bf16_stores:
            assert op.semantic_kind == "cache_store"
            assert op.execution.lowering.native_kind == Slot.of(SymbolName("ScatterNdUpdate"))
            call = op.execution.lowering.native_implementation.value
            assert call.abi_id == Slot.of(cann_symbols.ScatterNdUpdate)
            assert call.inputs[1].dtype == Slot.of(DTypeCode.INT64)
            assert call.inputs[1].shape.value[1] == _SCATTER_COORD_COLS

    # 3. A5 FP8/FP4 -> KvCompressEpilogV2.
    a5_fp8_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4")
    a5_fp8_stores = _bank_stores(_resolve_ops(a5_fp8_case))
    assert len(a5_fp8_stores) == _LAYERS + 1
    for op in a5_fp8_stores:
        assert op.semantic_kind == "kv_compress_epilog"
        assert op.execution.lowering.native_kind == Slot.of(SymbolName("KvCompressEpilogV2"))


def test_gate_a_aclgraph_padded_index_weights_use_active_rows() -> None:
    case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", concurrency=_PADDED_ACTIVE_ROWS, graph_capture_mode="full",
    )
    ops = _resolve_ops(case, concurrency=_PADDED_ACTIVE_ROWS)
    by_recipe = {
        _op_suffix(op): op for op in ops if _op_suffix(op) in {"index_weights_fp32", "index_weights_scale"}
    }
    assert set(by_recipe) == {"index_weights_fp32", "index_weights_scale"}
    expected_bytes = _PADDED_ACTIVE_ROWS * _INDEX_HEADS * 4
    for recipe_name, op in by_recipe.items():
        assert op.capture.value.graph_active_query_rows == Slot.of(_PADDED_ACTIVE_ROWS)
        assert op.capture.value.graph_physical_query_rows == Slot.of(_PADDED_BUCKET_ROWS)
        assert op.logical_outputs[0].shape == (_PADDED_ACTIVE_ROWS, _INDEX_HEADS), recipe_name
        assert op.logical_outputs[0].dtype == DTypeCode.FP32, recipe_name
        assert op.logical_outputs[0].logical_bytes == expected_bytes, recipe_name


@pytest.mark.parametrize(("model_name", "sku", "quant"), (
    ("glm-5.3-flash", _A3, "w8a8"), ("kimi-k3.1", _A3, "w8a8"), ("deepseek-v3.2", _A5, "w8a8"),
))
def test_non_v41_models_remain_unaffected_by_v41_dispatch(model_name: str, sku: str, quant: str) -> None:
    case = _compose(model_name, sku, quant=quant, layers=_LAYERS, concurrency=1)
    lowerings = case.runtime.kernels.get("lowerings", {})
    assert isinstance(lowerings, dict) and "v41_rotary" not in lowerings and "mqsmla_attention" not in lowerings
    assert "tilelang" not in case.runtime.environment_declaration.packages.installed_providers
    ops = _resolve_ops(case, concurrency=1)
    assert not any(_op_suffix(op) == "output_inverse_rotary_neg_sin" for op in ops)
    assert not any(op.execution.lowering.native_kind == Slot.of(SymbolName("KvCompressEpilogV2")) for op in ops)
    routers = [op for op in ops if _op_suffix(op) == "moe_gating_topk"]
    assert routers
    for op in routers:
        assert op.execution.kernels.present and op.execution.kernels.value.routing.present
        assert op.execution.kernels.value.routing.value.variant == "moe_gating_topk"
