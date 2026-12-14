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

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim import api
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.compose.operator_defaults import TP_REASON, static_mqsmla_reason
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, ResolvedAbiCapability
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import CacheRepresentation, ControlEdgeRecord
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import kv_cache_epilog_logical
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    resolve_mqsmla_cache_representations_logical,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PagedMlaPhysics
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import ManifestBinding
from mindie_agent.sim.stacks.vllm_ascend.adapter import _select_mqsmla_binding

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
_A5_DSL_BINDING = ManifestBinding(
    mechanism_id="mqsmla_dsl_544_320",
    state="merged",
    ref="cann/ops-transformer@2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
)


def _compose(model: str, sku: str, **overrides: object):
    options: dict[str, object] = {
        "layers": _LAYERS,
        "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _CONCURRENCY_EVEN,
        "admission_mode": _PROBE,
    }
    options.update(overrides)
    return api.compose_case(model, sku, options=options)


def _op_suffix(node: LogicalOpNode) -> str:
    return node.op_id.rsplit(".", 1)[-1]


def _resolve_ops(
    case, *, phase: str = "decode", q_len: int = 1, concurrency: int = _CONCURRENCY_EVEN,
) -> tuple[LogicalOpNode, ...]:
    invocation = CanonicalOriginSpine(case).resolve_invocation(
        StepRequest(phase, q_len, _PROMPT_TOKENS, concurrency, scope="body", admission_mode=_PROBE),
    )
    return invocation.logical_graph.nodes_by_rank[0][1]


def test_d1_a3_partial_rotary_across_all_sites_and_pcp_prefill() -> None:
    case = _compose(_DSV41, _A3, quant="w8a8")
    lowerings = case.runtime.kernels["lowerings"]
    assert isinstance(lowerings, dict) and lowerings["v41_rotary"] == "v41_partial_rotary"
    ops = _resolve_ops(case)
    rotaries = [op for op in ops if op.semantic_kind == "inplace_partial_rotary_mul"]
    recipes = {_op_suffix(op) for op in rotaries}
    assert {
        "q_rotary", "kv_rotary", "compress_rotary",
        "index_rotary", "index_query_rotary", "output_inverse_rotary",
    } <= recipes
    for op in rotaries:
        assert op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.InplacePartialRotaryMul))
        assert op.execution.fusion.fusion_role == Slot.of("inplace_partial_rotary_mul")
        assert op.semantics.present and isinstance(op.semantics.value, RotaryPositionalSemantics)
        assert op.semantics.value.rope_variant == "interleaved_1d"
        if _op_suffix(op) == "index_rotary":
            assert len(op.logical_outputs[0].shape) == 2 and op.ports.native_tensor_view.present
    assert not any(_op_suffix(op) == "output_inverse_rotary_neg_sin" for op in ops)
    l1_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", layers=1, concurrency=1)
    assert l1_case.runtime.kernels["lowerings"]["v41_rotary"] == "v41_partial_rotary"
    assert any(_op_suffix(op) == "output_inverse_rotary_neg_sin" for op in _resolve_ops(l1_case, concurrency=1))
    v4_case = _compose("deepseek-v4-flash-0731", _A5, quant="fp8", concurrency=1)
    assert v4_case.runtime.kernels["lowerings"]["v41_rotary"] == "v41_partial_rotary"
    v32_case = _compose("deepseek-v3.2", _A5, quant="fp8", concurrency=1)
    assert "v41_rotary" not in v32_case.runtime.kernels["lowerings"]

    pcp_case = _compose(
        _DSV41, _A3, quant="w8a8", pcp=2, tp=1, dp=1, ep=2, sp=False,
        concurrency=1, role="pd_prefill", ttft_slo_ms=_TTFT_SLO_MS,
    )
    pcp_ops = CanonicalOriginSpine(pcp_case).resolve_invocation(
        StepRequest("prefill", _PROMPT_TOKENS, 0, 1, scope="model", admission_mode=_PROBE),
    ).logical_graph.nodes_by_rank[0][1]
    pcp_compress_rotaries = [op for op in pcp_ops if _op_suffix(op) == "compress_rotary"]
    assert pcp_compress_rotaries
    assert all(
        op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.InplacePartialRotaryMul))
        for op in pcp_compress_rotaries
    )


def test_d1_a5_emits_typed_neg_sin_before_output_inverse_rotary() -> None:
    case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", concurrency=_PADDED_ACTIVE_ROWS)
    ops = _resolve_ops(case, concurrency=_PADDED_ACTIVE_ROWS)
    by_id = {op.op_id: op for op in ops}
    neg_ops = [op for op in ops if _op_suffix(op) == "output_inverse_rotary_neg_sin"]
    assert len(neg_ops) == _LAYERS
    for neg in neg_ops:
        assert neg.semantic_kind == "elementwise"
        assert neg.logical_outputs[0].dtype == DTypeCode.FP32
        assert neg.logical_outputs[0].shape == (_PADDED_BUCKET_ROWS, 1, 1, _ROPE_WIDTH)
        assert neg.semantics.present and isinstance(neg.semantics.value, VectorSemantics)
        assert len(neg.semantics.value.terms) == 1
        assert neg.semantics.value.terms[0].kind == "unary"
        assert neg.semantics.value.terms[0].operation == "neg"
        assert neg.execution.lowering.native_kind == Slot.of(SymbolName("Neg"))
        assert neg.execution.lowering.aclnn_symbol == Slot.of(SymbolName("aclnnNeg"))
        assert neg.execution.lowering.native_implementation.present
        assert neg.execution.lowering.native_implementation.value.abi_id == Slot.of("aclnnNeg")
        assert neg.data_deps == ()
        assert neg.ports.control_edges.present and len(neg.ports.control_edges.value) == len(neg.control_deps)
        inv_id = neg.op_id.replace("output_inverse_rotary_neg_sin", "output_inverse_rotary")
        inv = by_id[inv_id]
        assert neg.op_id in inv.control_deps
        assert neg.op_id not in inv.data_deps
        assert inv.ports.control_edges.present
        assert ControlEdgeRecord(NodeId(neg.op_id)) in inv.ports.control_edges.value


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
    ops = _resolve_ops(case)
    attns = [op for op in ops if _op_suffix(op) == "sparse_flash_mla"]
    assert len(attns) == _LAYERS
    for op in attns:
        assert op.execution.attention.heads == Slot.of(expected_heads)
        assert op.execution.lowering.kernel == Slot.of(SymbolName(expected_kernel))
        assert op.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.SparseFlashMla))
        call = op.execution.lowering.native_call.value
        assert call.native_kinds == (expected_kernel,)
        ports = {inp.port.value: inp for inp in call.inputs}
        assert "q" in ports and ports["q"].producer.present and "ori_kv" in ports and ports["ori_kv"].producer.present
        assert op.execution.attention.attention_batch == Slot.of(_CONCURRENCY_EVEN)
        assert op.execution.attention.local_pairs.present and len(op.requests) == _CONCURRENCY_EVEN
        geom = op.execution.attention.attention_contract.value.geometry
        assert geom.mla.present and not geom.mla.value.absorbed and geom.arithmetic_widths() == (512, 512)
        assert geom.paged.present and geom.paged.value.cmp_ratio >= 1
        assert geom.kv_layout == "PA_BBND" and geom.kv_dtype == DTypeCode.BF16
    for c2 in (attns[2], attns[3]):
        c2_ports = {inp.port.value: inp for inp in c2.execution.lowering.native_call.value.inputs}
        assert {"q", "ori_kv", "cmp_kv", "cmp_sparse_indices"} <= set(c2_ports)
        assert c2_ports["cmp_sparse_indices"].producer.present and c2_ports["cmp_kv"].producer.present
    if tp == 1 and stack_version is None:
        hw = resolve_hardware_env(_A3)
        abi = ResolvedAbiCapability(
            "sparse_flash_mla", cann_symbols.SparseFlashMla, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        )
        for op in (attns[0], attns[2]):
            spec = op.execution.attention.attention_contract.value.geometry
            pairs = op.execution.attention.local_pairs.value
            qk_w, v_w = spec.arithmetic_widths()
            expected_flops = 2 * pairs * expected_heads * (qk_w + v_w)
            kop = PhysicalKernelOp(
                (0, 0, 0, op.op_id), (op.op_id,), "paged_mla", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
            )
            assert PagedMlaPhysics().build_program(kop, hw).total_work.total_aic_flops >= expected_flops
        assert attns[0].execution.attention.local_pairs.value == 256
        assert attns[2].execution.attention.local_pairs.value == 768


def test_d3_a5_mqsmla_kernel_dispatch_provider_gate_and_ngp_head_guard() -> None:
    case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", tp=1, ep=1)
    assert _select_mqsmla_binding(
        case.model, hw="a5", phase="decode", parallel=ParallelSpec(tp=1, ep=1),
        manifest_hits=(_A5_DSL_BINDING,),
    ).present
    # Preserve A5 local_q_heads >= 64 NGP rejection at tp=2 (32) and tp=4 (16).
    for rejected_tp in (2, 4):
        assert _select_mqsmla_binding(
            case.model, hw="a5", phase="decode", parallel=ParallelSpec(tp=rejected_tp, ep=rejected_tp),
            manifest_hits=(_A5_DSL_BINDING,),
        ) == EMPTY_SLOT
        assert static_mqsmla_reason(
            arch="a5", cp=1, tp=rejected_tp, layer_plans=case.model.layer_plans, model=case.model,
        ) == TP_REASON
    # Respect explicit installed_providers without tilelang.
    assert _select_mqsmla_binding(
        case.model, hw="a5", phase="decode", parallel=ParallelSpec(tp=1, ep=1),
        manifest_hits=(_A5_DSL_BINDING,),
        eff_opts={"installed_providers_declared": True, "installed_providers": ["cann_ops_transformer"]},
    ) == EMPTY_SLOT

    # Default compose_case injects tilelang on A5 DSL; explicit installed_providers=() omits it.
    dsl_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", feature_track="proposed", tp=1, ep=1)
    assert "tilelang" in dsl_case.runtime.environment_declaration.packages.installed_providers
    no_tl_case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", feature_track="proposed", tp=1, ep=1, installed_providers=[],
    )
    assert "tilelang" not in no_tl_case.runtime.environment_declaration.packages.installed_providers
    assert "mqsmla_attention" not in no_tl_case.runtime.kernels["lowerings"]
    dsl_ops = _resolve_ops(dsl_case)
    mqsmla_ops = [op for op in dsl_ops if _op_suffix(op) == "mqsmla"]
    assert len(mqsmla_ops) == _LAYERS
    hw_a5 = resolve_hardware_env(_A5)
    dsl_abi = ResolvedAbiCapability(
        "tilelang_dsl.mixed_quant_sparse_flash_mla", "tilelang_dsl.mixed_quant_sparse_flash_mla", True, EMPTY_SLOT,
        "third_party_wheel", "caller", EMPTY_SLOT, active_feature_flags=("mqsmla_dsl_544_320",),
    )
    for op in mqsmla_ops:
        assert op.execution.lowering.kernel == Slot.of(SymbolName("MqsmlaKernel"))
        assert op.execution.lowering.native_call.value.native_kinds == ("MqsmlaKernel",)
        assert op.execution.lowering.native_kind == Slot.of(SymbolName("tilelang_dsl.mixed_quant_sparse_flash_mla"))
        assert op.execution.attention.kv_layout == Slot.of("PACKED_LATENT")
        geom = op.execution.attention.attention_contract.value.geometry
        assert geom.mla.present and not geom.mla.value.absorbed and geom.arithmetic_widths() == (512, 512)
        assert geom.kv_layout == "PACKED_LATENT" and geom.kv_dtype == DTypeCode.FP8_E4M3
        expected_flops = (
            2 * op.execution.attention.local_pairs.value
            * op.execution.attention.heads.value * sum(geom.arithmetic_widths())
        )
        kop = PhysicalKernelOp(
            (0, 0, 0, op.op_id), (op.op_id,), "paged_mla", dsl_abi, (), (), geom, 0, EMPTY_SLOT, 0, "eager", (), (),
        )
        assert PagedMlaPhysics().build_program(kop, hw_a5).total_work.total_aic_flops >= expected_flops
    # PP=2 stage 1 preserves topk_transfer producer, and symmetric packed formats derive structurally.
    pp2_case = _compose(_DSV41, _A3, quant="w8a8", layers=6, pp=2, tp=1, ep=1, sp=False)
    pp2_ops = CanonicalOriginSpine(pp2_case).resolve_invocation(
        StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY_EVEN, scope="body", admission_mode=_PROBE),
    ).logical_graph.nodes_by_rank[0][1]
    s1_l3 = next(op for op in pp2_ops if op.op_id == "s1.l3.sparse_flash_mla")
    s1_ports = {inp.port.value: inp.producer for inp in s1_l3.execution.lowering.native_call.value.inputs}
    assert s1_ports["cmp_sparse_indices"] == Slot.of(NodeId("s1.l3.topk_transfer"))
    sym_win = CacheRepresentation("window", DTypeCode.FP8_E4M3, Slot.of(32), Slot.of(1), Slot.of(DTypeCode.FP8_E8M0))
    sym_op = replace(
        s1_l3,
        execution=replace(
            s1_l3.execution, attention=replace(s1_l3.execution.attention, cache_format=Slot.of(sym_win)),
        ),
    )
    assert resolve_mqsmla_cache_representations_logical((sym_op,), (sym_op.op_id,))[1] == replace(
        sym_win, region="compressed_kv",
    )


def test_d4_three_way_window_compressed_cache_scatter_and_epilog_v2() -> None:
    # 1. A3 BF16 window_compressed -> ScatterNdUpdateSk (int32 [T, 2] indices).
    a3_case = _compose(_DSV41, _A3, quant="w8a8")
    a3_stores = [op for op in _resolve_ops(a3_case) if _op_suffix(op) in {"kv_store", "compressed_store"}]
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
        assert "mqsmla_attention" not in a5_bf16_case.runtime.kernels["lowerings"]
        assert a5_bf16_case.runtime.kernels["lowerings"]["v41_rotary"] == "v41_partial_rotary"
        a5_bf16_stores = [
            op for op in _resolve_ops(a5_bf16_case) if _op_suffix(op) in {"kv_store", "compressed_store"}
        ]
        assert len(a5_bf16_stores) == _LAYERS + 1
        for op in a5_bf16_stores:
            assert op.semantic_kind == "cache_store"
            assert op.execution.lowering.native_kind == Slot.of(SymbolName("ScatterNdUpdate"))
            call = op.execution.lowering.native_implementation.value
            assert call.abi_id == Slot.of(cann_symbols.ScatterNdUpdate)
            assert call.inputs[1].dtype == Slot.of(DTypeCode.INT64)
            assert call.inputs[1].shape.value[1] == _SCATTER_COORD_COLS

    # 3. A5 FP8/FP4 -> KvCompressEpilogV2; A3 window_compressed -> ScatterNdUpdateSk; non-window A3 -> KvCompressEpilog.
    a5_fp8_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4")
    a5_fp8_stores = [op for op in _resolve_ops(a5_fp8_case) if _op_suffix(op) in {"kv_store", "compressed_store"}]
    assert len(a5_fp8_stores) == _LAYERS + 1
    for op in a5_fp8_stores:
        assert op.semantic_kind == "kv_compress_epilog"
        assert op.execution.lowering.native_kind == Slot.of(SymbolName("KvCompressEpilogV2"))
    a3_window = kv_cache_epilog_logical(
        a3_stores[0], CacheFormat("fp8_e4m3", 32, "bf16"), "window", native=True, arch="A3",
    )
    assert a3_window.execution.lowering.native_kind == Slot.of(SymbolName("ScatterNdUpdateSk"))
    a3_non_window = kv_cache_epilog_logical(
        a3_stores[0], CacheFormat("fp8_e4m3", 32, "bf16"), "mla_kv", native=True, arch="A3",
    )
    assert a3_non_window.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.KvCompressEpilog))


def test_gate_a_aclgraph_padded_index_weights_use_active_rows() -> None:
    case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", concurrency=_PADDED_ACTIVE_ROWS)
    ops = _resolve_ops(case, concurrency=_PADDED_ACTIVE_ROWS)
    by_recipe = {
        _op_suffix(op): op for op in ops if _op_suffix(op) in {"index_weights_fp32", "index_weights_scale"}
    }
    assert set(by_recipe) == {"index_weights_fp32", "index_weights_scale"}
    expected_bytes = _PADDED_ACTIVE_ROWS * _INDEX_HEADS * 4
    for recipe_name, op in by_recipe.items():
        assert op.logical_outputs[0].shape == (_PADDED_ACTIVE_ROWS, _INDEX_HEADS), recipe_name
        assert op.logical_outputs[0].dtype == DTypeCode.FP32, recipe_name
        assert op.logical_outputs[0].logical_bytes == expected_bytes, recipe_name


@pytest.mark.parametrize(("model_name", "sku", "quant"), (
    ("glm-5.3-flash", _A3, "w8a8"), ("kimi-k3.1", _A3, "w8a8"), ("deepseek-v3.2", _A5, "w8a8"),
))
def test_non_v41_models_remain_unaffected_by_v41_dispatch(model_name: str, sku: str, quant: str) -> None:
    case = _compose(model_name, sku, quant=quant, layers=_LAYERS, concurrency=1)
    lowerings = case.runtime.kernels["lowerings"]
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
