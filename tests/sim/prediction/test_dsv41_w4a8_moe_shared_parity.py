# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-artifact parity tests for DSV4.1 A3 W4A8 MoE/shared fusion, A5 SwigluGroupQuant, and dense KV store."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.backends.abi_registry import default_sku_for_arch
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, LayerQuantBinding
from mindie_agent.sim.ir.domain_types import KernelId, SymbolName
from mindie_agent.sim.ir.hub_contracts import (
    AbiPinBinding,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.spec import DecodeRequest
from tests.sim.prediction._helpers import (
    build_pred_spec,
    compile_pred_step,
    compose_pred_case,
    evaluate_pred_step,
)

_A3 = "Ascend910_9392"
_A5 = "Ascend950DT_9582"
_DSV41 = "deepseek-v4.1-flash"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_LAYERS = 4
_LAYERS_THREE = 3
_LAYERS_TWO = 2
_TP_FOUR = 4
_SINGLE = 1
_PREFILL_TOKENS = 16
_DECODE_TOKENS = 1
_CONTEXT_512 = 512
_EXTREME_KV_LEN = 131072
_SCALE_FP32_BYTES = 4.0
_INT4_GROUP = 128
_HBM_CAP_SHIFT = 36
_HBM_UTIL = 0.9
_INT4_SHARED_OVERRIDE = (
    ("weight_format", "int4"),
    ("activation_format", "int8"),
    ("weight_block", (1, _INT4_GROUP)),
    ("scale_format", "fp32"),
    ("scale_bytes", _SCALE_FP32_BYTES),
    ("activation_scale_format", "fp32"),
    ("runtime_weight_scale_format", ""),
    ("runtime_weight_scale_bytes", 0.0),
    ("runtime_activation_scale_format", ""),
    ("runtime_int8_weight_metadata", ""),
)


def _compose(model: str, sku: str, *, quant: str | None = None, layers: int = _LAYERS, **extra: object) -> Case:
    opts: dict[str, object] = {
        "layers": layers,
        "concurrency": _SINGLE,
        "admission_mode": _PROBE,
    }
    if quant is not None:
        opts["quant"] = quant
    opts.update(extra)
    return compose_pred_case(model, sku, options=opts)


def _compile_with_int4_shared_expert(case: Case) -> PhysicalKernelPlan:
    quant = case.model.quant.value
    overrides = tuple(item for item in quant.category_overrides if item[0] != "shared_expert")
    overrides = (*overrides, ("shared_expert", _INT4_SHARED_OVERRIDE))
    # Apply the override at ingress so resolving the named W4A8 preset cannot
    # replace it with the checkpoint's W8A8 shared expert.
    spec, _ = build_pred_spec(
        _DSV41, _A3, layers=_LAYERS, concurrency=_SINGLE, admission_mode=_PROBE,
        quant="w4a8", tp=_TP_FOUR, dp=_SINGLE, ep=_TP_FOUR, sp=False,
    )
    spec = spec.with_opt(quant_spec=replace(quant, category_overrides=overrides))
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=_SINGLE, ctx=_CONTEXT_512))
    plan = compile_logical_step(step).physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return plan


def _compile_plan(
    case: Case,
    *,
    phase: str = "decode",
    tokens: int = _DECODE_TOKENS,
    context: int = _CONTEXT_512,
    concurrency: int = _SINGLE,
    allow_ideal: bool = False,
) -> tuple[CanonicalOriginSpine, PhysicalKernelPlan, dict[str, PhysicalKernelOp]]:
    step = StepRequest(phase, tokens, context, concurrency, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_pred_step(case, step)
    if not allow_ideal:
        plan.validate_executable_abis()
    plan.verify_work_conservation()
    return spine, plan, {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}


def test_d7_a3_w4a8_routed_gmm_swiglu_quant_v2_and_shared_dequant_swiglu_quant() -> None:
    base_case = _compose(_DSV41, _A3, quant="w4a8", tp=_TP_FOUR, dp=_SINGLE, ep=_TP_FOUR, sp=False)

    # Native deepseek-v4.1-flash w4a8 promotes shared_expert to W8A8_DYNAMIC, emitting DequantSwigluQuant.
    for phase, tokens, context in (("decode", _DECODE_TOKENS, _CONTEXT_512), ("prefill", _PREFILL_TOKENS, 0)):
        _, _, kernels = _compile_plan(base_case, phase=phase, tokens=tokens, context=context)
        gmm_fused = [
            k for k in kernels.values()
            if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion
        ]
        dsq_fused = [
            k for k in kernels.values()
            if "DequantSwigluQuant" in k.abi_binding.device_kernel_expansion
        ]
        unfused_swiglu = [k for k in kernels.values() if "SwiGlu" in k.abi_binding.device_kernel_expansion]
        assert len(gmm_fused) == _LAYERS
        assert len(dsq_fused) == _LAYERS
        assert not unfused_swiglu
        assert not any(op_id.endswith((".expert_gate_up", ".expert_up")) for op_id in kernels)
        for k in gmm_fused:
            assert k.abi_binding.aclnn_symbol == cann_symbols.GroupedMatmulSwigluQuantV2
        for k in dsq_fused:
            assert k.abi_binding.aclnn_symbol == cann_symbols.DequantSwigluQuant

    # Explicit INT4 shared_expert weights must never claim DequantSwigluQuant.
    int4_plan = _compile_with_int4_shared_expert(base_case)
    int4_shared_kernels = {k.occurrence_key[-1]: k for k in int4_plan.kernels_by_rank[0][1]}
    for layer in range(_LAYERS):
        shared = int4_shared_kernels[f"s0.l{layer}.shared.gate_up"]
        assert next(p for p in shared.input_ports if p.port_name == "weight").dtype == DTypeCode.INT4
    assert len([
        k for k in int4_shared_kernels.values()
        if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion
    ]) == _LAYERS
    assert not any(
        "DequantSwigluQuant" in k.abi_binding.device_kernel_expansion
        for k in int4_shared_kernels.values()
    )


def test_a5_mxfp_swiglu_group_quant_routed_and_shared_with_hbm_conservation() -> None:
    case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    expected_sgq = 2 * _LAYERS

    for phase, tokens, context in (("decode", _DECODE_TOKENS, _CONTEXT_512), ("prefill", _PREFILL_TOKENS, 0)):
        spine, plan, kernels = _compile_plan(case, phase=phase, tokens=tokens, context=context)
        receipt = spine.evaluate(plan)
        sgq = [k for k in kernels.values() if "SwigluGroupQuant" in k.abi_binding.device_kernel_expansion]
        swg = [k for k in kernels.values() if "SwiGlu" in k.abi_binding.device_kernel_expansion]
        assert len(sgq) == expected_sgq
        assert not swg
        routed_sgq = [
            k for k in sgq if k.occurrence_key[-1].endswith((".expert_down_quant", ".expert_down.quantize"))
        ]
        shared_sgq = [
            k for k in sgq if k.occurrence_key[-1].endswith((".shared.down_quant", ".shared.down.quantize"))
        ]
        assert len(routed_sgq) == _LAYERS
        assert len(shared_sgq) == _LAYERS
        evaluated_by_key = {row.occurrence_key: row for row in receipt.kernels}
        for k in sgq:
            assert k.abi_binding.abi_id == "SwigluGroupQuant"
            assert k.abi_binding.aclnn_symbol == "_C_ascend.npu_swiglu_group_quant"
            assert k.semantics.present and isinstance(k.semantics.value, VectorSemantics)
            prog = spine.lower_kernel(k, plan.hardware_env).source
            assert prog.total_work.hbm_read_bytes > 0
            assert prog.total_work.hbm_write_bytes > 0
            assert evaluated_by_key[k.occurrence_key].hbm_write_bytes > 0
        # MXFP4 grouped gate-up + SwigluGroupQuant stay separate kernels with real HBM traffic.
        routed_gate = [k for op_id, k in kernels.items() if op_id.endswith(".expert_up")]
        assert len(routed_gate) == _LAYERS
        for gate in routed_gate:
            assert spine.lower_kernel(gate, plan.hardware_env).source.total_work.hbm_write_bytes > 0
        sgq_ids = {k.occurrence_key[-1] for k in sgq}
        sgq_violations = [
            v for v in receipt.subgraph_conservation.value.violations if v.source_id in sgq_ids
        ]
        assert not sgq_violations

    # Ideal target and multi-rank DP/EP=4 preserve the same routed + shared SwigluGroupQuant topology.
    ideal_case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE,
        stack_version=StackReleasePin.IDEAL_TARGET.value, installed_providers=["tilelang"],
    )
    _, _, ideal_kernels = _compile_plan(ideal_case, allow_ideal=True)
    assert len([
        k for k in ideal_kernels.values() if "SwigluGroupQuant" in k.abi_binding.device_kernel_expansion
    ]) == expected_sgq

    dp4_case = _compose(
        _DSV41, _A5, quant="mxfp8_mxfp4", tp=_SINGLE, dp=_TP_FOUR, ep=_TP_FOUR, concurrency=_TP_FOUR,
    )
    _, _, dp4_kernels = _compile_plan(dp4_case, concurrency=_TP_FOUR)
    assert len([
        k for k in dp4_kernels.values() if "SwigluGroupQuant" in k.abi_binding.device_kernel_expansion
    ]) == expected_sgq


def test_a5_opaque_dsa_v41_attention_skips_rmsnorm_mx_quant_preserving_glm53() -> None:
    dsv_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    for phase, tokens, context in (("decode", _DECODE_TOKENS, _CONTEXT_512), ("prefill", _PREFILL_TOKENS, 0)):
        _, _, dsv_kernels = _compile_plan(dsv_case, phase=phase, tokens=tokens, context=context)
        assert not any(
            "RmsNormDynamicMxQuant" in k.abi_binding.device_kernel_expansion for k in dsv_kernels.values()
        )

    glm_case = _compose("glm-5.3-flash", _A5, quant="w8a8_mxfp8", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    _, _, glm_kernels = _compile_plan(glm_case)
    glm_rmx = {
        op_id for op_id, k in glm_kernels.items()
        if "RmsNormDynamicMxQuant" in k.abi_binding.device_kernel_expansion
    }
    for layer in range(_LAYERS_THREE):
        gate = glm_kernels[f"s0.l{layer}.gate_up"]
        assert gate.input_ports[0].producer_op_id in glm_rmx
    q_b = glm_kernels["s0.l3.q_b"]
    assert "DynamicMxQuant" in glm_kernels[q_b.input_ports[0].producer_op_id].abi_binding.device_kernel_expansion
    down = glm_kernels["s0.l3.expert_down"]
    assert "GroupedMatmulSwigluQuantV2" in glm_kernels[down.input_ports[0].producer_op_id].abi_binding.device_kernel_expansion
    assert not any("SwigluGroupQuant" in k.abi_binding.device_kernel_expansion for k in glm_kernels.values())


def test_dense_mla_scatter_pa_kv_cache_vs_window_compressed_epilog_v2_and_leaf_replay() -> None:
    dense_case = _compose(
        "deepseek-v3.2", _A5, tp=_TP_FOUR, layers=_LAYERS_TWO,
        graph_capture_mode="piecewise",
    )
    _, _, dense_kernels = _compile_plan(dense_case)
    dense_store = dense_kernels.get("s0.l0.kv_cache_store") or dense_kernels["s0.l0.kv_store"]
    assert dense_store.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache"

    v41_case = _compose(_DSV41, _A5, quant="mxfp8_mxfp4", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    _, _, v41_kernels = _compile_plan(v41_case)
    v41_store = v41_kernels.get("s0.l0.kv_cache_store") or v41_kernels["s0.l0.kv_store"]
    assert v41_store.abi_binding.aclnn_symbol == "_C_ascend.kv_compress_epilog_v2"
    assert v41_store.abi_binding.device_kernel_expansion == ("KvCompressEpilogV2",)

    # Replay path on deepseek-v4-flash-0731 exercises isolated kv_store and auto_default MoeGatingTopKHash.
    replay_case = compose_pred_case(
        "deepseek-v4-flash-0731", _A5, admission_mode=_PROBE, tp=_TP_FOUR, dp=_SINGLE, ep=_TP_FOUR,
        pp=_SINGLE, layers=_LAYERS_THREE, max_model_len=_EXTREME_KV_LEN,
        max_num_seqs=_SINGLE, max_num_batched_tokens=_SINGLE,
        graph_capture_mode="none", mtp_proposal_tokens=0,
    )
    replay_eval = evaluate_pred_step(
        replay_case,
        StepRequest("decode", _SINGLE, _EXTREME_KV_LEN - _SINGLE, _SINGLE, scope="body", admission_mode=_PROBE),
    )
    assert replay_eval.step_time_ms > 0

    # Explicit caller pin for MoeGatingTopKHash without abi_query must still require abi_query.
    resolver = DefaultAbiCapabilityResolver()
    sku = default_sku_for_arch("A5")
    hw = ResolvedHardwareEnv(
        sku, "A5", _SINGLE, _SINGLE << _HBM_CAP_SHIFT, _HBM_UTIL, (), (), _SINGLE, (),
        PrimitiveTableBinding("disabled", sku, "", (), ()),
    )
    policy = StackBindingPolicy(
        "vllm-ascend", "decode", "colocated",
        (AbiPinBinding("s0.l0.moe_gating_topk", KernelId(cann_symbols.MoeGatingTopKHash)),),
    )
    quant = LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default")
    node = LogicalOpNode(
        "s0.l0.moe_gating_topk", "moe_gating_topk_hash", 0, "decode", (), (), (), (), "topk",
        logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName(cann_symbols.MoeGatingTopKHash))),
    )
    with pytest.raises(UnmodeledCapabilityError, match="caller_abi_query_required"):
        resolver.resolve_abi(
            logical_op=node, hw=hw, cann_abi_snapshot=load_cann_abi_snapshot("A5"),
            stack_policy=policy, quant_binding=quant, requested_layout="ND", abi_query=EMPTY_SLOT,
        )


def test_non_mxfp_a5_w8a8_and_a3_w8a8_shared_and_routed_unchanged() -> None:
    a5_w8a8 = _compose(_DSV41, _A5, quant="w8a8", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    _, _, a5_kernels = _compile_plan(a5_w8a8)
    assert len([
        k for k in a5_kernels.values() if "DequantSwigluQuant" in k.abi_binding.device_kernel_expansion
    ]) == _LAYERS
    assert len([
        k for k in a5_kernels.values() if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion
    ]) == _LAYERS
    assert not any("SwigluGroupQuant" in k.abi_binding.device_kernel_expansion for k in a5_kernels.values())

    for model_name in ("glm-5.3-flash", "kimi-k3.1"):
        case = _compose(model_name, _A3, quant="w8a8", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
        _, _, kernels = _compile_plan(case)
        assert not any("SwigluGroupQuant" in k.abi_binding.device_kernel_expansion for k in kernels.values())


def test_a5_mxfp8_routed_keeps_grouped_swiglu_v2_and_passes_conservation() -> None:
    dsv41_mxfp8 = _compose(_DSV41, _A5, quant="w8a8_mxfp8", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    _, _, dsv41_kernels = _compile_plan(dsv41_mxfp8)
    dsv41_gmm = [
        k for k in dsv41_kernels.values()
        if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion
    ]
    dsv41_sgq = [
        k for k in dsv41_kernels.values()
        if "SwigluGroupQuant" in k.abi_binding.device_kernel_expansion
    ]
    assert len(dsv41_gmm) == _LAYERS
    assert len(dsv41_sgq) == _LAYERS
    assert all(
        k.occurrence_key[-1].endswith((".shared.down_quant", ".shared.down.quantize"))
        for k in dsv41_sgq
    )

    v32_mxfp8 = _compose("deepseek-v3.2", _A5, quant="mxfp8", tp=_SINGLE, dp=_SINGLE, ep=_SINGLE)
    _, _, v32_kernels = _compile_plan(v32_mxfp8)
    v32_expert_q = v32_kernels.get("s0.l3.expert_down_quant") or v32_kernels["s0.l3.expert_down.quantize"]
    v32_shared_q = v32_kernels.get("s0.l3.shared.down_quant") or v32_kernels["s0.l3.shared.down.quantize"]
    assert "GroupedMatmulSwigluQuantV2" in v32_expert_q.abi_binding.device_kernel_expansion
    assert "SwigluGroupQuant" in v32_shared_q.abi_binding.device_kernel_expansion
