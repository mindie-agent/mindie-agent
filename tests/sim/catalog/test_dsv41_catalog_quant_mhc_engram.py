# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact tests for DeepSeek-V4.1 D6/D8 catalog parity and A5 DSpark draft KV."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.catalog.quant import parse_quant_recipe, projection_quant
from mindie_agent.sim.catalog.weights import body_head_terms
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import _hf_quant_tag_for_role
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    attach_speculative_companion,
    resolve_speculative_companion,
)

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9362"
_A5_SKU = "Ascend910_9599"
_DSV41_FLASH = "deepseek-v4.1-flash"
_DSV41_ALIAS = "deepseek-v4.1"
_DSV4_FLASH = "deepseek-v4-flash-0731"
_DSV32 = "deepseek-v3.2"
_GLM53_FLASH = "glm-5.3-flash"
_KIMI_K31 = "kimi-k3.1"

_REDUCED_LAYERS = 4
_PROMPT_TOKENS = 256
_OUTPUT_TOKENS = 16
_CONCURRENCY = 2
_DSPARK_PROPOSALS = 7
_DSPARK_ACCEPTANCE = 4.0
_A3_TP_EP = 4
_A5_TP_EP = 1
_PER_CHANNEL_BLOCK = (1, 1)
_MXFP_BLOCK_1D = (1, 32)
_MXFP_BLOCK_2D = (32, 32)
_FP8_DEFAULT_BLOCK = (128, 128)
_W8A8_FLOAT_EXCLUSIONS = ("engram_gate", "mla.o_b")
_W8A8_QUANT_CATEGORIES = ("mla.q_a", "mla.kv_a", "mla.o_a", "indexer.wk", "shared_expert", "mla.q_b", "indexer.wq")
_W4A8_FLOAT_EXCLUSIONS = ("engram_gate", "mla.q_a", "mla.kv_a", "mla.o_a", "mla.o_b", "indexer.wk")
_W4A8_W8A8_CATEGORIES = ("shared_expert", "mla.q_b", "indexer.wq")
_PHANTOM_HC_HEAD_OPS = ("hc_head_proj", "hc_head_sigmoid", "_hc_combine_final_kernel")


def _decode_request() -> StepRequest:
    return StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY, scope="model", admission_mode=_PROBE)


def _compose(model_name: str, sku: str, **options: object):
    return api.compose_case(
        model_name,
        sku,
        options={
            "layers": _REDUCED_LAYERS,
            "prompt_tokens": _PROMPT_TOKENS,
            "output_tokens": _OUTPUT_TOKENS,
            "concurrency": _CONCURRENCY,
            "dp": 1,
            "admission_mode": _PROBE,
            **options,
        },
    )


# Full DSpark 7-proposal compile + evaluate exceeds the 15s tier0 budget under farm contention.
@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(
    ("model_name", "sku", "tp_ep", "quant_recipe", "feature_track"),
    [
        (_DSV41_FLASH, _A5_SKU, _A5_TP_EP, "w8a8_dynamic", "shipping"),
        (_DSV41_ALIAS, _A5_SKU, _A5_TP_EP, "w8a8_dynamic", "shipping"),
        (_DSV41_FLASH, _A5_SKU, _A5_TP_EP, "mxfp8_mxfp4", "shipping"),
        (_DSV41_ALIAS, _A5_SKU, _A5_TP_EP, "fp8", "shipping"),
        (_DSV41_FLASH, _A5_SKU, _A5_TP_EP, "w8a8_dynamic", "proposed"),
        (_DSV41_FLASH, _A3_SKU, _A3_TP_EP, "w8a8", "proposed"),
    ],
)
def test_dspark_builtin_preserves_bf16_draft_kv_across_tracks(
    model_name: str, sku: str, tp_ep: int, quant_recipe: str, feature_track: str,
) -> None:
    case = _compose(
        model_name, sku, quant=quant_recipe, tp=tp_ep, ep=tp_ep, sp=False,
        spec_method="dspark", mtp_proposal_tokens=_DSPARK_PROPOSALS,
        mtp_acceptance_length=_DSPARK_ACCEPTANCE, feature_track=feature_track,
        graph_capture_mode="full",
    )
    expected_target_kv = "fp8_e4m3" if sku == _A5_SKU else "bf16"
    assert case.model.quant.value.kv_dtype == expected_target_kv
    draft = case.model.auxiliary.value.dspark.value
    assert draft.kv_dtype == "bf16"
    assert draft_quant(case.model, draft).kv_dtype == "bf16"

    req = _decode_request()
    env = CanonicalOriginSpine(case).resolve_environment(req)
    draft_abi = next(cs for cs in env.cache_state_abis if cs.producer_key == "draft.l0.window_kv")
    assert draft_abi.recipe_abi_id == "mla_bf16_bf16"
    assert [plane.dtype.value for plane in draft_abi.planes] == ["bf16", "bf16"]

    _, _, _, physical = compile_origin_step(case, req)
    physical.validate_executable_abis()
    assert physical.verify_work_conservation().value.is_clean

    by_id = {op.occurrence_key[-1]: op for op in physical.kernels_by_rank[0][1]}
    kv_store = by_id["draft0.l0.context_kv_store"]
    assert kv_store.abi_binding.device_kernel_expansion == ("ScatterPaKvCache",)
    assert [tensor.dtype.value for tensor in kv_store.outputs] == ["bf16"]

    evaluation = api.evaluate_step(case, req)
    assert evaluation.span_ms > 0.0


def test_speculative_resolver_and_draft_quant_normalize_bfloat16_draft_kv() -> None:
    resolved = resolve_speculative_companion(
        _DSV41_FLASH,
        method=Slot.of("dspark"),
        hw_family="A5",
        target_tp=_A5_TP_EP,
        target_kv_dtype="fp8_e4m3",
        num_speculative_tokens=Slot.of(_DSPARK_PROPOSALS),
    )
    assert resolved.draft_kv_cache_dtype == "bfloat16"
    assert resolved.speculative_config["kv_cache_dtype"] == "bfloat16"

    v4_model = load_model(_DSV4_FLASH)
    assert v4_model.auxiliary.value.dspark.value.kv_dtype == ""
    v4_resolved = resolve_speculative_companion(
        _DSV4_FLASH,
        method=Slot.of("dspark"),
        hw_family="A5",
        target_tp=_A5_TP_EP,
        target_kv_dtype="fp8_e4m3",
        num_speculative_tokens=Slot.of(_DSPARK_PROPOSALS),
        model_spec=Slot.of(v4_model),
    )
    attached = attach_speculative_companion(v4_model, v4_resolved)
    assert attached.auxiliary.value.dspark.value.kv_dtype == "bf16"

    fp8_target = replace(v4_model, quant=Slot.of(replace(v4_model.quant.value, kv_dtype="fp8_e4m3")))
    bfloat16_draft = replace(v4_model.auxiliary.value.dspark.value, kv_dtype="bfloat16", weight_category="")
    assert draft_quant(fp8_target, bfloat16_draft).kv_dtype == "bf16"


def test_dsv41_projection_quant_float_exclusions_and_w4a8_shared_experts() -> None:
    model = load_model(_DSV41_FLASH)
    assert "engram_gate" in model.quant.value.exclusions
    assert "engram_gate" in parse_quant_recipe("mxfp8_mxfp4").spec.exclusions

    body_plan = model.layer_plans[1]
    draft_plan = model.auxiliary.value.dspark.value.layer_plans[0]

    def _pairs(spec: QuantSpec, cats: tuple[str, ...]) -> list[tuple[str, str]]:
        return [(spec.format_for(cat), spec.for_category(cat).activation_format) for cat in cats]

    w4a8_spec = parse_quant_recipe("w4a8").spec
    w4a8_resolved = projection_quant(w4a8_spec, body_plan)
    assert _pairs(w4a8_resolved, _W4A8_FLOAT_EXCLUSIONS) == [("bf16", "bf16")] * len(_W4A8_FLOAT_EXCLUSIONS)
    assert _pairs(w4a8_resolved, _W4A8_W8A8_CATEGORIES) == [("int8", "int8")] * len(_W4A8_W8A8_CATEGORIES)
    assert w4a8_resolved.for_category("shared_expert").weight_block == _PER_CHANNEL_BLOCK
    assert w4a8_resolved.for_category("shared_expert").runtime_int8_weight_metadata == "scale_only"
    assert w4a8_resolved.format_for("routed_expert") == "int4"

    for w8a8_recipe in ("w8a8", "w8a8_dynamic"):
        w8a8_resolved = projection_quant(parse_quant_recipe(w8a8_recipe).spec, body_plan)
        assert _pairs(w8a8_resolved, _W8A8_FLOAT_EXCLUSIONS) == [("bf16", "bf16")] * len(_W8A8_FLOAT_EXCLUSIONS)
        assert _pairs(w8a8_resolved, _W8A8_QUANT_CATEGORIES) == [("int8", "int8")] * len(_W8A8_QUANT_CATEGORIES)

    for recipe_name, expected_pair in (
        ("w4a16", ("int4", "bf16")),
        ("w8a16", ("int8", "bf16")),
        ("w4a4", ("int4", "int4")),
    ):
        other = projection_quant(parse_quant_recipe(recipe_name).spec, body_plan)
        assert (other.format_for("mla.q_a"), other.for_category("mla.q_a").activation_format) == expected_pair
        assert (other.format_for("shared_expert"), other.for_category("shared_expert").activation_format) == expected_pair
        assert other.format_for("engram_gate") == "bf16"

    explicit_w4a8: QuantSpec = replace(
        w4a8_spec,
        category_overrides=(("mla.q_a", (("weight_format", "int8"), ("activation_format", "int8"))),),
    )
    assert projection_quant(explicit_w4a8, body_plan).format_for("mla.q_a") == "int8"

    v4_body = load_model(_DSV4_FLASH).layer_plans[0]
    assert projection_quant(w4a8_spec, v4_body).format_for("shared_expert") == "int4"
    assert projection_quant(w4a8_spec, draft_plan).format_for("mla.q_a") == "int4"

    case = _compose(_DSV41_FLASH, _A3_SKU, quant="w4a8", tp=_A3_TP_EP, ep=_A3_TP_EP, sp=False)
    _, _, _, physical = compile_origin_step(case, _decode_request())
    physical.validate_executable_abis()
    assert physical.verify_work_conservation().value.is_clean

    by_id = {op.occurrence_key[-1]: op for op in physical.kernels_by_rank[0][1]}
    assert by_id["s0.l0.q_a"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.kv_a"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.grouped_output_b"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l1.engram_gate_t0"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.router"].abi_binding.device_kernel_expansion == ("MatMulV3",)
    assert by_id["s0.l0.q_b"].abi_binding.device_kernel_expansion == ("QuantBatchMatmulV3",)
    assert by_id["s0.l0.shared.down.quantize"].abi_binding.device_kernel_expansion == ("DequantSwigluQuant",)


def test_dsv41_router_fp32_and_hf_quant_tags() -> None:
    dsv41 = load_model(_DSV41_FLASH)
    assert (dsv41.layer_plans[0].router_dtype, dsv41.layer_plans[0].router_output_dtype) == ("", "fp32")

    glm = load_model(_GLM53_FLASH).layer_plans[0]
    kimi = load_model(_KIMI_K31).layer_plans[0]
    dsv32 = load_model(_DSV32).layer_plans[0]
    dsv4 = load_model(_DSV4_FLASH).layer_plans[0]
    assert (glm.router_dtype, glm.router_output_dtype) == ("", "fp32")
    assert (kimi.router_dtype, kimi.router_output_dtype) == ("", "")
    assert (dsv32.router_dtype, dsv32.router_output_dtype) == ("fp32", "")
    assert (dsv4.router_dtype, dsv4.router_output_dtype) == ("fp32", "")

    v4_mx_cfg = {
        "quant_method": "deepseek_v4_fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": list(_MXFP_BLOCK_2D),
        "expert_dtype": "fp4",
    }
    assert _hf_quant_tag_for_role(v4_mx_cfg, is_routed_expert=False).value == (
        "W8A8_MXFP8", Slot.of(_MXFP_BLOCK_2D),
    )
    assert _hf_quant_tag_for_role(v4_mx_cfg, is_routed_expert=True).value == (
        "W4A8_MXFP", Slot.of(_MXFP_BLOCK_1D),
    )

    v4_fp8_cfg = {"quant_method": "deepseek_v4_fp8", "fmt": "e4m3"}
    assert _hf_quant_tag_for_role(v4_fp8_cfg, is_routed_expert=False).value == (
        "FP8_DYNAMIC", Slot.of(_FP8_DEFAULT_BLOCK),
    )
    assert _hf_quant_tag_for_role(v4_fp8_cfg, is_routed_expert=True).value == (
        "FP8_DYNAMIC", Slot.of(_FP8_DEFAULT_BLOCK),
    )

    quarot_cfg = {"quant_method": "quarot_msmodelslim_mxfp8_mxfp4"}
    assert _hf_quant_tag_for_role(quarot_cfg, is_routed_expert=False).value == (
        "W8A8_MXFP8", Slot.of(_MXFP_BLOCK_1D),
    )
    assert _hf_quant_tag_for_role(quarot_cfg, is_routed_expert=True).value == (
        "W4A8_MXFP", Slot.of(_MXFP_BLOCK_1D),
    )


def test_dsv41_mhc_direct_collapse_and_engram_host_gather_dedup() -> None:
    dsv41 = load_model(_DSV41_FLASH)
    assert dsv41.layer_plans[0].hc_final_collapse == "none"
    assert dsv41.auxiliary.value.dspark.value.mhc_final_collapse == "none"
    assert [term.name for term in body_head_terms(dsv41)] == ["embedding", "final_norm", "lm_head"]
    assert load_model(_KIMI_K31).layer_plans[0].hc_final_collapse == "learned"
    assert load_model(_GLM53_FLASH).layer_plans[0].hc_final_collapse == "mean"

    req = _decode_request()
    offload_case = _compose(
        _DSV41_FLASH,
        _A3_SKU,
        quant="w8a8",
        tp=_A3_TP_EP,
        ep=_A3_TP_EP,
        sp=True,
        spec_method="dspark",
        mtp_proposal_tokens=_DSPARK_PROPOSALS,
        mtp_acceptance_length=_DSPARK_ACCEPTANCE,
    )
    _, _, _, physical = compile_origin_step(offload_case, req)
    physical.validate_executable_abis()
    assert physical.verify_work_conservation().value.is_clean

    kernels = physical.kernels_by_rank[0][1]
    by_id = {op.occurrence_key[-1]: op for op in kernels}
    assert by_id["s0.l0.q_a"].abi_binding.device_kernel_expansion == ("QuantBatchMatmulV3",)
    assert by_id["s0.l0.kv_a"].abi_binding.device_kernel_expansion == ("QuantBatchMatmulV3",)
    assert by_id["s0.l0.grouped_output_b"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l1.engram_gate_t0"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    kernel_ids = list(by_id)
    kernel_names = [name for op in kernels for name in op.abi_binding.device_kernel_expansion]
    assert [op_id for op_id in kernel_ids if any(tok in op_id for tok in _PHANTOM_HC_HEAD_OPS)] == []
    assert [name for name in kernel_names if name in _PHANTOM_HC_HEAD_OPS] == []

    offload_ops = CanonicalOriginSpine(offload_case).resolve_invocation(req).logical_graphs[0]
    logical_ids = [op.op_id for op in offload_ops]
    assert "s0.l1.engram_host_t0" in logical_ids
    assert [op_id for op_id in logical_ids if "engram_gather_t" in op_id] == []
    host_op = next(op for op in offload_ops if op.op_id == "s0.l1.engram_host_t0")
    assert host_op.execution.token_work.parameter_id.present
    assert host_op.execution.token_work.parameter_id.value.value == "engram:*:engram_table_0"

    hbm_case = _compose(
        _DSV41_FLASH,
        _A3_SKU,
        quant="w8a8",
        tp=_A3_TP_EP,
        ep=_A3_TP_EP,
        sp=False,
        engram_cpu_offload=False,
    )
    hbm_ops = [op.op_id for op in CanonicalOriginSpine(hbm_case).resolve_invocation(req).logical_graphs[0]]
    assert "s0.l1.engram_gather_t0" in hbm_ops
    assert [op_id for op_id in hbm_ops if "engram_host_t" in op_id] == []
