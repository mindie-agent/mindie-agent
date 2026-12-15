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
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.checkpoint_reader import read_hf_quantization_config
from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.catalog.engram import _lower_engram_logical
from mindie_agent.sim.catalog.quant import parse_quant_recipe, projection_quant
from mindie_agent.sim.catalog.weights import body_head_terms
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import compute_resident_memory, resolve_scenario, resolve_step
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier0

_A3_SKU = "Ascend910_9362"
_A5_SKU = "Ascend950DT_9582"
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
_W8A8_FLOAT_EXCLUSIONS = ("engram_gate", "mla.o_b")
_W8A8_QUANT_CATEGORIES = ("mla.q_a", "mla.kv_a", "mla.o_a", "indexer.wk", "shared_expert", "mla.q_b", "indexer.wq")
_W4A8_FLOAT_EXCLUSIONS = ("engram_gate", "mla.q_a", "mla.kv_a", "mla.o_a", "mla.o_b", "indexer.wk")
_W4A8_W8A8_CATEGORIES = ("shared_expert", "mla.q_b", "indexer.wq")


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
    spec = SimulationSpec(
        model=model_name,
        hardware=HardwareTarget(sku=sku, num_devices=tp_ep),
        parallel=ParallelSpec(tp=tp_ep, dp=1, ep=tp_ep, sp=False),
        opt=OptimizationSpec(
            quant=quant_recipe,
            graph_capture="full",
            feature_track=feature_track,  # type: ignore[arg-type]
        ),
        speculation=SpeculationSpec(
            method="dspark",
            proposal_tokens=_DSPARK_PROPOSALS,
            acceptance_length=_DSPARK_ACCEPTANCE,
        ),
        workload=WorkloadSpec(prompt_tokens=_PROMPT_TOKENS, output_tokens=_OUTPUT_TOKENS, concurrency=_CONCURRENCY),
        expert=ExpertOverrides(layers=_REDUCED_LAYERS),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    draft = scenario.model_spec.auxiliary.value.dspark.value
    assert draft.kv_dtype == "bf16"
    assert draft_quant(scenario.model_spec, draft).kv_dtype == "bf16"
    assert scenario.speculation.method == "dspark"
    assert scenario.speculation.verify_width == 1 + _DSPARK_PROPOSALS
    mem = compute_resident_memory(scenario)
    assert mem.weights_bytes > 0
    step = resolve_step(scenario, DecodeRequest(bs=_CONCURRENCY, ctx=_PROMPT_TOKENS))
    assert step.verify_width == 1 + _DSPARK_PROPOSALS
    assert step.active_tokens == _CONCURRENCY * (1 + _DSPARK_PROPOSALS)


def test_draft_quant_normalizes_bfloat16_draft_kv() -> None:
    v4_model = load_model(_DSV4_FLASH)
    assert v4_model.auxiliary.value.dspark.value.kv_dtype == ""
    fp8_target = replace(v4_model, quant=Slot.of(replace(v4_model.quant.value, kv_dtype="fp8_e4m3")))
    bfloat16_draft = replace(v4_model.auxiliary.value.dspark.value, kv_dtype="bfloat16", weight_category="")
    assert draft_quant(fp8_target, bfloat16_draft).kv_dtype == "bf16"

    v41_model = load_model(_DSV41_FLASH)
    assert v41_model.auxiliary.value.dspark.value.kv_dtype == "bf16"
    assert draft_quant(v41_model, v41_model.auxiliary.value.dspark.value).kv_dtype == "bf16"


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

    w4_sc = resolve_scenario(SimulationSpec(
        model=_DSV41_FLASH,
        hardware=HardwareTarget(sku=_A3_SKU, num_devices=_A3_TP_EP),
        parallel=ParallelSpec(tp=_A3_TP_EP, ep=_A3_TP_EP, sp=False),
        opt=OptimizationSpec(quant="w4a8"),
        expert=ExpertOverrides(layers=_REDUCED_LAYERS),
        admission_tier="structural_probe",
    ))
    assert w4_sc.quant.weight_bytes_per_elem == 0.5
    assert w4_sc.quant.quant_activation_dtype == "int8"
    assert w4_sc.quant.activation_dtype == "bf16"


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

    v4_mx = read_hf_quantization_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "deepseek_v4_fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4",
            },
        },
        checkpoint_id="local/v4-mx",
    )
    assert v4_mx.model_quant_type == "FP8_DYNAMIC+MXFP4_EXPERTS"

    v4_fp8 = read_hf_quantization_config(
        {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "deepseek_v4_fp8", "fmt": "e4m3"}},
        checkpoint_id="local/v4-fp8",
    )
    assert v4_fp8.model_quant_type == "FP8_DYNAMIC"

    quarot = read_hf_quantization_config(
        {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "quarot_msmodelslim_mxfp8_mxfp4"}},
        checkpoint_id="local/quarot",
    )
    assert quarot.model_quant_type == "W8A8_MXFP8+W4A8_MXFP"


def test_dsv41_mhc_direct_collapse_and_engram_host_gather_dedup() -> None:
    dsv41 = load_model(_DSV41_FLASH)
    assert dsv41.layer_plans[0].hc_final_collapse == "none"
    assert dsv41.auxiliary.value.dspark.value.mhc_final_collapse == "none"
    assert [term.name for term in body_head_terms(dsv41)] == ["embedding", "final_norm", "lm_head"]
    assert load_model(_KIMI_K31).layer_plans[0].hc_final_collapse == "learned"
    assert load_model(_GLM53_FLASH).layer_plans[0].hc_final_collapse == "mean"

    engram_plan = next(p for p in dsv41.layer_plans if p.index == dsv41.engram.value.tables[0].layer_id)
    parallel = SchemaParallelSpec(tp=_A3_TP_EP, ep=_A3_TP_EP)
    views = (RequestView("r0", 1, _PROMPT_TOKENS, True, "decode"),)

    offload_rt = Software(parallel=parallel, engram_cpu_offload=True)
    offload_nodes, _ = _lower_engram_logical(
        prefix=f"s0.l{engram_plan.index}", plan=engram_plan, stage=0, deps="in", model=dsv41,
        parallel=parallel, quant=dsv41.quant.value, mode="decode", padded_tokens=1, views=views, runtime=offload_rt,
    )
    offload_ids = [op.op_id for op in offload_nodes]
    assert f"s0.l{engram_plan.index}.engram_host_t0" in offload_ids
    assert [op_id for op_id in offload_ids if "engram_gather_t" in op_id] == []
    host_op = next(op for op in offload_nodes if op.op_id.endswith(".engram_host_t0"))
    assert host_op.execution.token_work.parameter_id.present
    assert host_op.execution.token_work.parameter_id.value.value == "engram:*:engram_table_0"

    hbm_rt = Software(parallel=parallel, engram_cpu_offload=False)
    hbm_nodes, _ = _lower_engram_logical(
        prefix=f"s0.l{engram_plan.index}", plan=engram_plan, stage=0, deps="in", model=dsv41,
        parallel=parallel, quant=dsv41.quant.value, mode="decode", padded_tokens=1, views=views, runtime=hbm_rt,
    )
    hbm_ids = [op.op_id for op in hbm_nodes]
    assert f"s0.l{engram_plan.index}.engram_gather_t0" in hbm_ids
    assert [op_id for op_id in hbm_ids if "engram_host_t" in op_id] == []
