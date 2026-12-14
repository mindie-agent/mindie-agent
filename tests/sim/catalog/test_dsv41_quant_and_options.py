# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.checkpoint_reader import (
    quant_spec_from_checkpoint_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.quant import parse_quant_recipe
from mindie_agent.sim.compose import resolve_case_contracts
from mindie_agent.sim.compose.inputs import validate_plane1_executable_model
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.public import sdk
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter

_A3_SKU = "Ascend910_9362"
_A5_SKU = "Ascend950DT_9582"
_PROBE_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DSV41_MODEL = "deepseek-v4.1-flash"
_DSV3_MODEL = "deepseek-v3"
_SINGLE_LAYER = 1
_DSV3_MOE_LAYERS = 4
_TP_SINGLE = 1
_TP_FOUR = 4
_TP_EIGHT = 8
_DP_TWO = 2
_DP_EIGHT = 8
_EP_EIGHT = 8
_FP8_BLOCK_SIZE = 32
_DECODE_TOKENS = 4
_DECODE_CONTEXT = 128
_DECODE_SEQUENCES = 4


def test_quarot_msmodelslim_mxfp8_mxfp4_accepted_by_plane1_and_compose() -> None:
    recipe = parse_quant_recipe("mxfp8_mxfp4")
    assert dict(recipe.spec.source)["quant_method"] == "quarot_msmodelslim_mxfp8_mxfp4"

    qmap = read_hf_quantization_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "quarot_msmodelslim_mxfp8_mxfp4",
                "scale_fmt": "ue8m0",
                "kv_cache_dtype": "fp8_e4m3",
            },
        },
        checkpoint_id="local/quarot-mxfp8-mxfp4",
    )
    assert qmap.model_quant_type == "W8A8_MXFP8+W4A8_MXFP"
    qspec = quant_spec_from_checkpoint_map(qmap, base_config={"torch_dtype": "bfloat16"})
    assert qspec.weight_format == "fp8_e4m3"
    assert qspec.expert_weight_format == "mxfp4"
    assert qspec.kv_dtype == "fp8_e4m3"

    case = sdk.compose_case(
        _DSV41_MODEL, _A5_SKU,
        options={
            "tp": _TP_SINGLE, "dp": _DP_EIGHT, "ep": _EP_EIGHT, "layers": _SINGLE_LAYER,
            "quant": "mxfp8_mxfp4", "admission_mode": _PROBE_MODE,
        },
    )
    assert case.model.quantization == "mxfp8_mxfp4"
    assert case.model.quant.present
    assert case.model.quant.value.weight_format == "fp8_e4m3"
    assert case.model.quant.value.expert_weight_format == "mxfp4"
    assert dict(case.model.quant.value.source)["quant_method"] == "quarot_msmodelslim_mxfp8_mxfp4"


def test_deepseek_v4_fp8_accepted_by_hf_reader_and_plane1_validator() -> None:
    raw_config = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "deepseek_v4_fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [_FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    qmap = read_hf_quantization_config(raw_config, checkpoint_id="local/deepseek-v4-fp8")
    assert qmap.model_quant_type == "FP8_DYNAMIC+MXFP4_EXPERTS"
    qspec = quant_spec_from_checkpoint_map(qmap, base_config=raw_config)
    assert qspec.weight_format == "fp8_e4m3"
    assert qspec.expert_weight_format == "mxfp4"

    base_model = load_model(_DSV41_MODEL)
    model = replace(
        base_model,
        quant=Slot.of(qspec),
        quantization=qspec.name,
        weight_dtype=qspec.weight_format,
        lowering_hints=replace(
            base_model.lowering_hints,
            declared_quant_method="deepseek_v4_fp8",
        ),
    )
    validate_plane1_executable_model(model, effective_quant_class="mxfp8_mxfp4")


@pytest.mark.parametrize("method", ["awq", "gptq", "unsupported_vendor_quant"])
def test_plane1_still_rejects_awq_gptq_and_unknown_quant_methods(method: str) -> None:
    base_model = load_model(_DSV41_MODEL)
    model = replace(
        base_model,
        lowering_hints=replace(base_model.lowering_hints, declared_quant_method=method),
    )
    with pytest.raises(ModelingError, match=f"model_quant_method_unsupported:{method}"):
        validate_plane1_executable_model(model, effective_quant_class="fp8")

    if method in {"awq", "gptq"}:
        qmap = read_hf_quantization_config(
            {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": method}},
            checkpoint_id=f"local/{method}",
        )
        assert qmap.model_quant_type == f"W4A16_{method.upper()}"
    else:
        with pytest.raises(ModelingError, match=f"unknown_checkpoint_quant_tag:{method}"):
            read_hf_quantization_config(
                {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": method}},
                checkpoint_id=f"local/{method}",
            )


@pytest.mark.parametrize(
    ("model_key", "sku", "base_options", "default_mlapo"),
    [
        (_DSV3_MODEL, _A5_SKU, {"tp": _TP_EIGHT, "ep": _EP_EIGHT, "layers": _DSV3_MOE_LAYERS, "quant": "bf16"}, True),
        (_DSV41_MODEL, _A3_SKU, {"tp": _TP_SINGLE, "dp": _DP_EIGHT, "ep": _EP_EIGHT, "layers": _SINGLE_LAYER}, False),
    ],
)
@pytest.mark.parametrize("enable_mlapo", [None, False, True])
def test_compose_case_enable_mlapo_forwarding_and_defaults(
    model_key: str,
    sku: str,
    base_options: dict[str, int | str],
    default_mlapo: bool,
    enable_mlapo: bool | None,
) -> None:
    options = {**base_options, "admission_mode": _PROBE_MODE}
    if enable_mlapo is not None:
        options["enable_mlapo"] = enable_mlapo
    case = sdk.compose_case(model_key, sku, options=options)
    scenario, _, _ = resolve_case_contracts(case)
    requested = dict(scenario.stack_options.requested_mechanisms)
    effective = dict(scenario.stack_options.effective_mechanisms)

    assert not case.runtime.execution_overrides.enable_mlapo.present
    assert case.runtime.spine_contract.value.requested_options.enable_mlapo == (
        EMPTY_SLOT if enable_mlapo is None else Slot.of(enable_mlapo)
    )
    if enable_mlapo is None:
        assert "enable_mlapo" not in requested
        assert effective["mlapo"] is default_mlapo
    else:
        assert requested["enable_mlapo"] is enable_mlapo
        assert effective["mlapo"] is enable_mlapo


@pytest.mark.parametrize("mix_placement", [None, False, True])
def test_compose_case_mix_placement_forwarding_and_defaults(mix_placement: bool | None) -> None:
    options: dict[str, int | bool | SimulationAdmissionMode] = {
        "tp": _TP_SINGLE, "dp": _DP_EIGHT, "ep": _EP_EIGHT,
        "layers": _SINGLE_LAYER, "admission_mode": _PROBE_MODE,
    }
    if mix_placement is not None:
        options["mix_placement"] = mix_placement
    case = sdk.compose_case(_DSV41_MODEL, _A3_SKU, options=options)
    scenario, _, _ = resolve_case_contracts(case)
    requested = dict(scenario.stack_options.requested_mechanisms)
    effective = dict(scenario.stack_options.effective_mechanisms)

    assert case.runtime.spine_contract.value.requested_options.mix_placement == (
        EMPTY_SLOT if mix_placement is None else Slot.of(mix_placement)
    )
    if mix_placement is None:
        assert "mix_placement" not in requested
        assert case.runtime.multistream_overlap_shared_expert is True
        assert effective["multistream_overlap_shared_expert"] is True
    elif mix_placement is False:
        assert requested["mix_placement"] is False
        assert case.runtime.multistream_overlap_shared_expert is True
        assert effective["multistream_overlap_shared_expert"] is True
    else:
        assert requested["mix_placement"] is True
        assert case.runtime.multistream_overlap_shared_expert is False
        assert effective["multistream_overlap_shared_expert"] is False


def test_compose_case_mix_placement_explicit_conflicts_rejected() -> None:
    with pytest.raises(ModelingError, match="Mix placement is not supported"):
        sdk.compose_case(
            _DSV41_MODEL,
            _A3_SKU,
            options={
                "tp": _TP_SINGLE,
                "dp": _DP_EIGHT,
                "ep": _EP_EIGHT,
                "layers": _SINGLE_LAYER,
                "mix_placement": True,
                "multistream_overlap_shared_expert": True,
                "admission_mode": _PROBE_MODE,
            },
        )
    with pytest.raises(ModelingError, match="Mix placement is not supported"):
        sdk.compose_case(
            _DSV41_MODEL,
            _A3_SKU,
            options={
                "tp": _TP_FOUR,
                "dp": _DP_TWO,
                "ep": _EP_EIGHT,
                "layers": _SINGLE_LAYER,
                "mix_placement": True,
                "enable_shared_expert_dp": True,
                "admission_mode": _PROBE_MODE,
            },
        )


def test_adapter_additional_config_forwards_enable_mlapo_and_mix_placement() -> None:
    case = sdk.compose_case(
        _DSV3_MODEL,
        _A5_SKU,
        options={"tp": _TP_EIGHT, "ep": _EP_EIGHT, "layers": _DSV3_MOE_LAYERS, "quant": "bf16", "admission_mode": _PROBE_MODE},
    )
    resolved = VllmAscendStackAdapter().resolve_options(
        case.model,
        case.machine,
        case.runtime.parallel,
        role="colocated",
        track="shipping",
        requested_options={
            "additional_config": {
                "enable_mlapo": False,
                "mix_placement": True,
                "multistream_overlap_shared_expert": False,
            },
        },
        field_origins={},
    )
    requested = dict(resolved.requested_mechanisms)
    effective = dict(resolved.effective_mechanisms)
    assert requested["enable_mlapo"] is False
    assert requested["mix_placement"] is True
    assert effective["mlapo"] is False


def test_compose_case_still_rejects_unknown_options_and_non_bool_flags() -> None:
    with pytest.raises(ModelingError, match="compose_case_unknown_options"):
        sdk.compose_case(_DSV41_MODEL, _A3_SKU, options={"unknown_flag_option": True})
    with pytest.raises(ModelingError, match="enable_mlapo_requires_bool"):
        sdk.compose_case(_DSV41_MODEL, _A3_SKU, options={"enable_mlapo": "yes"})
    with pytest.raises(ModelingError, match="mix_placement_requires_bool"):
        sdk.compose_case(_DSV41_MODEL, _A3_SKU, options={"mix_placement": 1})


def test_dsv41_mxfp8_mxfp4_with_mlapo_and_mix_placement_evaluates_step() -> None:
    case = sdk.compose_case(
        _DSV41_MODEL, _A5_SKU,
        options={
            "tp": _TP_SINGLE, "dp": _DP_EIGHT, "ep": _EP_EIGHT, "layers": _SINGLE_LAYER,
            "quant": "mxfp8_mxfp4", "enable_mlapo": False, "mix_placement": True,
            "admission_mode": _PROBE_MODE,
        },
    )
    result = sdk.evaluate_step(
        case,
        StepRequest(
            phase="decode", tokens=_DECODE_TOKENS, context=_DECODE_CONTEXT,
            sequences=_DECODE_SEQUENCES, admission_mode=_PROBE_MODE,
        ),
    )
    _, kernels = result.physical_plan.kernels_by_rank[0]
    assert len(kernels) > 0
