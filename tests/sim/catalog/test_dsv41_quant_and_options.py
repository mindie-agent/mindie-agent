# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet tests for DeepSeek-V4.1 quantization presets, HF reader, and L0/L2 option resolution."""
from __future__ import annotations

import pytest
from mindie_agent.sim.catalog.checkpoint_reader import (
    quant_spec_from_checkpoint_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.quant import parse_quant_recipe
from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.resolve import compute_resident_memory, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimDiagnosticError,
    SimulationSpec,
    from_launch,
)

_A3_SKU = "Ascend910_9362"
_A5_SKU = "Ascend950DT_9582"
_DSV41_MODEL = "deepseek-v4.1-flash"
_DSV3_MODEL = "deepseek-v3"
_SINGLE_LAYER = 1
_DSV3_MOE_LAYERS = 4
_TP_SINGLE = 1
_TP_EIGHT = 8
_DP_EIGHT = 8
_EP_EIGHT = 8
_FP8_BLOCK_SIZE = 32
_DECODE_CONTEXT = 128
_DECODE_SEQUENCES = 4


def test_quarot_msmodelslim_mxfp8_mxfp4_accepted_by_catalog_and_resolve() -> None:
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

    spec = SimulationSpec(
        model=_DSV41_MODEL,
        hardware=HardwareTarget(sku=_A5_SKU, num_devices=_DP_EIGHT),
        parallel=ParallelSpec(tp=_TP_SINGLE, dp=_DP_EIGHT, ep=_EP_EIGHT),
        opt=OptimizationSpec(quant="mxfp8_mxfp4"),
        expert=ExpertOverrides(layers=_SINGLE_LAYER),
        admission_tier="structural_probe",
    )
    sc = resolve_scenario(spec)
    assert sc.quant.quant_method == "mxfp8_mxfp4"
    assert sc.quant.weight_dtype == "fp8_e4m3"
    assert sc.quant.expert_weight_dtype == "mxfp4"
    assert sc.quant.weight_bytes_per_elem == 1.0
    assert sc.quant.expert_weight_bytes_per_elem == 0.5

    # Explicit A5-only mxfp8_mxfp4 must be rejected on A3.
    with pytest.raises(SimDiagnosticError) as a3_exc:
        resolve_scenario(spec.with_hardware(sku=_A3_SKU, num_devices=_DP_EIGHT))
    assert a3_exc.value.code == "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"


def test_deepseek_v4_fp8_accepted_by_hf_reader_and_resolve() -> None:
    raw_config: dict[str, JsonValue] = {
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

    sc = resolve_scenario(SimulationSpec(
        model=_DSV41_MODEL,
        hardware=HardwareTarget(sku=_A5_SKU, num_devices=_DP_EIGHT),
        parallel=ParallelSpec(tp=_TP_SINGLE, dp=_DP_EIGHT, ep=_EP_EIGHT),
        expert=ExpertOverrides(layers=_SINGLE_LAYER),
        admission_tier="structural_probe",
    ))
    assert sc.quant.weight_dtype == "fp8_e4m3"
    assert sc.quant.expert_weight_dtype == "mxfp4"


@pytest.mark.parametrize("method", ["awq", "gptq", "unsupported_vendor_quant"])
def test_hf_reader_classifies_awq_gptq_and_rejects_unknown_quant_methods(method: str) -> None:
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
    ("model_key", "sku", "tp", "dp", "layers"),
    [
        (_DSV3_MODEL, _A5_SKU, _TP_EIGHT, 1, _DSV3_MOE_LAYERS),
        (_DSV41_MODEL, _A3_SKU, _TP_SINGLE, _DP_EIGHT, _SINGLE_LAYER),
    ],
)
@pytest.mark.parametrize("mlapo", [None, False, True])
def test_mlapo_tristate_forwarding_and_defaults(
    model_key: str, sku: str, tp: int, dp: int, layers: int, mlapo: bool | None,
) -> None:
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku=sku, num_devices=tp * dp),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=_EP_EIGHT),
        opt=OptimizationSpec(quant="bf16", mlapo=UNSET if mlapo is None else mlapo),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )
    sc = resolve_scenario(spec)
    if mlapo is None:
        assert spec.opt.mlapo is UNSET
        assert sc.moe_comm.mlapo_enabled is False
    else:
        assert spec.opt.mlapo is mlapo
        assert sc.moe_comm.mlapo_enabled is mlapo
    _, contract, _, _ = bridge_scenario_to_contracts(sc)
    assert dict(contract.stack_options.effective_mechanisms)["enable_mlapo"] is sc.moe_comm.mlapo_enabled


def test_mc2_and_multistream_shared_expert_mutex_records_normalization() -> None:
    spec = SimulationSpec(
        model=_DSV41_MODEL,
        hardware=HardwareTarget(sku=_A3_SKU, num_devices=_DP_EIGHT),
        parallel=ParallelSpec(tp=_TP_SINGLE, dp=_DP_EIGHT, ep=_EP_EIGHT),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=OptimizationSpec(fused_mc2=2, multistream_shared_expert=True),
        expert=ExpertOverrides(layers=_SINGLE_LAYER),
        admission_tier="structural_probe",
    )
    sc = resolve_scenario(spec)
    assert sc.moe_comm.effective_fused_mc2 == 2
    assert sc.moe_comm.multistream_shared_expert is False
    assert any(n.rule_id == "MSO_MC2_MUTEX" for n in sc.receipt.normalizations)


def test_spec_and_overrides_reject_unknown_and_non_bool_flags() -> None:
    with pytest.raises(SimDiagnosticError) as unk_exc:
        from_launch(
            ["vllm", "serve", _DSV41_MODEL],
            hardware=_A3_SKU,
            overrides={"unknown_flag_option": True},
        )
    assert unk_exc.value.code == "SIM_SPEC_UNKNOWN_FIELD"

    with pytest.raises(SimDiagnosticError) as bool_exc:
        OptimizationSpec(mlapo="yes")  # type: ignore[arg-type]
    assert bool_exc.value.code == "SIM_SPEC_INVALID_VALUE"

    with pytest.raises(SimDiagnosticError) as int_bool_exc:
        OptimizationSpec(multistream_shared_expert=1)  # type: ignore[arg-type]
    assert int_bool_exc.value.code == "SIM_SPEC_INVALID_VALUE"


def test_dsv41_mxfp8_mxfp4_with_mlapo_resolves_memory_and_step() -> None:
    spec = SimulationSpec(
        model=_DSV41_MODEL,
        hardware=HardwareTarget(sku=_A5_SKU, num_devices=_DP_EIGHT),
        parallel=ParallelSpec(tp=_TP_SINGLE, dp=_DP_EIGHT, ep=_EP_EIGHT),
        opt=OptimizationSpec(quant="mxfp8_mxfp4", mlapo=False),
        expert=ExpertOverrides(layers=_SINGLE_LAYER),
        admission_tier="structural_probe",
    )
    sc = resolve_scenario(spec)
    mem = compute_resident_memory(sc)
    assert mem.weights_bytes > 0
    step = resolve_step(sc, DecodeRequest(bs=_DECODE_SEQUENCES, ctx=_DECODE_CONTEXT))
    assert step.batch_size == _DECODE_SEQUENCES
    assert step.kv_step_read_tokens > 0
