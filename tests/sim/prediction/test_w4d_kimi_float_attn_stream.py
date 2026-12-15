# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity for Kimi-K3 W4A8 checkpoints whose attention projections stay FLOAT.

The plain ``Kimi-K3-w4a8`` ModelSlim description keeps KDA ``q/k/v_proj``, MLA
``q_a/q_b/kv_a_proj_with_mqa`` and the dense-prefix MLP FLOAT, while ``-int-flex``
declares them ``W8A8_DYNAMIC``. vllm-ascend ``kimi_kda.py`` only overlaps the QKV
activation quantization with the BFG GEMM on ``kda_bfg`` when QKV is quantized, so the
FLOAT checkpoint must lower to one compute stream with BF16 projections.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

_A3 = "Ascend910_9362"
_FLOAT_CATEGORIES = (
    "kda.q", "kda.k", "kda.v", "mla.q_a", "mla.q_b", "mla.kv_a",
    "dense_mlp.gate", "dense_mlp.up", "dense_mlp.gate_up", "dense_mlp.down",
)
_RETAINED = ("kda.o", "kda.b", "mla.kv_b", "mla.o", "shared_expert.down", "shared_expert.gate_up",
             "latent_moe.up", "latent_moe.down")
pytestmark = pytest.mark.tier0


def _base_spec() -> SimulationSpec:
    return SimulationSpec(
        model="kimi-k3",
        hardware=HardwareTarget(sku=_A3, num_devices=4),
        parallel=ParallelSpec(tp=4, dp=1, ep=4),
        opt=OptimizationSpec(
            quant="w4a8_dynamic",
            kv_cache_dtype="bf16",
            multistream_shared_expert=False,
        ),
        expert=ExpertOverrides(layers=5, n_routed_experts=16, num_experts_per_tok=16),
        admission_tier="structural_probe",
    )


def _kernels(quant_override: QuantSpec | None = None) -> tuple[Counter[str], Counter[str]]:
    scenario = resolve_scenario(_base_spec(), enforce_production_admission=False)
    if quant_override is not None:
        scenario = replace(scenario, model_spec=replace(scenario.model_spec, quant=Slot.of(quant_override)))
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=1024))
    comp = compile_logical_step(step)
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    kernels = [k for _, rank in comp.physical_plan.kernels_by_rank[:1] for k in rank]
    return (
        Counter(str(k.stream_id) for k in kernels),
        Counter(sym for k in kernels for sym in k.abi_binding.device_kernel_expansion),
    )


def _float_attention_quant() -> QuantSpec:
    scenario = resolve_scenario(_base_spec(), enforce_production_admission=False)
    base = scenario.model_spec.quant.value
    spec = replace(base, exclusions=tuple(dict.fromkeys((*base.exclusions, *_FLOAT_CATEGORIES))))
    for category in _FLOAT_CATEGORIES:
        assert spec.format_for(category) == "bf16"
    for category in _RETAINED:
        assert spec.format_for(category) == base.format_for(category)
    return spec


def test_int_flex_qkv_overlaps_bfg_on_secondary_stream() -> None:
    streams, symbols = _kernels()
    assert len(streams) == 2
    assert symbols["RecurrentKda"] > 0


def test_float_attention_checkpoint_is_single_stream_bf16_projections() -> None:
    float_quant = _float_attention_quant()
    _, quantized = _kernels()
    streams, symbols = _kernels(float_quant)
    assert len(streams) == 1
    assert symbols["RecurrentKda"] == quantized["RecurrentKda"]
    assert symbols["GroupedMatmul"] == quantized["GroupedMatmul"]
    moved = symbols["MatMulV2"] - quantized["MatMulV2"]
    assert moved > 0
    assert quantized["QuantBatchMatmulV3"] - symbols["QuantBatchMatmulV3"] == moved
