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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_FLOAT_CATEGORIES = (
    "kda.q", "kda.k", "kda.v", "mla.q_a", "mla.q_b", "mla.kv_a",
    "dense_mlp.gate", "dense_mlp.up", "dense_mlp.gate_up", "dense_mlp.down",
)
_RETAINED = ("kda.o", "kda.b", "mla.kv_b", "mla.o", "shared_expert.down", "shared_expert.gate_up",
             "latent_moe.up", "latent_moe.down")
_OPTIONS: dict[str, object] = {
    "admission_mode": _PROBE, "tp": 4, "dp": 1, "ep": 4, "layers": 5,
    "n_routed_experts": 16, "num_experts_per_tok": 16, "quant": "w4a8_dynamic",
    "kv_cache_dtype": "bf16", "multistream_overlap_shared_expert": False,
}
pytestmark = pytest.mark.tier0


def _kernels(options: dict[str, object]) -> tuple[Counter[str], Counter[str]]:
    case = compose_case("kimi-k3", _A3, options=options)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 4, 1024, 4, scope="model", admission_mode=_PROBE))
    comp = spine.compile_invocation(inv.program, inv)
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    kernels = [k for _, rank in comp.physical_plan.kernels_by_rank[:1] for k in rank]
    return (Counter(str(k.stream_id) for k in kernels),
            Counter(sym for k in kernels for sym in k.abi_binding.device_kernel_expansion))


def _float_attention_options() -> dict[str, object]:
    base = compose_case("kimi-k3", _A3, options=_OPTIONS).model.quant.value
    spec = replace(base, exclusions=tuple(dict.fromkeys((*base.exclusions, *_FLOAT_CATEGORIES))))
    for category in _FLOAT_CATEGORIES:
        assert spec.format_for(category) == "bf16"
    for category in _RETAINED:
        assert spec.format_for(category) == base.format_for(category)
    return {**_OPTIONS, "quant": plain_json_object(spec.to_dict())}


def test_int_flex_qkv_overlaps_bfg_on_secondary_stream() -> None:
    streams, symbols = _kernels(_OPTIONS)
    assert len(streams) == 2
    assert symbols["RecurrentKda"] > 0


def test_float_attention_checkpoint_is_single_stream_bf16_projections() -> None:
    _, quantized = _kernels(_OPTIONS)
    streams, symbols = _kernels(_float_attention_options())
    assert len(streams) == 1
    assert symbols["RecurrentKda"] == quantized["RecurrentKda"]
    assert symbols["GroupedMatmul"] == quantized["GroupedMatmul"]
    moved = symbols["MatMulV2"] - quantized["MatMulV2"]
    assert moved > 0
    assert quantized["QuantBatchMatmulV3"] - symbols["QuantBatchMatmulV3"] == moved
