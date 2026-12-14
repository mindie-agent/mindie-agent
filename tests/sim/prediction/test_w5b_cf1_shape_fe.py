# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-5b structural parity tests for MLA C8KV prolog, dense-prefix SP, MSA & RmsNorm shapes."""

from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_NIGHTLY = "nightly-main@a28bbccfd"
_CTX = 4096
_LAYERS_16 = 16
_LAYERS_4 = 4
_LAYERS_2 = 2
_BATCH_FOUR = 4
_BATCH_ONE = 1
_BATCH_SIXTEEN = 16
_DENSE_AR_COUNT = 7
_EXPECTED_AG = 27
_EXPECTED_RS = 26
_MSA_TOPK = 16
_HEAD_DIM = 128
_MSA_TP4_HEADS = 1
_MSA_TP2_HEADS = 2
_Q30B_Q_HEADS = 8
_Q30B_K_HEADS = 1


def _compile(
    model: str, sku: str, options: dict[str, object], *, sequences: int = _BATCH_FOUR,
) -> tuple[PhysicalKernelOp, ...]:
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, _CTX, sequences, scope="model", admission_mode=_PROBE))
    comp = spine.compile_invocation(inv.program, inv)
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    return dict(comp.physical_plan.kernels_by_rank)[0]


def _sym_counts(kernels: tuple[PhysicalKernelOp, ...]) -> Counter[str]:
    return Counter(sym for k in kernels for sym in k.abi_binding.device_kernel_expansion)


@pytest.mark.parametrize("sequences", [_BATCH_ONE, _BATCH_FOUR])
def test_glm52_a3_w4a8c8_selects_mla_prolog_v3_and_defers_sp_past_dense_prefix(sequences: int) -> None:
    kernels = _compile(
        "glm-5.2", _A3,
        {
            "layers": _LAYERS_16, "dp": 2, "tp": 2, "ep": 4, "quant": "w4a8_dynamic",
            "kv_cache_dtype": "int8", "enable_flashcomm1": True, "sp": True, "stack_version": _RC1,
        },
        sequences=sequences,
    )
    syms = _sym_counts(kernels)
    assert syms["MlaPrologV3"] == _LAYERS_16
    assert syms["InterleaveRope"] == 0
    assert syms["ScatterPaKvCache"] == 0
    assert (syms["hcom_allReduce_"], syms["hcom_allGather_"], syms["hcom_reduceScatter_"]) == (
        _DENSE_AR_COUNT, _EXPECTED_AG, _EXPECTED_RS,
    )
    assert syms["AddRmsNormDynamicQuant"] >= _BATCH_FOUR


# Compiles two 16L DP+TP+EP W8A8C8 models (~10s local / >15s tier0 budget under A3 farm concurrency).
@pytest.mark.case_timeout(60)
def test_dsv32_and_glm52_static_w8a8c8_keep_decomposed_mla_with_dense_prefix_allreduce() -> None:
    for model, dp, ep in (("deepseek-v3.2", 4, 8), ("glm-5.2", 2, 4)):
        kernels = _compile(
            model, _A3,
            {
                "layers": _LAYERS_16, "dp": dp, "tp": 2, "ep": ep, "quant": "w8a8c8",
                "kv_cache_dtype": "int8", "enable_flashcomm1": True, "sp": True, "stack_version": _RC1,
            },
        )
        syms = _sym_counts(kernels)
        assert syms["MlaPrologV3"] == 0
        assert (syms["hcom_allReduce_"], syms["hcom_allGather_"], syms["hcom_reduceScatter_"]) == (
            _DENSE_AR_COUNT, _EXPECTED_AG, _EXPECTED_RS,
        )


@pytest.mark.parametrize(("dp", "tp", "sequences", "idx_heads"), [
    (1, 4, _BATCH_FOUR, _MSA_TP4_HEADS),
    (2, 2, _BATCH_SIXTEEN, _MSA_TP2_HEADS),
])
def test_minimax_m31_msa_index_score_emits_3d_query_and_topk_output_shape(
    dp: int, tp: int, sequences: int, idx_heads: int,
) -> None:
    kernels = _compile(
        "minimax-m3.1", _A3_9382,
        {"layers": _LAYERS_4, "dp": dp, "tp": tp, "ep": 4, "quant": "w8a8_dynamic"},
        sequences=sequences,
    )
    msa = next(k for k in kernels if "MsaIndexScore" in k.abi_binding.device_kernel_expansion)
    assert msa.inputs[0].logical_shape == (sequences, idx_heads, _HEAD_DIM)
    assert msa.outputs[0].logical_shape == (idx_heads, sequences, _MSA_TOPK)


@pytest.mark.parametrize("sequences", [_BATCH_ONE, _BATCH_FOUR])
def test_qwen3_30b_rmsnorm_launch_ports_emit_3d_singleton_and_packed_views(sequences: int) -> None:
    kernels = _compile(
        "qwen3-30b-a3b", _A3,
        {
            "layers": _LAYERS_2, "dp": 1, "tp": 4, "ep": 4, "quant": "w8a8_dynamic",
            "enable_flashcomm1": True, "sp": True, "stack_version": _NIGHTLY,
            "graph_capture_mode": "decode_only_graph_capture",
        },
        sequences=sequences,
    )
    rms_entry = next(e for e in default_abi_registry().lookup("torch_npu.npu_rms_norm", "A3") if e.launch_ports.present)
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    for suffix, heads in (("q", _Q30B_Q_HEADS), ("k", _Q30B_K_HEADS)):
        norm = by_id[f"s0.l0.{suffix}_norm"]
        ins, outs = rms_entry.launch_ports.value.project(norm.input_ports, norm.output_ports)
        assert ins[0].physical_shape == (sequences, heads, _HEAD_DIM)
        assert outs[0].physical_shape == (sequences, heads, _HEAD_DIM)
    if sequences > _BATCH_ONE:
        k_slice = by_id["s0.l0.k_norm.affine.before.key.0"]
        assert k_slice.output_ports[0].physical_shape == (sequences, _Q30B_K_HEADS * _HEAD_DIM)
