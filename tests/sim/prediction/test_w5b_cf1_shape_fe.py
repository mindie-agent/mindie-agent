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
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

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
    tp, dp, ep = options["tp"], options["dp"], options["ep"]
    assert isinstance(tp, int) and isinstance(dp, int) and isinstance(ep, int)
    sp = options.get("sp")
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    flashcomm1 = options.get("enable_flashcomm1")
    stack_pin = options.get("stack_version")
    raw_cap = options.get("graph_capture_mode")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=sp if isinstance(sp, bool) else UNSET),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
            graph_capture="full_decode_only" if raw_cap == "decode_only_graph_capture" else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=sequences, ctx=_CTX))
    comp = compile_logical_step(step)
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
    # Before SP, dense FFNs and the first MoE layer's prolog can consume
    # fused quantization. The index projections still need the BF16 hidden state.
    model = load_model("glm-5.2")
    layers = model.layer_plans[:_LAYERS_16]
    first_moe = next(i for i, layer in enumerate(layers) if layer.ffn == "moe")
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    fused = {name for name, k in by_id.items() if "AddRmsNormDynamicQuant" in k.abi_binding.device_kernel_expansion}
    assert fused == {*(f"s0.l{i}.norm2" for i in range(first_moe)), f"s0.l{first_moe}.norm1"}
    for i, layer in enumerate(layers):
        prefix = f"s0.l{i}."
        prolog = by_id[prefix + "mla_prolog.native"]
        assert prolog.spec.kind == "attention" and prolog.spec.prolog.value.weight_quant_mode == 2
        payload, scale = prolog.input_ports[:2]
        assert payload.dtype.value == "int8" and payload.logical_shape == (sequences, model.hidden_size)
        assert payload.scales.bound_port == scale.port_name == "dequant_scale_x"
        assert scale.dtype.value == "fp32" and scale.logical_shape == (sequences, 1)
        assert payload.scale_bytes == scale.physical_bytes == sequences * 4
        assert payload.producer_op_id == scale.producer_op_id
        assert (payload.producer_port_name, scale.producer_port_name) == ("payload", "activation_scales")
        source = by_id[payload.producer_op_id]
        if i == first_moe:
            assert source.occurrence_key[-1] == prefix + "norm1"
            assert any(port.port_name == "gamma" for port in source.input_ports)
        else:
            assert source.abi_binding.device_kernel_expansion == ("DynamicQuant",)
            assert source.input_ports[0].producer_op_id == prefix + ("norm1" if i < first_moe else "sp_pre_attn_allgather")
        owns_query = layer.indexer or layer.owns_topk or layer.index_query_per_layer
        assert prolog.spec.prolog.value.emit_query_norm_out == owns_query
        if owns_query:
            q, q_scale = by_id[prefix + "index_q"].input_ports[:2]
            assert q.producer_op_id == q_scale.producer_op_id == prolog.occurrence_key[-1]
            assert q.producer_port_name == "query_norm_out" and q.dtype.value == "int8"
            assert q.logical_shape == (sequences, layer.q_lora_rank)
            assert q_scale.producer_port_name == "activation_scales" and q_scale.physical_bytes == sequences * 4
        else:
            assert {p.port_name for p in prolog.output_ports} == {"query_out", "query_rope_out"}
            assert any(p.port_name == "query_norm_out" and p.onchip_ub_resident for p in prolog.input_ports)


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
        v_slice = by_id["s0.l0.kv_cache_store.affine.before.value.0"]
        assert v_slice.output_ports[0].physical_shape == (sequences, _Q30B_K_HEADS, _HEAD_DIM)
