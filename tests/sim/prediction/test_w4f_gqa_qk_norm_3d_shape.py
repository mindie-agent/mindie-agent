# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regression tests for GQA 3D QK-norm affine slice/input shapes."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.schema.stack import compute_model_checkpoint_fingerprint
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_DECODE_CONTEXT = 512
_BATCH_FOUR = 4
_TP4 = 4
_EP4 = 4
_TWO_LAYERS = 2
_GEMMA_LAYERS = 6
_HEAD_DIM = 128
_Q30B_LOCAL_Q = 8
_Q30B_LOCAL_KV = 1
_Q32B_LOCAL_Q = 16
_Q32B_LOCAL_KV = 2


def _compile(case: api.Case, sequences: int):
    step = StepRequest("decode", 1, _DECODE_CONTEXT, sequences, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return invocation, plan.kernels_by_rank[0][1]


def _unfused_text_case(model_key: str, sku: str, options: dict[str, object]) -> api.Case:
    base = api.compose_case(model_key, sku, options={
        "admission_mode": _PROBE,
        "graph_capture_mode": "none",
        "exclude_optimizations": ("qkv_norm_rope_fusion",),
        **options,
    })
    model = replace(base.model, catalog_facts=())
    admission = replace(
        base.runtime.admission,
        model_checkpoint_fingerprint=compute_model_checkpoint_fingerprint(model),
    )
    return replace(base, model=model, runtime=replace(base.runtime, admission=admission))


def test_qwen3_30b_tp4_unfused_qk_norm_emits_3d_q_and_2d_singleton_k_slice() -> None:
    case = _unfused_text_case("qwen3-30b-a3b", _A3, {
        "layers": _TWO_LAYERS, "tp": _TP4, "ep": _EP4, "quant": "w8a8_dynamic",
    })
    _, kernels = _compile(case, _BATCH_FOUR)
    by_id = {k.occurrence_key[-1]: k for k in kernels}

    q_slice = by_id["s0.l0.q_norm.affine.before.query.0"]
    q_norm = by_id["s0.l0.q_norm"]
    k_slice = by_id["s0.l0.k_norm.affine.before.key.0"]
    k_norm = by_id["s0.l0.k_norm"]

    assert q_slice.abi_binding.device_kernel_expansion == ("Slice",)
    assert q_slice.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_Q, _HEAD_DIM)
    assert q_norm.abi_binding.device_kernel_expansion == ("RmsNorm",)
    assert q_norm.input_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_Q, _HEAD_DIM)
    assert q_norm.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_Q, _HEAD_DIM)

    assert k_slice.abi_binding.device_kernel_expansion == ("Slice",)
    assert k_slice.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_KV * _HEAD_DIM)
    assert k_norm.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_KV, _HEAD_DIM)


def test_qwen3_32b_tp4_unfused_qk_norm_emits_3d_q_and_k_inputs() -> None:
    case = _unfused_text_case("qwen3-32b", _A3, {
        "layers": _TWO_LAYERS, "tp": _TP4, "quant": "bf16",
    })
    _, kernels = _compile(case, _BATCH_FOUR)
    by_id = {k.occurrence_key[-1]: k for k in kernels}

    for suffix, port, heads in (("q", "query", _Q32B_LOCAL_Q), ("k", "key", _Q32B_LOCAL_KV)):
        sl = by_id[f"s0.l0.{suffix}_norm.affine.before.{port}.0"]
        norm = by_id[f"s0.l0.{suffix}_norm"]
        expected = (_BATCH_FOUR, heads, _HEAD_DIM)
        assert sl.output_ports[0].physical_shape == expected
        assert norm.input_ports[0].physical_shape == expected
        assert norm.output_ports[0].physical_shape == expected


def test_qwen3_30b_b1_preserves_zero_copy_alias_without_slice() -> None:
    case = _unfused_text_case("qwen3-30b-a3b", _A3, {
        "layers": _TWO_LAYERS, "tp": _TP4, "ep": _EP4, "quant": "w8a8_dynamic",
    })
    invocation, kernels = _compile(case, 1)
    prepared = _rank_inputs(0, invocation.logical_graphs[0])
    assert isinstance(prepared.affine.verdicts["s0.l0.q_norm", "query"], AliasZeroCopyWitness)
    assert isinstance(prepared.affine.verdicts["s0.l0.k_norm", "key"], AliasZeroCopyWitness)
    kernel_ids = {k.occurrence_key[-1] for k in kernels}
    assert "s0.l0.q_norm.affine.before.query.0" not in kernel_ids
    assert "s0.l0.k_norm.affine.before.key.0" not in kernel_ids


@pytest.mark.parametrize("sequences", [1, _BATCH_FOUR])
def test_gemma4_v_norm_preserves_explicit_2d_slice_contract(sequences: int) -> None:
    case = api.compose_case("gemma-4-31b", _A5, options={
        "admission_mode": _PROBE, "language_model_only": True,
        "layers": _GEMMA_LAYERS, "tp": _TP4, "quant": "bf16", "sp": False,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    invocation, _ = _compile(case, sequences)
    prepared = _rank_inputs(0, invocation.logical_graphs[0])
    for port, suffix in (("query", "q"), ("key", "k"), ("value", "v")):
        verdict = prepared.affine.verdicts[f"s0.l0.{suffix}_norm", port]
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.before_stages[0].aclnn_symbol == cann_symbols.Slice
