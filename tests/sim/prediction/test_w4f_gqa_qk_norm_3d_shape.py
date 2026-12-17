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
from mindie_agent.sim.frontend.driver import FrontendCompiledStep, compile_logical_step
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.ir.affine_legalize import MaterializeGlueOpWitness
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.stack_contracts import compute_model_checkpoint_fingerprint
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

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


def _compile(
    model_key: str,
    sku: str,
    options: dict[str, object],
    sequences: int,
    *,
    strip_catalog_facts: bool = False,
) -> tuple[FrontendCompiledStep, tuple[PhysicalKernelOp, ...]]:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    sp = options.get("sp")
    layers = options.get("layers")
    quant = options.get("quant")
    lm_only = options.get("language_model_only")
    raw_cap = options.get("graph_capture_mode")
    graph_capture = (
        "eager"
        if raw_cap == "none"
        else "full_decode_only"
        if raw_cap == "decode_only_graph_capture"
        else UNSET
    )
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp, ep, 1)),
        parallel=ParallelSpec(tp=tp, ep=ep, sp=sp if isinstance(sp, bool) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            graph_capture=graph_capture,
        ),
        expert=ExpertOverrides(
            layers=layers if isinstance(layers, int) else UNSET,
            language_model_only=lm_only if isinstance(lm_only, bool) else UNSET,
        ),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    if strip_catalog_facts:
        stripped = replace(scenario.model_spec, catalog_facts=())
        assert compute_model_checkpoint_fingerprint(stripped)
        scenario = replace(scenario, model_spec=stripped)
    step = resolve_step(scenario, DecodeRequest(bs=sequences, ctx=_DECODE_CONTEXT))
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    return compiled, compiled.physical_plan.kernels_by_rank[0][1]


def test_qwen3_30b_tp4_unfused_qk_norm_emits_3d_q_and_2d_singleton_k_slice() -> None:
    _, kernels = _compile(
        "qwen3-30b-a3b",
        _A3,
        {"layers": _TWO_LAYERS, "tp": _TP4, "ep": _EP4, "quant": "w8a8_dynamic", "graph_capture_mode": "none"},
        _BATCH_FOUR,
        strip_catalog_facts=True,
    )
    by_id = {k.occurrence_key[-1]: k for k in kernels}

    q_norm = by_id["s0.l0.q_norm"]
    k_norm = by_id["s0.l0.k_norm"]
    v_slice = by_id["s0.l0.kv_cache_store.affine.before.value.0"]

    assert q_norm.abi_binding.device_kernel_expansion == ("RmsNorm",)
    assert q_norm.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_Q, _HEAD_DIM)
    assert k_norm.abi_binding.device_kernel_expansion == ("RmsNorm",)
    assert k_norm.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_KV, _HEAD_DIM)
    assert v_slice.abi_binding.device_kernel_expansion == ("Slice",)
    assert v_slice.output_ports[0].physical_shape == (_BATCH_FOUR, _Q30B_LOCAL_KV, _HEAD_DIM)


def test_qwen3_32b_tp4_unfused_qk_norm_emits_3d_q_and_k_inputs() -> None:
    _, kernels = _compile(
        "qwen3-32b",
        _A3,
        {"layers": _TWO_LAYERS, "tp": _TP4, "quant": "bf16", "graph_capture_mode": "none"},
        _BATCH_FOUR,
        strip_catalog_facts=True,
    )
    by_id = {k.occurrence_key[-1]: k for k in kernels}

    for suffix, heads in (("q", _Q32B_LOCAL_Q), ("k", _Q32B_LOCAL_KV)):
        norm = by_id[f"s0.l0.{suffix}_norm"]
        expected = (_BATCH_FOUR, heads, _HEAD_DIM)
        assert norm.abi_binding.device_kernel_expansion == ("RmsNorm",)
        assert norm.output_ports[0].physical_shape == expected


def test_qwen3_30b_b1_preserves_zero_copy_alias_without_slice() -> None:
    compiled, kernels = _compile(
        "qwen3-30b-a3b",
        _A3,
        {"layers": _TWO_LAYERS, "tp": _TP4, "ep": _EP4, "quant": "w8a8_dynamic", "graph_capture_mode": "none"},
        1,
        strip_catalog_facts=True,
    )
    prepared = prepare_rank_inputs(0, compiled.verified_program.graph.nodes_by_rank[0][1])
    for key, verdict in prepared.affine.verdicts.items():
        if key[0] in {"s0.l0.q_norm", "s0.l0.k_norm"}:
            assert not isinstance(verdict, MaterializeGlueOpWitness)
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    assert "s0.l0.q_norm.affine.before.query.0" not in by_id
    assert "s0.l0.k_norm.affine.before.key.0" not in by_id
    assert by_id["s0.l0.q_norm"].output_ports[0].physical_shape == (1, _Q30B_LOCAL_Q, _HEAD_DIM)
    assert by_id["s0.l0.k_norm"].output_ports[0].physical_shape == (1, _Q30B_LOCAL_KV, _HEAD_DIM)


@pytest.mark.parametrize("sequences", [1, _BATCH_FOUR])
def test_gemma4_v_norm_preserves_explicit_2d_slice_contract(sequences: int) -> None:
    compiled, _ = _compile(
        "gemma-4-31b",
        _A5,
        {
            "language_model_only": True,
            "layers": _GEMMA_LAYERS,
            "tp": _TP4,
            "quant": "bf16",
            "sp": False,
            "graph_capture_mode": "decode_only_graph_capture",
        },
        sequences,
    )
    prepared = prepare_rank_inputs(0, compiled.verified_program.graph.nodes_by_rank[0][1])
    for port, suffix in (("query", "q"), ("key", "k"), ("value", "v")):
        verdict = prepared.affine.verdicts[f"s0.l0.{suffix}_norm", port]
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.before_stages[0].aclnn_symbol == cann_symbols.Slice
