# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural routing tests for A5 SparseFlashMla and SparseFlashAttention dispatch."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.evaluator import evaluate_physical_plan
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY.value
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_DSL_MQSMLA = "tilelang_dsl.mixed_quant_sparse_flash_mla"


def _compile_and_verify(
    case: Case, *, role: Literal["prefill", "decode"], q_len: int, kv_len: int, batch: int,
    check_subgraph: bool = True,
) -> PhysicalKernelPlan:
    req = StepRequest(role, q_len, kv_len, batch, scope="model", admission_mode=_PROBE)
    _, _, _, plan = compile_origin_step(case, req)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    if check_subgraph:
        receipt = evaluate_physical_plan(plan, scope="model")
        assert receipt.subgraph_conservation.value.is_clean
    return plan


def _attention_ops(plan: PhysicalKernelPlan) -> tuple[PhysicalKernelOp, ...]:
    return tuple(
        op for op in plan.kernels_by_rank[0][1]
        if op.spec.kind == "attention" and "prolog" not in op.abi_binding.implementation_id
    )


def _a5_case(
    model: str,
    *,
    quant: str,
    layers: int = 4,
    tp: int = 2,
    ep: int | None = None,
    batch: int = 4,
    prompt_tokens: int = 4096,
    stack_version: str = _NIGHTLY,
    kv_cache_dtype: str | None = None,
    feature_track: str | None = None,
) -> Case:
    options: dict[str, SimulationAdmissionMode | int | str] = {
        "admission_mode": _PROBE,
        "layers": layers,
        "quant": quant,
        "dp": 1,
        "tp": tp,
        "ep": tp if ep is None else ep,
        "pp": 1,
        "prompt_tokens": prompt_tokens,
        "output_tokens": 16,
        "concurrency": batch,
        "stack_version": stack_version,
        "graph_capture_mode": "decode_only_graph_capture",
    }
    if kv_cache_dtype is not None:
        options["kv_cache_dtype"] = kv_cache_dtype
    if feature_track is not None:
        options["feature_track"] = feature_track
    return compose_case(model, _A5, options=options)


@pytest.mark.parametrize(
    ("model", "quant", "kv_cache_dtype", "tp", "stack_version"),
    [
        pytest.param("deepseek-v4.1-flash", "bf16", None, 1, _NIGHTLY, id="gated-ring-bf16-nightly"),
        pytest.param("deepseek-v4.1-flash", "bf16", None, 1, _RC1, id="gated-ring-bf16-rc1"),
        pytest.param("deepseek-v4.1-flash", "mxfp8_mxfp4", "bf16", 1, _NIGHTLY, id="gated-ring-mxfp4-bf16kv"),
        pytest.param("deepseek-v4-pro", "bf16", None, 1, _NIGHTLY, id="weighted-pool-128h-bf16-nightly"),
        pytest.param("deepseek-v4-pro", "w4a8_mxfp", "bf16", 1, _RC1, id="weighted-pool-128h-w4a8-bf16kv-rc1"),
    ],
)
def test_a5_window_compressed_bf16_kv_routes_to_sparse_flash_mla(
    model: str, quant: str, kv_cache_dtype: str | None, tp: int, stack_version: str,
) -> None:
    case = _a5_case(
        model, quant=quant, kv_cache_dtype=kv_cache_dtype,
        layers=2, tp=tp, batch=4, stack_version=stack_version,
    )
    plan = _compile_and_verify(case, role="decode", q_len=1, kv_len=4096, batch=4)
    ops = _attention_ops(plan)
    assert len(ops) == 2
    for op in ops:
        assert op.abi_binding.aclnn_symbol == cann_symbols.SparseFlashMla
        assert op.abi_binding.abi_verification_basis == "verified_shipping"


@pytest.mark.parametrize(
    "quant",
    [
        pytest.param("mxfp8_mxfp4", id="mxfp8-mxfp4"),
        pytest.param("w4a8_mxfp", id="w4a8-mxfp"),
        pytest.param("w8a8_mxfp8", id="w8a8-mxfp8"),
    ],
)
def test_a5_window_compressed_packed_kv_routes_to_dsl_mqsmla(quant: str) -> None:
    case = _a5_case("deepseek-v4.1-flash", quant=quant, layers=4, tp=1, batch=4)
    plan = _compile_and_verify(case, role="decode", q_len=1, kv_len=4096, batch=4)
    ops = _attention_ops(plan)
    assert len(ops) == 4
    for op in ops:
        assert op.abi_binding.aclnn_symbol == _DSL_MQSMLA
        assert op.abi_binding.abi_verification_basis == "verified_shipping"


@pytest.mark.parametrize(
    ("model", "role", "q_len", "kv_len", "batch"),
    [
        pytest.param("deepseek-v3.2", "decode", 1, 4096, 4, id="dsv32-mxfp8-mxfp4-decode"),
        pytest.param("deepseek-v3.2", "prefill", 4096, 4096, 1, id="dsv32-mxfp8-mxfp4-prefill"),
        pytest.param("glm-5.2", "decode", 1, 4096, 4, id="glm52-shared-topk-mxfp8-mxfp4-decode"),
    ],
)
def test_a5_dense_indexed_rope_fp8_kv_routes_to_kv_quant_sfa(
    model: str, role: Literal["prefill", "decode"], q_len: int, kv_len: int, batch: int,
) -> None:
    case = _a5_case(model, quant="mxfp8_mxfp4", layers=4, tp=2, batch=batch)
    plan = _compile_and_verify(case, role=role, q_len=q_len, kv_len=kv_len, batch=batch)
    ops = _attention_ops(plan)
    assert len(ops) == 4
    for op in ops:
        assert op.abi_binding.aclnn_symbol == cann_symbols.KvQuantSparseFlashAttentionVllm


@pytest.mark.parametrize(
    "quant",
    [
        pytest.param("bf16", id="bf16"),
        pytest.param("w4a8_mxfp", id="w4a8-mxfp"),
        pytest.param("w8a8_mxfp8", id="w8a8-mxfp8"),
    ],
)
def test_a5_dense_indexed_rope_bf16_kv_prefill_routes_to_sparse_flash_attention(quant: str) -> None:
    case = _a5_case("deepseek-v3.2", quant=quant, layers=2, tp=2, ep=1, batch=1)
    plan = _compile_and_verify(case, role="prefill", q_len=4096, kv_len=4096, batch=1)
    ops = _attention_ops(plan)
    assert len(ops) == 2
    for op in ops:
        assert op.abi_binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm


def test_a5_dense_indexed_nope_bf16_prefill_routes_to_sparse_flash_mla() -> None:
    case = _a5_case("glm-5.3-flash", quant="bf16", layers=4, tp=2, batch=1)
    plan = _compile_and_verify(
        case, role="prefill", q_len=4096, kv_len=4096, batch=1, check_subgraph=False,
    )
    ops = _attention_ops(plan)
    assert len(ops) == 1
    assert ops[0].abi_binding.aclnn_symbol == cann_symbols.SparseFlashMla
    assert ops[0].abi_binding.abi_verification_basis == "verified_shipping"


def test_a5_structural_guards_preserve_nope_fp8_and_rename_invariance() -> None:
    nope_fp8 = _a5_case("glm-5.3-flash", quant="mxfp8", layers=4, tp=8, batch=1, prompt_tokens=512)
    nope_plan = _compile_and_verify(nope_fp8, role="decode", q_len=1, kv_len=512, batch=1)
    nope_ops = _attention_ops(nope_plan)
    assert len(nope_ops) == 1
    assert nope_ops[0].abi_binding.aclnn_symbol == cann_symbols.FusedInferAttentionScore

    # Pure structural invariance: renaming model.name must not change A5 SFA/SparseFlashMla routing.
    base_window = _a5_case("deepseek-v4.1-flash", quant="bf16", layers=2, tp=1, batch=4)
    renamed_window = replace(base_window, model=replace(base_window.model, name="synthetic-window-mla"))
    win_plan = _compile_and_verify(renamed_window, role="decode", q_len=1, kv_len=4096, batch=4)
    assert all(op.abi_binding.aclnn_symbol == cann_symbols.SparseFlashMla for op in _attention_ops(win_plan))

    base_fp8 = _a5_case("deepseek-v3.2", quant="mxfp8_mxfp4", layers=2, tp=2, ep=1, batch=4)
    renamed_fp8 = replace(base_fp8, model=replace(base_fp8.model, name="synthetic-indexed-mla"))
    fp8_plan = _compile_and_verify(renamed_fp8, role="decode", q_len=1, kv_len=4096, batch=4)
    assert all(
        op.abi_binding.aclnn_symbol == cann_symbols.KvQuantSparseFlashAttentionVllm
        for op in _attention_ops(fp8_plan)
    )
