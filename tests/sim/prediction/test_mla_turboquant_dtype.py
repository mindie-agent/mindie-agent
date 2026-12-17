# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for MLA TurboQuant 4-bit KV tensor-view DTypeCode resolution."""
from __future__ import annotations

from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import _cache_rows
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9382"
_LAYERS = 4
_TP = 1
_DP = 8
_EP = 8
_CONCURRENCY = 1
_PREFILL_TOKENS = 64
_DECODE_TOKENS = 1
_ZERO_CONTEXT = 0
_DECODE_CONTEXT = 512
_TURBOQUANT_V4_ROW_BYTES = 512 // 2 + 2
_TURBOQUANT_SFA_ROW_BYTES = _TURBOQUANT_V4_ROW_BYTES + 64 * 2


def test_resolve_kv_tensor_dtype_maps_turboquant_and_stays_fail_closed() -> None:
    assert parse_dtype_code("bf16") is DTypeCode.BF16
    assert parse_dtype_code("fp8") is DTypeCode.FP8_E4M3
    assert parse_dtype_code("int8") is DTypeCode.INT8
    assert parse_dtype_code("int4") is DTypeCode.INT4

    for invalid in ("", "unknown_kv_dtype", "c8", "turboquant_4bit_nc"):
        with pytest.raises((ModelingError, ValueError)):
            parse_dtype_code(invalid)


@pytest.mark.parametrize(
    ("model_id", "expected_mode", "expected_layout", "expected_row_bytes"),
    [
        ("deepseek-v4-pro-0813", "turboquant_v4", "TURBOQUANT_V4", _TURBOQUANT_V4_ROW_BYTES),
        ("deepseek-v4-flash-0731", "turboquant_v4", "TURBOQUANT_V4", _TURBOQUANT_V4_ROW_BYTES),
        ("deepseek-v3.2", "turboquant_sfa", "TURBOQUANT_SFA", _TURBOQUANT_SFA_ROW_BYTES),
    ],
)
@pytest.mark.parametrize(
    ("phase", "tokens", "context"),
    [
        ("prefill", _PREFILL_TOKENS, _ZERO_CONTEXT),
        ("decode", _DECODE_TOKENS, _DECODE_CONTEXT),
    ],
)
def test_mla_turboquant_key_tensor_view_lowers_to_int4(
    model_id: str,
    expected_mode: str,
    expected_layout: str,
    expected_row_bytes: int,
    phase: Literal["prefill", "decode"],
    tokens: int,
    context: int,
) -> None:
    opts: dict[str, object] = {
        "kv_cache_dtype": "turboquant_4bit_nc",
        "quant": "w8a8_dynamic",
        "tp": _TP,
        "dp": _DP,
        "ep": _EP,
        "layers": _LAYERS,
        "admission_mode": _PROBE,
    }
    if expected_mode == "turboquant_v4":
        opts["indexer_kv_dtype"] = "int8"
    case = compose_pred_case(model_id, _A3_SKU, options=opts)
    _, _, graph, plan = compile_pred_step(
        case,
        StepRequest(phase, tokens, context, _CONCURRENCY, scope="body", admission_mode=_PROBE),
    )
    cache_abi = graph.checkpoint_quant.cache_state_abi
    assert cache_abi.main_kv_dtype is DTypeCode.INT4
    assert cache_abi.fa_quant_mode == expected_mode
    assert cache_abi.kv_layout == expected_layout
    assert cache_abi.packed_row_bytes_override == expected_row_bytes

    attn_ops = [op for op in graph.nodes_by_rank[0][1] if op.semantic_kind == "mla"]
    assert [op.layer_idx for op in attn_ops] == list(range(_LAYERS))
    kernels = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
    for op in attn_ops:
        inputs = {p.port.value: p for p in op.ports.tensor_inputs}
        kernel = kernels[op.op_id]
        spec = kernel.spec
        assert isinstance(spec, AttentionKernelSpec)
        assert inputs["q"].dtype.value is spec.query_dtype is DTypeCode.BF16
        assert op.logical_outputs[0].dtype is spec.output_dtype is DTypeCode.BF16
        # Flash starts with two window-only layers (compress_ratios 0, 0, 4, 128).
        # Pro uses compressed KV from layer zero (128, 128, 4, 128).
        if model_id == "deepseek-v4-flash-0731" and op.layer_idx < 2:
            assert inputs["k"].dtype.value is spec.kv_dtype is DTypeCode.BF16
            assert spec.fa_quant_mode == "none" and "cmp_kv_scales" not in inputs
            continue
        assert inputs["k"].dtype.value is spec.kv_dtype is DTypeCode.INT4
        assert spec.fa_quant_mode == expected_mode and spec.kv_layout == expected_layout
        rows = _cache_rows(spec, spec.mla.value, kernel)
        if expected_mode == "turboquant_v4":
            assert inputs["ori_kv"].dtype.value is DTypeCode.BF16
            assert inputs["cmp_kv_scales"].dtype.value is DTypeCode.BF16
            assert (rows.primary, rows.secondary) == (512 * 2, expected_row_bytes)
        else:
            assert inputs["value"].dtype.value is DTypeCode.INT4
            assert inputs["kr_cache"].dtype.value is DTypeCode.BF16
            assert inputs["kr_cache"].shape.value[-1] == 64
            assert rows.primary == rows.secondary == expected_row_bytes


@pytest.mark.parametrize(
    ("model_id", "phase", "tokens", "context"),
    [
        ("deepseek-v4-pro-0813", "decode", _DECODE_TOKENS, _DECODE_CONTEXT),
        ("deepseek-v4-flash-0731", "decode", _DECODE_TOKENS, _DECODE_CONTEXT),
        ("deepseek-v4.1-flash", "prefill", _PREFILL_TOKENS, _ZERO_CONTEXT),
    ],
)
def test_mla_bf16_kv_tensor_view_non_regression(
    model_id: str, phase: Literal["prefill", "decode"], tokens: int, context: int,
) -> None:
    case = compose_pred_case(
        model_id,
        _A3_SKU,
        options={
            "kv_cache_dtype": "bf16",
            "quant": "w8a8_dynamic",
            "tp": _TP,
            "dp": _DP,
            "ep": _EP,
            "layers": _LAYERS,
            "admission_mode": _PROBE,
        },
    )
    invocation = resolve_pred_invocation(
        case,
        StepRequest(phase, tokens, context, _CONCURRENCY, scope="body", admission_mode=_PROBE),
    )
    attn_ops = [op for op in invocation.logical_graph.nodes_by_rank[0][1] if op.semantic_kind == "mla"]
    assert [op.layer_idx for op in attn_ops] == list(range(_LAYERS))
    for op in attn_ops:
        inputs = {p.port.value: p for p in op.ports.tensor_inputs}
        assert inputs["q"].dtype.value is DTypeCode.BF16
        assert inputs["k"].dtype.value is DTypeCode.BF16
        assert op.logical_outputs[0].dtype is DTypeCode.BF16
