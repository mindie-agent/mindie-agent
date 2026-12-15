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
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.prediction._helpers import compose_pred_case, resolve_pred_invocation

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
_TURBOQUANT_V4_ROW_BYTES = 258
_TURBOQUANT_SFA_ROW_BYTES = 386
_QUERY_SHAPE = (1, 16, 512)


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
    invocation = resolve_pred_invocation(
        case,
        StepRequest(phase, tokens, context, _CONCURRENCY, scope="body", admission_mode=_PROBE),
    )
    cache_abi = invocation.logical_graph.checkpoint_quant.cache_state_abi
    assert cache_abi.main_kv_dtype is DTypeCode.INT4
    assert cache_abi.fa_quant_mode == expected_mode
    assert cache_abi.kv_layout == expected_layout
    assert cache_abi.packed_row_bytes_override == expected_row_bytes

    attn_ops = [op for op in invocation.logical_graph.nodes_by_rank[0][1] if op.execution.attention.attention_tensor_view.present]
    assert len(attn_ops) == _LAYERS
    for op in attn_ops:
        view = op.execution.attention.attention_tensor_view.value
        assert view.query.value.dtype.value is DTypeCode.BF16
        assert view.key.value.dtype.value is DTypeCode.INT4
        assert view.output.value.dtype.value is DTypeCode.BF16
        assert op.execution.memory.kv_row_bytes.value == expected_row_bytes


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
    attn_ops = [op for op in invocation.logical_graph.nodes_by_rank[0][1] if op.execution.attention.attention_tensor_view.present]
    assert attn_ops
    for op in attn_ops:
        view = op.execution.attention.attention_tensor_view.value
        assert view.query.value.dtype.value is DTypeCode.BF16
        assert view.key.value.dtype.value is DTypeCode.BF16
        assert view.output.value.dtype.value is DTypeCode.BF16
