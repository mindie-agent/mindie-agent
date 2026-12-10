# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lock flagship graph decode and the Qwen GBSA metadata ABI."""

from math import isfinite

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.schema.stack import compute_model_checkpoint_fingerprint
from mindie_agent.sim.schema.step import OriginStepRow, StepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A2 = "Ascend910B4-1"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROMPT_TOKENS = 512
_CONCURRENCY = 4
_GBSA_METADATA_WORDS = 1024


def _decode_step(model: str, hardware: str, quant: str) -> StepEvaluation:
    case = api.compose_case(model, hardware, options={
        "admission_mode": _PROBE,
        "layers": 4, "quant": quant, "dp": 1, "tp": 4, "ep": 4, "pp": 1,
        "prompt_tokens": _PROMPT_TOKENS, "output_tokens": 32, "concurrency": _CONCURRENCY,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    result = api.evaluate_step(case, StepRequest("decode", 1, _PROMPT_TOKENS, _CONCURRENCY, scope="model", admission_mode=_PROBE))
    assert result.five_tuple_key.value.model_checkpoint_fingerprint == compute_model_checkpoint_fingerprint(case.model)
    assert result.operators
    assert isfinite(result.span_ms) and result.span_ms > 0
    return result


@pytest.mark.parametrize(("hardware", "quant"), (
    (_A2, "bf16"), (_A2, "w8a8"),
    (_A3, "w8a8"), (_A3, "w4a8"),
    (_A5, "mxfp8"), (_A5, "bf16"), (_A5, "w4a8_mxfp"),
))
def test_qwen38_flash_next_binds_gbsa_metadata(hardware: str, quant: str) -> None:
    result = _decode_step("qwen3.8-flash-next", hardware, quant)
    metadata = [row for row in result.operators if row.implementation == "gbsa_metadata"]
    assert metadata
    for row in metadata:
        assert isinstance(row, OriginStepRow)
        abi = row.physical_kernel.abi_binding
        assert abi.aclnn_symbol == symbols.GenericBlockSparseAttentionMetadata
        assert abi.abi_available and abi.abi_verification_basis == "verified_shipping"

        call = row.op_spec.value.execution.lowering.metadata_call.value
        assert tuple((port.port.value, port.dtype.value) for port in call.inputs) == (
            ("sparse_block_idx", "int32"), ("sparse_block_count", "int32"),
        )
        output, = call.outputs
        assert (output.port.value, output.dtype.value, output.shape.value) == (
            "metadata", "int32", (_GBSA_METADATA_WORDS,),
        )


@pytest.mark.parametrize("model", ("kimi-k3", "kimi-k3.1"))
@pytest.mark.parametrize(("hardware", "quant"), (
    (_A3, "w4a8"), (_A3, "w8a8"),
    (_A5, "mxfp8"), (_A5, "fp8"), (_A5, "w4a8_mxfp"),
))
def test_kimi_flagship_graph_decode(model: str, hardware: str, quant: str) -> None:
    _decode_step(model, hardware, quant)
