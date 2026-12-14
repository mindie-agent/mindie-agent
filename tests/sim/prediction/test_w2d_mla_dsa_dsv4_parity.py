# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for MLA/DSA/DSV4 Wave I-2a structural fixes."""
from __future__ import annotations

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public import api
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "ascend950pr"


def _eval_decode(model: str, sku: str, options: dict[str, object]) -> OriginStepEvaluation:
    case = api.compose_case(model, hardware=sku, options={"admission_mode": _PROBE, **options})
    result = api.evaluate_step(case, StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    return result


@pytest.mark.parametrize(("model", "opts"), [
    ("glm-5.3", {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}),
    ("deepseek-v2-lite", {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}),
])
def test_mla_absorb_and_expand_never_quantize_activations(model: str, opts: dict[str, object]) -> None:
    """W_UK_T (q_absorb) and W_UV (v_expand) stay unquantized BF16 on W8A8 MLA/SFA."""
    ev = _eval_decode(model, _A3, opts)
    _, kernels = ev.physical_plan.kernels_by_rank[0]
    op_ids = {op.occurrence_key[-1] for op in kernels}
    assert "s0.l0.q_absorb.quantize" not in op_ids
    assert "s0.l0.v_expand.quantize" not in op_ids
    for role in ("s0.l0.q_absorb", "s0.l0.v_expand"):
        op = next((item for item in kernels if item.occurrence_key[-1] == role), None)
        if op is None and role == "s0.l0.q_absorb":
            assert "s0.l0.mla_prolog.native" in op_ids
            continue
        assert op is not None and {port.dtype for port in op.input_ports} == {"bf16"}


def test_dense_sfa_indexer_rotaries_bind_triton_siso_and_float_sfa_vllm() -> None:
    """Dense kpool=1 SFA stamps _triton_rope_siso on indexer rotaries and SparseFlashAttentionVllm."""
    ev = _eval_decode(
        "glm-5.3", _A3,
        {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"},
    )
    _, kernels = ev.physical_plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[-1]: op for op in kernels}
    assert by_id["s0.l0.index_rotary"].logical_attrs.native_kind == Slot.of(SymbolName("_triton_rope_siso"))
    assert by_id["s0.l0.index_query_rotary"].logical_attrs.native_kind == Slot.of(SymbolName("_triton_rope_siso"))
    attn = next(op for op in kernels if op.occurrence_key[-1].startswith("s0.l0.latent_attention"))
    assert attn.abi_binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm
    assert attn.abi_binding.device_kernel_expansion == ("SparseFlashAttentionVllm",)


@pytest.mark.parametrize(("sku", "expected_store"), [
    (_A3, ("ScatterNdUpdateSk",)),
    (_A5, ("ScatterPaCache",)),
])
def test_deepseek_v32_defaults_to_bf16_lightning_indexer(sku: str, expected_store: tuple[str, ...]) -> None:
    """DSV3.2 defaults to BF16 LightningIndexer unless indexer_kv_dtype=int8 is requested."""
    quant = "w8a8_dynamic" if sku == _A3 else "fp8"
    ev = _eval_decode(
        "deepseek-v3.2", sku,
        {"tp": 1, "dp": 4, "ep": 4, "layers": 4, "quant": quant, "kv_cache_dtype": "bf16"},
    )
    _, kernels = ev.physical_plan.kernels_by_rank[0]
    l0 = {op.occurrence_key[-1].rsplit(".", 1)[-1]: op for op in kernels if ".l0." in op.occurrence_key[-1]}
    assert "index_lightning" in l0
    assert l0["index_lightning"].abi_binding.device_kernel_expansion == ("LightningIndexer",)
    assert l0["index_store"].abi_binding.device_kernel_expansion == expected_store
    assert "index_query_hadamard" not in l0 and "index_key_hadamard" not in l0


def test_dsv4_a3_turboquant4_scatters_both_window_and_compressed_stores() -> None:
    """A3 window_compressed TurboQuant4 routes kv_store and compressed_store to ScatterNdUpdateSk."""
    ev = _eval_decode(
        "deepseek-v4-pro-0813", _A3,
        {
            "tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic",
            "kv_cache_dtype": "turboquant_4bit_nc", "indexer_kv_dtype": "int8",
            "sp": False, "enable_flashcomm1": False,
        },
    )
    _, kernels = ev.physical_plan.kernels_by_rank[0]
    l0 = {op.occurrence_key[-1].rsplit(".", 1)[-1]: op for op in kernels if ".l0." in op.occurrence_key[-1]}
    assert l0["kv_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    assert l0["compressed_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
