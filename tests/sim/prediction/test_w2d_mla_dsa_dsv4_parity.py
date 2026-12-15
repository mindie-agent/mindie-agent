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
from mindie_agent.sim.frontend.driver import FrontendCompiledStep, compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _compile_decode(model: str, sku: str, options: dict[str, object]) -> FrontendCompiledStep:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    sp = options.get("sp")
    flashcomm1 = options.get("enable_flashcomm1")
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    idx_dtype = options.get("indexer_kv_dtype")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            sp=sp if isinstance(sp, bool) else UNSET,
        ),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            indexer_kv_dtype=idx_dtype if isinstance(idx_dtype, str) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=dp, ctx=512))
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    return compiled


@pytest.mark.parametrize(("model", "opts"), [
    ("glm-5.3", {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}),
    ("deepseek-v2-lite", {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}),
])
def test_mla_absorb_and_expand_never_quantize_activations(model: str, opts: dict[str, object]) -> None:
    """W_UK_T (q_absorb) and W_UV (v_expand) stay unquantized BF16 on W8A8 MLA/SFA."""
    compiled = _compile_decode(model, _A3, opts)
    _, kernels = compiled.physical_plan.kernels_by_rank[0]
    op_ids = {op.occurrence_key[-1] for op in kernels}
    assert "s0.l0.q_absorb.quantize" not in op_ids
    assert "s0.l0.v_expand.quantize" not in op_ids
    assert "s0.l0.q_absorb_act_quant" not in op_ids
    assert "s0.l0.v_expand_act_quant" not in op_ids
    for role in ("s0.l0.q_absorb", "s0.l0.v_expand"):
        op = next((item for item in kernels if item.occurrence_key[-1] == role), None)
        if op is None and role == "s0.l0.q_absorb":
            assert "s0.l0.mla_prolog" in op_ids or "s0.l0.mla_prolog.native" in op_ids
            continue
        assert op is not None and {port.dtype for port in op.input_ports} == {DTypeCode.BF16}


def test_dense_sfa_indexer_rotaries_bind_triton_siso_and_float_sfa_vllm() -> None:
    """Dense kpool=1 SFA stamps _triton_rope_siso on indexer rotaries and SparseFlashAttentionVllm."""
    compiled = _compile_decode(
        "glm-5.3", _A3,
        {"tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"},
    )
    _, kernels = compiled.physical_plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[-1]: op for op in kernels}
    assert by_id["s0.l0.index_rotary"].logical_attrs.native_kind == Slot.of(SymbolName("_triton_rope_siso"))
    assert by_id["s0.l0.index_query_rotary"].logical_attrs.native_kind == Slot.of(SymbolName("_triton_rope_siso"))
    assert by_id["s0.l0.indexer"].abi_binding.aclnn_symbol == cann_symbols.LightningIndexer
    assert by_id["s0.l0.indexer"].abi_binding.device_kernel_expansion == ("LightningIndexer",)
    assert {p.dtype for p in by_id["s0.l0.indexer"].input_ports} == {DTypeCode.BF16}
    assert by_id["s0.l0.index_cache_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    attn = by_id["s0.l0.attn"]
    assert attn.abi_binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm
    assert attn.abi_binding.device_kernel_expansion == ("SparseFlashAttentionVllm",)


@pytest.mark.parametrize(("sku", "expected_store"), [
    (_A3, ("ScatterNdUpdateSk",)),
    (_A5, ("ScatterPaCache",)),
])
def test_deepseek_v32_defaults_to_bf16_lightning_indexer(sku: str, expected_store: tuple[str, ...]) -> None:
    """DSV3.2 defaults to BF16 LightningIndexer unless indexer_kv_dtype=int8 is requested."""
    quant = "w8a8_dynamic" if sku == _A3 else "fp8"
    compiled = _compile_decode(
        "deepseek-v3.2", sku,
        {"tp": 1, "dp": 4, "ep": 4, "layers": 4, "quant": quant, "kv_cache_dtype": "bf16"},
    )
    _, kernels = compiled.physical_plan.kernels_by_rank[0]
    l0 = {op.occurrence_key[-1].rsplit(".", 1)[-1]: op for op in kernels if ".l0." in op.occurrence_key[-1]}
    assert "indexer" in l0
    assert l0["indexer"].abi_binding.device_kernel_expansion == ("LightningIndexer",)
    assert l0["index_cache_store"].abi_binding.device_kernel_expansion == expected_store
    assert "index_query_hadamard" not in l0 and "index_key_hadamard" not in l0


def test_dsv4_a3_turboquant4_scatters_both_window_and_compressed_stores() -> None:
    """A3 window_compressed TurboQuant4 routes kv_cache_store and compressed_cache_store to ScatterNdUpdateSk."""
    compiled = _compile_decode(
        "deepseek-v4-pro-0813", _A3,
        {
            "tp": 2, "dp": 2, "ep": 4, "layers": 4, "quant": "w8a8_dynamic",
            "kv_cache_dtype": "turboquant_4bit_nc", "indexer_kv_dtype": "int8",
            "sp": False, "enable_flashcomm1": False,
        },
    )
    _, kernels = compiled.physical_plan.kernels_by_rank[0]
    l0 = {op.occurrence_key[-1].rsplit(".", 1)[-1]: op for op in kernels if ".l0." in op.occurrence_key[-1]}
    assert l0["kv_cache_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    assert l0["compressed_cache_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
