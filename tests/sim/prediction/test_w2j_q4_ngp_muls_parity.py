# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-2c parity tests for Qwen3.8/3.5 checkpoints, NGP#17, and muls_add_kernel."""
from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import _DECLARED_TRITON_ABIS
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, VerifyRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
)

pytestmark = pytest.mark.tier0

_A3, _A5 = "Ascend910_9362", "Ascend950DT_9582"
_RC1, _NIGHTLY = StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value


def _launch_counts_by_role(model: str, hw: str, options: dict[str, object]) -> tuple[Counter[str], Counter[str]]:
    tp, dp, ep = options.get("tp", 1), options.get("dp", 1), options.get("ep", 1)
    assert isinstance(tp, int) and isinstance(dp, int) and isinstance(ep, int)
    sp = options.get("sp")
    flashcomm1 = options.get("enable_flashcomm1")
    layers = options.get("layers")
    n_routed = options.get("n_routed_experts")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    stack_pin = options.get("stack_version")
    torch_compile = options.get("enable_torch_compile")
    raw_cap = options.get("graph_capture_mode")
    spec_method = options.get("spec_method")
    proposals = options.get("mtp_proposal_tokens", 0)
    assert isinstance(proposals, int) and proposals >= 0
    has_mtp = proposals > 0
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=hw, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=sp if isinstance(sp, bool) else UNSET),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            graph_capture="eager" if raw_cap == "none" else UNSET,
            torch_compile=torch_compile if isinstance(torch_compile, bool) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
        ),
        speculation=SpeculationSpec(
            method=(spec_method if isinstance(spec_method, str) else "mtp") if has_mtp else UNSET,
            proposal_tokens=proposals if has_mtp else UNSET,
        ),
        expert=ExpertOverrides(
            layers=layers if isinstance(layers, int) else UNSET,
            n_routed_experts=n_routed if isinstance(n_routed, int) else UNSET,
        ),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = VerifyRequest(bs=1, ctx=512, proposal_tokens=proposals) if has_mtp else DecodeRequest(bs=1, ctx=512)
    step = resolve_step(scenario, req)
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    target: Counter[str] = Counter()
    draft: Counter[str] = Counter()
    draft_nodes = {n.op_id for n in compiled.verified_program.graph.nodes_by_rank[0][1] if n.role == "draft"}
    for kernel in compiled.physical_plan.kernels_by_rank[0][1]:
        counts = draft if kernel.occurrence_key[-1] in draft_nodes else target
        counts.update(kernel.abi_binding.device_kernel_expansion)
    return target, draft


def _launch_counts(model: str, hw: str, options: dict[str, object]) -> Counter[str]:
    target, draft = _launch_counts_by_role(model, hw, options)
    return target + draft


def test_qwen38_flash_next_non_mtp_vs_mtp_and_ngp17() -> None:
    tp4 = _launch_counts("qwen3.8-flash-next", _A3, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "stack_version": _NIGHTLY,
    })
    assert (tp4["QuantBatchMatmulV3"], tp4["DequantSwigluQuant"], tp4["SwiGlu"]) == (14, 4, 0)
    mtp, draft = _launch_counts_by_role("qwen3.8-flash-next", _A3, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic",
        "spec_method": "qwen3_5_mtp", "mtp_proposal_tokens": 3, "stack_version": _NIGHTLY,
    })
    # The W8A8_DYNAMIC exclusion applies to the MTP weights. Verification
    # still executes all four target layers at the selected precision.
    tracked = ("QuantBatchMatmulV3", "DequantSwigluQuant", "SwiGlu")
    assert tuple(mtp[s] for s in tracked) == tuple(tp4[s] for s in tracked)
    assert tuple(draft[s] for s in tracked) == (0, 0, 3)
    with pytest.raises(ModelingError, match=r"NGP#17:.*lastdim=160:requires_multiple_of_64"):
        _launch_counts("qwen3.8-flash-next", _A3, {
            "layers": 24, "n_routed_experts": 64, "tp": 8, "ep": 8,
            "sp": True, "enable_flashcomm1": True, "quant": "w8a8_dynamic",
            "stack_version": _RC1,
        })
    q4 = _launch_counts("qwen4-35b-a3b", _A3, {
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "w8a8_dynamic",
        "stack_version": StackReleasePin.ASCEND_QWEN4_PREVIEW.value,
    })
    assert q4["SwiGlu"] == 4 and q4["QuantBatchMatmulV3"] <= 2


def test_qwen35_397b_cache_free_mxfp_keeps_gdn_and_shared_bf16() -> None:
    entry = lookup_curated_checkpoint("Eco-Tech/Qwen3.5-397B-A17B-w4a8-mxfp")
    assert entry.present and entry.value.cache_rule.kv_tag == ""
    counts = _launch_counts("qwen3.5-397b-a17b", _A5, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w4a8_mxfp",
        "kv_cache_dtype": "mxfp8", "stack_version": _RC1,
    })
    assert counts["SwiGlu"] == 4 and counts["QuantBatchMatmulV3"] == 1 and counts["MatMulV3"] >= 20


def test_muls_add_kernel_expansion_and_decoupled_source() -> None:
    assert "vllm_ascend" not in _DECLARED_TRITON_ABIS["moe_muls_add"].source
    base = {"layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic"}
    for model, stack in (("deepseek-v3.2", _RC1), ("glm-5.2", _NIGHTLY), ("minimax-m3.1-flash", _RC1)):
        assert _launch_counts(model, _A3, {**base, "stack_version": stack})["muls_add_kernel"] >= 1, model
    eager = _launch_counts("deepseek-v3.2", _A3, {
        **base, "enable_torch_compile": False, "graph_capture_mode": "none", "stack_version": _RC1,
    })
    assert eager["muls_add_kernel"] == 0
    for model, extra in (
        ("glm-5.3-flash", {"spec_method": "mtp", "mtp_proposal_tokens": 3}),
        ("deepseek-v4.1-flash", {}),
        ("kimi-k3.1", {"quant": "bf16"}),
    ):
        assert _launch_counts(model, _A3, {**base, "stack_version": _RC1, **extra})["muls_add_kernel"] == 0, model
