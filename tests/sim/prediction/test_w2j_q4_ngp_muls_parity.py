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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.hub.abi_resolver import _DECLARED_TRITON_ABIS
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9362", "Ascend950DT_9582"
_RC1, _NIGHTLY = StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value


def _launch_counts(model: str, hw: str, options: dict[str, object]) -> Counter[str]:
    case = compose_case(model, hw, options={**options, "admission_mode": _PROBE})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    counts: Counter[str] = Counter()
    for kernel in plan.kernels_by_rank[0][1]:
        for sym in kernel.abi_binding.device_kernel_expansion:
            counts[sym] += 1
    return counts


def test_qwen38_flash_next_non_mtp_vs_mtp_and_ngp17() -> None:
    tp4 = _launch_counts("qwen3.8-flash-next", _A3, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "stack_version": _NIGHTLY,
    })
    assert (tp4["QuantBatchMatmulV3"], tp4["DequantSwigluQuant"], tp4["SwiGlu"]) == (14, 4, 0)
    mtp = _launch_counts("qwen3.8-flash-next", _A3, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic",
        "spec_method": "qwen3_5_mtp", "mtp_proposal_tokens": 3, "stack_version": _NIGHTLY,
    })
    assert (mtp["QuantBatchMatmulV3"], mtp["DequantSwigluQuant"], mtp["SwiGlu"]) == (3, 0, 10)
    tp8_case = compose_case("qwen3.8-flash-next", _A3, options={
        "layers": 24, "n_routed_experts": 64, "tp": 8, "ep": 8,
        "sp": True, "enable_flashcomm1": True, "quant": "w8a8_dynamic",
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    with pytest.raises(ModelingError, match=r"NGP#17:.*lastdim=160:requires_multiple_of_64"):
        spine = CanonicalOriginSpine(tp8_case)
        inv = spine.resolve_invocation(StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
        spine.compile_physical_plan(inv.program, inv)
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
