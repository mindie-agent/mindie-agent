# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests ensuring unknown `--quant` presets are rejected instead of falling back to BF16."""

from __future__ import annotations

import pytest
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.resolve.stack_solvers import solve_quant_binding
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.sim.spec.types import OptimizationSpec


@pytest.mark.tier1
@pytest.mark.parametrize("bad_quant", ["w4a8c8_mxfp", "mxfp8+mxfp4", "totally_unknown_quant"])
def test_unknown_quant_preset_raises_instead_of_silent_bf16_fallback(bad_quant: str) -> None:
    model = load_model("qwen4-35b-a3b")
    with pytest.raises(SimDiagnosticError) as exc_info:
        solve_quant_binding(model, OptimizationSpec(quant=bad_quant), "A5")
    text = str(exc_info.value)
    assert "SIM_RESOLVE_QUANT_UNKNOWN" in text or "SIM_SPEC_INVALID_VALUE" in text


@pytest.mark.tier1
@pytest.mark.parametrize("good_quant", ["w4a8_mxfp", "w8a8_mxfp8", "w4a8", "bf16", "auto"])
def test_supported_quant_presets_continue_to_resolve(good_quant: str) -> None:
    model = load_model("qwen4-35b-a3b")
    binding, _, _ = solve_quant_binding(model, OptimizationSpec(quant=good_quant), "A5")
    assert binding.weight_bytes_per_elem > 0
