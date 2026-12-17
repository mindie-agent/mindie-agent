# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live Ascend NPU contract for capacity-padded unfused MoE GELU + Mul activations."""

from __future__ import annotations

import math
import os

import pytest
from mindie_agent.sim.frontend.ffn_moe import _emit_split_gated_activation
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.model_types import LayerPlan
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_ACTIVE_ROWS = 10
_MACT_ROWS = 32
_WIDTH = 704


@pytest.mark.live_npu
@pytest.mark.case_timeout(25)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die")
@pytest.mark.parametrize(("dtype_name", "atol", "rtol"), (("bf16", 2e-2, 2e-2), ("fp16", 5e-3, 5e-3)))
def test_live_unfused_moe_gelu_mul_runs_over_capacity_padded_rows(
    dtype_name: str, atol: float, rtol: float,
) -> None:
    """Verify chunk(2, dim=-1) + exact/tanh GELU * up runs over physical Mact rows on Ascend NPU."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    device = torch.device("npu", torch.npu.current_device())

    # Construct a capacity-padded gate/up producer tensor [Mact, 2 * I]:
    # active prefix [:ACTIVE_ROWS] + distinct nonzero padded tail [ACTIVE_ROWS:MACT_ROWS].
    base = torch.linspace(-2.5, 2.5, _MACT_ROWS * 2 * _WIDTH, dtype=torch.float32).reshape(_MACT_ROWS, 2 * _WIDTH)
    base[_ACTIVE_ROWS:, :] = base[_ACTIVE_ROWS:, :] * 0.5 + 0.75
    packed_cpu = base.to(torch_dtype)
    packed_npu = packed_cpu.to(device)

    # Mirror vllm_ascend/ops/fused_moe/moe_mlp.py:108-113 on physical producer.shape[0].
    gate_npu, up_npu = packed_npu.chunk(2, dim=-1)
    assert gate_npu.shape == (_MACT_ROWS, _WIDTH)
    assert up_npu.shape == (_MACT_ROWS, _WIDTH)
    assert gate_npu.storage_offset() == 0
    assert up_npu.storage_offset() == _WIDTH
    assert gate_npu.untyped_storage().data_ptr() == packed_npu.untyped_storage().data_ptr()
    assert up_npu.untyped_storage().data_ptr() == packed_npu.untyped_storage().data_ptr()

    out_exact = torch.nn.functional.gelu(gate_npu, approximate="none") * up_npu
    out_tanh = torch.nn.functional.gelu(gate_npu, approximate="tanh") * up_npu
    torch.npu.synchronize()

    assert out_exact.shape == (_MACT_ROWS, _WIDTH)
    assert out_tanh.shape == (_MACT_ROWS, _WIDTH)
    assert out_exact.dtype == torch_dtype
    assert out_tanh.dtype == torch_dtype

    gate_ref, up_ref = packed_cpu.float().chunk(2, dim=-1)
    ref_exact = (torch.nn.functional.gelu(gate_ref, approximate="none") * up_ref).to(torch_dtype)
    ref_tanh = (torch.nn.functional.gelu(gate_ref, approximate="tanh") * up_ref).to(torch_dtype)
    torch.testing.assert_close(out_exact.cpu(), ref_exact, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_tanh.cpu(), ref_tanh, atol=atol, rtol=rtol)
    # Padded tail rows are actively processed by both GELU and Mul (not truncated to active rows).
    assert torch.any(out_exact[_ACTIVE_ROWS:].cpu() != 0)
    assert torch.any(out_tanh[_ACTIVE_ROWS:].cpu() != 0)
    # Both flags can dispatch aclnnGelu on A3. Check that the stimulus
    # distinguishes the two mathematical functions before device rounding.
    gate = gate_npu.float()
    exact = 0.5 * gate * (1.0 + torch.erf(gate / math.sqrt(2.0)))
    approx = 0.5 * gate * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (gate + 0.044715 * gate**3)))
    assert float((exact - approx).abs().max().item()) > 0.0
    torch.testing.assert_close(out_exact.float(), exact * up_npu.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_tanh.float(), approx * up_npu.float(), atol=atol, rtol=rtol)

    # Cross-check physical lane bytes against clean-sheet SSA split gated activation contract.
    expected_lane_bytes = out_exact.numel() * out_exact.element_size()
    dt_code = parse_dtype_code(dtype_name)
    for act_kind, expected_terms in (("gelu", 8), ("gelu_tanh", 7)):
        builder = LogicalGraphBuilder(
            prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("live",), replica=0,
        )
        packed_in = builder.input("expert_up", (_MACT_ROWS, 2 * _WIDTH), dt_code)
        gate_val = builder.narrow(packed_in, axis=1, start=0, length=_WIDTH)
        up_val = builder.narrow(packed_in, axis=1, start=_WIDTH, length=_WIDTH)
        _emit_split_gated_activation(
            builder, gate_val, up_val, LayerPlan(index=0, ffn_activation=act_kind), name="expert_act",
        )
        nodes = {n.op_id: n for n in builder.emit_logical_nodes(stage=0, requests=("live",), layer_idx=0)}
        gelu_node = nodes["s0.l0.expert_act_gelu"]
        mul_node = nodes["s0.l0.expert_act"]
        assert isinstance(gelu_node.semantics.value, VectorSemantics)
        assert len(gelu_node.semantics.value.terms) == expected_terms
        assert gelu_node.logical_outputs[0].shape == (_MACT_ROWS, _WIDTH)
        assert gelu_node.logical_outputs[0].logical_bytes == expected_lane_bytes
        assert isinstance(mul_node.semantics.value, VectorSemantics)
        assert mul_node.logical_outputs[0].logical_bytes == expected_lane_bytes
