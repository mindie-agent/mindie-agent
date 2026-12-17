# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MiniMax sparse selection traffic, projection precision, and PP conservation."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction.runtime.host_submission import is_zero_kernel_view
from mindie_agent.sim.resolve import resolve_step
from mindie_agent.sim.resolve.scenario import resolve_bound_scenario
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model_types import category_overrides_from_mapping
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import ExpertOverrides
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import build_pred_spec, compile_pred_step, compose_pred_case

_A3 = "Ascend910_9382"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DECODE = StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE)

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("model", ("minimax-m3", "minimax-m3.1"))
def test_mixed_index_qk_is_packed_and_pp2_tp2_ep2_conserves_work(model: str) -> None:
    options = {
        "layers": 8, "pp": 2, "tp": 2, "ep": 2, "sp": False, "quant": "w8a8",
    }
    case = compose_pred_case(model, _A3, options=options)
    quant = replace(case.model.quant.value, category_overrides=category_overrides_from_mapping({
        "indexer": {"weight_format": "bf16", "activation_format": "bf16"},
    }))
    # Pass the mixed checkpoint into Resolve. Its layer slice is already bound.
    mixed = replace(case.model, quant=Slot.of(quant))
    spec, _ = build_pred_spec(model, _A3, options=options)
    scenario = resolve_bound_scenario(replace(spec, model=mixed.name, expert=ExpertOverrides()), mixed)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=4096)))
    logical_graph, physical = compiled.verified_program.graph, compiled.physical_plan
    physical.validate_executable_abis()
    receipt = physical.verify_work_conservation().value
    assert receipt.checked_entries > 0
    assert receipt.enforcement_mode == "strict_fail_closed"
    assert not receipt.violations

    ops = {op.op_id: op for _, rank_ops in logical_graph.nodes_by_rank for op in rank_ops}
    kernels = {kernel.occurrence_key[-1]: kernel for _, rank in physical.kernels_by_rank for kernel in rank}
    for plan in case.model.layer_plans:
        prefix = f"s{plan.index // 4}.l{plan.index}"
        assert kernels[prefix + ".qkv"].abi_binding.abi_id == symbols.QuantMatmulV4
        if not plan.indexer:
            assert prefix + ".index_qk" not in ops
            continue
        packed = ops[prefix + ".index_qk"]
        assert kernels[packed.op_id].abi_binding.abi_id == symbols.Matmul
        geo = packed.logical_attrs.matrix_geometry.value
        assert (geo.m, geo.n, geo.k) == (1, (plan.index_heads // 2 + 1) * plan.index_dim, case.model.hidden_size)
        assert packed.logical_outputs[0].logical_bytes == geo.n * dtype_bytes(case.model.activation_dtype)
        for name in ("index_wq", "index_wk"):
            view = ops[f"{prefix}.{name}"]
            assert view.ports.alias_of.value.value == packed.op_id
            assert is_zero_kernel_view(view) and view.op_id not in kernels
        assert packed.op_id in kernels[f"{prefix}.index_scores"].data_deps

    sends = [op for op in ops.values() if op.semantic_kind == "pp_p2p"]
    assert sends
    for send in sends:
        assert send.stage == 0 and send.sharding.destination_stage.value == 1
        assert send.sharding.wire_bytes.value == case.model.hidden_size * dtype_bytes(case.model.activation_dtype) / 2
        gather = ops[send.op_id + ".tp_gather"]
        assert gather.stage == 1 and gather.data_deps == (send.op_id,)
        assert gather.logical_outputs[0].shape == (1, case.model.hidden_size)


def test_msa_metadata_counts_and_sequence_lengths_are_the_reads() -> None:
    case = compose_pred_case("minimax-m3.1", _A3, options={"layers": 1, "quant": "bf16"})
    _, _, logical_graph, _ = compile_pred_step(case, _DECODE)
    metadata, = (
        op for _, rank_ops in logical_graph.nodes_by_rank for op in rank_ops
        if op.semantic_kind == "attention_metadata"
    )
    counts, = (port for port in metadata.ports.tensor_inputs if port.port.value == "sparse_block_count")
    heads, rows = counts.shape.value
    count_spec, = (spec for spec in metadata.logical_inputs if spec.name == "sparse_block_count")
    assert count_spec.logical_bytes == heads * rows * 4
    assert metadata.execution.lowering.metadata_batch.value == 1
    assert metadata.logical_outputs[0].logical_bytes == 4096


@pytest.mark.live_npu
@pytest.mark.case_timeout(45)
def test_live_minimax_gemma_norm_uses_unit_offset_gamma() -> None:
    torch, torch_npu = require_live_npu()
    model = load_model("minimax-m3.1")
    width = model.hidden_size
    device = torch.device("npu", torch.npu.current_device())
    values = torch.linspace(-1, 2, width, device=device, dtype=torch.bfloat16).reshape(1, width)
    gamma = torch.linspace(-0.25, 0.25, width, device=device, dtype=torch.bfloat16)
    normalized, rstd = torch_npu.npu_gemma_rms_norm(values, gamma, model.norm_eps)
    expected_rstd = torch.rsqrt(values.float().square().mean(-1, keepdim=True) + model.norm_eps)
    expected = values.float() * expected_rstd * (1 + gamma.float())
    torch.testing.assert_close(normalized, expected.to(values.dtype), atol=0.016, rtol=0.01)
    torch.testing.assert_close(rstd, expected_rstd)
