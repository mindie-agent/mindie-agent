# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-4b AscendGemmaRMSNorm gamma_shift and grouped int32 ABI signature."""

from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.frontend import grouped_int32_builders, native_norm_builders
from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import residual_norm_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, options: dict[str, object], *, tokens: int = 1, context: int = 512, bs: int | tuple[int, ...] = 1):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", tokens, context, bs, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(inv.program, inv)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    nodes = list(inv.logical_graph.nodes_by_rank[0][1])
    kernels = {k.occurrence_key[-1]: k for k in compiled.physical_plan.kernels_by_rank[0][1]}
    return case, nodes, kernels


def test_unit_offset_bf16_models_emit_deduped_gamma_shift_before_add_rmsnorm() -> None:
    for model, sku, opts in (
        ("qwen3.6-35b-a3b", _A3, {"layers": 4, "tp": 1, "dp": 4, "ep": 4}),
        ("qwen3.8-2.4t-a95b", _A5, {"layers": 4, "tp": 1, "dp": 4, "ep": 4}),
        ("minimax-m3.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2}),
    ):
        bs = (1, 1) if opts.get("concurrency") == 2 else 1
        case, nodes, kernels = _compile(model, sku, opts, bs=bs)
        by_id = {node.op_id: node for node in nodes}
        gammas = [
            node for node in nodes
            if node.op_id.endswith(".gamma_shift")
            and not node.op_id.endswith((".q_norm.gamma_shift", ".k_norm.gamma_shift"))
        ]
        assert gammas and len(gammas) == len({g.op_id for g in gammas})
        assert any(
            by_id[g.op_id.removesuffix(".gamma_shift")].semantic_kind in {"add_rmsnorm", "add_rmsnorm_quant"}
            for g in gammas
        )
        for g in gammas:
            assert g.semantic_kind == "elementwise" and g.logical_outputs[0].shape == (case.model.hidden_size,)
            parent_id = g.op_id.removesuffix(".gamma_shift")
            assert parent_id in by_id and g.op_id in by_id[parent_id].data_deps
            assert by_id[parent_id].semantic_kind in {"rmsnorm", "add_rmsnorm", "add_rmsnorm_quant"}
            assert kernels[g.op_id].abi_binding.abi_id == "aclnnAdds"
            assert kernels[g.op_id].abi_binding.device_kernel_expansion == ("Add",)
    _, glm_nodes, _ = _compile("glm-5.2", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4})
    assert not any(node.op_id.endswith(".gamma_shift") for node in glm_nodes)


def test_residual_norm_reuses_existing_gamma_shift_without_double_emit() -> None:
    case, nodes, _ = _compile("qwen3.6-35b-a3b", _A3, {"layers": 2, "tp": 1, "dp": 4, "ep": 4})
    gammas = [node for node in nodes if node.op_id.endswith(".gamma_shift")]
    assert gammas
    rebuilt = native_norm_builders.gamma_shift_logical(gammas[0], case.model.hidden_size, 1.0, "bf16")
    assert rebuilt.semantic_kind == "elementwise" and rebuilt.op_id.endswith(".gamma_shift")
    assert rebuilt.logical_outputs[0].shape == (case.model.hidden_size,)
    # Re-running residual_norm_logical over an already-rewritten graph must not double-emit gamma_shift.
    rerun = residual_norm_logical(nodes, None)
    assert [node.op_id for node in rerun if node.op_id.endswith(".gamma_shift")] == [
        node.op_id for node in gammas
    ]


def test_grouped_int32_builders_refreshes_precision_abi_signature() -> None:
    _, nodes, _ = _compile("minimax-m3.1", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, tokens=4)
    l3_nodes = [node for node in nodes if node.layer_idx == 3]
    lowered = {node.op_id: node for node in grouped_int32_builders._lower_logical(l3_nodes, {}, set())}
    gate = lowered["s0.l3.expert_up"]
    assert gate.logical_outputs[0].dtype.value == "int32"
    assert gate.quant.output_format.value == "int32"
    assert gate.quant.precision_abi_signature.present
    act = lowered["s0.l3.expert_act"]
    assert act.semantic_kind == "dequant_swiglu_quant"
    assert act.execution.lowering.native_kind.value.value == "DequantSwigluQuant"
    assert not act.quant.precision_abi_signature.present
    assert act.quant.input_format.value == "int32" and act.quant.output_format.value == "int8"
