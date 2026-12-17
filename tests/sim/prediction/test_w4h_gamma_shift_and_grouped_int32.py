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
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)

_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, options: dict[str, object], *, tokens: int = 1, context: int = 512, bs: int | tuple[int, ...] = 1):
    del tokens
    tp = int(options.get("tp", 1))
    dp = int(options.get("dp", 1))
    ep = int(options.get("ep", 1))
    batch = sum(bs) if isinstance(bs, tuple) else bs
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=options.get("sp", UNSET)),
        opt=OptimizationSpec(quant=str(options["quant"]) if "quant" in options else UNSET),
        workload=WorkloadSpec(concurrency=int(options.get("concurrency", batch))),
        expert=ExpertOverrides(layers=int(options["layers"]) if "layers" in options else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=batch, ctx=context)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    nodes = list(compiled.verified_program.graph.nodes_by_rank[0][1])
    kernels = {k.occurrence_key[-1]: k for k in compiled.physical_plan.kernels_by_rank[0][1]}
    return compiled.build_result.deployment.as_case(), nodes, kernels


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
