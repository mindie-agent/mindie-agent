# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-4 shared-expert gate placement under flashcomm1 sequence parallelism.

vllm-ascend ``Qwen3NextSparseMoeBlock`` / ``AscendSharedFusedMoE`` evaluate
``sigmoid(shared_expert_gate(x)) * shared_expert(x)`` on the all-gathered
hidden states and only then reduce-scatter the gated shared output, so the
gate ``MatMulV2 -> Sigmoid -> Mul`` chain runs on the gathered rows.
"""

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _ops(options: dict[str, object], sequences: int):
    case = compose_case("qwen3.6-35b-a3b", "Ascend910_9362", options={"admission_mode": _PROBE, "layers": 4, **options})
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", 1, 4096, sequences, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(invocation.program, invocation)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    return {op.op_id: op for _, nodes in compiled.logical_nodes for op in nodes}


def test_shared_gate_runs_on_gathered_rows_before_sp_reduce_scatter() -> None:
    ops = _ops({"tp": 2, "ep": 2, "enable_flashcomm1": True, "sp": True}, sequences=16)
    gate, sigmoid = ops["s0.l0.shared_gate"], ops["s0.l0.shared_gate_sigmoid"]
    applied, scatter = ops["s0.l0.shared_gate_apply"], ops["s0.l0.shared.sp_scatter"]
    assert gate.data_deps == ("s0.l0.shared.sp_gather",)
    assert sigmoid.logical_outputs[0].shape == (16, 1)
    assert applied.logical_outputs[0].shape == (16, 2048)
    assert applied.data_deps == ("s0.l0.shared.down", sigmoid.op_id)
    assert scatter.data_deps == (applied.op_id,)
    assert ops["s0.l0.join"].data_deps[-1] == scatter.op_id


def test_shared_gate_without_sequence_parallel_keeps_local_rows() -> None:
    ops = _ops({"tp": 1, "dp": 1, "ep": 1, "quant": "bf16"}, sequences=4)
    assert ops["s0.l0.shared_gate"].logical_attrs.matrix_geometry.value.m == 4
    assert ops["s0.l0.shared_gate_sigmoid"].logical_outputs[0].shape == (4, 1)
    assert ops["s0.l0.shared_gate_apply"].data_deps[0] == "s0.l0.shared.down"
    assert "s0.l0.shared.sp_scatter" not in ops


def _kernel_counts(model: str, sku: str, options: dict[str, object]) -> dict[str, int]:
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", 1, 4096, 4, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(invocation.program, invocation)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    counts: dict[str, int] = {}
    for kernel in compiled.physical_plan.kernels_by_rank[0][1]:
        for sym in kernel.abi_binding.device_kernel_expansion:
            counts[sym] = counts.get(sym, 0) + 1
    return counts


def test_w4a4_int4_disables_add_rmsnorm_dynamic_quant_fusion() -> None:
    """Upstream AddRMSNormQuantFusionPass skips norm-quant fusion on W4A4 int4 graphs."""
    counts = _kernel_counts("qwen3-32b", "Ascend910_9362", {"layers": 2, "tp": 4, "ep": 1, "quant": "w4a4_dynamic"})
    assert counts.get("AddRmsNormDynamicQuant", 0) == 0
    assert counts.get("AddRmsNormBias", 0) == 4
    assert counts.get("DynamicQuant", 0) == 8


def test_standard_add_rmsnorm_bias_does_not_fuse_dynamic_mx_quant() -> None:
    """Upstream AddRMSNormDynamicMXQuantPattern matches npu_add_rms_norm, not npu_add_rms_norm_bias."""
    counts = _kernel_counts("minimax-m2", "Ascend950DT_9582", {"layers": 4, "tp": 2, "dp": 2, "ep": 4, "quant": "w8a8_mxfp8"})
    assert counts.get("AddRmsNormDynamicMxQuant", 0) == 0
    assert counts.get("RmsNormDynamicMxQuant", 0) == 1
    assert counts.get("AddRmsNormBias", 0) == 8
    assert counts.get("DynamicMxQuant", 0) == 7

