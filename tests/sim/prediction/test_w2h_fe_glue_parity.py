# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-2b cross-family frontend & conservation glue."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.parameter_obligations import parameter_consumer_roles
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpAttributes, LogicalOpNode
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mc2.megamoe import _validate_fused_expert_geometry
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, *, options: dict[str, object], tokens: int = 1, context: int = 1024):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", tokens, context, 1, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(invocation.program, invocation)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {op.op_id: op for _, rank_ops in compiled.logical_nodes for op in rank_ops}
    kernels = {kernel.occurrence_key[-1]: kernel for _, rank in compiled.physical_plan.kernels_by_rank for kernel in rank}
    return spine, compiled, ops, kernels


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_shared_expert_gate_inserts_sigmoid_before_mul_on_shared_stream(sku: str) -> None:
    _, _, ops, kernels = _compile(
        "qwen3.6-35b-a3b", sku, options={"layers": 4, "quant": "bf16", "tp": 1, "dp": 1, "ep": 1},
    )
    gate = ops["s0.l0.shared_gate"]
    sigmoid = ops["s0.l0.shared_gate_sigmoid"]
    applied = ops["s0.l0.shared_gate_apply"]
    assert sigmoid.data_deps == (gate.op_id,)
    assert sigmoid.logical_outputs[0].shape == (1, 1)
    assert applied.data_deps == ("s0.l0.shared.down", sigmoid.op_id)
    assert gate.stream == sigmoid.stream == applied.stream
    assert kernels[sigmoid.op_id].abi_binding.aclnn_symbol == symbols.Sigmoid
    assert kernels[sigmoid.op_id].abi_binding.device_kernel_expansion == ("Sigmoid",)
    assert kernels[applied.op_id].abi_binding.aclnn_symbol == symbols.Mul
    assert kernels[applied.op_id].abi_binding.device_kernel_expansion == ("Mul",)


def test_qsa_output_gate_emits_sigmoid_mul_and_step_headwise_emits_mul() -> None:
    _, _, qsa_ops, qsa_kernels = _compile(
        "qwen3.8-flash-next", _A3,
        options={"layers": 4, "quant": "bf16", "tp": 4, "dp": 1, "ep": 4, "concurrency": 4},
        tokens=4, context=512,
    )
    qsa_gates = [op_id for op_id in qsa_ops if op_id.endswith(".output_gate")]
    assert qsa_gates
    for gate_id in qsa_gates:
        sig_id = f"{gate_id}_sigmoid"
        assert sig_id in qsa_kernels
        assert qsa_kernels[sig_id].abi_binding.device_kernel_expansion == ("Sigmoid",)
        assert qsa_kernels[gate_id].abi_binding.device_kernel_expansion == ("Mul",)
    assert not any(
        "_flash_attention_gate_kernel" in k.abi_binding.device_kernel_expansion
        for k in qsa_kernels.values()
    )

    _, _, step_ops, step_kernels = _compile(
        "step-3.7-flash", _A3, options={"layers": 4, "quant": "bf16", "tp": 4, "dp": 1, "ep": 4},
    )
    assert step_ops["s0.l0.g_sigmoid"].semantic_kind == "sigmoid"
    assert step_kernels["s0.l0.g_sigmoid"].abi_binding.device_kernel_expansion == ("Sigmoid",)
    assert step_kernels["s0.l0.output_gate"].abi_binding.aclnn_symbol == symbols.Mul
    assert step_kernels["s0.l0.output_gate"].abi_binding.device_kernel_expansion == ("Mul",)
    assert not any(
        "_flash_attention_gate_kernel" in k.abi_binding.device_kernel_expansion
        for k in step_kernels.values()
    )


def test_step5_a5_clipped_swiglu_keeps_swiglustep_kernel() -> None:
    _, _, ops, kernels = _compile(
        "step-5-preview", _A5, options={"layers": 4, "quant": "bf16", "tp": 4, "dp": 1, "ep": 4},
    )
    for op_id in ("s0.l0.swiglu", "s0.l1.swiglu", "s0.l2.swiglu", "s0.l3.expert_act", "s0.l3.shared.swiglu"):
        assert op_id in kernels
        assert kernels[op_id].abi_binding.device_kernel_expansion == ("_swiglustep_kernel",)
    assert not any(op_id.endswith(".gate_clamp") for op_id in ops)


def test_kv_rmsnorm_rope_cache_v2_claims_kv_a_norm_obligation() -> None:
    node = LogicalOpNode(
        "s0.l0.kv_store", "kv_compress", 0, "decode", (), (), (), (), "kv_compress",
        logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName(symbols.KvRmsNormRopeCacheV2))),
    )
    assert "kv_a_norm" in tuple(parameter_consumer_roles(node))


def test_megamoe_oai_alpha_beta_adds_two_extra_ops_per_element() -> None:
    case = compose_case(
        "qwen3.5-122b-a10b", _A5,
        options={
            "admission_mode": _PROBE, "layers": 1, "quant": "mxfp8", "tp": 1, "dp": 2, "ep": 2,
            "sp": False, "enable_torch_compile": False, "concurrency": 2,
            "enable_fused_mc2": 2, "installed_providers": ["cann_ops_transformer"],
        },
    )
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, 256, (1, 1), scope="model", admission_mode=_PROBE),
    )
    compiled = spine.compile_invocation(invocation.program, invocation)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    megamoe_kernel = next(
        k for _, rank in compiled.physical_plan.kernels_by_rank for k in rank
        if isinstance(k.spec, MoeDispatchKernelSpec) and k.abi_binding.aclnn_symbol == symbols.MegaMoe
    )
    assert isinstance(megamoe_kernel.spec, MoeDispatchKernelSpec)
    hw = compiled.physical_plan.hardware_env
    base_geo = _validate_fused_expert_geometry(megamoe_kernel, megamoe_kernel.spec, hw)
    assert base_geo.clamp_extra == 0

    clamped_sem = NormPointwiseSemantics(
        op_kind="pointwise", eps=EMPTY_SLOT, gamma_offset=0.0, has_weight=False, has_norm_bias=False,
        residual_order="none", gated_norm_order="none", variance_reduction=EMPTY_SLOT,
        activation=ActivationScalarSpec("clipped_swiglu", alpha=1.0, beta=0.0, clamp_limit=Slot.of(7.0)),
        cast_spec=EMPTY_SLOT,
    )
    clamped_geo = _validate_fused_expert_geometry(
        replace(megamoe_kernel, semantics=Slot.of(clamped_sem)), megamoe_kernel.spec, hw,
    )
    assert clamped_geo.clamp_extra == 3

    oai_sem = replace(
        clamped_sem,
        activation=ActivationScalarSpec("clipped_swiglu", alpha=1.702, beta=1.0, clamp_limit=Slot.of(7.0)),
    )
    oai_geo = _validate_fused_expert_geometry(
        replace(megamoe_kernel, semantics=Slot.of(oai_sem)), megamoe_kernel.spec, hw,
    )
    assert oai_geo.clamp_extra == 5

    oai_attr_geo = _validate_fused_expert_geometry(
        replace(
            megamoe_kernel,
            semantics=EMPTY_SLOT,
            logical_attrs=replace(megamoe_kernel.logical_attrs, activation_kind=Slot.of("swigluoai")),
        ),
        megamoe_kernel.spec, hw,
    )
    assert oai_attr_geo.clamp_extra == 5
