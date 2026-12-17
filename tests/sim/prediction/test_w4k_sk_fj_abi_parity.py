# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock parity tests for Wave I-4c SuperKernel fork/join, A5 flatten/layout, and #298 ABI bindings."""
from __future__ import annotations

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.frontend.driver import audit_post_lowering_capture, compile_logical_step
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    SuperKernelAbiBinding,
    load_cann_abi_snapshot,
)
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions, Override
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPortContract,
    DTypeCode,
    parse_declared_launch_port,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.hub_contracts import LayerQuantBinding, StackBindingPolicy
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)


def _eval_sk(model: str, sku: str, options: dict[str, object], *, cann: str) -> PhysicalKernelPlan:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    pp = int(options.get("pp", 1)) if isinstance(options.get("pp"), int) else 1
    sp = options.get("sp")
    se_dp = options.get("enable_shared_expert_dp")
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    mso = options.get("multistream_overlap_shared_expert")
    flashcomm1 = options.get("enable_flashcomm1")
    npugraph_ex = options.get("enable_npugraph_ex")
    stack_pin = options.get("stack_version")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp * pp, ep * pp, 1)),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pp=pp,
            sp=sp if isinstance(sp, bool) else UNSET,
            shared_expert_dp=se_dp if isinstance(se_dp, bool) else UNSET,
        ),
        env=RuntimeEnv(
            stack="vllm-ascend",
            stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET,
            cann_version=cann,
        ),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            multistream_shared_expert=mso if isinstance(mso, bool) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
            npugraph_ex=npugraph_ex if isinstance(npugraph_ex, bool) else UNSET,
            graph_capture="full",
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=4096))
    compiled = compile_logical_step(step)
    built_graph = compiled.build_result
    fopts = Slot.of(FeatureRequestOptions(
        enable_super_kernel=Override.of(True),
        enable_npugraph_ex=Override.of(True),
        graph_capture_mode=Override.of("full"),
        sp=Override.of(bool(sp)) if isinstance(sp, bool) else Override(),
        env_enable_flashcomm1=Override.of(bool(flashcomm1)) if isinstance(flashcomm1, bool) else Override(),
        multistream_overlap_shared_expert=Override.of(bool(mso)) if isinstance(mso, bool) else Override(),
    ))
    spine = CanonicalOriginSpine(
        built_graph.deployment,
        primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
        feature_options=fopts,
        resource_fusion=False,
    )
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    raw_plan = spine.compile_logical_program(
        compiled.verified_program,
        environment=env,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        resource_fusion=False,
    )
    plan, _ = audit_post_lowering_capture(
        capture_intent=compiled.build_result.capture_intent,
        verified_program=compiled.verified_program,
        physical_plan=raw_plan,
        deployment=built_graph.deployment, request_views=dict(built_graph.request.requests_by_replica),
        env=env,
    )
    plan.validate_executable_abis()
    return plan


def test_w4k_superkernel_event_boundaries_primary_port_and_conservation() -> None:
    rc1 = _eval_sk(
        "glm-5.2",
        "Ascend910_9382",
        {
            "tp": 2, "dp": 2, "ep": 4, "pp": 1, "sp": True, "layers": 4, "quant": "w8a8_dynamic",
            "kv_cache_dtype": "bf16", "multistream_overlap_shared_expert": True,
            "enable_shared_expert_dp": True, "enable_npugraph_ex": True,
            "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257",
        },
        cann="9.3.0.P257",
    )
    assert rc1.verify_work_conservation().value.is_clean
    ks = rc1.kernels_by_rank[0][1]
    sks = [k for k in ks if isinstance(k.abi_binding, SuperKernelAbiBinding)]
    assert sks
    for k in sks:
        mems = [m.abi_binding.device_kernel_expansion[0] for m in k.region_members]
        assert not ({"AddRmsNormBias", "MatMulV3"} <= set(mems))
        assert not ({"GroupedMatmulSwigluQuant", "GroupedMatmul"} <= set(mems))
        if len(mems) >= 2 and k.region_members[0].outputs:
            assert k.outputs[0].dtype == k.region_members[0].outputs[0].dtype
    dsv = _eval_sk(
        "deepseek-v3.2",
        "Ascend910_9362",
        {
            "tp": 4, "dp": 1, "ep": 4, "pp": 1, "sp": True, "enable_flashcomm1": True,
            "layers": 5, "quant": "w8a8_dynamic", "multistream_overlap_shared_expert": False,
            "enable_npugraph_ex": True, "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257",
        },
        cann="9.3.0.P257",
    )
    assert dsv.verify_work_conservation().value.is_clean
    dsv_sks = [k for k in dsv.kernels_by_rank[0][1] if isinstance(k.abi_binding, SuperKernelAbiBinding)]
    assert dsv_sks


def test_w4k_a5_add_flatten_nd_gmm_layout_and_abi_bindings() -> None:
    reg = default_abi_registry()
    a5_entries = {e.entry_id: e for e in reg.get_snapshot("A5").entries}
    a3_entries = {e.entry_id: e for e in reg.get_snapshot("A3").entries}
    assert a5_entries["a5_cann_add"].launch_ports.present and a5_entries["a5_cann_add"].launch_ports.value.inputs[0].source == "@0_flat"
    assert a5_entries["a5_cann_adds"].launch_ports.present and len(a5_entries["a5_cann_adds"].launch_ports.value.inputs) == 1
    assert not a3_entries["a3_cann_add"].launch_ports.present
    contract = DeclaredLaunchPortContract((parse_declared_launch_port("x1::ND:@0_flat"), parse_declared_launch_port("x2::ND:@in1_flat")), (parse_declared_launch_port("y::ND:@0"),))
    same = (TensorPortContract("x1", "strided", DTypeCode.BF16, (4, 5120), (4, 5120), 40960, 40960), TensorPortContract("x2", "strided", DTypeCode.BF16, (4, 5120), (4, 5120), 40960, 40960))
    bcast = (TensorPortContract("x1", "strided", DTypeCode.BF16, (4, 1024), (4, 1024), 8192, 8192), TensorPortContract("x2", "strided", DTypeCode.BF16, (1, 1024), (1, 1024), 2048, 2048))
    out_same = (TensorPortContract("y", "strided", DTypeCode.BF16, (4, 5120), (4, 5120), 40960, 40960),)
    assert contract.project(same, out_same)[0][0].physical_shape == (20480,) and contract.project(same, out_same)[1][0].physical_shape == (4, 5120)
    assert contract.project(bcast, (TensorPortContract("y", "strided", DTypeCode.BF16, (4, 1024), (4, 1024), 8192, 8192),))[0][0].physical_shape == (4, 1024)
    gm = a5_entries["a5_cann_grouped_matmul"]
    for idx in (10, 17, 18):
        assert gm.tuple_launch_ports[idx].present and gm.tuple_launch_ports[idx].value.inputs[1].storage_format == "ND"
    for idx in (8, 9, 12):
        assert gm.tuple_launch_ports[idx].present and gm.tuple_launch_ports[idx].value.inputs[1].storage_format == "FRACTAL_NZ"
    for arch_map, eid in ((a3_entries, "a3_cann_rmsnorm_dynamic_quant"), (a5_entries, "a5_cann_rmsnorm_dynamic_quant")):
        assert arch_map[eid].device_kernel_expansion == ("RmsNormDynamicQuant",) and set(arch_map[eid].tuple_core_types) == {"AIV"}
    resolver, hw, snap = DefaultAbiCapabilityResolver(), resolve_hardware_env("Ascend910_9362"), load_cann_abi_snapshot("A3", "9.3.0")
    policy = StackBindingPolicy("vllm-ascend:0.15.0rc1-cann9.3.0.P257", "decode", "colocated")
    qbind = LayerQuantBinding(0, "int8", "int8", "int8", "int8", DTypeCode.INT8, "stack_default")
    dq_op = LogicalOpNode("s0.l3.expert_act", "swiglu", 3, "ffn", (), (), (), (), "none", logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName("DequantSwigluQuant"))))
    dq_q = AbiQueryKey.create("A3", hw.canonical_sku, "aclnnDequantSwigluQuant", "dequant_swiglu_quant", "target", "none", "shipping", (OperandPortSig("x", "int32", "ND", False, (8, 512), "none", (), "none", ()), OperandPortSig("weight_scale", "fp32", "ND", False, (4, 512), "none", (), "none", ()), OperandPortSig("activation_scales", "fp32", "ND", False, (8,), "none", (), "none", ())), (OperandPortSig("y", "int8", "ND", False, (8, 256), "per_token_int8", (), "fp32", (8,)), OperandPortSig("activation_scales", "fp32", "ND", False, (8,), "none", (), "none", ())), "local", 1, "none", 1, "none", "none", "none", (), False, False, 0, 0, 0, 0, 0, "none", False, 1, "none", False, 1, False, frozenset(), "9.3.0")
    dq_res = resolver.resolve_abi(logical_op=dq_op, hw=hw, cann_abi_snapshot=snap, stack_policy=policy, quant_binding=qbind, requested_layout="ND", abi_query=Slot.of(dq_q))
    assert dq_res.abi_available and dq_res.device_kernel_expansion == ("DequantSwigluQuant",)
    rn_op = LogicalOpNode("s0.l0.q_norm_quant", "rmsnorm_quant", 0, "norm", (), (), (), (), "none", logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName("RmsNormDynamicQuant"))))
    rn_q = AbiQueryKey.create("A3", hw.canonical_sku, "aclnnRmsNormDynamicQuant", "rmsnorm_quant", "target", "none", "shipping", (OperandPortSig("x", "bf16", "ND", False, (8, 512), "dense", (), "none", ()), OperandPortSig("gamma", "bf16", "ND", False, (512,), "dense", (), "none", ())), (OperandPortSig("payload", "int8", "ND", False, (8, 512), "per_token_int8", (), "fp32", (8,)), OperandPortSig("activation_scales", "fp32", "ND", False, (8,), "none", (), "none", ())), "local", 1, "none", 1, "none", "none", "none", (), False, False, 0, 0, 0, 0, 0, "none", False, 1, "none", False, 1, False, frozenset({"norm_quant_fusion"}), "9.3.0")
    rn_res = resolver.resolve_abi(logical_op=rn_op, hw=hw, cann_abi_snapshot=snap, stack_policy=policy, quant_binding=qbind, requested_layout="ND", abi_query=Slot.of(rn_q))
    assert rn_res.abi_available and rn_res.device_kernel_expansion == ("RmsNormDynamicQuant",)
