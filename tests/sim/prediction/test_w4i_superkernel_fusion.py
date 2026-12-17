# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock tests for capability-gated CANN SuperKernel scope fusion."""
from __future__ import annotations

import ast
from pathlib import Path

from mindie_agent.sim.frontend.driver import audit_post_lowering_capture, compile_logical_step
from mindie_agent.sim.hub.abi_resolver import SUPERKERNEL_FAMILY, SuperKernelAbiBinding
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions, Override
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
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


def _eval(model: str, sku: str, options: dict[str, object], *, cann: str, enable_sk: bool) -> PhysicalKernelPlan:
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
    fopts = (
        Slot.of(FeatureRequestOptions(
            enable_super_kernel=Override.of(True),
            enable_npugraph_ex=Override.of(True),
            graph_capture_mode=Override.of("full"),
            sp=Override.of(bool(sp)) if isinstance(sp, bool) else Override(),
            multistream_overlap_shared_expert=Override.of(bool(mso)) if isinstance(mso, bool) else Override(),
        ))
        if enable_sk
        else EMPTY_SLOT
    )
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


def test_superkernel_disabled_and_enabled_p253_vs_rc1() -> None:
    off = _eval(
        "deepseek-v3.2",
        "Ascend910_9362",
        {
            "tp": 2, "dp": 2, "ep": 4, "pp": 1, "sp": True, "layers": 4, "quant": "w8a8_dynamic",
            "multistream_overlap_shared_expert": False, "enable_npugraph_ex": True,
            "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257",
        },
        cann="9.3.0.P257",
        enable_sk=False,
    )
    assert not any(isinstance(k.abi_binding, SuperKernelAbiBinding) for k in off.kernels_by_rank[0][1])
    base = {
        "tp": 2, "dp": 2, "ep": 4, "pp": 1, "sp": True, "layers": 4, "quant": "w8a8_dynamic",
        "multistream_overlap_shared_expert": False, "enable_npugraph_ex": True,
    }
    rc1 = _eval(
        "deepseek-v3.2", "Ascend910_9362",
        {**base, "stack_version": "vllm-ascend:0.15.0rc1-cann9.3.0.P257"},
        cann="9.3.0.P257", enable_sk=True,
    )
    p253 = _eval(
        "deepseek-v3.2", "Ascend910_9362",
        {**base, "stack_version": "vllm-ascend:0.15.0.dev0-cann9.3.0.P253"},
        cann="9.3.0.P253", enable_sk=True,
    )
    for plan in (rc1, p253):
        sks = [k for k in plan.kernels_by_rank[0][1] if isinstance(k.abi_binding, SuperKernelAbiBinding)]
        assert sks
        assert all(k.family == SUPERKERNEL_FAMILY for k in sks)
        assert {k.occurrence_key for k in sks} <= dict(plan.sealed_region_programs).keys()
        assert not any(
            "sk_scope_kernel" in s
            for k in plan.kernels_by_rank[0][1]
            for s in k.abi_binding.device_kernel_expansion
        )
        assert plan.verify_work_conservation().value.is_clean


def test_b2a_rewriter_ssa_cores_zero_recipe_and_stage4_purity() -> None:
    root = Path(__file__).resolve().parents[3]
    owned_sources = (
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/superkernel_fusion.py",
    )
    superkernel_src = (root / "mindie_agent/sim/prediction/superkernel_fusion.py").read_text(encoding="utf-8")
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "recipe"
        for n in ast.walk(ast.parse(superkernel_src, filename="superkernel_fusion.py"))
    )
    graph_rewrite_src = (root / "mindie_agent/sim/hub/graph_rewrite.py").read_text(encoding="utf-8")
    assert "hc_query_ports" not in graph_rewrite_src

    checked_cores: list[str] = []
    violations: list[str] = []
    for rel in owned_sources:
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        target_defs = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and (node.name.endswith("_logical") or node.name == "retarget_layer_node")
        ]
        checked_cores.extend(f"{rel}:{node.name}" for node in target_defs)
        violations.extend(
            f"{rel}:{node.name}"
            for node in target_defs
            if any(isinstance(sub, ast.Attribute) and sub.attr == "recipe" for sub in ast.walk(node))
        )
    assert checked_cores, "expected at least one pure SSA *_logical / retarget_layer_node function"
    assert not violations, f"pure SSA cores must not read .recipe: {violations}"
