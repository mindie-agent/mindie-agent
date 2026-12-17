# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the ordinary FFN route after typing the routed helpers."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.backends.abi_registry import register_abi_snapshot, unregister_abi_snapshot
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    build_step_capture_intent,
)
from mindie_agent.sim.frontend.driver import admit_and_compile_step
from mindie_agent.sim.frontend.ffn_moe import build_ffn_layer
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, PrefillRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.types import ParallelSpec as SpecParallelSpec

pytestmark = pytest.mark.tier0


@pytest.fixture
def fourth_arch():
    arch = "A6-5D1-W2"
    source = resolve_abi_registry().get_snapshot("A5")
    entries = tuple(replace(entry, device_arch=arch) for entry in source.entries)
    snapshot = AbiCatalogSnapshot.create(arch, "5D1-W2-extension", source.stack_or_cann_version, entries,
                                         schema_version=source.schema_version)
    register_abi_snapshot(snapshot)
    try:
        yield arch
    finally:
        unregister_abi_snapshot(arch)


@pytest.mark.parametrize("limit", (6.0, 7.0))
@pytest.mark.parametrize("sku", ("Ascend950DT_9582", "Ascend910_9362"))
@pytest.mark.parametrize(("model_key", "ffn"), (("qwen3-32b", "dense"), ("qwen3-30b-a3b", "moe")))
def test_fourth_arch_preserves_ordinary_ffn(fourth_arch: str, model_key: str, ffn: str, sku: str, limit: float) -> None:
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku=sku, num_devices=1),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=2, ctx=16))
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    model = deployment.contract.model
    plan = next(item for item in model.layer_plans if item.ffn == ffn)
    plan = replace(plan, ffn_activation="silu", swiglu_limit=limit)
    views = dict(step_request.requests_by_replica)[0]
    cap_intent = build_step_capture_intent(step)

    # A device ABI extension alone cannot opt a new family into the stack.
    unsupported = replace(scenario.hardware, arch_family=fourth_arch)  # type: ignore[arg-type]
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED"):
        _ = replace(scenario, hardware=unsupported).stack_policy_bundle

    def _run_for_arch(arch_name: str):
        # The resolved stack policy remains fixed when only the machine's
        # registered ABI snapshot changes underneath the FFN capsule.
        snapshot = resolve_abi_registry().get_snapshot(arch_name)
        machine = replace(deployment.contract.hardware, arch_family=snapshot.device_arch, sku=snapshot.sku_id)
        rctx = ReplicaBuildContext(
            scenario=scenario, step=step, runtime=deployment.runtime, machine=machine,
            request_views=dict(step_request.requests_by_replica), model=model, replica=0, stage=0, role="decode",
            views=views, request_ids=tuple(v.request_id for v in views),
            active_tokens=2, padded_tokens=2, logit_rows=2,
            q_lens=(1, 1), context_lens=(16, 16), seq_lens=(17, 17), sequence_pairs=(),
            act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16, index_dtype=DTypeCode.BF16,
            block_size=128, kernel_block_size=128, kv_pool_num_blocks=64,
            capture_intent=cap_intent, capture_decl=build_capture_declaration(step, 2, 0),
        )
        seed = LogicalGraphBuilder(prefix="ffn", layer_idx=0, role="decode", stage=0, requests=rctx.request_ids)
        hidden = seed.input("h", (2, model.hidden_size), DTypeCode.BF16, producer=NodeId("input"), port=PortName("out"))
        residual = seed.input("r", (2, model.hidden_size), DTypeCode.BF16, producer=NodeId("input"), port=PortName("residual"))
        lctx = LayerBuildContext(replica_ctx=rctx, layer_idx=0, plan=plan, stage=0, prefix="ffn")
        nodes, tail_val = build_ffn_layer(lctx, hidden, residual, ExplainAccumulator())
        return nodes, str(tail_val.producer)

    baseline, baseline_tail = _run_for_arch(scenario.hardware.arch_family)
    ops, tail = _run_for_arch(fourth_arch)
    assert tail == baseline_tail == ops[-1].op_id
    assert [
        (op.op_id, op.semantic_kind, op.data_deps, op.logical_outputs, op.logical_attrs.matrix_geometry, op.execution.lowering.resource_work)
        for op in ops
    ] == [
        (op.op_id, op.semantic_kind, op.data_deps, op.logical_outputs, op.logical_attrs.matrix_geometry, op.execution.lowering.resource_work)
        for op in baseline
    ]
    assert ops == baseline
    calls = tuple(op.execution.lowering.native_kind.value.value for op in ops if op.execution.lowering.native_kind.present)
    if limit == 7.0:
        # The exact step clamp has a dedicated physical lowering.
        activation, = (op for op in ops if op.execution.pointwise.activation == Slot.of("swiglustep"))
        semantics = activation.semantics.value
        assert isinstance(semantics, NormPointwiseSemantics)
        assert semantics.activation.kind == "clipped_swiglu"
        assert semantics.activation.clamp_limit == Slot.of(limit)
    elif scenario.stack_policy_bundle.sp_norm.expands_clipped_swiglu:
        assert calls.count("ClipByValueV2") == 2
        assert "Sigmoid" in calls and symbols.ClippedSwiglu not in calls
    else:
        assert any(op.execution.lowering.native_kind == Slot.of(SymbolName(symbols.ClippedSwiglu)) for op in ops)


@pytest.mark.parametrize(("model", "options"), (
    ("qwen3-32b", {"tp": 2, "quant": "bf16"}),
    ("deepseek-v3.2", {"tp": 2, "ep": 2, "layers": 4, "quant": "fp8"}),
    ("qwen3-30b-a3b", {"tp": 1, "quant": "w8a8"}),
))
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_model_ffn_lowers_and_replays(model, options, phase) -> None:
    tp = int(options.get("tp", 1))
    ep = int(options.get("ep", 1))
    layers = int(options.get("layers", 1))
    quant = str(options["quant"])
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=max(tp, ep)),
        parallel=SpecParallelSpec(tp=tp, ep=ep if "ep" in options else UNSET),
        opt=OptimizationSpec(quant=quant),
        workload=WorkloadSpec(prompt_tokens=16, output_tokens=2, concurrency=1),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(
        scenario,
        DecodeRequest(bs=1, ctx=16) if phase == "decode" else PrefillRequest(bs=1, prompt_len=16),
    )
    compiled = admit_and_compile_step(step)
    kernels = compiled.evaluated_origin.value.kernels
    ffn = [kernel for kernel in kernels if kernel.occurrence_key[-1].endswith((".down", ".expert_down", ".expert_down.quantize"))]
    assert ffn
    assert all(0 < kernel.l_star_us <= kernel.duration_us for kernel in ffn)
