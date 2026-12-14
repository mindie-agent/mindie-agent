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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import register_abi_snapshot, unregister_abi_snapshot
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.case import RuntimeStackContext, Software
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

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


@pytest.mark.parametrize(("model_key", "ffn"), (("qwen3-32b", "dense"), ("qwen3-30b-a3b", "moe")))
def test_fourth_arch_preserves_ordinary_ffn(fourth_arch, model_key: str, ffn: str) -> None:
    model = load_model(model_key)
    plan = next(plan for plan in model.layer_plans if plan.ffn == ffn)
    plan = replace(plan, ffn_activation="silu", swiglu_limit=7.0)
    lower = feedforward.FFN_BUILDERS[ffn]
    kwargs = dict(
        prefix="ffn", plan=plan, deps="input", stage=0, requests=("r0",), tokens=2,
        model=model, parallel=ParallelSpec(), mode="decode",
    )
    baseline, baseline_tail = lower(runtime=Software(stack_context=RuntimeStackContext(target_arch="A5")), **kwargs)
    ops, tail = lower(runtime=Software(stack_context=RuntimeStackContext(target_arch=fourth_arch.lower())), **kwargs)
    assert tail == baseline_tail == ops[-1].op_id
    assert [
        (op.op_id, op.semantic_kind, op.data_deps, op.logical_outputs, op.logical_attrs.matrix_geometry, op.execution.lowering.resource_work)
        for op in ops
    ] == [
        (op.op_id, op.semantic_kind, op.data_deps, op.logical_outputs, op.logical_attrs.matrix_geometry, op.execution.lowering.resource_work)
        for op in baseline
    ]
    assert any(op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(symbols.ClippedSwiglu)) for op in ops)


@pytest.mark.parametrize(("model", "options"), (
    ("qwen3-32b", {"tp": 2, "quant": "bf16"}),
    ("deepseek-v3.2", {"tp": 2, "ep": 2, "layers": 4, "quant": "fp8"}),
    ("qwen3-30b-a3b", {"tp": 1, "quant": "w8a8"}),
))
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_model_ffn_lowers_and_replays(model, options, phase) -> None:
    case = compose_case(model, "Ascend950DT_9582", options={"admission_mode": _PROBE, "layers": 1, "prompt_tokens": 16, "output_tokens": 2, **options})
    request = (
        StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
        if phase == "decode" else StepRequest("prefill", admission_mode=_PROBE, tokens=16, scope="model")
    )
    spine, _, _, plan = compile_origin_step(case, request)
    kernels = evaluate_origin_step(spine, plan, request, ReplayOptions()).kernels
    ffn = [kernel for kernel in kernels if kernel.occurrence_key[-1].endswith((".down", ".expert_down", ".expert_down.quantize"))]
    assert ffn
    assert all(0 < kernel.l_star_us <= kernel.duration_us for kernel in ffn)
