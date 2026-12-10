# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for canonical environment bindings and SLA sizing."""

import json
from pathlib import Path

import pytest
from mindie_agent import sim
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.sdk import evaluate_step
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_DECODE = StepRequest(admission_mode=_PROBE, phase="decode", tokens=1, context=16, sequences=1, scope="model")


def test_calibration_bundle_is_admitted_for_full_case(tmp_path: Path) -> None:
    case = parse_case(compose_case("qwen3-32b", "a3", admission_mode=_PROBE, tp=1, layers=8))
    manifest = {
        "schema_version": "mindie-calibration-bundle/2",
        "target_stack": {
            "sku": case.machine.sku, "soc_arch": case.machine.arch_family,
            "driver_version": "26.2.rc1", "cann_version": "26.2.rc1",
        },
        "artifacts": [],
    }
    digest = canonical_bundle_sha256(manifest)
    bundle = tmp_path / "calibration_bundle.v2.json"
    bundle.write_text(json.dumps({**manifest, "bundle_sha256": digest}), encoding="utf-8")

    spine = CanonicalOriginSpine(case, calibration_bundle=Slot.of(bundle))
    environment = spine.resolve_environment(_DECODE)
    invocation = spine.resolve_invocation(_DECODE, environment=environment)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    evaluated = spine.evaluate(plan)
    for hardware in (environment.hardware, plan.hardware_env, evaluated.hardware_env):
        receipt = hardware.calibration_receipt.value
        assert receipt.bundle_admitted and receipt.bundle_sha256 == digest
    assert spine.measure_step_span_ms(_DECODE) > 0
    assert not hasattr(spine, "_repeat_samples")


@pytest.mark.parametrize(("dtype", "block_size", "expected"), [
    ("bf16", None, 128),
    ("bf16", 16, 16),
    ("bf16", 256, 256),
    ("mxfp8", None, 512),
    ("mxfp8", 64, 64),
    ("mxfp8", 128, 128),
])
def test_cache_abi_uses_runtime_block_size_or_format_default(
    dtype: str, block_size: int | None, expected: int,
) -> None:
    case = parse_case(compose_case(
        "qwen3-32b", "a5", admission_mode=_PROBE, tp=1, layers=1, kv_cache_dtype=dtype, block_size=block_size,
    ))
    case = parse_case(json.loads(json.dumps(plain_json_object(case.to_dict()))))
    environment = CanonicalOriginSpine(case).resolve_environment(_DECODE)
    cache = environment.checkpoint_quant.cache_state_abi
    assert cache.main_kv_dtype == dtype
    assert cache.kv_block_size_tokens == expected


def test_top_level_sla_sizing_uses_canonical_step_evaluation() -> None:
    case = parse_case(compose_case(
        "qwen3-32b", "a3", admission_mode=_PROBE, tp=1, layers=1, prompt_tokens=16, output_tokens=2,
    ))
    step = evaluate_step(case, _DECODE)
    report = sim.solve_sla_sizing(
        case, admission_mode=_PROBE, sla_ms=2 * step.span_ms, context=_DECODE.context, max_sequences_per_dp=1,
        output_budget=0, sensitivity="baseline", fast_span_probes=False,
    )
    scenario, = report["scenarios"]
    assert sim.solve_hardware_sla_throughput is sim.solve_sla_sizing
    assert scenario["scenario_id"] == "baseline"
    assert scenario["b_feasible"] == 1
    assert scenario["step_ms_feasible"] == pytest.approx(step.span_ms)
