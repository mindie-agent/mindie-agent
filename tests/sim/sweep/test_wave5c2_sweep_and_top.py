# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import sys
from dataclasses import replace
from types import FrameType

from _support.clean_step import compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import runtime_advisor, solve
from mindie_agent.sim.backends.abi_registry import (
    ProbedAbiRegistry,
    default_abi_registry,
    register_abi_snapshot,
    registered_soc_archs,
    unregister_abi_snapshot,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.step import NS_PER_MS
from mindie_agent.sim.sweep import sweep_topologies_iter

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_EXTENSION_ARCH = "A6-W07"


def test_native_readiness_looks_up_live_fourth_arch() -> None:
    source = default_abi_registry().get_snapshot("A2")
    entry = replace(source.entries[0], device_arch=_EXTENSION_ARCH)
    catalog = AbiCatalogSnapshot.create(
        _EXTENSION_ARCH, "w07-test-sku", source.stack_or_cann_version,
        (entry,), schema_version=source.schema_version,
    )
    lookups: list[str] = []
    snapshot_code = ProbedAbiRegistry.get_snapshot.__code__

    def record_lookup(frame: FrameType, event: str, _result: object) -> None:
        if event == "call" and frame.f_code is snapshot_code:
            lookups.append(frame.f_locals["device_arch"])

    original_archs = registered_soc_archs()
    assert len(original_archs) == 3
    register_abi_snapshot(catalog)
    previous_profile = sys.getprofile()
    sys.setprofile(record_lookup)
    try:
        live_archs = registered_soc_archs()
        assert set(live_archs) == {*original_archs, _EXTENSION_ARCH}
        lookups.clear()
        assert runtime_advisor.probe_native_execution_readiness().abi_snapshot_ready
        assert tuple(lookups) == live_archs
        lookups.clear()
        assert solve._native_execution_readiness()["abi_snapshot_ready"] is True
        assert tuple(lookups) == live_archs
    finally:
        sys.setprofile(previous_profile)
        unregister_abi_snapshot(_EXTENSION_ARCH)
    assert registered_soc_archs() == original_archs


def test_sweep_screen_projects_one_canonical_receipt() -> None:
    case = compose_clean_case("qwen3-8b", "a3", options={"tp": 1, "layers": 1, "admission_mode": _PROBE})
    evaluate_code = CanonicalOriginSpine.evaluate.__code__
    receipts: list[EvaluatedOriginReceipt] = []

    def record_receipt(frame: FrameType, event: str, result: object) -> None:
        if event == "return" and frame.f_code is evaluate_code and isinstance(result, EvaluatedOriginReceipt):
            receipts.append(result)

    rows = sweep_topologies_iter(
        case, candidates=({"tp": 1},), num_devices=1, sla_ms=100,
        context=32, output_budget=4, max_sequences_per_dp=1, two_stage=True, admission_mode=_PROBE,
    )
    previous_profile = sys.getprofile()
    sys.setprofile(record_receipt)
    try:
        screen = next(rows)
        assert len(receipts) == 1
        receipt = receipts[0]
        assert screen["evaluation_stage"] == "b1_screen"
        assert screen["step_ms_at_b1"] == receipt.summary.step_span_ns / NS_PER_MS
        assert screen["graph_step_ms"] == screen["step_ms_at_b1"]
        assert screen["screen_lower_bound_ms"] == receipt.summary.l_star_step_us / 1000
        assert receipt.receipt_sha256
    finally:
        sys.setprofile(previous_profile)
        rows.close()


def test_build_topologies_pd_ep_factorization_never_emits_invalid_placement() -> None:
    from mindie_agent.sim.catalog.loading import load_model
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.sweep.pd import (
        PREFILL_PCP_MIN_PROMPT_TOKENS,
        _build_topologies,
        _PinnedAxes,
    )
    from mindie_agent.sim.sweep.resize import ep_layout_valid

    model_spec = load_model("qwen3-30b-a3b")
    assert model_spec.num_experts > 0

    # Verify the concrete failing tuples are rejected by the shared placement validator.
    for invalid in (
        ParallelSpec(dp=3, tp=1, ep=2, pp=1, pcp=2, cp=1),
        ParallelSpec(dp=3, tp=2, ep=3, pp=1, pcp=1, cp=1),
        ParallelSpec(dp=3, tp=1, ep=6, pp=1, pcp=4, cp=1),
    ):
        assert invalid.expert_placement_error().present
        assert not ep_layout_valid(invalid)

    # Sweep all 8-die PD splits (1P+7D .. 7P+1D) and colocated sizes with wide-prefill PCP enabled.
    for max_dies in range(1, 9):
        for role in ("colocated", "pd_prefill", "pd_decode"):
            for paired_stage in (False, True):
                topos = _build_topologies(
                    role=role,
                    max_dies=max_dies,
                    is_moe=True,
                    layers=model_spec.layers,
                    prompt_tokens=PREFILL_PCP_MIN_PROMPT_TOKENS,
                    pinned=_PinnedAxes(),
                    model_spec=model_spec,
                    paired_stage=paired_stage,
                )
                for topo in topos:
                    assert not topo.expert_placement_error().present, f"invalid placement emitted: {topo}"
                    topo.validate_expert_placement()

    # Specifically verify dp=3, tp=1, pcp=2 under max_dies=6 (e.g. 6P+2D on 8 dies):
    # ep=2 must never be emitted while valid ep in {1, 3, 6} remain available.
    prefill_6 = _build_topologies(
        role="pd_prefill",
        max_dies=6,
        is_moe=True,
        layers=model_spec.layers,
        prompt_tokens=PREFILL_PCP_MIN_PROMPT_TOKENS,
        pinned=_PinnedAxes(),
        model_spec=model_spec,
        paired_stage=True,
    )
    dp3_pcp2_eps = {t.ep for t in prefill_6 if t.dp == 3 and t.tp == 1 and t.pp == 1 and t.pcp == 2}
    assert 2 not in dp3_pcp2_eps
    assert {1, 3, 6}.issubset(dp3_pcp2_eps)
