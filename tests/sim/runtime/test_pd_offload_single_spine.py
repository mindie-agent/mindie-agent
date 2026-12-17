# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify serving declarations through public composition and the canonical replay."""

from dataclasses import replace

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.companion_drafts import COMPANION_DRAFTS
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.model_validation import validate_plane1_executable_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
    require_machine_memory_hierarchy,
)
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_object, project_json
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.study import study
from mindie_agent.sim.sweep.engine import _rebind_sequence_parallel

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_WORKLOAD = {"admission_mode": _PROBE, "prompt_tokens": 32, "output_tokens": 2, "concurrency": 1}
_PD_WORKLOAD = {**_WORKLOAD, "layers": 1, "tp": 1, "num_devices": 1, "deployment": "pd_disaggregated"}


def _case_to_pd_raw(case) -> dict[str, object]:
    return {
        "machine": plain_json_object(case.machine.to_dict()),
        "model": plain_json_object(case.model.to_dict()),
        "workload": plain_json_object(case.workload.to_dict()),
        "runtime": {
            "parallel": plain_json_object(case.runtime.parallel.to_dict()),
            "max_num_seqs": case.runtime.max_num_seqs,
            "max_num_batched_tokens": case.runtime.max_num_batched_tokens,
            "max_model_len": case.runtime.max_model_len,
            "kv_block_size": case.runtime.kv_block_size,
            "graph_capture_mode": case.runtime.graph_capture_mode,
            "kernels": plain_json_object(case.runtime.kernels),
            "submission": plain_json_object(case.runtime.submission),
            "admission": plain_json_object(project_json(case.runtime.admission)),
        },
        "slo": plain_json_object(case.slo.to_dict()),
    }


@pytest.mark.parametrize(("protocol", "path", "policy"), (
    ("v1", "roce", "delayed_free"),
    ("v2", "ubmem", "ack"),
))
def test_pd_transfer_contract_survives_compose_round_trip(protocol, path, policy):
    spec = build_clean_spec("qwen3-8b", _A3, options={
        **_PD_WORKLOAD,
        "pd_kv_transfer": f"{protocol}:{path}:{policy}",
    })
    scenario = resolve_scenario(spec)
    assert scenario.serving.pd_kv_transfer == f"{protocol}:{path}:{policy}"
    deployment = resolve_deployment(scenario)
    scenario_contract = deployment.contract
    lowering = deployment.contract.lowering_plan
    transfer = PdKvTransferSpec("blocking", protocol=protocol, transport_path=path, release_policy=policy)
    assert (transfer.protocol, transfer.transport_path, transfer.release_policy) == (protocol, path, policy)
    assert transfer.mode == "blocking"
    assert scenario_contract.deployment_mode == "pd_disaggregated"
    assert lowering.scheduling.pd_kv_transfer.present == scenario_contract.pd_transfer.present


@pytest.mark.parametrize(("protocol", "path"), (("v1", "roce"), ("v2", "ubmem")))
def test_study_pd_serving_matches_canonical_replay(protocol, path):
    case = compose_clean_case("qwen3-8b", _A3, options={
        **_PD_WORKLOAD,
        "pd_kv_transfer": f"{protocol}:{path}",
    })
    transfer = PdKvTransferSpec("blocking", protocol=protocol, transport_path=path)
    raw = {
        **_case_to_pd_raw(case),
        "pools": {"prefill": {"slo": {"ttft_ms": 100}}, "decode": {"slo": {"tpot_ms": 100}}},
        "connector": {"bytes_per_s": 12_500_000_000, "receive_storage": "staging"},
    }
    expected = plain_json_object(project_json(CanonicalOriginSpine.predict_pd(
        raw, transfer_spec=transfer, admission_mode=_PROBE,
    )))
    result = study(
        [{"id": "split", "case": raw}], [{"id": "decode", "phase": "decode", "tokens": 1, "context": 32}],
        level="graph", serving=True, admission_mode=_PROBE,
    )
    candidate, = result["candidates"]
    assert candidate["status"] == "modeled", (candidate, result["evaluations"])
    serving = candidate["serving"]
    assert serving["status"] == expected["status"] == "modeled"
    assert serving["metrics"] == expected["metrics"]
    assert serving["memory"] == expected["memory"]
    for key in ("connector", "pd_handoffs", "handoff_bytes"):
        assert serving[key] == expected["execution"][key]
    handoff, = serving["pd_handoffs"]
    assert handoff["source_release_ms"] >= handoff["transport_complete_ms"]
    assert handoff["consumer_ready_ms"] >= handoff["transport_complete_ms"]


def test_sparse_offload_options_and_known_zero_traffic():
    spec = build_clean_spec("glm-5.3-flash", _A3, options={
        **_WORKLOAD, "layers": 4, "deployment": "pd_decode", "sparse_kv_offload": True,
        "language_model_only": True,
    })
    scenario = resolve_scenario(spec)
    case = resolve_deployment(scenario).as_case()
    assert scenario.spec.opt.sparse_kv_offload is True
    hierarchy = require_machine_memory_hierarchy(case.machine)
    for blocks in ((), ((0, 1),)):
        access = AttentionAccessSpec(
            (1,), (32,), row_bytes=32, topk=16, selected_rows_known=True,
            block_table=blocks, block_size=32 if blocks else 0,
        )
        zero = plan_attention_traffic(access, hierarchy, AttentionSchedule())
        unknown = plan_attention_traffic(
            replace(access, selected_rows_known=False), hierarchy, AttentionSchedule(),
        )
        assert zero.logical_read_bytes == zero.hbm_read_bytes == zero.working_set_bytes == 0
        assert unknown.logical_read_bytes > 0 and unknown.hbm_read_bytes > 0


def test_compose_forwards_kimi_swa_draft_selector():
    selector = "Inferact/Kimi-K3.1-Pro-DSpark"
    spec = build_clean_spec("kimi-k3.1", _A3, options={
        **_WORKLOAD, "layers": 13, "tp": 4, "va_recommended": False, "graph_capture_mode": "none",
        "quant": "bf16", "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
        "draft_model": selector,
    })
    scenario = resolve_scenario(spec)
    assert scenario.speculation.draft_model == selector
    bound = COMPANION_DRAFTS[selector.lower()].bind(scenario.model_spec, selector)
    assert (bound.architecture, bound.sliding_window) == ("swa", 2048)


def test_fc1_accepts_pp2tp2ep2_and_rejects_glm_kda_stage_entry():
    options = {**_WORKLOAD, "layers": 4, "tp": 2, "ep": 2, "num_devices": 4, "enable_flashcomm1": True}
    case = compose_clean_case("qwen3-30b-a3b", _A3, options={**options, "pp": 2})
    assert (case.runtime.parallel.pp, case.runtime.parallel.tp, case.runtime.parallel.ep) == (2, 2, 2)
    assert case.runtime.sharding_overrides.enable_flashcomm1 is True
    assert _rebind_sequence_parallel(case, case.runtime.parallel).runtime.parallel == case.runtime.parallel
    glm_options = {**options, "language_model_only": True, "sp": True}
    glm = compose_clean_case("glm-5.3-flash", _A3, options={**glm_options, "pp": 1, "num_devices": 2})
    assert glm.runtime.parallel.pp == 1
    assert glm.runtime.sharding_overrides.enable_flashcomm1 is True


def test_admitted_model_compiles_and_standalone_draft_is_rejected():
    case = compose_clean_case("qwen3-8b", _A3, options={**_WORKLOAD, "layers": 1})
    _, _, _, plan = compile_clean_step(case, StepRequest("decode", 1, 128, 1, scope="model", admission_mode=_PROBE))
    plan.validate_executable_abis()
    draft_model = load_model("kimi-k3-dspark")
    with pytest.raises(ModelingError, match="^model_standalone_draft_unsupported:kimi-k3-dspark$"):
        validate_plane1_executable_model(draft_model)
