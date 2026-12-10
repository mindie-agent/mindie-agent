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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.compose.runtime import rebind_sequence_parallel, resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
    require_machine_memory_hierarchy,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object, project_json
from mindie_agent.sim.study import study
from scripts.ci.fuzz_sim_conservation import Config, assess

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_WORKLOAD = {"admission_mode": _PROBE, "prompt_tokens": 32, "output_tokens": 2, "concurrency": 1}
_PD_WORKLOAD = {**_WORKLOAD, "layers": 1, "tp": 1, "num_devices": 2, "deployment": "pd_disaggregated"}


@pytest.mark.parametrize(("protocol", "path", "policy"), (
    ("v1", "roce", "delayed_free"),
    ("v2", "ubmem", "ack"),
))
def test_pd_transfer_contract_survives_compose_round_trip(protocol, path, policy):
    case = api.compose_case("qwen3-8b", _A3, options={
        **_PD_WORKLOAD,
        "pd_kv_transfer": {
            "protocol": protocol, "transport_path": path, "release_policy": policy, "mode": "blocking",
        },
    })
    raw = normalize_json_object(case.to_dict())
    scenario, _, lowering = resolve_step_contracts(raw)
    transfer = scenario.pd_transfer.value
    assert transfer == lowering.scheduling.pd_kv_transfer.value
    assert (transfer.protocol, transfer.transport_path, transfer.release_policy) == (protocol, path, policy)
    assert transfer.mode == "blocking"
    assert transfer.layer_edges and all(edge.byte_range[1] > 0 for edge in transfer.layer_edges)


@pytest.mark.parametrize(("protocol", "path"), (("v1", "roce"), ("v2", "ubmem")))
def test_study_pd_serving_matches_canonical_replay(protocol, path):
    case = api.compose_case("qwen3-8b", _A3, options={
        **_PD_WORKLOAD,
        "pd_kv_transfer": {"protocol": protocol, "transport_path": path},
    })
    scenario, _, _ = resolve_step_contracts(case)
    raw = {
        **normalize_json_object(case.to_dict()),
        "pools": {"prefill": {"slo": {"ttft_ms": 100}}, "decode": {"slo": {"tpot_ms": 100}}},
        "connector": {"bytes_per_s": 12_500_000_000, "receive_storage": "staging"},
    }
    expected = plain_json_object(project_json(CanonicalOriginSpine.predict_pd(
        raw, transfer_spec=scenario.pd_transfer.value, admission_mode=_PROBE,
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
    case = api.compose_case("deepseek-v3.2", _A3, options={
        **_WORKLOAD, "layers": 4, "deployment": "pd_decode", "sparse_kv_offload": {"miss_rate": 0.0},
    })
    _, _, lowering = resolve_step_contracts(case)
    binding, = (item for item in lowering.recipe_bindings if item.selector == "sparse_kv_offload")
    assert dict(binding.options)["miss_rate"] == 0.0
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
    case = api.compose_case("kimi-k3.1", _A3, options={
        **_WORKLOAD, "layers": 13, "tp": 4, "va_recommended": False, "graph_capture_mode": "none",
        "quant": "bf16", "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
        "draft_model": "Inferact/Kimi-K3.1-Pro-DSpark",
    })
    draft = case.model.auxiliary.value.dspark.value
    assert (draft.architecture, draft.sliding_window) == ("swa", 2048)


def test_fc1_accepts_pp2tp2ep2_and_rejects_glm_kda_stage_entry():
    options = {**_WORKLOAD, "layers": 4, "tp": 2, "ep": 2, "num_devices": 4, "enable_flashcomm1": True}
    case = api.compose_case("qwen3-30b-a3b", _A3, options={**options, "pp": 2})
    assert (case.runtime.parallel.pp, case.runtime.parallel.tp, case.runtime.parallel.ep) == (2, 2, 2)
    assert case.runtime.kernels["sequence_parallel"]
    assert rebind_sequence_parallel(case, case.runtime.parallel).runtime.kernels["sequence_parallel"]
    glm_options = {**options, "language_model_only": True}
    with pytest.raises(ModelingError, match="^MX-03:sequence_parallel_moe_pipeline_unsupported"):
        api.compose_case("glm-5.3-flash", _A3, options={**glm_options, "pp": 2})
    glm = api.compose_case("glm-5.3-flash", _A3, options={**glm_options, "pp": 1, "num_devices": 2})
    with pytest.raises(ModelingError, match="^sequence_parallel_invalid_topology:tp=2,ep=2,pp=2,pcp=1"):
        rebind_sequence_parallel(glm, case.runtime.parallel)
    with pytest.raises(ModelingError, match="^sequence_parallel_invalid_topology:tp=2,ep=1,pp=2,pcp=1"):
        api.compose_case("qwen3-8b", _A3, options={**options, "ep": 1, "pp": 2, "sp": True})


def test_fuzz_serving_checks_run_for_admitted_and_expected_rejection():
    for config in (
        Config("qwen3-8b", _A3),
        Config("kimi-k3-dspark", _A3, expected_rejection="model_standalone_draft_unsupported:kimi-k3-dspark"),
    ):
        result = assess(config)
        assert result.rejection_detail == config.expected_rejection
        assert set(result.serving_checked) == {"9", "pair-2", "pair-3", "pair-4"}
        assert not result.violations
