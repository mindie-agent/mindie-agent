# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regression tests for the actual C7, capture, checkpoint and runtime codecs."""
from __future__ import annotations

from copy import deepcopy

import pytest
from mindie_agent.sim.agent import decode_simulation_options, decode_simulation_spec
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.feature_plan import ResolvedMoeComm
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.structure import decode_software, parse_case, parse_model
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object, project_json, wire_mapping
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import (
    RuntimeAdmissionPolicy,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    Software,
)
from tests.sim._support.operator_cases import declared_case


@pytest.mark.parametrize("encoder", [canonical_json_value, project_json])
def test_runtime_typed_records_and_slots_round_trip(encoder):
    original = Software(
        max_num_seqs=3, enable_chunked_prefill=False,
        parallel=ParallelSpec(tp=2, cp=2, rank_table=Slot.of(((0, 1),))),
        resolved_moe_comm=Slot.of(ResolvedMoeComm(0, False)),
        stack_context=RuntimeStackContext(raw_eager=True, model_runner_v2=Slot.of(False)),
        speculative_input=RuntimeSpeculativeInput(
            num_speculative_tokens_declared=True, draft_proposal_tokens=(0, 2),
            draft_accept_tokens=Slot.of(0.0), draft_enforce_eager=Slot.of(False),
        ),
        admission=RuntimeAdmissionPolicy(
            production_prediction=False, diagnostic_mode=True, diagnostic_gaps=("missing.stack",),
        ),
        kernels={"scalar": 0.5, "flags": [False, True]},
    )
    encoded = wire_mapping(encoder(original), "expected_runtime")
    snapshot = deepcopy(encoded)
    assert decode_software(encoded) == original
    assert encoded == snapshot


def test_runtime_accepts_equal_aliases_and_an_explicit_zero():
    parsed = decode_software({
        "parallel": {"tp": 2, "cp": 2, "dcp": 2}, "tp": 2, "dcp": 2,
        "environment": {"task_queue_level": 0},
        "speculative_input": {
            "num_speculative_tokens": 0,
            "draft_enforce_eager": {"$slot": True, "value": False},
            "draft_accept_tokens": {"$slot": True, "v": 0},
        },
    })
    assert parsed.parallel.dcp == 2
    assert parsed.environment_declaration.task_queue_level == 0
    assert parsed.speculative_input.declared_proposal_tokens == Slot.of(0)
    assert parsed.speculative_input.draft_accept_tokens == Slot.of(0.0)
    assert parsed.speculative_input.draft_enforce_eager == Slot.of(False)


@pytest.mark.parametrize(("payload", "reason"), [
    ({"parallel": {"cp": 1, "dcp": 2}}, "cp_dcp_conflict"),
    ({"parallel": {"cp": 1}, "dcp": 2}, "cp_dcp_conflict"),
    ({"parallel": {"tp": 1}, "tp": 2}, "tp_conflict"),
    ({"parallel": {"tp": 0}}, "tp_invalid"),
    ({"parallel": {"dp": True}}, "dp_invalid"),
    ({"parallel": {"seq": 2}}, "unknown_field"),
    ({"parallel": []}, "invalid_runtime_parallel"),
    ({"mxx_model_len": 4}, "unexpected_runtime_fields"),
    ({"max_num_seqs": False}, "integer_required"),
    ({"max_num_batched_tokens": 1.5}, "integer_required"),
    ({"kv_block_size": 0}, "invalid_runtime_kv_block_size"),
    ({"async_scheduling": "false"}, "boolean_required"),
    ({"enable_torch_compile": 1}, "boolean_required"),
    ({"stack_context": {"captured_execution_mode": "bogus"}}, "captured_execution_mode"),
    ({"admission": {"production_prediction": "false"}}, "boolean_required"),
    ({"admission": {"stage_e_admission_mode": "other"}}, "stage_e_admission_mode"),
    ({"resolved_moe_comm": {"enable_fused_mc2": 4}}, "invalid_enable_fused_mc2"),
    ({"speculative_input": []}, "invalid_runtime_speculative_input"),
    ({"speculative_input": {"draft_mode": "other"}}, "draft_mode"),
    ({"speculative_input": {"draft_proposal_tokens": [1, False]}}, "integer_required"),
    ({"speculative_input": {"draft_max_model_len": -1}}, "draft_max_model_len"),
    ({"speculative_input": {"fields": [["draft_mode", "mtp"], ["draft_mode", "mtp"]]}}, "duplicate_record_field"),
    ({"speculative_input": {"fields": [["draft_mode"]]}}, "invalid_record_pair"),
    ({"admission": {"fields": [], "production_prediction": True}}, "invalid_record_envelope"),
    ({"admission": {"$type": "other", "fields": []}}, "invalid_record_type"),
    ({"splitting_ops": [False]}, "string_required"),
    ({"graph_capture_keys": "4,5"}, "array_required"),
])
def test_runtime_rejects_untyped_or_ambiguous_fields(payload, reason):
    with pytest.raises(ModelingError, match=reason):
        decode_software(normalize_json_object(payload))


@pytest.mark.parametrize("slot", [
    {"$slot": True}, {"$slot": False, "v": False}, {"$slot": "no"},
    {"$slot": True, "value": False, "v": False}, {"$slot": True, "v": None},
    {"$slot": 1, "value": False}, {"$slot": True, "v": 1},
])
def test_invalid_envelope_cannot_disable_a_feature(slot):
    with pytest.raises(ModelingError, match="slot|boolean_required"):
        decode_software(normalize_json_object({"stack_context": {"model_runner_v2": slot}}))


def test_case_normalization_detaches_the_input_and_checks_the_declared_partition():
    document = declared_case()
    document["runtime"]["kernels"] = {"lowerings": {}, "moe_transport": {"mode": "ep_alltoall"}}
    original = deepcopy(document)
    bound = parse_case(document)
    assert original == document
    assert parse_case(bound) is parse_case(bound)
    assert bound.runtime.sharding_overrides.ep_ranks_per_node == bound.machine.ranks_per_node
    document["runtime"]["kernels"]["lowerings"] = []
    assert bound.runtime.kernels["lowerings"] == {}
    with pytest.raises(ModelingError, match="invalid_kernels_lowerings"):
        parse_case(document)
    original["runtime"]["pp_layer_partition"] = []
    with pytest.raises(ModelingError, match="pp_partition_count"):
        parse_case(original)
    assert parse_model(bound).workload.requests == ()


def _profile_case():
    document = declared_case(dp=2)
    document["runtime"]["metadata"] = {
        "stage_e_admission_mode": "uncertified_structural_probe",
        "spec_tokens": 0,
        "profiler_provenance": {"no_forward_latency_leakage": True},
        "profile_step": {
            "selection_basis": "observed_window", "phase": "decode", "scope": "model",
            "query_tokens": 1, "context_tokens": [0, 3], "chunk_id": 0,
            "sequences": [{"request_id": "a", "samples": False}, {"request_id": "b"}],
            "replica_assignment": {"a": 1, "b": 0},
        },
    }
    return document


def test_split_evidence_and_typed_ingress_preserve_dp_and_zero_geometry():
    from mindie_agent.sim.agent import read_profiler_case
    from mindie_agent.sim.agent.case_bridge import decode_profiler_ingress
    from mindie_agent.sim.schema.step import ProfileStepEvidence, resolve_step_request

    document = _profile_case()
    original = deepcopy(document)
    bound = decode_profiler_ingress(normalize_json_object(document)).value
    case = read_profiler_case(document)
    assert bound.case == case
    assert case.runtime.speculative_input.declared_proposal_tokens == Slot.of(0)
    assert bound.request == resolve_step_request(case, evidence=ProfileStepEvidence.from_software(case.runtime)).request
    assert [(v.request_id, v.context, v.samples) for v in bound.request.requests] == [
        ("a", 0, False), ("b", 3, True),
    ]
    assert [(rank, rows[0].request_id) for rank, rows in bound.request.requests_by_replica] == [(0, "b"), (1, "a")]
    assert document == original


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("sequences", [{"request_id": "a"}, {"request_id": "a"}], "duplicate_request_id"),
    ("context_tokens", [0, -1], "invalid_context_tokens"),
    ("query_tokens", 0, "invalid_query_tokens"),
    ("query_tokens", [1, 2, 3], "must_match_sequences"),
    ("replica_assignment", {"a": 0}, "every_request"),
    ("replica_assignment", {"a": 0, "b": 2}, "out_of_range"),
    ("replica_assignment", {"a": 0, "b": -1}, "out_of_range"),
    ("selection_basis", "invented", "selection_basis"),
    ("media_tokens_per_sequence", 0, "invalid_media_tokens"),
])
def test_profiler_request_rejects_inconsistent_geometry(key, value, reason):
    from mindie_agent.sim.agent.case_bridge import decode_profiler_ingress

    document = _profile_case()
    document["runtime"]["metadata"]["profile_step"][key] = value
    with pytest.raises(ValueError, match=reason):
        decode_profiler_ingress(normalize_json_object(document))
    from mindie_agent.sim.agent import read_profiler_case

    with pytest.raises(ValueError, match=reason):
        read_profiler_case(document)


def test_c7_archive_validates_all_steps_before_selection_and_allows_absent_steps():
    from mindie_agent.sim.agent import read_profiler_case
    from mindie_agent.sim.agent.case_bridge import decode_profiler_ingress

    document = _profile_case()
    metadata = document["runtime"]["metadata"]
    single = metadata.pop("profile_step")
    assert not read_profiler_case(document).runtime.profiler_provenance.value.profile_step_geometry.present
    steps = [dict(single, step_id="first"), dict(single, step_id="second")]
    metadata["profile_step"] = {"steps": steps}
    assert len(read_profiler_case(document).runtime.profiler_provenance.value.profile_step_geometry.value.steps) == 2
    with pytest.raises(ModelingError, match="requires_--step-id:first,second"):
        decode_profiler_ingress(normalize_json_object(document))
    steps[1]["step_id"] = "first"
    with pytest.raises(ModelingError, match="duplicate_id:first"):
        read_profiler_case(document)
    steps[1].update(step_id="other", context_tokens=-1)
    with pytest.raises(ModelingError, match="invalid_context_tokens"):
        read_profiler_case(document)


def test_c7_projection_rejects_parallel_conflict_and_unknown_sections():
    from mindie_agent.integrations.profiler_adapter import canonical_profiler_case

    document = _profile_case()
    document["runtime"]["parallel"] = {"cp": 1, "dcp": 2}
    with pytest.raises(ModelingError, match="cp_dcp_conflict"):
        canonical_profiler_case(document)
    with pytest.raises(ModelingError, match="unexpected_profiler_case_fields:paralell"):
        canonical_profiler_case(dict(_profile_case(), paralell={"dp": 2}))


def test_c7_rejects_conflicting_admission_and_nested_boolean_numeric_aliases():
    from mindie_agent.sim.agent import read_profiler_case

    document = _profile_case()
    rt = document["runtime"]
    rt["admission"] = {"stage_e_admission_mode": "certified_shipping"}
    with pytest.raises(ModelingError, match="conflicting_profiler_admission"):
        read_profiler_case(document)
    del rt["admission"]
    rt["speculative_input"] = {"num_speculative_tokens": False}
    with pytest.raises(ModelingError, match="conflicting_profiler_speculation"):
        read_profiler_case(document)
    del rt["speculative_input"]
    step = deepcopy(rt["metadata"]["profile_step"])
    step["sequences"][0]["samples"] = 0
    rt["profiler_provenance"] = {"profile_step": step}
    with pytest.raises(ModelingError, match="conflicting_profiler_provenance:profile_step"):
        read_profiler_case(document)


@pytest.mark.parametrize(("runtime", "reason"), [
    ([], "invalid_checkpoint_runtime"),
    ({"parallel": []}, "invalid_runtime_parallel"),
    ({"parallel": {"tp": 0}}, "tp_invalid"),
    ({"parallel": {"tp": 1.2}}, "tp_invalid"),
    ({"parallel": {"dp": True}}, "dp_invalid"),
    ({"parallel": {"cp": 1, "dcp": 2}}, "cp_dcp_conflict"),
    ({"parallel": {"tp": 1}, "tp": 2}, "tp_conflict"),
    ({"parallel": {"pp": 2}}, "single_pipeline_stage"),
])
def test_advisor_rejects_malformed_checkpoint_geometry(runtime, reason):
    from mindie_agent.integrations.sim_adapter import advisor_checkpoint_weight_bytes

    document = declared_case()
    document["runtime"] = runtime
    with pytest.raises(ValueError, match=reason):
        advisor_checkpoint_weight_bytes(document)


def test_advisor_weight_projection_accepts_equivalent_cp_spellings():
    from mindie_agent.integrations.sim_adapter import advisor_checkpoint_weight_bytes

    document = declared_case()
    parallel = {"cp": 1, "dcp": 1}
    document["runtime"]["parallel"] = parallel
    total, quant = advisor_checkpoint_weight_bytes(document)
    assert total > 0 and quant == 0
    del parallel["cp"]
    assert advisor_checkpoint_weight_bytes(document) == (total, quant)


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize(("options", "error"), [
    ({"tp": 0}, "invalid_capture_parallelism:tp"),
    ({"ep": False}, "invalid_capture_parallelism:ep"),
    ({"dcp": "1"}, "invalid_capture_parallelism:dcp"),
    ({"cp": 1, "dcp": 2}, "cp_dcp_conflict"),
    ({"sp": "false"}, "capture_boolean_required:sp"),
    ({"enable_chunked_prefill": 0}, "capture_boolean_required:enable_chunked_prefill"),
    ({"enable_flashcomm1": 1}, "capture_boolean_required:enable_flashcomm1"),
    ({"enable_fused_mc2": False}, "enable_fused_mc2"),
    ({"prompt_tokens": 0}, "prompt_tokens"),
    ({"concurrency": 0}, "concurrency"),
    ({"output_tokens": 0.5}, "output_tokens"),
    ({"graph_capture_mode": "unknown"}, "graph_capture_mode"),
    ({"quant": ""}, "quant"),
    ({"draft_max_model_len": 0}, "draft_max_model_len"),
    ({"mtp_acceptance_length": 0}, "acceptance_length"),
    ({"mtp_acceptance_length": 2**2048}, "finite_number_required"),
    ({"mtp_proposal_tokens": 0, "spec_method": "mtp"}, "zero_proposals_conflict"),
    ({"mtp_proposal_tokens": -1}, "proposal_tokens"),
    ({"pp_layer_partition": [1, True]}, "pp_layer_partition"),
    ({"tp_width": 2}, "unexpected_capture_fields"),
])
def test_capture_and_export_use_the_same_strict_ingress(options, error, export):
    from mindie_agent.integrations.profiler_adapter import _sim_export_services
    from mindie_agent.sim.agent import CapturePredictor

    with pytest.raises(ValueError, match=error):
        if export:
            _sim_export_services().compose_case("qwen3-8b", "a3", **options)
        else:
            CapturePredictor().compose_case("qwen3-8b", "a3", options=options)


def test_capture_and_c7_preserve_explicit_zero_false_and_missing_observation():
    from mindie_agent.integrations.profiler_adapter import _sim_export_services
    from mindie_agent.sim.agent import read_profiler_case
    from mindie_agent.sim.agent.case_bridge import decode_capture_request
    from mindie_agent.sim.spec import UNSET

    options = {
        "tp": 2, "cp": 1, "dcp": 1, "sp": False, "enable_fused_mc2": 0,
        "enable_chunked_prefill": False, "async_scheduling": False, "prefix_tokens": 0,
        "mtp_proposal_tokens": 0, "mtp_acceptance_length": None, "layers": 1,
    }
    request = decode_capture_request("qwen3-8b", "a3", options)
    assert request.model.layers == 1
    assert request.spec.hardware.num_devices == 2
    assert request.spec.opt.fused_mc2 == 0
    assert request.spec.speculation.proposal_tokens == 0
    assert request.spec.speculation.observed_acceptance_length is UNSET
    assert request.spec.parallel.sp is False
    assert request.spec.workload.prefix_tokens == 0
    wire = _sim_export_services().compose_case("qwen3-8b", "a3", **options)
    case = read_profiler_case(wire)
    assert case.runtime.speculative_input.declared_proposal_tokens == Slot.of(0)
    assert case.runtime.resolved_moe_comm.value.enable_fused_mc2 == 0
    assert not case.runtime.enable_chunked_prefill
    assert not case.runtime.async_scheduling
    assert case.workload.requests[0].prefix_tokens == 0


def test_capture_observations_do_not_become_speculation_policy():
    from mindie_agent.sim.agent.case_bridge import decode_capture_request
    from mindie_agent.sim.spec import UNSET

    options = {"spec_method": "mtp", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 1.5}
    replay = decode_capture_request("deepseek-v3.2", "a3", options).spec.speculation
    export = decode_capture_request("deepseek-v3.2", "a3", options, export=True).spec.speculation
    assert replay.observed_acceptance_length == export.acceptance_length == 1.5
    assert replay.acceptance_length is export.observed_acceptance_length is UNSET


def _calibration_ingress(**changes):
    from mindie_agent.sim.agent.case_bridge import decode_calibration
    from mindie_agent.sim.calibration import load_calibration_bundle

    sku = "Ascend950DT_9582"
    bundle = load_calibration_bundle({"sku": sku}, target_sku=sku)
    observation = {
        "step": 0, "phase": "prefill", "scope": "body", "tokens": 4, "context": 0,
        "rank_id": 0, "window": {"start_ns": 0, "end_ns": 1000},
        "elapsed_span_ms": 0.001, "measurement_basis": "device_elapsed",
        "sequences": 2, "prompt_tokens": 4, "output_tokens": 1, **changes,
    }
    return decode_calibration(bundle, "qwen3-8b", (observation,))


def test_qualified_holdout_binds_only_declared_workload_and_rank():
    accepted, = _calibration_ingress(input_len=4, batch_size=2, output_len=1).holdouts
    assert accepted.spec.workload.prompt_tokens == 4
    assert accepted.observed_us == 1
    assert accepted.request.bs == 2 and accepted.scope == "body"
    assert accepted == _calibration_ingress(input_len=4, batch_size=2, output_len=1).holdouts[0]
    slower, = _calibration_ingress(elapsed_span_ms=20).holdouts
    assert (slower.spec, slower.request) == (accepted.spec, accepted.request)
    assert slower.observation_sha256 != accepted.observation_sha256
    for changes in ({"rank_id": False}, {"dp": 2}, {"qualified": False}, {"elapsed_span_ms": 0}):
        rejected = _calibration_ingress(**changes)
        assert not rejected.holdouts
        assert any("observed_subgraphs[0]" in message for message in rejected.warnings)


@pytest.mark.parametrize(("override", "reason"), [
    ({"input_len": 8}, "conflicting_dimensions"),
    ({"batch_size": 1}, "conflicting_dimensions"),
    ({"output_len": True}, "conflicting_dimensions"),
    ({"tp": 0}, "tp_invalid"),
    ({"cp": 1, "dcp": 2}, "cp_dcp_conflict"),
    ({"tokens": False}, "integer_required"),
    ({"context": -1}, "invalid_holdout_context"),
    ({"phase": "decode"}, "decode_requires_single_token"),
    ({"hardware_sku": "another"}, "calibration_holdout_sku_mismatch"),
])
def test_holdout_aliases_and_geometry_are_strict(override, reason):
    with pytest.raises(ValueError, match=reason):
        _calibration_ingress(**override)


@pytest.mark.parametrize(("options", "reason"), [
    ({"context": False}, "integer_required"),
    ({"context": -1}, "invalid_structure_context"),
    ({"tokens": 0}, "invalid_structure_tokens"),
    ({"sequences": "2"}, "integer_required"),
    ({"expand_calls": 0}, "boolean_required"),
    ({"draft_prepare": "true"}, "boolean_required"),
    ({"media_tokens_per_sequence": 0}, "invalid_structure_media_tokens_per_sequence"),
    ({"scope": ""}, "invalid_structure_step"),
    ({"admission_mode": ""}, "SimulationAdmissionMode"),
    ({"replicas": [0, 0]}, "invalid_structure_replicas"),
    ({"replicas": [True]}, "invalid_structure_replicas"),
    ({"surprise": 0}, "unexpected_structure_fields"),
])
def test_structure_options_reject_bad_shapes_before_compilation(options, reason):
    from mindie_agent.sim.agent.case_bridge import decode_structure_request

    with pytest.raises(ValueError, match=reason):
        decode_structure_request(parse_case(declared_case()), options)


def test_structure_binding_freezes_source_and_retains_explicit_flags():
    from mindie_agent.sim.agent.case_bridge import decode_structure_request

    source = {"kind": "capture", "evidence": [{"v": 0}]}
    options = {"context": 0, "source": source, "expand_calls": False, "draft_prepare": False}
    bound = decode_structure_request(parse_case(declared_case()), options)
    source["evidence"][0]["v"] = 1
    assert bound.source.value["evidence"][0]["v"] == 0
    assert not bound.expand_calls and not bound.step.draft_prepare
    assert bound.step.context == 0


def test_adapter_sim_declaration_and_checkpoint_use_identical_parallel_axes():
    from mindie_agent.sim.agent.case_bridge import decode_advisor_checkpoint

    document = {
        "model": {"catalog_key": "qwen3-8b"}, "machine": {"sku": "a3"},
        "runtime": {"parallel": {"tp": 2, "dp": 2, "cp": 2, "dcp": 2}},
    }
    spec = decode_simulation_spec(
        document, None, decode_simulation_options({"prompt_tokens": 32, "output_tokens": 2, "concurrency": 4}),
    )
    checkpoint = decode_advisor_checkpoint(document)
    assert spec.hardware.num_devices == checkpoint.parallel.world_size == 4
    assert spec.parallel.dcp == checkpoint.parallel.dcp == 2
    assert spec.workload.prompt_tokens == 32
    assert spec.workload.output_tokens == 2 and spec.workload.concurrency == 4
    assert spec.hardware.sku == "a3"


@pytest.mark.parametrize(("document", "reason"), [
    ({"runtime": []}, "invalid_simulation_runtime"),
    ({"runtime": {"parallel": {"tp": 0}}}, "tp_invalid"),
    ({"runtime": {"parallel": {"cp": 2, "dcp": 1}}}, "cp_dcp_conflict"),
    ({"machine": {"num_devices": 0}}, "num_devices"),
    ({"machine": {"sku": ""}}, "hardware.sku"),
    ({"model": {"catalog_key": "", "name": "qwen3-8b"}}, "identity_required"),
    ({"model": {"catalog_key": "qwen3-8b", "name": "qwen3-32b"}}, "identity_conflict"),
    ({"model": {"hf_config": []}}, "invalid_sim_hf_config"),
])
def test_spec_decoder_rejects_conflicting_or_malformed_declarations(document, reason):

    with pytest.raises(ValueError, match=reason):
        decode_simulation_spec({"model": {"name": "qwen3-8b"}, **document}, None, decode_simulation_options({}))


@pytest.mark.parametrize("option", [
    "num_devices", "prompt_tokens", "output_tokens", "batch_size", "concurrency", "layers",
])
@pytest.mark.parametrize("value", [0, False, "1", 1.2])
def test_numeric_sim_options_never_coerce_or_replace_explicit_values(option, value):

    with pytest.raises(ValueError, match=option):
        decode_simulation_options({option: value})


def test_hardware_inventory_agrees_with_advisor_and_ceiling():
    from mindie_agent.integrations.sim_adapter import (
        ceiling_hardware_facts,
        list_sim_hardware_skus,
        resolve_advisor_machine,
    )

    rows = list_sim_hardware_skus()
    assert rows
    for row in rows:
        sku = row["sku"]
        advisor = resolve_advisor_machine(sku, topology_preset=row["default_topology_preset"])
        facts = ceiling_hardware_facts(sku)
        assert row["memory_bytes"] == advisor.memory_bytes == facts["memory_bytes"]
        assert row["hbm_bytes_per_s"] == advisor.hbm_bytes_per_s == facts["hbm_bytes_per_s"]
        assert row["dies_per_package"] == advisor.dies_per_package


@pytest.mark.parametrize("overrides", [
    {"exit_code": False}, {"exit_code": "0"}, {"outcome": "unknown"}, {"is_error": 0},
    {"payload": {"schema": "mindie-sim.catalog/2", "status": False}},
    {"payload": {"schema": "mindie-sim.catalog/2", "schema_version": "mindie-sim.predict/2"}},
    {"payload": {"schema": "mindie-sim.catalog/2", "outcome": "failed"}},
])
def test_worker_rejects_inconsistent_success_documents(overrides):
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.integrations.api import IntegrationOutcome
    from mindie_agent.integrations.sim_adapter import _decode_worker_document

    raw = {"schema": "mindie.result/1", "payload": {"schema": "mindie-sim.catalog/2"}, **overrides}
    assert _decode_worker_document("catalog", IntegrationOutcome(OutcomeState.SUCCEEDED, 0, raw)) is None


def test_worker_accepts_consistent_domain_failure_without_mutating_the_envelope():
    from mindie_agent.core.outcome import ExitCode, OutcomeState
    from mindie_agent.integrations.api import IntegrationOutcome
    from mindie_agent.integrations.sim_adapter import _decode_worker_document

    raw = {
        "schema": "mindie.result/1", "outcome": "failed", "is_error": True,
        "error_code": "SIM_INFEASIBLE_HBM_OOM",
        "payload": {"domain_outcome": "infeasible", "infeasible_receipt": {"reason": "hbm_oom"}},
    }
    outcome = IntegrationOutcome(OutcomeState.FAILED, ExitCode.DOMAIN_GATE_3, raw)
    result = _decode_worker_document("predict", outcome)
    assert result.failure.reason == "hbm_oom"
    assert "error_code" not in raw["payload"]
    raw["payload"]["error_code"] = "OTHER"
    assert _decode_worker_document("predict", outcome) is None


@pytest.mark.parametrize(("document", "reason"), [
    ({"domain_outcome": "unknown"}, "invalid_sim_domain_outcome"),
    ({"domain_outcome": "partial"}, "missing_sim_domain_receipt"),
    ({"domain_outcome": "partial", "coverage_receipt": {}}, "missing_sim_domain_error_code"),
    ({"domain_outcome": "partial", "coverage_receipt": {"reason": 0}, "error_code": "X"},
     "invalid_sim_domain_receipt"),
])
def test_domain_receipts_require_a_valid_classification_and_witness(document, reason):
    from mindie_agent.integrations.sim_adapter import _decode_domain_receipt

    with pytest.raises(ValueError, match=reason):
        _decode_domain_receipt(document)


@pytest.mark.parametrize("encoder", [canonical_json_value, project_json])
def test_c7_evidence_round_trips_through_runtime_records(encoder):
    from mindie_agent.sim.agent import read_profiler_case

    original = read_profiler_case(_profile_case()).runtime
    restored = decode_software(wire_mapping(encoder(original), "expected_runtime"))
    assert restored == original
    assert restored.profiler_provenance.value.profile_step_geometry.value.steps[0].sequences[0].samples == Slot.of(False)


@pytest.mark.parametrize("suffix", ["version", "impl"])
def test_shipped_stack_spelling_and_explicit_stack_must_agree(suffix):
    alias, field = "vllm_" + suffix, "stack_" + suffix
    assert decode_software({alias: "X"}) == decode_software({field: "X", alias: "X"})
    with pytest.raises(ModelingError, match="conflict"):
        decode_software({alias: "X", field: "Y"})


def test_wire_numeric_overflow_is_a_schema_error():
    with pytest.raises(ModelingError, match="finite_number_required"):
        decode_software({"gpu_memory_utilization": 10**400})


@pytest.mark.parametrize("encoder", [canonical_json_value, project_json])
def test_runtime_overrides_and_acceptance_table_are_bound_and_preserved(encoder):
    runtime = decode_software({
        "mtp_acceptance_by_output_tokens": {"4096": 3.89, "64": 0},
        "acceptance_source": "explicit",
        "sequence_parallel": False, "enable_prefix_caching": False, "kv_cache_dtype": "bf16",
        "sharding_overrides": {
            "force_eplb_mode": "dp_ep", "sp_enabled": False, "ep_overlap_ratio": 0,
            "quantized_allreduce": {"enabled": True, "min_numel": 0}, "scoped_tp_config": {"o_proj_tp_size": 2},
        },
        "execution_overrides": {
            "enable_eplb": True, "kv_cache_memory_bytes": 0, "kv_cache_dtype": "bf16",
            "recipe_binding_origins": [{"binding_key": "kernels.matmul", "origin": "caller"}],
        },
        "media_engram": {
            "request_media_grids": [{"request_id": "a", "grids": [{"frames": 2, "width_patches": 6}]}],
            "request_media_tokens": [{"request_id": "a", "tokens": 3}],
        },
    })
    assert runtime.sharding_overrides.sp_enabled == Slot.of(False)
    assert runtime.sharding_overrides.scoped_tp_config.value.o_proj_tp_size == 2
    assert runtime.execution_overrides.enable_prefix_caching == Slot.of(False)
    assert runtime.execution_overrides.kv_cache_memory_bytes == Slot.of(0)
    assert runtime.media_engram.tokens_for("a") == 3
    assert runtime.mtp_acceptance_for_output(64) == Slot.of(0.0)
    assert decode_software(wire_mapping(encoder(runtime), "expected_runtime")) == runtime


@pytest.mark.parametrize(("data", "reason"), [
    ({"mtp_acceptance_by_output_tokens": [[4, 0], [4, 1]]}, "duplicate_acceptance_length"),
    ({"mtp_acceptance_by_output_tokens": {"04": 1}}, "invalid_acceptance_length"),
    ({"acceptance_source": "untrusted"}, "invalid_acceptance_source"),
    ({"sharding_overrides": {"force_eplb_mode": "bad"}}, "force_eplb_mode"),
    ({"execution_overrides": {"enable_eplb": "true"}}, "boolean_required"),
    ({"execution_overrides": {"offload": {"unknown": 1}}}, "unsupported_wire_field"),
    ({"spine_contract": {"invalid": 1}}, "unsupported_wire_field"),
    ({"sharding_overrides": {"sp_enabled": True}, "sequence_parallel": False}, "conflicting_runtime_alias"),
    ({"enable_prefix_caching": True, "execution_overrides": {"enable_prefix_caching": 1}}, "conflicting_runtime_alias"),
    ({"draft_max_model_len": 0, "speculative_input": {"draft_max_model_len": 1}}, "conflicting_runtime_alias"),
    ({"speculative_input": {"num_speculative_tokens": 0, "draft_proposal_tokens": 1}}, "conflicting_speculative"),
])
def test_runtime_rejects_unsupported_fields_and_conflicting_proposals(data, reason):
    with pytest.raises(ModelingError, match=reason):
        decode_software(data)


@pytest.mark.parametrize(("options", "reason"), [
    ({"sku": "a3", "hardware": "a5"}, "sku_hardware_conflict"),
    ({"stack": "raw-eager", "runtime_stack": "other"}, "stack_runtime_stack_conflict"),
    ({"deployment": "pd_prefill", "deployment_mode": "pd_decode"}, "deployment_mode_deployment_conflict"),
    ({"sku": ""}, "sku_and_stack_required"),
    ({"render_launch": 0}, "boolean_required"),
    ({"allow_cross_sku_overlay": "false"}, "boolean_required"),
    ({"allow_unbound_formula": 1}, "boolean_required"),
    ({"max_sequences_per_dp": False}, "integer_required"),
    ({"num_devices": 0}, "invalid_solve_num_devices"),
    ({"mtp_tokens": -1}, "invalid_solve_mtp_tokens"),
    ({"pool_prefix_hit_ratio": True}, "finite_number_required"),
    ({"pinned_parallel": {"tp": 0}}, "pinned_parallel_tp"),
    ({"pinned_prefill_parallel": {"dp": True}}, "integer_required"),
    ({"pinned_decode_parallel": {"cp": 1, "dcp": 2}}, "cp_dcp_conflict"),
    ({"efficiency_options": {"phase": "decode", "context": True}}, "integer_required"),
    ({"efficiency_options": {"phase": "decode", "sequences": [0, 0]}}, "invalid_efficiency_sequences"),
    ({"efficiency_options": []}, "invalid_efficiency_options"),
    ({"optimizations": "auto"}, "sequence_required"),
    ({"primitive_table": {}}, "invalid_solve_primitive_table"),
    ({"budget_controller": False}, "invalid_solve_budget_controller"),
    ({"trace_path": ""}, "read_only_deployment_solve"),
    ({"jobs": True}, "invalid_jobs"),
    ({"surprise": 1}, "unexpected_solve_fields"),
])
def test_solve_rejects_malformed_inputs_before_search(options, reason):
    from mindie_agent.integrations.sim_adapter import solve_sim_deployment

    with pytest.raises(ValueError, match=reason):
        solve_sim_deployment("qwen3-8b", **options)


def test_solver_inputs_keep_zero_false_and_per_replica_counts():
    from mindie_agent.sim.agent.case_bridge import decode_deployment_request

    values = {
        "hardware": "a3", "sku": "a3", "mtp_tokens": 0, "mtp_accept": 0.0, "kv_pooling": False,
        "allow_unbound_formula": False, "kv_transfer_bw_gbps": 0,
        "pinned_parallel": {"cp": 2, "dcp": 2},
        "efficiency_options": {"phase": "decode", "context": 0, "sequences": [0, 1]},
    }
    before = deepcopy(values)
    request = decode_deployment_request("qwen3-8b", values, default_stack="vllm-ascend")
    assert request.mtp_tokens == Slot.of(0)
    assert request.mtp_accept == Slot.of(0.0)
    assert request.kv_pooling.value is False
    assert request.allow_unbound_formula.value is False
    assert request.kv_transfer_bw_gbps.value == 0.0
    assert request.efficiency_options.value.sequences.value == (0, 1)
    assert request.efficiency_options.value.context.value == 0
    assert request.efficiency_options.value.to_wire() == values["efficiency_options"]
    assert request.pinned_parallel.value.entries == (("dcp", 2),)
    assert values == before


def test_service_reconciliation_preserves_zero_estimates_and_never_accepts_empty_evidence():
    from mindie_agent.integrations.sim_adapter import reconcile_sim_service_observation

    result = reconcile_sim_service_observation({"ttft_ms": 0}, {"ttft_ms": 2}, tolerance_pct=0)
    assert result["metric_ape_pct"] == {"ttft_ms": 100.0}
    assert not result["within_tolerance"]
    with pytest.raises(ValueError, match="nonzero_observation"):
        reconcile_sim_service_observation({"ttft_ms": 1}, {"ttft_ms": 0})
    with pytest.raises(ValueError, match="no_comparable"):
        reconcile_sim_service_observation({"ttft_ms": 1}, {"tpot_ms": 2})
    with pytest.raises(ValueError, match="finite_number_required"):
        reconcile_sim_service_observation({"ttft_ms": True}, {"ttft_ms": 2})


def test_inline_profiler_metadata_has_no_source_path():
    runtime = decode_software(normalize_json_object({"profiler_provenance": {"source_path": None}}))
    assert runtime.profiler_provenance.value.source_path == ""
    with pytest.raises(ModelingError, match="string_required"):
        decode_software({"profiler_provenance": {"source_path": False}})


@pytest.mark.parametrize(("invalid", "reason"), [
    ({"sent": "false"}, "invalid_profile_control_response"),
    ({"sent": False}, "conflicting_profile_success"),
    ({"http_status": True}, "invalid_profile_http_status"),
    ({"http_status": 0}, "invalid_profile_http_status"),
    ({"http_status": 503}, "conflicting_profile_success"),
    ({"status": "unknown", "reconcile": None}, "profile_unknown_requires"),
    ({"status": "failed", "error": {"code": 0}}, "invalid_profile_control_error"),
    ({"action": "stop_profile"}, "action_mismatch"),
    ({"execution_id": "other"}, "execution_id_mismatch"),
    ({"receipt_warning": 0}, "invalid_profile_receipt_warning"),
])
def test_profiler_collect_receipt_rejects_inconsistent_transport_evidence(invalid, reason):
    from mindie_agent.integrations.profiler_adapter import _decode_collect_action

    result = {"status": "ok", "sent": True, "http_status": 200, "body": "", **invalid}
    with pytest.raises(ValueError, match=reason):
        _decode_collect_action("start", "https://profile.example", "test", result)


def test_rejected_http_capture_preserves_dispatch_and_http_reason():
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.integrations.profiler_adapter import _decode_collect_action

    action = _decode_collect_action("start", "https://profile.example", "test", {
        "status": "failed", "sent": True, "http_status": 409, "body": "busy",
        "error": {"code": "http_rejected", "message": "busy"},
    })
    assert action.receipt.outcome is OutcomeState.FAILED
    assert action.receipt.request_dispatched and action.receipt.retry_forbidden
    assert action.receipt.error_reason == "http_status_409"


@pytest.mark.parametrize(("options", "reason"), [
    ({"allow_npu_smi": "false"}, "invalid_allow_npu_smi"),
    ({"sku": 0}, "nonempty_string_required:sku"),
    ({"cann": False}, "nonempty_string_required:cann"),
    ({"allow_npu_msi": False}, "unexpected_stack_fields"),
])
def test_profiler_stack_input_is_validated_before_collection(options, reason):
    from mindie_agent.integrations.profiler_adapter import collect_stack_fingerprint_and_abi

    with pytest.raises(ValueError, match=reason):
        collect_stack_fingerprint_and_abi({"framework": "vllm", **options})


@pytest.mark.parametrize(("overrides", "reason"), [
    ({"cards": True}, "cards_must_be_an_integer"),
    ({"local": "false"}, "local_must_be_a_boolean"),
    ({"devices": [False]}, "invalid_devices"),
    ({"command": ["python3", 0]}, "invalid_command_token"),
])
def test_capture_plan_rejects_coercible_options(tmp_path, overrides, reason):
    from mindie_agent.integrations.profiler_adapter import build_capture_command

    with pytest.raises(ValueError, match=reason):
        build_capture_command("offline_msprof", output_dir=tmp_path, **overrides)


def _native_op(**overrides):
    from mindie_agent.integrations.profiler_adapter import _sim_export_services

    values = dict(
        op_id="native/0", family="matmul", phase="primitive", stage=0, layer=0,
        requests=(), semantic_shape=(2, 3, 4), local_shape=(2, 3, 4),
        padded_shape=(2, 3, 4), launch_shape=(2, 3, 4),
        flops=48.0, hbm_bytes=52.0, mte2_bytes=40.0, mte3_bytes=12.0, vector_ops=0,
        dtype="bf16", matrix_flops=(("bfloat16", 48.0),), metadata=(("native_abi", True),),
    )
    return _sim_export_services().op_spec()(**(values | overrides))


def test_native_metadata_preserves_scale_work_broadcast_and_zero_weight():
    op = _native_op(metadata=(
        ("native_abi", True), ("packed_weight_bytes", 0), ("matrix_groups", 2),
        ("matrix_epilogue", {"kind": "row_column_scale", "row_scale_bytes": 4,
                             "column_scale_bytes": 0, "operations_per_output": 1.0,
                             "row_scale_broadcast": True}),
    ))
    assert op.quant.packed_weight_bytes == Slot.of(0)
    assert op.quant.matrix_epilogue.value.row_scale_broadcast
    assert op.quant.matrix_epilogue.value.column_scale_bytes == 0
    assert op.execution.lowering.matrix_groups == Slot.of(2)
    assert op.execution.lowering.resource_work.value.aic_flops == (("bf16", 48.0),)


@pytest.mark.parametrize(("overrides", "reason"), [
    ({"stage": False}, "invalid_native_op_position"),
    ({"local_shape": (2.5, 3, 4)}, "invalid_native_shape"),
    ({"requests": (False,)}, "invalid_native_op_requests"),
    ({"mte2_bytes": float("inf")}, "invalid_native_work"),
    ({"vector_ops": True}, "invalid_native_work"),
    ({"matrix_flops": (("int64", 2.0),)}, "precision|dtype_code"),
    ({"matrix_flops": (("bf16", -1),)}, "invalid_native_work"),
    ({"metadata": (("matrix_groups", 0),)}, "matrix_groups"),
    ({"metadata": (("matrix_groups", 2), ("matrix_groups", 2))}, "duplicate_native_metadata"),
    ({"metadata": (("packed_weight_bytes", False),)}, "integer_required"),
    ({"metadata": (("matrix_epilogue", {"kind": "unknown"}),)}, "matrix_epilogue_kind"),
    ({"metadata": (("matrix_epilogue", {"row_scale_bytes": -1}),)}, "negative_matrix_epilogue_work"),
    ({"metadata": (("matrix_epilogue", {"operations_per_output": "2"}),)}, "finite_number_required"),
    ({"metadata": (("matrix_group", 1),)}, "unexpected_native_metadata"),
])
def test_native_ops_reject_lost_work_and_invalid_geometry(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _native_op(**overrides)


def test_launch_sizes_come_from_typed_spec_and_aliases_must_agree():
    from mindie_agent.integrations.profiler_adapter import _sim_export_services

    parse = _sim_export_services().parse_launch
    launch = parse("""vllm serve m --compilation-config '{"cudagraph_capture_sizes": [1,2]}'""")
    assert launch.raw_stack_flags["compilation_config"]["cudagraph_capture_sizes"] == [1, 2]
    with pytest.raises(ValueError, match="conflicting_cudagraph_capture_sizes"):
        parse("""vllm serve m --compilation-config '{"cudagraph_capture_sizes": [1,2],
              "decode_cudagraph_capture_request_sizes": [1,4]}'""")


def test_bound_plan_arm_separates_fusion_from_explicit_zero_work_and_stream():
    from mindie_agent.sim.agent.intervene import decode_plan_intervention, graph, physical

    fused = decode_plan_intervention(graph("fuse", scope=("norm",), changes={"fusion": "tiny_local"}))
    assert fused.hbm_scale == 0.5 and fused.floor_scale == 1.0
    assert not fused.stream_id.present
    arm = physical("override", scope=("norm",), changes={
        "stream_id": 0, "capture_mode": "none", "work_scale": 0.0, "compute_scale": 2,
        "fuse_hbm_traffic": True,
    })
    before = arm.canonical_digest()
    bound = decode_plan_intervention(arm)
    assert bound.stream_id == Slot.of(0)
    assert bound.capture_mode == Slot.of("eager")
    assert bound.compute_scale == 2
    assert bound.floor_scale == bound.hbm_scale == bound.comm_scale == 0.0
    assert before == arm.canonical_digest()


@pytest.mark.parametrize(("changes", "reason"), [
    ({"hbm_scale": float("nan")}, "invalid_scale"),
    ({"work_scale": 2**2048}, "invalid_scale"),
    ({"compute_scale": False}, "invalid_scale"),
    ({"comm_scale": None}, "invalid_scale"),
    ({"stream_id": True}, "invalid_stream_id"),
    ({"capture_mode": "eagerish"}, "invalid_capture_mode"),
    ({"fuse_hbm_traffic": 1}, "invalid_fusion"),
    ({"fusion": "fuse", "fuse_hbm_traffic": False}, "conflicting_fusion"),
    ({"compute_scael": 0.5}, "unsupported_plan_intervention_field"),
])
def test_engine_plan_rejects_invalid_changes_before_evaluation(changes, reason):
    from mindie_agent.sim.agent.intervene import decode_plan_intervention, physical

    arm = physical("invalid", scope=("norm",), changes=changes)
    with pytest.raises(ModelingError, match=reason):
        decode_plan_intervention(arm)


def test_config_intervention_binds_nested_and_dotted_aliases_once():
    from mindie_agent.sim.agent.evaluator import _CONFIG_NAMES
    from mindie_agent.sim.agent.intervene import ConfigChange, config, decode_config_changes

    arm = config("same", {"parallel": {"cp": 2}, "dcp": 2, "fused_mc2": 0})
    assert decode_config_changes(arm.changes, _CONFIG_NAMES) == (
        ConfigChange("parallel.dcp", 2), ConfigChange("opt.fused_mc2", 0),
    )
    for conflicting in (True, 2):
        mixed = config("different", {"parallel.dcp": 1, "cp": conflicting})
        with pytest.raises(ModelingError, match="conflicting_config_intervention:parallel.dcp"):
            decode_config_changes(mixed.changes, _CONFIG_NAMES)


@pytest.mark.parametrize(("field", "alias", "value", "conflict"), [
    ("request_id", "id", "r", "other"),
    ("prompt_tokens", "prompt_len", 4, True),
    ("output_tokens", "output_len", 3, 1),
    ("prefix_tokens", "prefix_len", 0, False),
    ("text_prompt_tokens", "text_tokens", 4, 0),
])
def test_case_rejects_hidden_workload_alias_conflicts(field, alias, value, conflict):
    document = declared_case()
    request = document["workload"]["requests"][0]
    request.update({field: value, alias: value})
    assert parse_case(document).workload.requests[0].request_id == "r"
    request[alias] = conflict
    with pytest.raises(ModelingError, match=f"{field}_{alias}_conflict"):
        parse_case(document)


def test_synthetic_request_axes_do_not_coerce_str_or_bool():
    for invalid in ({"num_requests": "1"}, {"prompt_len": 4.0}, {"synthetic": "true"}):
        document = declared_case()
        document["workload"] = {"num_requests": 1, "prompt_len": 4, "output_len": 1, **invalid}
        with pytest.raises(ModelingError, match="required:workload"):
            parse_case(document)


@pytest.mark.parametrize("model", ["qwen3-8b", "deepseek-v3"])
def test_advisor_projection_round_trips_catalog_and_weight_metadata(model):
    from mindie_agent.integrations.sim_adapter import (
        advisor_checkpoint_weight_bytes,
        project_advisor_model,
    )

    projected = project_advisor_model(model, tp=2, dcp=1, cp=1)
    direct = {"model": {"name": model}, "runtime": {"parallel": {"tp": 2}}}
    total, metadata = advisor_checkpoint_weight_bytes(projected)
    assert (total, metadata) == advisor_checkpoint_weight_bytes(direct)
    assert total > 0
    assert (metadata > 0) == (model == "deepseek-v3")


def test_advisor_project_and_query_share_strict_runtime_and_model_aliases():
    from mindie_agent.integrations.sim_adapter import (
        advisor_checkpoint_weight_bytes,
        project_advisor_model,
    )

    with pytest.raises(ModelingError, match="tp_invalid"):
        project_advisor_model("qwen3-8b", tp="1")
    with pytest.raises(ModelingError, match="cp_dcp_conflict"):
        project_advisor_model("qwen3-8b", cp=1, dcp=2)
    with pytest.raises(ModelingError, match="identity_conflict"):
        advisor_checkpoint_weight_bytes({"model": {"catalog_key": "qwen3-8b", "name": "qwen3-32b"}})
    with pytest.raises(ModelingError, match="catalog_key_conflict"):
        advisor_checkpoint_weight_bytes({"model": {"catalog_key": "qwen3-8b", "preset": "qwen3-32b"}})
    with pytest.raises(ModelingError, match="unexpected_runtime_fields"):
        advisor_checkpoint_weight_bytes({"model": "qwen3-8b", "runtime": {"paralell": {"dp": 2}}})


@pytest.mark.parametrize("model", ["qwen3-8b", {"name": "qwen3-8b"}])
def test_flat_launch_and_nested_parallel_aliases_bind_the_same_axes(model):
    from mindie_agent.sim.agent.case_bridge import decode_advisor_checkpoint

    document = {
        "model": model, "tp": 2, "cp": 2,
        "parallel": {"tensor_parallel_size": 2, "sp": False},
        "d_parallel": {"dcp": 2},
    }
    original = deepcopy(document)
    spec = decode_simulation_spec(document, None, decode_simulation_options({}))
    checkpoint = decode_advisor_checkpoint(document)
    assert spec.parallel.tp == checkpoint.parallel.tp == 2
    assert spec.parallel.dcp == checkpoint.parallel.dcp == 2
    assert spec.parallel.sp is False
    assert document == original


@pytest.mark.parametrize("overrides", [
    {"runtime": {"parallel": {"tp": 4}}},
    {"runtime": {"tensor_parallel_size": 4}},
    {"parallel": {"tensor_parallel_size": True}},
    {"d_parallel": {"tp": 8}},
    {"parallel": {"cp": 1}, "d_parallel": {"dcp": 2}},
])
def test_projection_and_launch_reject_disagreeing_sources(overrides):
    from mindie_agent.sim.agent.case_bridge import decode_advisor_checkpoint

    document = {"model": "qwen3-8b", "tp": 2, **overrides}
    with pytest.raises(ModelingError, match="conflict|invalid"):
        decode_simulation_spec(document, None, decode_simulation_options({}))
    with pytest.raises(ModelingError, match="conflict|invalid"):
        decode_advisor_checkpoint(document)


def test_structure_decodes_gdn_options_without_mutating_source_or_overriding_hardware():
    import json

    document = declared_case()
    store = {"from_hardware": False, "bytes_per_element": 2}
    document["runtime"]["kernels"] = {"lowerings": {"gdn_decode": {"options": {
        "recurrent_implementation": "decode", "gating_beta_store": store,
    }}}}
    machine = parse_case(document).machine
    assumptions = dict(machine.assumptions)
    assert assumptions["gdn_recurrent_implementation"] == "decode"
    assert json.loads(assumptions["gdn_gating_beta_store"]) == {"from_hardware": False}
    assert store["bytes_per_element"] == 2
    store["from_hardware"] = True
    assert json.loads(dict(parse_case(document).machine.assumptions)["gdn_gating_beta_store"]) == store


@pytest.mark.parametrize("suffix", ["impl", "version"])
def test_unregistered_stack_names_cannot_define_runtime_aliases(suffix):
    with pytest.raises(ModelingError, match="unexpected_runtime_fields"):
        decode_software({f"unregistered_{suffix}": "X"})


def test_declared_gdn_implementation_must_be_text():
    document = declared_case()
    document["runtime"]["kernels"] = {"lowerings": {"gdn_decode": {"options": {
        "recurrent_implementation": None,
    }}}}
    with pytest.raises(ModelingError, match="string_required:gdn_decode.options.recurrent_implementation"):
        parse_case(document)


def test_stdin_launch_preserves_typed_arguments_and_reports_the_declared_zero():
    import json
    import sys

    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "mindie_agent", "sim", "predict", "--step",
         "--from-script", "-", "--hardware", "Ascend910_9362", "--json"),
        Deadline.from_timeout(30),
        env_overrides=(("MINDIE_TASK_TARGET", ""), ("MINDIE_DISABLE_UPDATE_CHECK", "1")),
        stdin_bytes=b"vllm serve qwen3-32b --tensor-parallel-size 0\n",
    ))
    assert result.exit_code == 2, result.stderr.decode()
    error = json.loads(result.stdout)
    assert error["error_code"] == "INVALID_ARGUMENTS"
    assert "parallel.tp=0" in error["message"]


@pytest.mark.parametrize("parse", [parse_case, parse_model])
def test_misspelled_case_sections_do_not_default_runtime(parse):
    document = declared_case()
    document["runimte"] = document.pop("runtime")
    with pytest.raises(ModelingError, match="unexpected_case_fields:runimte"):
        parse(document)


@pytest.mark.parametrize("missing", ["machine", "runtime", "model", "workload"])
def test_incomplete_c7_cannot_fall_through_to_launch(missing):
    from mindie_agent.sim.agent.case_bridge import decode_profiler_ingress

    document = _profile_case()
    del document[missing]
    with pytest.raises(ModelingError, match="missing_runtime|case_decoding|workload"):
        decode_profiler_ingress(normalize_json_object(document))
    launch = {"model": "qwen3-8b", "hardware": {"sku": "Ascend910_9362"}, "parallel": {"tp": 2}}
    assert not decode_profiler_ingress(normalize_json_object(launch)).present


def test_checkpoint_query_rejects_misspelled_axis_groups():
    from mindie_agent.sim.agent.case_bridge import decode_advisor_checkpoint

    with pytest.raises(ModelingError, match="unexpected_checkpoint_fields:paralell"):
        decode_advisor_checkpoint({"model": "qwen3-8b", "paralell": {"tp": 2}})


def test_named_structural_case_keeps_the_label_out_of_causal_inputs():
    document = declared_case()
    assert parse_case(dict(document, name="test-case")) == parse_case(document)
    with pytest.raises(ModelingError, match="invalid_case_name"):
        parse_case(dict(document, name=False))


@pytest.mark.parametrize("token", [
    True, "0.5", {"$f64": "0x7ff0000000000000"}, {"$f64": "0x7ff8000000000000"},
    {"$f64": "0x3fe0000000000000", "value": 0.5}, {"$f64": "0x3fe0"},
])
def test_runtime_floats_reject_nonfinite_or_ambiguous_encodings(token):
    with pytest.raises(ModelingError, match="finite_number_required|invalid_canonical_float"):
        decode_software({"gpu_memory_utilization": token})


def test_catalog_quant_projection_preserves_an_already_bound_catalog():
    from mindie_agent.integrations.sim_adapter import _catalog_document

    catalog = {"schema": "mindie-sim.catalog/2", "quant": ["bf16"]}
    projected = _catalog_document(catalog)
    assert projected["quant"] == {"presets": ["bf16"]}
    assert catalog["quant"] == ["bf16"]
    projected["quant"]["source"] = "builtin"
    assert _catalog_document(projected) == projected
    for invalid in (False, {}, {"presets": "bf16"}, [0], {"presets": [""]}):
        with pytest.raises(ValueError, match="invalid_sim_quant"):
            _catalog_document(dict(catalog, quant=invalid))
