# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise Stage-E admission with packaged models and sealed temporary evidence."""

import json
from dataclasses import replace
from hashlib import sha256
from os import utime
from time import perf_counter

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.abi_invocation import L1BackendKind
from mindie_agent.contracts.abi_registry import all_registry_templates, resolve_captured_signature
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry
from mindie_agent.contracts.cann_abi import cann_version_in_window, parse_cann_version
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.contracts.diagnostic import DiagnosticGapItem, OnboardingGapLedger
from mindie_agent.contracts.reconciliation import classify_observed_kernel_signature
from mindie_agent.contracts.stage_e_admission import (
    CertificationStatus,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
    is_supported_effective_quant_class,
    is_valid_nonzero_sha256,
)
from mindie_agent.profiler.analyze.classify import classify_event
from mindie_agent.sim.catalog.cache_pools import (
    REGIME_DEDICATED_GQA_KPOOL_LINEAR,
    REGIME_SHARED_SLAB_PRIVATE_AUX,
    resolve_pool_allocator_contract,
)
from mindie_agent.sim.catalog.checkpoint_reader import (
    _normalize_compressed_tensors_targets,
    read_checkpoint_quant_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx
from mindie_agent.sim.hub.evaluator import (
    _l1_backend_overheads,
    evaluate_physical_plan,
    evaluate_plan,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan, MemoryBindings
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import CONFIG_DIR, list_models, load_model
from mindie_agent.sim.prediction.api import predict
from mindie_agent.sim.prediction.disaggregated.serving import predict_pd
from mindie_agent.sim.public import sdk
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.contracts import Extension, ExtensionError, Provider, load_extensions
from mindie_agent.sim.reporting import prepare_msprof_trace
from mindie_agent.sim.schema.abi import _validate_sha256
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import evaluate_five_tuple_admission, load_five_tuple_ledger
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.stacks.ideal_target.adapter import IdealTargetStackAdapter
from mindie_agent.sim.stacks.vllm_ascend import profiles
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter
from mindie_agent.sim.stacks.vllm_ascend.capability_catalog import kv_trace_supported
from mindie_agent.sim.sweep import sweep_topologies_iter
from scripts.dev.ingest_truth_pool import ingest_truth_pool
from tests.sim._oracles.cache_meta_layers import dedicated_qwen_cache_layers
from tests.sim.spec_oracle.test_closure_oracles import _full_decode_origin, _qwen_pd_case

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_REQUEST = StepRequest("decode", tokens=1, context=128, sequences=1, scope="model", admission_mode=_PROBE)
_EAGER = {"layers": 1, "quant": "bf16", "raw_eager": True}
_DIAGNOSTIC = OnboardingGapLedger(
    "qwen3-8b", _A5, StackReleasePin.ASCEND_V0340RC1.value,
    (DiagnosticGapItem("admission", "qwen3-8b", "missing scoped measurement"),), "missing evidence",
)


def _digest(label: str) -> str:
    return sha256(label.encode()).hexdigest()


def _base_config() -> dict:
    return json.loads((CONFIG_DIR / "qwen3-32b.json").read_text(encoding="utf-8"))


def test_ce_e1_fail_closed_model_identity_and_inspection(tmp_path):
    config = _base_config()
    mystery = {**config, "architectures": ["CompletelyInventedMysteryForCausalLM"],
               "model_type": "mystery_arch_999"}
    with pytest.raises(ModelingError, match="model_architecture_unrecognized:"):
        build_model_spec("mystery", mystery)
    geometry = {key: value for key, value in config.items() if key not in {"architectures", "model_type"}}
    with pytest.raises(ModelingError, match="model_architecture_unrecognized:"):
        sdk.compose_case(geometry, _A5, options={"admission_mode": _PROBE})
    draft = {**config, "architectures": ["DSparkDraftModel"], "model_type": "k3_dspark"}
    with pytest.raises(ModelingError, match="draft|unrecognized"):
        sdk.compose_case(draft, _A5, options={"admission_mode": _PROBE})
    vlm = {**config, "qkv_bias": False, "vision_config": {"hidden_size": 32}}
    with pytest.raises(ModelingError, match="model_vision_unmodeled"):
        sdk.compose_case(vlm, _A5)
    assert sdk.compose_case(vlm, _A5, options={"language_model_only": True}).model.layers > 0
    assert model_coverage(replace(load_model("qwen3-8b"), metadata=()))["model_coverage"] == "unknown"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    quant = tmp_path / "quantize_config.json"
    quant.write_text(json.dumps({"quant_method": "fp8", "activation_scheme": "dynamic"}), encoding="utf-8")
    assert "FP8" in read_checkpoint_quant_map(quant).model_quant_type
    catalog = list_models()
    assert len(catalog) == 61
    assert all(load_model(row["key"]).layers > 0 for row in catalog)


@pytest.fixture(scope="module")
def compiled():
    case = sdk.compose_case("qwen3-8b", _A5, options=_EAGER)
    spine, _, _, plan = compile_origin_step(case, _REQUEST)
    return case, spine, plan


def test_ce_e2_default_locked_and_a2_archival(compiled):
    _, _, plan = compiled
    key = plan.execution_envelope.value.five_tuple_key.value
    result = evaluate_five_tuple_admission(
        replace(key, family="invented-family", effective_quant_class="w4a16"), admission_mode=_PROBE,
    )
    assert result.status is CertificationStatus.LOCKED
    assert result.reason == "unsupported_effective_quant_class"
    archived = replace(key, hw_sku="Ascend910B4")
    assert evaluate_five_tuple_admission(archived, admission_mode=_PROBE).status is CertificationStatus.LEGACY_A2_ARCHIVED
    with pytest.raises(ModelingError, match="legacy_a2_archived_not_certified"):
        evaluate_five_tuple_admission(archived)
    case = sdk.compose_case("glm-5.3-flash", _A5, options={"layers": 1})
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        sdk.evaluate_step(case, StepRequest("decode", context=128, scope="model"))
    step = sdk.evaluate_step(case, _REQUEST)
    assert step.provenance_tier == ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE


def test_ce_e2_scoped_signed_ledger(compiled, tmp_path):
    case, _, _ = compiled
    runtime = replace(case.runtime, metadata=(*case.runtime.metadata, ("cann_version", "9.3.0.P257")))
    _, _, _, plan = compile_origin_step(replace(case, runtime=runtime), _REQUEST)
    key = plan.execution_envelope.value.five_tuple_key.value
    evidence = normalize_json_object({
        **key.canonical_dict(), "status": "CERTIFIED", "pool_entry_id": "scoped-test",
        "receipt_signature_sha256": _digest(key.canonical_key_str()),
        "clean_sample_count": 2, "clean_max_ape_pct": 6.0, "ood_sample_count": 2, "ood_max_ape_pct": 12.0,
        "clock_basis": "device_event", "metric": "step_span_us",
    })
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(plain_json_object(ingest_truth_pool(evidence, load_five_tuple_ledger()))), encoding="utf-8")
    ledger = load_five_tuple_ledger(path)
    assert load_five_tuple_ledger(path.resolve()) is ledger
    admitted = evaluate_five_tuple_admission(key, ledger=ledger)
    assert admitted.provenance_tier is ProvenanceTier.SEALED_SIMULATION
    assert admitted.matched_pool_entry_id == "scoped-test"
    assert admitted.scope_sha256 == key.scope.scope_sha256()
    for fields in (
        {"batch_range": (2, 2)}, {"context_len_range": (129, 129)}, {"decode_len_range": (2, 2)},
        {"verified_layers": 2}, {"parallel_topology": "tp=2"}, {"capture_mode": "aclgraph_piecewise"},
        {"feature_flags": ("unexpected",)},
    ):
        with pytest.raises(ModelingError, match="scope_not_covered"):
            evaluate_five_tuple_admission(replace(key, scope=replace(key.scope, **fields)), ledger=ledger)
    payload = path.read_text(encoding="utf-8")
    original_stat = path.stat()
    path.write_text(payload.replace("scoped-test", "stale-entry"), encoding="utf-8")
    utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    with pytest.raises(ModelingError, match="five_tuple_ledger_seal_mismatch"):
        load_five_tuple_ledger(path)


def test_ce_e2_replay_submit_and_diagnostic_bypasses(compiled):
    case, spine, plan = compiled
    envelope = plan.execution_envelope.value
    stale = replace(plan, execution_envelope=Slot.of(replace(envelope, ledger_sha256=_digest("stale ledger"))))
    view = RequestView("stage-e", 1, 128, True, "decode")
    cohort = CohortIterationPlan("stage-e", 0, ((0, IterationPlan((view,))),), ((0, 0),))
    memory = MemoryBindings(_digest("placement"), _digest("cache-state"))
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        spine.submit_iteration_plan(EMPTY_SLOT, cohort, memory, {})
    with pytest.raises(ModelingError, match="diagnostic_unsealed"):
        spine.submit_iteration_plan(EMPTY_SLOT, _DIAGNOSTIC, memory, {})
    for consume in (
        spine._measure_independent, evaluate_physical_plan,
        lambda physical: evaluate_plan(physical, "model", registry=spine.leaf_registry, lower=spine.lower_kernel),
    ):
        with pytest.raises(ModelingError, match="stage_e_admission_seal_mismatch"):
            consume(stale)
        with pytest.raises(ModelingError, match="diagnostic_unsealed"):
            consume(_DIAGNOSTIC)
    for consume in (sdk.evaluate_origin, sdk.build_export_bundle):
        with pytest.raises(ModelingError, match="diagnostic_unsealed"):
            consume(_DIAGNOSTIC)
        with pytest.raises(ModelingError, match="diagnostic_unsealed"):
            consume(case, admission_mode=ProvenanceTier.DIAGNOSTIC_UNSEALED)
    with pytest.raises(ModelingError, match="diagnostic_unsealed"):
        sdk.evaluate_step(case, _DIAGNOSTIC)


def test_ce_e2_report_provider_and_export_bypasses(compiled):
    case, _, _ = compiled
    step = sdk.evaluate_step(case, _REQUEST)
    other = sdk.compose_case("qwen3-32b", _A5, options=_EAGER)
    stale = replace(step, ledger_sha256=_digest("stale ledger"))
    certified_request = replace(_REQUEST, admission_mode=SimulationAdmissionMode.CERTIFIED_SHIPPING)
    for requested_case, request, supplied, error in (
        (case, _REQUEST, stale, "seal_mismatch"),
        (case, certified_request, replace(step, request=certified_request), "admission_mismatch"),
        (other, _REQUEST, step, "case_mismatch"),
    ):
        def report(result=supplied, **_options):
            return result

        extension = Extension("stage_e_report", "1.0.0", providers=(Provider("step", "stage_e", report, purpose="report"),))
        with pytest.raises(ExtensionError, match=error):
            sdk.evaluate_step(requested_case, request, extensions=load_extensions(extensions=extension))
    for export in (sdk.evaluate_origin, sdk.build_export_bundle):
        with pytest.raises(ModelingError, match="case_mismatch"):
            export(other, step_eval=step)
        with pytest.raises(ModelingError, match="admission|seal_mismatch"):
            export(case, step_eval=stale)


def test_service_replay_requires_stage_e_admission():
    case = sdk.compose_case("qwen3-8b", _A5, options={**_EAGER, "prompt_tokens": 8, "output_tokens": 2})
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        sdk.evaluate_service(case)
    with pytest.raises(ModelingError, match="diagnostic_unsealed"):
        sdk.evaluate_service(_DIAGNOSTIC, admission_mode=_PROBE)
    with pytest.raises(ModelingError, match="diagnostic_unsealed"):
        sdk.evaluate_service(case, admission_mode=ProvenanceTier.DIAGNOSTIC_UNSEALED)
    service = sdk.evaluate_service(case, admission_mode=_PROBE)
    assert service.completed_requests == 1 and service.emitted_tokens == 2 and service.span_ms > 0
    assert service.summary["provenance_tier"] == ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    assert service.summary["ledger_sha256"] == load_five_tuple_ledger().ledger_sha256


def _pd_declaration():
    case = sdk.compose_case("qwen3-8b", _A5, options={**_EAGER, "prompt_tokens": 8, "output_tokens": 2})
    return {
        **plain_json_object(case.to_dict()),
        "pools": {"prefill": {"slo": {"ttft_ms": 100.0}}, "decode": {}},
        "connector": {"bytes_per_s": 12.5e9},
    }


def test_pd_admission_rejects_diagnostic_flags_in_each_pool():
    for name, flag, value in (
        ("prefill", "diagnostic_mode", True),
        ("decode", "production_prediction", False),
    ):
        raw = _pd_declaration()
        raw["pools"][name]["runtime"] = {**raw["runtime"], "metadata": {**raw["runtime"]["metadata"], flag: value}}
        for evaluate in (sdk.evaluate_service, predict_pd):
            with pytest.raises(ModelingError, match="diagnostic_unsealed_execution_forbidden"):
                evaluate(raw, admission_mode=_PROBE)


@pytest.mark.case_timeout(60)
def test_replay_rejects_changed_case_views_and_substituted_kernels():
    case = sdk.compose_case("qwen3-8b", _A5, options={**_EAGER, "prompt_tokens": 128, "output_tokens": 2})
    spec, = case.workload.requests
    spec = replace(spec, prefix_tokens=16, prefix_cache_key="original")
    case = replace(case, workload=replace(case.workload, requests=(spec,)))
    spine, _, _, plan = compile_origin_step(case, _REQUEST)
    assert spine.evaluate_admitted_step_plan(_REQUEST, plan).workload_binding_sha256 == plan.workload_binding_sha256
    for changed in (replace(spec, prefix_tokens=32), replace(spec, prefix_cache_key="changed")):
        other = replace(case, workload=replace(case.workload, requests=(changed,)))
        with pytest.raises(ModelingError, match="admission_workload_mismatch"):
            CanonicalOriginSpine(other).evaluate_admitted_step_plan(_REQUEST, plan)
    kernels = tuple(kernel for _, group in plan.kernels_by_rank for kernel in group)
    with pytest.raises(ModelingError, match="physical_plan_submission_kernels_mismatch"):
        submit_iteration_plan(plan, kernels[:-1], spine.lower_kernel)
    oracle_case = _qwen_pd_case()
    oracle, = oracle_case.workload.requests
    assert sum(
        _full_decode_origin(oracle_case, RequestView(oracle.request_id, 1, context, True, "decode")).summary.step_span_ns
        for context in range(oracle.prompt_tokens, oracle.prompt_tokens + oracle.output_tokens - 1)
    ) == 18_340_279


def test_export_preparers_reject_receipt_workload_mismatch(compiled):
    case, _, _ = compiled
    bundle = sdk.build_export_bundle(case, step_eval=sdk.evaluate_step(case, _REQUEST), target_synthesis=False)
    corrupt = replace(bundle, workload_binding_sha256=_digest("another workload"))
    for prepare in (prepare_msprof_trace, prepare_comparison_xlsx):
        with pytest.raises(ModelingError, match="export_receipt_workload_mismatch"):
            prepare(corrupt)


def test_dense_pd_prefill_five_tuple_binds_handoff_precision():
    request = replace(_REQUEST, phase="prefill", tokens=16, context=0)
    plans = [
        compile_origin_step(sdk.compose_case(
            "qwen3-8b", _A5, options={
                **_EAGER, "runtime_stack": "raw-eager", "role": "pd_prefill",
                "kv_cache_dtype": dtype, "ttft_slo_ms": 100.0,
            },
        ), request)[3]
        for dtype in ("bf16", "int8")
    ]
    bf16, c8 = (plan.execution_envelope.value.five_tuple_key.value for plan in plans)
    assert bf16.effective_quant_class == "bf16"
    assert c8.effective_quant_class == "bf16+handoff_c8"
    assert is_supported_effective_quant_class(c8.effective_quant_class)
    assert c8.key_sha256() != bf16.key_sha256()


def test_bind_machine_rejects_cann_patch_relabeling(compiled):
    case, _, _ = compiled
    runtime = replace(case.runtime, metadata=(*case.runtime.metadata, ("cann_version", "9.3.0.P257")))
    patched = replace(case, runtime=runtime)
    spine, _, _, plan = compile_origin_step(patched, _REQUEST)
    rebound = spine.bind_machine(plan)
    assert rebound.execution_envelope.value.five_tuple_key.value.stack_pin_and_cann.endswith("+9.3.0.P257")
    changed = replace(runtime, metadata=(*case.runtime.metadata, ("cann_version", "9.3.0.P253")))
    with pytest.raises(ModelingError, match="stage_e_declared_cann_version_mismatch"):
        CanonicalOriginSpine(replace(case, runtime=changed)).bind_machine(plan)


def test_headroom_uses_resolved_pd_role_for_auto_and_explicit_arms():
    options = {**_EAGER, "prompt_tokens": 128, "output_tokens": 2}
    case = sdk.compose_case("qwen3-8b", _A5, options={**options, "role": "pd_decode"})
    result = sdk.compare_simulator_vs_modeler_headroom(case, _REQUEST)
    assert result.modeler_evaluation.physical_plan.replay_context.value.role == "pd_decode"
    ideal = sdk.compose_case("qwen3-8b", _A5, options={**options, "runtime_stack": "ideal-target"})
    with pytest.raises(ModelingError, match="headroom_arm_deployment_role_mismatch"):
        sdk.compare_simulator_vs_modeler_headroom(case, _REQUEST, ideal_case=ideal)


def test_prediction_and_feature_tracks_enforce_admission_mode(compiled, capsys):
    case, _, _ = compiled
    for scope in ("body", "model"):
        with pytest.raises(ModelingError, match="five_tuple_not_certified"):
            predict(case, scope=scope, context=128)
        assert predict(case, scope=scope, context=128, admission_mode=_PROBE)["status"] == "modeled"
    with pytest.raises(ModelingError, match="five_tuple_invalid_admission_mode"):
        predict(case, scope="body", admission_mode=None)
    raw = _pd_declaration()
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        predict_pd(raw)
    assert predict_pd(raw, admission_mode=_PROBE)["status"] == "modeled"
    cli = ["sim", "feature-tracks", "--model", "qwen3-8b", "--hardware", _A5, "--layers", "1",
           "--context", "128", "--sequences", "1", "--no-ablate-prs"]
    assert main(cli) != 0
    captured = capsys.readouterr()
    assert "five_tuple_not_certified" in captured.out + captured.err
    assert main([*cli, "--admission-mode", _PROBE.value]) == 0


def test_step_replay_and_report_bind_the_requested_workload(compiled):
    case, spine, plan = compiled
    step = sdk.evaluate_step(case, _REQUEST)
    for request in (
        replace(_REQUEST, phase="prefill"), replace(_REQUEST, tokens=2),
        replace(_REQUEST, context=4096), replace(_REQUEST, sequences=2),
        replace(_REQUEST, scope="body"),
        replace(_REQUEST, requests=(RequestView("new", 1, 128, True, "decode"),)),
    ):
        with pytest.raises(ModelingError, match="admission_workload_mismatch"):
            spine.evaluate_admitted_step_plan(request, plan)

    changed_context = replace(_REQUEST, context=4096)
    supplied = replace(step, request=changed_context)

    def report(**_options):
        return supplied

    extension = Extension("stage_e_workload", "1.0.0", providers=(Provider("step", "stage_e", report, purpose="report"),))
    with pytest.raises(ExtensionError, match="admission_workload_mismatch"):
        sdk.evaluate_step(case, changed_context, extensions=load_extensions(extensions=extension))
    stale = replace(plan, execution_envelope=Slot.of(replace(plan.execution_envelope.value, ledger_sha256=_digest("stale"))))
    kernels = tuple(kernel for _, group in stale.kernels_by_rank for kernel in group)
    with pytest.raises(ModelingError, match="admission_seal_mismatch"):
        submit_iteration_plan(stale, kernels, spine.lower_kernel)


def test_trace_and_xlsx_ingress_check_export_admission(compiled):
    case, _, _ = compiled
    bundle = sdk.build_export_bundle(case, step_eval=sdk.evaluate_step(case, _REQUEST), target_synthesis=False)
    for prepare in (prepare_msprof_trace, prepare_comparison_xlsx):
        for field, value, error in (
            ("provenance_tier", ProvenanceTier.DIAGNOSTIC_UNSEALED, "diagnostic_unsealed"),
            ("ledger_sha256", _digest("stale export ledger"), "export_receipt_admission_mismatch:ledger_sha256"),
        ):
            corrupt = replace(bundle, effective_config={**bundle.effective_config, field: value})
            with pytest.raises(ModelingError, match=error):
                prepare(corrupt)


def test_sweep_resume_checks_admission_commitment(compiled, tmp_path):
    case, _, _ = compiled
    checkpoint = tmp_path / "sweep.jsonl"
    options = dict(candidates=[{"tp": 1}], context=128, output_budget=0, sla_ms=100.0,
                   max_sequences_per_dp=1, output_jsonl=checkpoint)
    row, = sweep_topologies_iter(case, admission_mode=_PROBE, **options)
    assert row["step_ms_at_b1"] > 0
    resumed, = sweep_topologies_iter(case, admission_mode=_PROBE, resume=True, **options)
    assert resumed["resumed_from_checkpoint"]
    for altered in (
        {key: value for key, value in row.items() if key != "admission_mode"},
        {**row, "ledger_sha256": _digest("stale saved ledger")},
    ):
        checkpoint.write_text(json.dumps(altered) + "\n", encoding="utf-8")
        current, = sweep_topologies_iter(case, admission_mode=_PROBE, resume=True, **options)
        assert not current.get("resumed_from_checkpoint")
        assert current["step_ms_at_b1"] == row["step_ms_at_b1"]
    shipping, = sweep_topologies_iter(case, resume=True, **options)
    assert not shipping.get("resumed_from_checkpoint")
    assert shipping["candidate_id"] != row["candidate_id"]
    assert "five_tuple_not_certified" in str(shipping["reason"])


def test_five_tuple_distinguishes_prefill_lengths_and_cache_precision(compiled):
    case, _, plan = compiled
    cold = replace(_REQUEST, phase="prefill", context=0, tokens=16)
    scopes = [compile_origin_step(case, replace(cold, tokens=count))[3].execution_envelope.value.five_tuple_key.value
              for count in (16, 1024)]
    assert scopes[0].key_sha256() != scopes[1].key_sha256()
    assert scopes[0].scope.scope_sha256() != scopes[1].scope.scope_sha256()
    scope = scopes[0].scope
    assert scope.prefill_len_range == (16, 16)
    assert not scope.contains_workload(
        1, 0, 0, scope.phase, scope.capture_mode, scope.parallel_topology,
        scope.feature_flags, scope.verified_layers, prefill_len=1024,
    )

    c8 = sdk.compose_case("qwen3-8b", _A5, options={**_EAGER, "kv_cache_dtype": "int8"})
    _, _, _, c8_plan = compile_origin_step(c8, _REQUEST)
    base_key = plan.execution_envelope.value.five_tuple_key.value
    c8_key = c8_plan.execution_envelope.value.five_tuple_key.value
    assert base_key.effective_quant_class == "bf16"
    assert c8_key.effective_quant_class == "bf16+kv_c8"
    assert c8_key.key_sha256() != base_key.key_sha256()
    assert is_supported_effective_quant_class(c8_key.effective_quant_class)
    assert is_supported_effective_quant_class("w8a8+w8a8_dynamic")
    assert is_supported_effective_quant_class("fp8_dynamic+mxfp4_experts")
    assert not any(map(is_supported_effective_quant_class, ("auto", "auto_va", "w4a16", "bf16+w8a8_proxy", "bf16+unknown")))


def test_exact_cann_patch_is_preserved(compiled):
    case, _, plan = compiled
    key = plan.execution_envelope.value.five_tuple_key.value
    assert key.stack_pin_and_cann.endswith("+9.3.0")
    with pytest.raises(ModelingError, match="exact_cann_patch_required"):
        evaluate_five_tuple_admission(key)
    for declared in ("9.3.0.P257", "9.3.0.P253"):
        assert parse_cann_version(declared).raw_version == declared
        assert cann_version_in_window(declared, "9.3.0", "9.3.0")
        runtime = replace(case.runtime, metadata=(*case.runtime.metadata, ("cann_version", declared)))
        _, _, _, patched_plan = compile_origin_step(replace(case, runtime=runtime), _REQUEST)
        committed = patched_plan.execution_envelope.value.five_tuple_key.value
        assert committed.stack_pin_and_cann.endswith("+" + declared)


def test_headroom_rejects_misaligned_explicit_arms(compiled):
    case, _, _ = compiled
    unrelated = sdk.compose_case("qwen3-32b", _A3, options={**_EAGER, "runtime_stack": "ideal-target"})
    with pytest.raises(ModelingError, match="headroom_arm_identity_mismatch"):
        sdk.compare_simulator_vs_modeler_headroom(case, _REQUEST, ideal_case=unrelated)


@pytest.mark.case_timeout(60)
def test_ce_e3_ideal_bailing_full_schedule():
    ideal = sdk.compose_case("bailing-v3", _A5, options={"runtime_stack": "ideal-target", "quant": "bf16"})
    full = load_model("bailing-v3")
    assert ideal.model.layers == full.layers
    assert {plan.attention for plan in ideal.model.layer_plans} == {"kda", "mla"}
    result = sdk.evaluate_step(ideal, _REQUEST)
    assert result.provenance_tier == ProvenanceTier.THEORETICAL_UPPER_BOUND
    bindings = [op.abi_binding for _, ops in result.physical_plan.kernels_by_rank for op in ops]
    assert bindings
    assert {binding.binding_origin for binding in bindings} == {"ideal_hardware_primitive"}
    assert {binding.abi_verification_basis for binding in bindings} == {"theoretical_hardware_envelope"}
    assert is_valid_nonzero_sha256(result.ledger_sha256)
    with pytest.raises(ModelingError, match="model_shipping_architecture_unmerged"):
        sdk.compose_case("bailing-v3", _A5)
    with pytest.raises(ModelingError, match="invalid_digest"):
        _validate_sha256("".join(["0"] * 64), "invalid_digest")


@pytest.mark.case_timeout(60)
def test_ce_e3_sdk_and_cli_headroom(compiled, capsys):
    case, _, _ = compiled
    headroom = sdk.compare_simulator_vs_modeler_headroom(case, _REQUEST)
    assert headroom.simulator_provenance_tier == ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    assert headroom.modeler_provenance_tier == ProvenanceTier.THEORETICAL_UPPER_BOUND
    assert 0 < headroom.roofline_floor_us <= headroom.modeler_ideal_step_us
    status = main(["sim", "headroom", "--model", "qwen3-8b", "--hardware", _A5, "--context", "128",
                   "--admission-mode", _PROBE.value, "--json"])
    captured = capsys.readouterr()
    assert status == 0, captured.out + captured.err
    payload = json.loads(captured.out)
    assert payload["payload"]["modeler_provenance_tier"] == "THEORETICAL_UPPER_BOUND"


def test_ce_e3_large_quant_rule_index_and_unknown_tags():
    targets = [f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"
               for layer in range(65) for expert in range(503)]
    assert len(targets) == 32695
    start = perf_counter()
    normalized = _normalize_compressed_tensors_targets(targets)
    assert perf_counter() - start < 0.5
    assert len(normalized) == len(targets)
    config = _base_config()
    config["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "float-quantized",
        "config_groups": {"linear": {"targets": targets, "weights": {"num_bits": 8, "type": "float"},
                                     "input_activations": {"num_bits": 8, "type": "float"}}},
    }
    checkpoint = read_hf_quantization_config(config, checkpoint_id="xing-scale")
    assert checkpoint.rule_index is checkpoint.rule_index
    for target in (normalized[0], normalized[len(normalized) // 2], normalized[-1]):
        legacy = next(rule for rule in checkpoint.rules if rule.pattern == target)
        assert checkpoint.rule_index.resolve_rule(target).value == legacy
        assert checkpoint.resolve_raw_tag(target).value == legacy.raw_tag
    assert not checkpoint.resolve_raw_tag("unrelated.weight").found

    case = sdk.compose_case("qwen3-8b", _A5, options={**_EAGER, "runtime_stack": "ideal-target"})
    raw_checkpoint = read_hf_quantization_config(_base_config(), checkpoint_id="qwen3")
    unknown = replace(raw_checkpoint.rules[0], pattern="unrelated.weight", raw_tag="unrecognized_xing_tag")
    checkpoint = replace(raw_checkpoint, rules=(*raw_checkpoint.rules, unknown))
    assert checkpoint.resolve_raw_tag("unrelated.weight").value == unknown.raw_tag
    adapter = IdealTargetStackAdapter()
    options = adapter.resolve_options(
        case.model, case.machine, case.runtime.parallel, role="colocated", track="target",
        requested_options={}, field_origins={},
    )
    with pytest.raises(ModelingError, match="unknown_checkpoint_quant_tag:UNRECOGNIZED_XING_TAG"):
        adapter.resolve_quant_instantiation(
            case.model, checkpoint, case.machine, case.runtime.parallel, options, role="colocated", phase="decode",
        )


    for attribute in ("layer_scoped_kv", "layer_scoped_index", "draft_layer_scoped_kv", "draft_layer_scoped_index"):
        cache = replace(raw_checkpoint.cache_rule, **{attribute: ((99, "invalid_unused_cache"),)})
        with pytest.raises(ModelingError, match="unknown_checkpoint_cache_tag:INVALID_UNUSED_CACHE"):
            adapter.resolve_quant_instantiation(
                case.model, replace(raw_checkpoint, cache_rule=cache), case.machine, case.runtime.parallel,
                options, role="colocated", phase="decode",
            )


def test_gqa_kpool_linear_cache_slots_with_and_without_ple():
    config = json.loads((CONFIG_DIR / "qwen3.8-flash-next.json").read_text(encoding="utf-8"))
    base = build_model_spec("qwen4", config)
    parallel = ParallelSpec()
    assert resolve_pool_allocator_contract(base, parallel).pool_regime == REGIME_SHARED_SLAB_PRIVATE_AUX
    assert dedicated_qwen_cache_layers(config) == ()
    text = {key: value for key, value in config["text_config"].items()
            if not key.startswith(("ple_", "ngram_")) and key not in {"heads_per_ngram", "split_ngram_parts"}}
    non_ple = {**config, "text_config": text}
    expected = dedicated_qwen_cache_layers(non_ple)
    contract = resolve_pool_allocator_contract(build_model_spec("qwen4", non_ple), parallel, block_size=Slot.of(3))
    assert contract.pool_regime == REGIME_DEDICATED_GQA_KPOOL_LINEAR
    assert contract.subsumed_layers == expected
    assert contract.local_slot_counts == (len(expected),)
    assert contract.normalized_block_size == text["indexer_compress_ratio"]
    assert contract.slab_stride_u == 0 and contract.private_state_bytes_by_stage[0] > 0


@pytest.mark.parametrize("sku", [_A3, _A5])
def test_l1_backend_timing_uses_real_dispatch_envelope(sku):
    case = sdk.compose_case("qwen3-8b", sku, options=_EAGER)
    spine, _, _, plan = compile_origin_step(case, _REQUEST)
    rank, kernels = plan.kernels_by_rank[0]
    kernel = next(op for op in kernels if op.family == "qkv_projection")
    assert kernel.abi_binding.l1_backend is L1BackendKind.CANN_ACLNN

    variants = {
        backend: replace(kernel, abi_binding=replace(kernel.abi_binding, l1_backend=backend))
        for backend in L1BackendKind
    }
    envelope = plan.hardware_env.dispatch_envelope
    overheads = {backend: _l1_backend_overheads(op, envelope) for backend, op in variants.items()}
    assert len(set(overheads.values())) == len(L1BackendKind), overheads
    assert overheads[L1BackendKind.CANN_ACLNN] == (0.0, 0.0, 0.0)

    def span(variant, source):
        changed = replace(source, kernels_by_rank=((rank, tuple(variant if op is kernel else op for op in kernels)),))
        return spine._measure_independent(changed).value[rank]

    timings = {backend: span(variant, plan) for backend, variant in variants.items()}
    baseline = timings[L1BackendKind.CANN_ACLNN]
    assert baseline == spine._measure_independent(plan).value[rank]
    assert any(timing > baseline for timing in timings.values())

    binding = replace(plan.hardware_env.primitive_binding, dispatch_envelope=EMPTY_SLOT)
    neutral = replace(plan, hardware_env=replace(plan.hardware_env, primitive_binding=binding))
    assert len({span(variant, neutral) for variant in variants.values()}) == 1


def test_broadcast_tensor_and_collective_aliases_are_disjoint():
    registry = AbiSignatureRegistry(all_registry_templates())
    tensor = resolve_captured_signature(registry, op_type="BroadcastTo", name=None)
    collective = resolve_captured_signature(registry, op_type="HcclBroadcast", name=None)
    assert tensor is not None and collective is not None
    copy = classify_event(name="BroadcastTo", op_type="BroadcastTo", core="AI_VECTOR_CORE")
    comm = classify_event(name="HcclBroadcast", op_type="HcclBroadcast", core="COMMUNICATION")
    assert (copy.block, copy.is_comm) == ("Copy_Layout", False)
    assert (comm.block, comm.is_comm) == ("Comm", True)
    assert classify_cann_op("BroadcastTo").family == "Copy_Layout"
    assert classify_observed_kernel_signature("BroadcastTo", "") == ("elementwise", None)
    assert classify_observed_kernel_signature("HcclBroadcast", "") == ("collective", "broadcast")
    assert tensor.ecosystem == "cann_aclnn" and collective.ecosystem == "hccl"
    assert resolve_captured_signature(registry, op_type=None, name="BroadcastTo") == tensor
    assert resolve_captured_signature(registry, op_type=None, name="HcclBroadcast") == collective


@pytest.mark.parametrize(("sku", "arch", "level"), [(_A3, "a3", 3), (_A5, "a5", 1)])
def test_mc2_adapter_and_profile_match_composition(sku, arch, level):
    case = sdk.compose_case("deepseek-v3.2", sku, options={
        "tp": 2, "ep": 2, "enable_fused_mc2": level, "quant": "bf16", "admission_mode": _PROBE,
    })
    effective, _, dispositions = profiles.resolve_fused_mc2_and_mso(
        arch=arch, model=case.model, parallel=case.runtime.parallel,
        requested_fused_mc2=Slot.of(level), requested_mso=False,
    )
    assert effective == level
    assert ("enable_fused_mc2", "accepted", f"arch={arch}:level={level}") in dispositions
    adapter = VllmAscendStackAdapter()
    resolved = adapter.resolve_options(
        case.model, case.machine, case.runtime.parallel, role="colocated", track="shipping",
        requested_options={"enable_fused_mc2": level}, field_origins={"enable_fused_mc2": "caller"},
    )
    assert dict(resolved.effective_mechanisms)["enable_fused_mc2"] == effective


def test_kv_trace_c8_and_context_parallel_couplings():
    release = StackReleasePin.ASCEND_V0340RC1.value
    nightly = StackReleasePin.ASCEND_NIGHTLY.value
    assert kv_trace_supported(release) and not kv_trace_supported(nightly)
    adapter = VllmAscendStackAdapter()
    assert "kv_trace" in adapter.capability_catalog(release).shipped_knobs
    assert "kv_trace" not in adapter.capability_catalog(nightly).shipped_knobs
    gqa = sdk.compose_case("qwen3-8b", _A3, options={**_EAGER, "kv_cache_dtype": "int8"})
    mla = sdk.compose_case("deepseek-v3", _A3, options={**_EAGER, "tp": 2, "dcp": 2})
    sfa = sdk.compose_case("deepseek-v3.2", _A3, options={**_EAGER, "tp": 2, "dcp": 2})
    assert profiles.gqa_c8_quantization(gqa.model, "int8", explicit=True)
    assert not profiles.gqa_c8_quantization(mla.model, "int8", explicit=True)
    assert mla.runtime.parallel.cp == sfa.runtime.parallel.cp == 2
    with pytest.raises(ModelingError, match="dcp_requires_mla_or_sfa_sparse"):
        sdk.compose_case("qwen3-8b", _A3, options={**_EAGER, "tp": 2, "dcp": 2})

    def resolve(case, parallel, *, role="colocated", **requested):
        return adapter.resolve_options(
            case.model, case.machine, parallel, role=role, track="shipping",
            requested_options=requested, field_origins={},
        )

    dcp = ParallelSpec(tp=2, cp=Slot.of(2))
    with pytest.raises(ModelingError, match="dcp_requires_mla_or_sfa_sparse"):
        resolve(gqa, dcp)
    resolve(mla, dcp)
    resolve(sfa, dcp)

    kv_trace = {"kv_trace": {"enabled": True}}
    traced = resolve(gqa, gqa.runtime.parallel, stack_revision=release, additional_config=kv_trace)
    assert dict(dict(traced.effective_mechanisms)["kv_trace"])["enabled"] is True
    with pytest.raises(ModelingError, match="kv_trace_unsupported_release"):
        resolve(gqa, gqa.runtime.parallel, stack_revision=nightly, additional_config=kv_trace)
    with pytest.raises(ModelingError, match="C8 KV cache quantization on GQA"):
        resolve(gqa, gqa.runtime.parallel, role="pd_decode", kv_cache_dtype="int8", kv_cache_dtype_explicit=True)
    resolve(mla, mla.runtime.parallel, role="pd_decode", kv_cache_dtype="int8", kv_cache_dtype_explicit=True)
    with pytest.raises(ModelingError, match="C8 KV cache quantization on GQA"):
        sdk.compose_case("qwen3-8b", _A3, options={**_EAGER, "kv_cache_dtype": "int8", "deployment_mode": "pd_decode"})
