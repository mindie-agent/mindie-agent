# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for capture Case selection and memory source classification."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.agent import predict
from mindie_agent.sim.agent.case_bridge import case_and_request_to_resolved_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.provenance import (
    OpaqueProvenance,
    export_provenance_records,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import (
    bridge_scenario_to_contracts,
    bridge_step_to_runtime,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import RuntimeAdmissionPolicy
from mindie_agent.sim.schema.runtime_evidence import (
    ProfileReplicaAssignmentEntry,
    ProfilerProvenance,
    ProfileStepEntry,
    ProfileStepGeometrySpec,
    ProfileStepSequenceEntry,
)
from mindie_agent.sim.schema.step import ProfileStepEvidence, StepRequest, resolve_step_request
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    PrefillRequest,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.profiler_evidence import decode_profiler_evidence

_SCENARIOS: dict[int, ResolvedScenario] = {}


@dataclass(frozen=True, slots=True)
class _StepReceipt:
    span_ms: float
    request: StepRequest


def evaluate_step(case, request: StepRequest) -> _StepReceipt:
    from mindie_agent.sim.hub.spine import _stage_e_mode

    scenario = _SCENARIOS.get(id(case))
    if scenario is not None:
        seqs = (
            sum(request.sequences)
            if isinstance(request.sequences, tuple)
            else max(1, int(request.sequences))
        )
        wl_req = (
            PrefillRequest(bs=seqs, prompt_len=max(1, int(request.tokens)))
            if request.phase == "prefill"
            else DecodeRequest(bs=seqs, ctx=max(1, int(request.context)))
        )
        resolved_step = resolve_step(scenario, wl_req)
    else:
        resolved_step = case_and_request_to_resolved_step(case, request)
    bridge = bridge_step_to_runtime(resolved_step)
    _stage_e_mode(case, request.admission_mode, bridge.scenario_contract.stack_id)
    CanonicalOriginSpine(case).resolve_environment(
        request,
        scenario=bridge.scenario_contract,
        quant_plan=bridge.quant_plan,
        lowering=bridge.lowering_plan,
    )
    pred = predict(resolved_step, mode="step")
    return _StepReceipt(span_ms=pred.span_ms, request=request)


def _decode_exported_case(payload: dict, model_ref: str):
    machine = payload["machine"]
    runtime = payload["runtime"]
    par = runtime.get("parallel") or {}
    reqs = (payload.get("workload") or {}).get("requests") or []
    prompt_t = int(reqs[0].get("prompt_tokens", 19)) if reqs else 19
    output_t = int(reqs[0].get("output_tokens", 2)) if reqs else 2
    spec = SimulationSpec(
        model=model_ref,
        hardware=HardwareTarget(sku=machine["sku"], num_devices=max(1, int(machine.get("num_devices", 1)))),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(
            prompt_tokens=prompt_t,
            output_tokens=output_t,
            concurrency=max(1, len(reqs)),
            max_num_seqs=int(runtime.get("max_num_seqs", 4)),
            max_num_batched_tokens=int(runtime.get("max_num_batched_tokens", 128)),
            max_model_len=int(runtime.get("max_model_len", 128)),
            block_size=int(runtime.get("kv_block_size", 16)),
            chunked_prefill=bool(runtime.get("enable_chunked_prefill", False)),
        ),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    case, *_ = bridge_scenario_to_contracts(scenario)
    adm_raw = runtime.get("admission") or {}
    meta_raw = runtime.get("metadata") or {}
    admission = RuntimeAdmissionPolicy(
        stage_e_admission_mode=str(
            adm_raw.get("stage_e_admission_mode")
            or SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value
        ),
        production_prediction=bool(adm_raw.get("production_prediction", True)),
        diagnostic_mode=bool(adm_raw.get("diagnostic_mode", False)),
        diagnostic_gaps=tuple(adm_raw.get("diagnostic_gaps") or ()),
    )
    step_raw = meta_raw.get("profile_step") or {}
    step_geom = EMPTY_SLOT
    if step_raw:
        q_raw = step_raw.get("query_tokens", 1)
        c_raw = step_raw.get("context_tokens", 0)
        q_tuple = tuple(int(v) for v in q_raw) if isinstance(q_raw, list) else (int(q_raw),)
        c_tuple = tuple(int(v) for v in c_raw) if isinstance(c_raw, list) else (int(c_raw),)
        seq_raw = step_raw.get("sequences") or ()
        if isinstance(seq_raw, list) and seq_raw:
            seq_entries = tuple(
                ProfileStepSequenceEntry(
                    request_id=str(item.get("request_id", f"req_{idx}"))
                    if isinstance(item, dict)
                    else str(item),
                )
                for idx, item in enumerate(seq_raw)
            )
        else:
            seq_entries = tuple(
                ProfileStepSequenceEntry(request_id=f"req_{idx}")
                for idx in range(max(1, len(reqs)))
            )
        rep_raw = step_raw.get("replica_assignment")
        if isinstance(rep_raw, dict) and rep_raw:
            rep_entries = tuple(
                ProfileReplicaAssignmentEntry(request_id=str(k), replica=int(v))
                for k, v in rep_raw.items()
            )
        else:
            rep_entries = tuple(
                ProfileReplicaAssignmentEntry(request_id=entry.request_id, replica=0)
                for entry in seq_entries
            )
        step_geom = Slot.of(
            ProfileStepGeometrySpec(
                steps=(
                    ProfileStepEntry(
                        step_id=str(step_raw.get("step_id", "")),
                        selection_basis=str(step_raw.get("selection_basis", "")),
                        scenario=str(step_raw.get("scenario", "")),
                        phase=str(step_raw.get("phase", "")),
                        scope=str(step_raw.get("scope", "model")),
                        query_tokens=q_tuple,
                        context_tokens=c_tuple,
                        sequences=seq_entries,
                        replica_assignment=rep_entries,
                    ),
                ),
            )
        )
    prov = ProfilerProvenance(
        source_kind="capture",
        profile_step=OpaqueProvenance.from_pairs(
            tuple((k, str(v)) for k, v in step_raw.items() if isinstance(v, (str, int, float, bool)))
        ),
        profile_step_geometry=step_geom,
    )
    _ = par
    raw_name = str((payload.get("model") or {}).get("name") or "")
    model_name = "qwen3-4b" if not raw_name or raw_name.endswith(".json") else raw_name
    result = replace(
        case,
        model=replace(case.model, name=model_name),
        runtime=replace(
            case.runtime,
            admission=admission,
            profiler_provenance=Slot.of(prov),
        ),
    )
    _SCENARIOS[id(result)] = replace(scenario, model_spec=replace(scenario.model_spec, name=model_name))
    return result

_WAVE_DENSE = "a5_w14_qwen3_4b_real_tp1_bs1_full_decode"
_WAVE_PREFILL = "a5_w14_qwen3_30b_a3b_moe_bf16_tp1_prefill2048"
_WAVE_VLM = "a5_w14_qwen35_35b_a3b_bf16_vlm_tp1_bs4_vit336"
_WAVE_A3 = "a3_52_w14_qwen3_8b_real_tp2_bs1_full_decode"
_C8 = "a5_950dt_e2e_w4_qwen3_32b_w8a8c8_dp1_tp4_aclgraph_c8_scales_retry"
_MLA = "a5_950dt_e2e_dsv32_16l_fp8_dp1_tp8_ep8_forced_lb_aclgraph_mtp_spec3"
_A3_CROSS_SKU = "a3_9382_qwen3_32b_w8a8_cross_sku_anchor"


@pytest.fixture
def archive() -> Path:
    root = os.environ.get("PASS3_CORPUS")
    if not root:
        pytest.skip("set PASS3_CORPUS to verify the original capture archives")
    return Path(root)


def _export(source: Path, output: Path, *args: str) -> dict:
    assert main(["profiler", "export-sim-case", str(source), "-o", str(output), *args]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload) == {"machine", "model", "workload", "runtime", "slo"}
    return payload


def _provenance_entry(provenance: OpaqueProvenance, label: str) -> str:
    return next((entry.text for entry in export_provenance_records(provenance) if entry.label == label), "")


def _typed_step_evidence(case) -> ProfileStepEvidence:
    admission = case.runtime.admission
    production = admission.production_prediction is not False and not admission.diagnostic_mode
    prov = case.runtime.profiler_provenance
    if not prov.present or not prov.value.profile_step_geometry.present:
        return ProfileStepEvidence(production=production, diagnostic_gaps=admission.diagnostic_gaps)
    step_wire = prov.value.profile_step_geometry.value.to_wire_dict()
    basis = _provenance_entry(prov.value.profile_step, "selection_basis")
    scenario = _provenance_entry(prov.value.profile_step, "scenario")
    if "steps" not in step_wire:
        if basis:
            step_wire["selection_basis"] = basis
        if scenario:
            step_wire["scenario"] = scenario
    return ProfileStepEvidence(
        production=production,
        diagnostic_gaps=admission.diagnostic_gaps,
        geometry=Slot.of(step_wire),
    )


@pytest.mark.archive_integration
@pytest.mark.parametrize(
    ("name", "sku", "requests", "prompt", "output", "phase", "ffn", "tp"),
    (
        (_WAVE_DENSE, "Ascend950DT_9582", 1, 120, 12, "decode", "dense", 1),
        (_WAVE_PREFILL, "Ascend950DT_9582", 2, 1812, 1, "prefill", "moe", 1),
        (_WAVE_VLM, "Ascend950DT_9582", 4, 119, 16, "decode", "moe", 1),
        (_WAVE_A3, "Ascend910_9362", 1, 244, 20, "decode", "dense", 2),
    ),
)
def test_wave_archive_cli_export(archive, tmp_path, name, sku, requests, prompt, output, phase, ffn, tp):
    root = archive / "wave14" / name
    source = json.loads((root / "capture_meta.json").read_text(encoding="utf-8"))
    recorded = source["profiled_requests"]
    content = _export(root, tmp_path / "case.json", "--diagnostic")
    workload = content["workload"]["requests"]
    assert [(r["prompt_tokens"], r["output_tokens"]) for r in workload] == [(prompt, output)] * requests
    case = parse_case(content)
    assert case.machine.sku == sku
    assert case.model.ffn == ffn
    assert case.runtime.parallel.tp == tp
    assert case.runtime.parallel.dp == case.runtime.parallel.ep == 1
    assert case.runtime.profiler_provenance.present
    prov = case.runtime.profiler_provenance.value
    assert int(_provenance_entry(prov.observed_profile, "kernel_occurrences")) > 0
    assert ast.literal_eval(_provenance_entry(prov.observed_profile, "top_operators"))
    metrics = ast.literal_eval(_provenance_entry(prov.observed_profile, "request_metrics"))
    assert metrics["ttft_samples"] == len(recorded)
    assert metrics["ttft_p50_ms"] == median(row["ttft_ms"] for row in recorded)
    assert metrics["tpot_samples"] == (len(recorded) if output > 1 else 0)
    assert case.runtime.admission.production_prediction is False
    assert case.runtime.kv_block_size == 128
    evidence = _typed_step_evidence(case)
    with pytest.raises(ModelingError, match="profile_step_nonproduction_case"):
        resolve_step_request(case, evidence=evidence)
    selected = resolve_step_request(case, allow_diagnostic=True, evidence=evidence)
    assert selected.selection_basis == "declared_scenario"
    assert selected.request.phase == phase
    assert selected.request.sequences == requests
    assert selected.request.context == (prompt if phase == "decode" else 0)
    assert selected.request.tokens == (1 if phase == "decode" else prompt)
    assert len(selected.request.requests) == requests
    if name == _WAVE_VLM:
        assert prov.profile_step_geometry.present
        step_entry = prov.profile_step_geometry.value.steps[0]
        assert step_entry.image_size == Slot.of((224,))
        assert case.model.vision is not None
        assert {"text_config", "vision_config"} <= {
            entry.label for entry in export_provenance_records(prov.capture_model_config)
        }
        assert all(view.media_encoded for view in selected.request.requests)
        prefill_wire = {
            **replace(step_entry, phase="prefill").to_wire_dict(),
            "selection_basis": "declared_scenario",
        }
        media_evidence = ProfileStepEvidence(production=True, geometry=Slot.of(prefill_wire))
        with pytest.raises(ModelingError, match="processor_evidence_required"):
            resolve_step_request(case, evidence=media_evidence)


@pytest.mark.archive_integration
def test_flat_rank_number_and_case_metadata(archive, tmp_path):
    capture = archive / "wave14" / _WAVE_A3
    direct = capture / "kernel_details_rank1.csv"
    result = _export(direct, tmp_path / "rank.json", "--diagnostic", "--rank", "1")
    parsed = parse_case(result)
    assert parsed.runtime.profiler_provenance.present
    prov = parsed.runtime.profiler_provenance.value
    assert _provenance_entry(prov.observed_profile, "rank_id") == "rank1"
    assert prov.profile_step_geometry.present
    assert prov.profile_step_geometry.value.steps[0].context_tokens == (244,)
    target = tmp_path / "wrong.json"
    assert main(["profiler", "export-sim-case", str(direct), "--diagnostic",
                 "--rank", "99", "-o", str(target)]) == 2
    assert not target.exists()


@pytest.mark.archive_integration
def test_pass_one_c8_capture(archive, tmp_path):
    capture = archive / "csvs" / _C8
    result = _export(capture, tmp_path / "c8.json", "--diagnostic")
    case = parse_case(result)
    assert case.runtime.profiler_provenance.present
    prov = case.runtime.profiler_provenance.value
    assert ast.literal_eval(_provenance_entry(prov.bridge_summary, "system"))["quantization"] == "w8a8c8"
    assert prov.quantization_initialization == "dummy_c8_scales"
    assert case.model.kv_dtype == "int8"
    assert case.runtime.parallel.tp == 4
    selection = resolve_step_request(case, allow_diagnostic=True, evidence=_typed_step_evidence(case))
    assert [view.context for view in selection.request.requests] == [478, 701, 617, 505]
    assert [row.output_tokens for row in case.workload.requests] == [40] * 4


@pytest.mark.archive_integration
def test_pass_one_mla_and_speculative_layout(archive, tmp_path):
    result = _export(archive / "csvs" / _MLA, tmp_path / "mla.json", "--diagnostic")
    case = parse_case(result)
    assert case.runtime.profiler_provenance.present
    prov = case.runtime.profiler_provenance.value
    assert case.model.attention == "mla"
    assert case.model.ffn == "moe"
    assert (case.runtime.parallel.dp, case.runtime.parallel.tp, case.runtime.parallel.ep) == (1, 8, 8)
    assert ast.literal_eval(_provenance_entry(prov.bridge_summary, "system"))["spec_method"] == "deepseek_mtp"
    assert case.runtime.speculative_input.spec_method == case.runtime.speculative_input.draft_mode == "mtp"
    assert case.runtime.speculative_input.num_speculative_tokens == 3
    selection = resolve_step_request(case, allow_diagnostic=True, evidence=_typed_step_evidence(case))
    assert evaluate_step(case, selection.request).span_ms > 0


@pytest.mark.archive_integration
def test_pass_one_selected_subcapture_preserves_sku_and_sp(archive, tmp_path):
    root = archive / "csvs" / _A3_CROSS_SKU
    source = root / "kernel_details_dp1_tp2_sp_aclgraph.csv"
    result = _export(source, tmp_path / "sp.json", "--diagnostic")
    case = parse_case(result)
    assert case.machine.sku == "Ascend910_9382"
    assert case.runtime.profiler_provenance.present
    assert ast.literal_eval(_provenance_entry(case.runtime.profiler_provenance.value.bridge_summary, "parallel"))["sp"] is True


@pytest.fixture
def production_case(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "run_meta.json").write_text(json.dumps({
        "hardware": "Ascend910_9382", "model_name": "qwen3-4b", "quant": "bf16",
        "graph_mode": "eager",
        "parallel": dict.fromkeys(("tp", "dp", "ep", "pp", "dcp", "pcp"), 1),
        "workload": dict(batch_size=2, prompt_tokens=19, output_tokens=2, prefix_len=0, phase="decode"),
        "runtime": dict(max_num_seqs=4, max_num_batched_tokens=128, max_model_len=128,
                        kv_block_size=16, enable_chunked_prefill=False),
    }), encoding="utf-8")
    (capture / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 256,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "intermediate_size": 512, "vocab_size": 512, "head_dim": 64, "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    return _decode_exported_case(_export(capture, tmp_path / "production.json"), str(capture))


def test_decoded_case_reaches_simulator_sdk(production_case):
    selected = resolve_step_request(production_case, evidence=_typed_step_evidence(production_case))
    assert selected.production_prediction
    assert production_case.machine.sku == "Ascend910_9382"
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    assert production_case.runtime.admission.stage_e_admission_mode == mode.value
    with pytest.raises(ModelingError, match="stage_e_certified_request_conflicts_with_probe_case"):
        evaluate_step(production_case, selected.request)
    receipt = evaluate_step(production_case, replace(selected.request, admission_mode=mode))
    assert receipt.span_ms > 0
    assert receipt.request.phase == "decode"
    assert receipt.request.context == 19
    assert receipt.request.sequences == 2


@pytest.mark.parametrize(("gaps", "message"), [
    (None, ""),
    ("runtime.kv_block_size", "runtime.kv_block_size"),
])
def test_diagnostic_step_reports_missing_or_scalar_gaps(production_case, gaps, message):
    admission = RuntimeAdmissionPolicy(
        diagnostic_mode=True,
        diagnostic_gaps=() if gaps is None else (gaps,),
    )
    case = replace(production_case, runtime=replace(production_case.runtime, admission=admission))
    with pytest.raises(ModelingError) as error:
        resolve_step_request(case, evidence=_typed_step_evidence(case))
    assert str(error.value) == "profile_step_nonproduction_case:" + message


def test_saved_observed_step_selection_is_explicit_and_preserves_chunk(production_case):
    first = {
        "step_id": "3", "phase": "prefill", "selection_basis": "observed_window",
        "scope": "model", "chunk_id": 2, "query_tokens": [7, 9], "context_tokens": [2, 5],
        "sequences": [{"request_id": "a", "samples": False}, {"request_id": "b", "samples": True}],
        "replica_assignment": {"a": 0, "b": 0},
    }
    other = {**first, "step_id": "4"}
    steps_payload = {"steps": [first, other]}
    step_geom = decode_profiler_evidence({"multi_step": True, "steps": [first, other]})
    assert step_geom.multi_step and len(step_geom.steps) == 2
    evidence = ProfileStepEvidence(production=True, geometry=Slot.of(steps_payload))
    with pytest.raises(ModelingError, match="--step-id"):
        resolve_step_request(production_case, evidence=evidence)
    with pytest.raises(ModelingError, match="unknown_step_id"):
        resolve_step_request(production_case, step_id=Slot.of("99"), evidence=evidence)
    selection = resolve_step_request(production_case, step_id=Slot.of("3"), evidence=evidence)
    assert selection.selection_basis == "observed_window"
    assert selection.step_id == Slot.of("3")
    assert selection.request.chunk_id == 2
    assert [(v.q_len, v.context, v.samples) for v in selection.request.requests] == [(7, 2, False), (9, 5, True)]


def test_decoder_preserves_explicit_replica_assignment(production_case):
    parallel = production_case.runtime.parallel
    deployment = replace(parallel, cp=Slot.of(parallel.cp), dp=2)
    case = replace(production_case, runtime=replace(production_case.runtime, parallel=deployment))
    step = {
        "phase": "decode", "selection_basis": "observed_window", "scope": "model",
        "query_tokens": 1, "context_tokens": [19, 28, 35],
        "sequences": [{"request_id": rid} for rid in ("a", "b", "c")],
        "replica_assignment": {"a": 0, "b": 1, "c": 0},
    }
    step_geom = decode_profiler_evidence({"steps": [{**step, "query_tokens": [1]}]})
    assert dict(step_geom.steps[0].replica_assignment) == {
        "a": 0, "b": 1, "c": 0,
    }
    selection = resolve_step_request(case, evidence=ProfileStepEvidence(production=True, geometry=Slot.of(step)))
    assert selection.request.sequences == (2, 1)
    assert [(rank, [(v.request_id, v.context) for v in views])
            for rank, views in selection.request.requests_by_replica] == [(0, [("a", 19), ("c", 35)]), (1, [("b", 28)])]


def test_hand_authored_case_requires_geometry(production_case):
    case = replace(
        production_case,
        runtime=replace(production_case.runtime, profiler_provenance=EMPTY_SLOT),
    )
    evidence = _typed_step_evidence(case)
    with pytest.raises(ModelingError, match="step_geometry_required"):
        resolve_step_request(case, evidence=evidence)
    with pytest.raises(ModelingError, match="requires_all_geometry"):
        resolve_step_request(case, phase=Slot.of("decode"), evidence=evidence)
    resolved = resolve_step_request(
        case, phase=Slot.of("prefill"), tokens=Slot.of(8), context=Slot.of(3),
        sequences=Slot.of(2), evidence=evidence,
    )
    assert resolved.request.context == 3
