# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile declared calibration geometry without consuming observed performance."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from mindie_agent.contracts.wire import ONE_LAYER_PROBE_SUMMARY_SCHEMA
from mindie_agent.sim.calibration.bundle import (
    STANDARD_CALIBRATION_FAMILIES,
    CalibrationBundleInfo,
)
from mindie_agent.sim.calibration.parity import ParityPair, parity_statistics
from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    compile_logical_step,
    evaluate_compiled_step,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import canonical_json_value, canonical_sha256
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.json_wire import JsonTree, plain_json_value, project_json
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.spec import DecodeRequest, PrefillRequest, WorkloadSpec

from .case_bridge import (
    CalibrationHoldout,
    CalibrationIngress,
    CalibrationModel,
    CalibrationOverlay,
    CaseDocument,
    calibration_spec,
    decode_calibration,
    decode_parity_summary,
)


def one_layer_probe_plan(
    model: CalibrationModel, *, sku: str, stack: str, batch_size: int, input_len: int, output_len: int,
) -> dict[str, JsonTree]:
    """Seal Prefill and first Decode plans without running Engine or exporting any estimated times."""
    scenario = resolve_scenario(calibration_spec(
        model, sku, WorkloadSpec(prompt_tokens=input_len, output_tokens=output_len, concurrency=batch_size),
        stack=stack, layers=1, parallel=ParallelSpec(),
    ))
    cases: list[JsonTree] = []
    for request in (PrefillRequest(bs=batch_size, prompt_len=input_len), DecodeRequest(bs=batch_size, ctx=input_len)):
        step = resolve_step(scenario, request)
        compiled = compile_logical_step(step)
        plan = compiled.physical_plan
        cases.append({
            "case_id": f"{step.phase}-{step.resolved_digest}", "phase": step.phase, "scope": "model",
            "batch_size": batch_size, "sequences": batch_size, "input_len": input_len, "output_len": output_len,
            "layers": 1, "tokens": input_len if step.phase == "prefill" else 1,
            "context": 0 if step.phase == "prefill" else input_len, "graph_id": plan.logical_graph_sha256,
            "node_count": sum(len(nodes) for _, nodes in compiled.build_result.nodes_by_rank),
            "kernel_count": sum(len(kernels) for _, kernels in plan.kernels_by_rank),
            "physical_plan_sha256": plan.physical_plan_sha256, "resolved_digest": step.resolved_digest,
        })
    return {
        "schema": ONE_LAYER_PROBE_SUMMARY_SCHEMA, "plan_id": canonical_sha256(cases), "timing_free": True,
        "model": scenario.model_spec.name, "layers": 1, "sku": scenario.hardware.sku,
        "stack": stack, "spec_digest": scenario.spec_digest, "cases": cases,
    }


def _holdout_step(holdout: CalibrationHoldout) -> FrontendCompiledStep:
    step = resolve_step(resolve_scenario(holdout.spec), holdout.request)
    return compile_logical_step(step, scope=holdout.scope)


def _replay_fitted(compiled: FrontendCompiledStep, table: PrimitiveTable) -> EvaluatedOriginReceipt:
    """Change only the primitive binding, preserving the admitted kernel plan and its exact occurrences."""
    built = compiled.build_result
    if table.sku != built.deployment.contract.hardware.sku:
        raise ValueError("calibration_holdout_table_sku_mismatch")
    spine = CanonicalOriginSpine.from_deployment(built.deployment, table)
    environment = spine.resolve_environment(built.request, scenario=built.deployment.contract)
    return spine.evaluate(replace(compiled.physical_plan, hardware_env=environment.hardware), built.request.scope)


def _comparison(
    pair: ParityPair, baseline: EvaluatedOriginReceipt, calibrated: EvaluatedOriginReceipt,
    overlay: CalibrationOverlay,
) -> dict[str, JsonTree]:
    before = {kernel.occurrence_key: kernel for kernel in baseline.kernels}
    after = {kernel.occurrence_key: kernel for kernel in calibrated.kernels}
    if (before.keys() != after.keys() or len(before) != len(baseline.kernels) or len(after) != len(calibrated.kernels)
            or any(before[k].family != after[k].family for k in before)):
        raise ValueError("calibration_holdout_kernel_identity_mismatch")
    changed = sorted({before[k].family for k in before if before[k].duration_ns != after[k].duration_ns})
    prior = dict(baseline.hardware_env.primitive_binding.bands)
    # Fitting a fabric tier does not mean a single-die holdout consumed it.
    fabric_tiers = {kernel.fabric_tier for kernel in after.values() if kernel.link_bytes > 0}
    applied = {
        key.removesuffix(".p50"): value for key, value in calibrated.hardware_env.primitive_binding.bands
        if changed and key.endswith(".p50") and key.removesuffix(".p50") in overlay.fitted_metrics
        and (key not in prior or prior[key] != value)
        and (not key.startswith("P18_hccl_collective_band.") or key.split(".")[1] in fabric_tiers)
    }
    before_ms = baseline.summary.step_span_us / 1000
    after_ms = calibrated.summary.step_span_us / 1000
    measured_ms = pair.observed_us / 1000
    return {
        "observation_sha256": pair.observation_sha256, "scope": baseline.scope,
        "baseline_receipt_sha256": baseline.receipt_sha256, "calibrated_receipt_sha256": calibrated.receipt_sha256,
        "bundle_sha256": overlay.digest, "measured_device_elapsed_ms": measured_ms,
        "baseline_device_elapsed_ms": before_ms, "calibrated_device_elapsed_ms": after_ms,
        "baseline_signed_residual_ms": before_ms - measured_ms, "calibrated_signed_residual_ms": after_ms - measured_ms,
        "changed_kernel_families": changed, "applied_metrics": applied,
    }


def reconcile_calibration(
    bundle: CalibrationBundleInfo, *, model: CalibrationModel | None,
    observations: Sequence[CaseDocument],
) -> dict[str, JsonTree]:
    """Grade only measured device spans with independently replayable geometry."""
    return _reconcile(decode_calibration(bundle, model, observations))


def _optional_metric(value: Slot[float]) -> float | None:
    return value.value if value.present else None


def _reconcile(ingress: CalibrationIngress) -> dict[str, JsonTree]:
    from mindie_agent.sim.primitives import load_primitives

    sku = ingress.sku
    baseline_table = load_primitives(sku)
    warnings = list(ingress.warnings)
    holdouts: list[ParityPair] = []
    scopes: set[str] = set()
    comparisons: list[JsonTree] = []
    receipts: dict[str, JsonTree] = {}
    for holdout in ingress.holdouts:
        compiled = _holdout_step(holdout)
        baseline = evaluate_compiled_step(compiled).evaluated_origin.value
        pair = ParityPair(
            holdout.observed_us, baseline.summary.step_span_us, holdout.observation_sha256,
            baseline.receipt_sha256, holdout.locator,
        )
        holdouts.append(pair)
        scopes.add(baseline.scope)
        if ingress.overlay.present:
            overlay = ingress.overlay.value
            calibrated = _replay_fitted(compiled, overlay.table)
            comparisons.append(_comparison(pair, baseline, calibrated, overlay))
            for result in (baseline, calibrated):
                receipts[result.receipt_sha256] = {
                    "canonical_receipt": plain_json_value(canonical_json_value(result)),
                    "summary": plain_json_value(project_json(result.summary)),
                }
    family_parity = {name: parity_statistics(pairs) for name, pairs in ingress.families}
    regressions: list[JsonTree] = []
    for family, stats in family_parity.items():
        summary = decode_parity_summary(stats)
        if summary.regression:
            regressions.append({
                "family": family, "mape_pct": summary.mape_pct.value, "signed_bias_pct": summary.signed_bias_pct.value,
                "max_abs_diff_us": summary.max_abs_diff_us.value,
            })
    samples = [pair for _, pairs in ingress.families for pair in pairs] + holdouts
    overall = decode_parity_summary(parity_statistics(samples))
    covered = sorted(family_parity) if family_parity else sorted(scopes)
    phase = "phase_b_sim_aligned" if samples else "phase_a_empirical"
    if not samples:
        warnings.append("sim_alignment_zero_matched_samples")
    return {
        "schema": "mindie-sim.calibration-reconciliation/1", "sku": sku, "phase": phase, "bundle_tier": phase,
        "provenance": "user-calibrated-sim-aligned" if samples else "user-calibrated-empirical",
        "baseline_table_sha256": baseline_table.envelope_sha256, "bundle_sha256": (
            ingress.bundle_sha256.value if ingress.bundle_sha256.present else None
        ),
        "holdout_receipts": receipts, "warnings": warnings,
        "sim_alignment": {
            "present": bool(samples), "phase": phase, "baseline_id": f"sim-builtin:{sku}",
            "sample_count": len(samples), "overall_mape_pct": _optional_metric(overall.mape_pct),
            "overall_p90_ape_pct": _optional_metric(overall.p90_ape_pct),
            "overall_bias_pct": _optional_metric(overall.signed_bias_pct),
            "covered_families": covered,
            "baseline_fallback_families": [fam for fam in STANDARD_CALIBRATION_FAMILIES if fam not in covered],
            "family_parity": family_parity,
            "regression_flags": regressions,
            "subgraph_parity": parity_statistics(holdouts) if ingress.observations_declared else None,
            "holdout_comparisons": comparisons,
        },
    }
