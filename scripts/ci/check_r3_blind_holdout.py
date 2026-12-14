# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify a named, disjoint silicon holdout for the offline R3 gate.

The manifest uses schema mindie-sim.r3-holdout/1 and contains manifest_id,
fit_capture_uris and splits (R3-A and R3-B). Each split contains cases with
reconciliation reports. R3-B cases also declare die_count and may declare
routing_pair/routing (balanced or skew2x) for matched straggler evidence.
Current reports publish physical_plan_sha256 and the matched rank count for
CSV-derived stragglers. Earlier reports used plan_sha256.
"""

import argparse
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.reconciliation import P90, percentile
from mindie_agent.profiler.reconcile.law5_and_waterfall import grade_accuracy
from mindie_agent.sim.reconciliation.campaign_integrity import capture_digest, require_disjoint

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_REPORT_SEALS = ("receipt_sha256", "hardware_env_sha256")
_PLAN_SEAL_FIELDS = ("physical_plan_sha256", "plan_sha256")
_OBSERVED_DVFS_MODES = ("timestamped", "pmu_saturated_envelope")
_R3_B_DIE_COUNT = 8


def _valid_seal(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _case_failures(case, *, split):
    report = case["report"]
    uri = report["capture_uri"]
    if report["schema_version"] != "mindie-sim.reconciliation-report/2" or capture_digest(uri) != report["capture_sha256"]:
        yield "invalid reconciliation report identity"
    for field in _REPORT_SEALS:
        if not _valid_seal(report.get(field)):
            yield f"missing or invalid {field} seal"
    plan_seals = [report[field] for field in _PLAN_SEAL_FIELDS if field in report]
    if not plan_seals or not all(map(_valid_seal, plan_seals)):
        yield "missing or invalid physical_plan_sha256 seal (plan_sha256 seal alias)"
    elif len({seal.lower() for seal in plan_seals}) != 1:
        yield "conflicting physical_plan_sha256 and plan_sha256 seals"
    dvfs = report.get("dvfs")
    if not isinstance(dvfs, dict) or dvfs.get("dvfs_estimation_mode") not in _OBSERVED_DVFS_MODES:
        yield "missing observed DVFS evidence"
    if report.get("waterfall") is None:
        yield "missing observed-clock waterfall"
    else:
        waterfall = report["waterfall"]
        if (type(waterfall["waterfall_residual_ns"]) is not int or abs(waterfall["waterfall_residual_ns"]) > 100
                or type(waterfall["integer_conservation_ns"]) is not int or waterfall["integer_conservation_ns"] != 0
                or waterfall["flags"]):
            yield "waterfall conservation or cancellation gate failed"
    if report["disjoint_from_fit_lineage"] is not True:
        yield "reconciliation reported fit_evaluation_lineage_overlap"
    host = report["layer4_host_bubble"]
    driver_wait = host.get("suspected_driver_wait_bias")
    if type(driver_wait) is not bool:
        yield "L4 missing driver wait evidence"
    elif driver_wait:
        yield "L4 driver_wait_bias_detected"
    if split == "R3-A":
        driver = report.get("driver_version")
        if not isinstance(driver, str) or not driver.strip() or driver.strip().lower() == "unknown":
            yield "L4 missing A3 driver identity"
        if not report["layer1_ops"] or not report["layer2_regions"] or not report["layer3_comms"]:
            yield "R3-A requires L1, L2 and L3 evidence"
        regions = report["layer2_regions"]
        if regions and all("layer_index" in region for region in regions) and not any(
                type(region["layer_index"]) is int and region["layer_index"] >= 0 for region in regions):
            yield "L2 missing transformer model-region evidence"
        for op in report["layer1_ops"]:
            if op["l_star_floor_breach"]:
                yield f"L1 l_star_floor_breach {op['pred_aclnn_symbol']}"
        for region in report["layer2_regions"]:
            if not abs(region["pred_share_pct"] - region["obs_share_pct"]) <= 5:
                yield f"L2 region_share_mismatch {region['region_id']}"
        for comm in report["layer3_comms"]:
            if comm["wire_bytes_ratio"] != 1:
                yield f"L3 collective_wire_bytes_mismatch {comm['collective_kind']}"
    elif case["die_count"] != _R3_B_DIE_COUNT:
        yield "L3 expected an eight-die A5 capture"


def _speedup_passes(host):
    predicted, observed = (host[f"{kind}_eager_over_aclgraph_speedup"] for kind in ("pred", "obs"))
    return (predicted is not None and observed is not None and math.isfinite(predicted)
            and math.isfinite(observed) and observed > 0 and predicted > 0
            and (predicted > 1) == (observed > 1) and abs(predicted / observed - 1) <= 0.2)


def _a5_pair_failures(cases):
    paired = [case["report"]["layer4_host_bubble"] for case in cases
              if case["report"]["layer4_host_bubble"]["obs_eager_over_aclgraph_speedup"] is not None]
    if not paired or not all(map(_speedup_passes, paired)):
        yield "R3-B L4 missing paired speedup evidence or ACLGraph speedup outside 20%"
    pairs = {}
    for case in cases:
        if pair := case.get("routing_pair"):
            arms = pairs.setdefault(pair, {})
            routing = case["routing"]
            if routing in arms:
                yield f"R3-B L3 duplicate routing arm {pair}/{routing}"
            values = []
            for row in case["report"]["layer3_comms"]:
                ratio = row["rank_straggler_ratio"]
                if ratio is None:
                    continue
                if (type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 1
                        or row.get("group_size", _R3_B_DIE_COUNT) != _R3_B_DIE_COUNT
                        or row.get("rank_straggler_rank_count", _R3_B_DIE_COUNT) != _R3_B_DIE_COUNT):
                    yield f"R3-B L3 invalid eight-rank straggler evidence for {pair}/{routing}"
                else:
                    values.append(ratio)
            arms[routing] = max(values, default=math.nan)
    if not pairs:
        yield "R3-B L3 missing paired straggler evidence"
    for pair, arms in pairs.items():
        if arms.keys() != {"balanced", "skew2x"} or not 1 <= arms["balanced"] < arms["skew2x"] < math.inf:
            yield f"R3-B L3 expected skew2x over balanced for {pair}"


def holdout_failures(manifest):
    if manifest["schema_version"] != "mindie-sim.r3-holdout/1" or not manifest["manifest_id"].strip():
        raise ValueError("invalid R3 manifest schema")
    if manifest.get("non_release_fixture"):
        yield "non_release_fixture cannot qualify as R3 release evidence"
    splits = manifest["splits"]
    if splits.keys() != {"R3-A", "R3-B"} or not manifest["fit_capture_uris"]:
        raise ValueError("R3-A, R3-B and nonempty fit lineage are required")
    evaluation = [case["report"]["capture_uri"] for cases in splits.values() for case in cases]
    require_disjoint(manifest["fit_capture_uris"], evaluation)
    if len(set(map(capture_digest, evaluation))) != len(evaluation):
        raise ValueError("duplicate evaluation capture digest")
    used_digests = set(map(capture_digest, evaluation))
    fit_digests = set(map(capture_digest, manifest["fit_capture_uris"]))
    for split, skus in (("R3-A", {"Ascend910_9362", "Ascend910_9382"}),
                        ("R3-B", {"Ascend950DT_9581", "Ascend950DT_9582"})):
        cases = splits[split]
        observed_skus = {case["report"]["sku_id"] for case in cases}
        if not observed_skus or not observed_skus <= skus or (split == "R3-A" and observed_skus != skus):
            yield f"{split} incomplete or invalid SKU coverage"
        errors, timings = [], []
        for case in cases:
            report = case["report"]
            yield from (f"{split} {report['capture_uri']} {failure}" for failure in _case_failures(case, split=split))
            supporting = report.get("supporting_capture_sha256s", ())
            if not isinstance(supporting, (list, tuple)) or not all(map(_valid_seal, supporting)):
                yield f"{split} {report['capture_uri']} invalid supporting capture seal"
            else:
                digests = {seal.lower() for seal in supporting}
                if digests & fit_digests:
                    yield f"{split} {report['capture_uri']} supporting capture fit_evaluation_lineage_overlap"
                if digests & used_digests or len(digests) != len(supporting):
                    yield f"{split} {report['capture_uri']} duplicate evaluation capture digest"
                used_digests.update(digests)
            host = report["layer4_host_bubble"]
            predicted, observed = host["pred_step_span_us"], host["obs_wall_span_us"]
            if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in (predicted, observed)):
                yield f"{split} {report['capture_uri']} L4 invalid step evidence"
                continue
            error = abs((predicted - observed) / observed) * 100
            errors.append(error)
            timings.append((predicted, observed))
            reported_ape = report.get("overall_step_ape_pct")
            if type(reported_ape) not in (int, float) or not math.isfinite(reported_ape):
                yield f"{split} {report['capture_uri']} L4 missing or invalid overall_step_ape_pct"
            elif not math.isclose(error, reported_ape, abs_tol=1e-9):
                yield f"{split} {report['capture_uri']} L4 inconsistent step APE"
        verdict = grade_accuracy("tier3_blind_ood_12pct", timings, ranking=timings)
        if not verdict.passed:
            mape = verdict.measured_mape_pct
            tau = verdict.kendall_tau
            mape_text = f"{mape:.3f}%" if mape is not None else "unobserved"
            tau_text = f"{tau:.3f}" if tau is not None else "unobserved"
            yield (f"{split} Tier-3 step MAPE {mape_text} (limit {verdict.threshold_pct}%)"
                   f" or Kendall tau-b {tau_text} (minimum 0.80) failed")
        if split == "R3-A" and errors:
            p90 = percentile(errors, P90)
            if p90 > 25:
                yield f"R3-A L4 step P90 {p90:.3f}% exceeds 25%"
        if split == "R3-B":
            yield from _a5_pair_failures(cases)


def negative_boundary_failures():
    from mindie_agent.sim.api import compose_case
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.schema.step import StepRequest

    for sku in ("Ascend910_9392", "Ascend950PR_9579", "Ascend950PR_958b", "Ascend950DT_9582"):
        case = compose_case("qwen3-32b", sku, options={"layers": 1, "prompt_tokens": 128, "output_tokens": 2})
        request = StepRequest("decode", context=128, scope="model")
        spine = CanonicalOriginSpine(case)
        environment = spine.resolve_environment(request)
        default = environment.hardware.primitive_binding
        if sku.startswith("Ascend950PR") and (default.sku_id != sku or default.dispatch_envelope.present
                or any(key.startswith("P05_l2_residency_reuse.ws_sweep_bytes_per_s.") or
                       (key.startswith(("P05_", "P15_")) and key.endswith(".p50")) for key, _ in default.bands)):
            yield f"R3-C {sku} unexpected calibrated P05/P15 data in default binding"
        hw = resolve_hardware_env(case.machine, mode="disabled", runtime_env=environment.hardware.runtime_env)
        binding = hw.primitive_binding
        if (binding.mode != "disabled" or binding.bands or binding.gather_cold_surface
                or binding.strided_cold_surface or hw.dispatch_envelope.present):
            yield f"R3-C {sku} unexpected primitive binding {binding.mode}"
        invocation = spine.resolve_invocation(request, environment=replace(environment, hardware=hw))
        plan = spine.compile_physical_plan(invocation.program, invocation)
        receipt = spine.evaluate(plan, "model")
        if (not receipt.kernels or not 0 <= receipt.summary.l_star_step_us <= receipt.summary.step_span_us + 1e-6
                or any(not 0 <= k.l_star_us <= k.duration_us + 1e-6 for k in receipt.kernels)):
            yield f"R3-C {sku} physical lower-bound violation"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Sanitized R3-A/B reconciliation manifest")
    args = parser.parse_args(argv)
    try:
        failures = list(holdout_failures(json.loads(args.manifest.read_bytes())))
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        failures = [f"manifest error: {exc}"]
    if not failures:
        failures.extend(negative_boundary_failures())
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print(f"R3 {'FAIL' if failures else 'PASS'} ({len(failures)} findings)")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
