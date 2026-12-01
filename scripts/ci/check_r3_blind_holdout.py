# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify sanitized four-layer reconciliation reports for the offline R3 gate.

The optional manifest uses schema mindie-sim.r3-holdout/1 and contains
fit_capture_uris and splits (R3-A and R3-B). Each split contains cases with
reconciliation reports. R3-B cases also declare die_count and may declare
routing_pair/routing (balanced or skew2x) for matched straggler evidence.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.sim.api import compose_case
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.step import StepRequest

_CAPTURE_URI = re.compile(r"capture://[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*/([a-f0-9]{64})")


def capture_digest(uri: str) -> str:
    match = _CAPTURE_URI.fullmatch(uri)
    if match is None:
        raise ValueError(f"invalid sanitized capture URI {uri!r}")
    return match[1]


def require_disjoint(fit_capture_uris, eval_capture_uris) -> None:
    overlap = {capture_digest(uri) for uri in fit_capture_uris} & {capture_digest(uri) for uri in eval_capture_uris}
    if overlap:
        raise ValueError(f"fit_evaluation_lineage_overlap: {', '.join(sorted(overlap))}")


def _case_failures(case, *, split):
    report = case["report"]
    uri = report["capture_uri"]
    if report["schema_version"] != "mindie-sim.reconciliation-report/2" or capture_digest(uri) != report["capture_sha256"]:
        yield "invalid reconciliation report identity"
    if report["disjoint_from_fit_lineage"] is not True:
        yield "reconciliation reported fit_evaluation_lineage_overlap"
    host = report["layer4_host_bubble"]
    if host["suspected_driver_wait_bias"]:
        yield "L4 driver_wait_bias_detected"
    if split == "R3-A":
        if report["driver_version"] != "26.2.rc1":
            yield "L4 expected A3 driver 26.2.rc1"
        for op in report["layer1_ops"]:
            if op["l_star_floor_breach"]:
                yield f"L1 l_star_floor_breach {op['pred_aclnn_symbol']}"
        for region in report["layer2_regions"]:
            if not abs(region["pred_share_pct"] - region["obs_share_pct"]) <= 5:
                yield f"L2 region_share_mismatch {region['region_id']}"
        for comm in report["layer3_comms"]:
            if comm["wire_bytes_ratio"] != 1:
                yield f"L3 collective_wire_bytes_mismatch {comm['collective_kind']}"
    elif case["die_count"] != 8:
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
            values = [row["rank_straggler_ratio"] for row in case["report"]["layer3_comms"]
                      if row["rank_straggler_ratio"] is not None]
            arms[routing] = max(values, default=math.nan)
    if not pairs:
        yield "R3-B L3 missing paired straggler evidence"
    for pair, arms in pairs.items():
        if arms.keys() != {"balanced", "skew2x"} or not 1 <= arms["balanced"] < arms["skew2x"] < math.inf:
            yield f"R3-B L3 expected skew2x over balanced for {pair}"


def holdout_failures(manifest):
    if manifest["schema_version"] != "mindie-sim.r3-holdout/1":
        raise ValueError("invalid R3 manifest schema")
    splits = manifest["splits"]
    if splits.keys() != {"R3-A", "R3-B"} or not manifest["fit_capture_uris"]:
        raise ValueError("R3-A, R3-B and nonempty fit lineage are required")
    evaluation = [case["report"]["capture_uri"] for cases in splits.values() for case in cases]
    require_disjoint(manifest["fit_capture_uris"], evaluation)
    if len(set(map(capture_digest, evaluation))) != len(evaluation):
        raise ValueError("duplicate evaluation capture digest")
    for split, skus in (("R3-A", {"Ascend910_9362", "Ascend910_9382"}),
                        ("R3-B", {"Ascend950DT_9581", "Ascend950DT_9582"})):
        cases = splits[split]
        observed_skus = {case["report"]["sku_id"] for case in cases}
        if not observed_skus or not observed_skus <= skus or (split == "R3-A" and observed_skus != skus):
            yield f"{split} incomplete or invalid SKU coverage"
        errors = []
        for case in cases:
            report = case["report"]
            yield from (f"{split} {report['capture_uri']} {failure}" for failure in _case_failures(case, split=split))
            error = report["overall_step_ape_pct"]
            if error is None or not math.isfinite(error) or error < 0:
                yield f"{split} {report['capture_uri']} L4 invalid step APE"
            else:
                errors.append(error)
        if errors and mean(errors) > 15:
            yield f"{split} L4 step MAPE {mean(errors):.3f}% exceeds 15%"
        if split == "R3-A" and errors:
            p90 = sorted(errors)[math.ceil(len(errors) * 0.9) - 1]
            if p90 > 25:
                yield f"R3-A L4 step P90 {p90:.3f}% exceeds 25%"
        if split == "R3-B":
            yield from _a5_pair_failures(cases)


def negative_boundary_failures():
    for sku, mode in (("Ascend910_9392", None), ("Ascend950PR_9579", "disabled"),
                      ("Ascend950PR_958b", "disabled"),
                      ("Ascend950DT_9582", "disabled")):
        case = compose_case("qwen3-32b", sku, options={"layers": 1, "prompt_tokens": 128, "output_tokens": 2})
        request = StepRequest("decode", context=128, scope="model")
        spine = CanonicalOriginSpine(case)
        environment = spine.resolve_environment(request)
        default = environment.hardware.primitive_binding
        if sku.startswith("Ascend950PR") and (default.sku_id != sku or default.dispatch_envelope is not None
                or any(key.startswith("P05_l2_residency_reuse.ws_sweep_bytes_per_s.") or
                       (key.startswith(("P05_", "P15_")) and key.endswith(".p50")) for key, _ in default.bands)):
            yield f"R3-C {sku} unexpected calibrated P05/P15 data in default binding"
        hw = resolve_hardware_env(case.machine, mode=mode, runtime_env=environment.hardware.runtime_env)
        binding = hw.primitive_binding
        if (binding.mode != "disabled" or binding.bands or binding.gather_cold_surface
                or binding.strided_cold_surface or hw.dispatch_envelope is not None):
            yield f"R3-C {sku} unexpected primitive binding {binding.mode}"
        graph = spine.build_logical_graph(request, environment)
        plan = spine.compile_physical_plan(graph, hw)
        receipt = spine.evaluate(plan, "model")
        if (not receipt.kernels or not 0 <= receipt.summary.l_star_step_us <= receipt.summary.step_span_us + 1e-6
                or any(not 0 <= k.l_star_us <= k.duration_us + 1e-6 for k in receipt.kernels)):
            yield f"R3-C {sku} physical lower-bound violation"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Sanitized R3-A/B reconciliation manifest")
    args = parser.parse_args(argv)
    failures = list(negative_boundary_failures())
    if args.manifest is not None:
        try:
            failures.extend(holdout_failures(json.loads(args.manifest.read_bytes())))
        except TimeoutError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append(f"manifest error: {exc}")
    else:
        print("R3-A/B: no silicon manifest supplied; accuracy unverified")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print(f"R3 {'FAIL' if failures else 'PASS'} ({'A/B/C' if args.manifest else 'C'}, {len(failures)} findings)")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
