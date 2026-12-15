#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Plan the smallest structural probe for a Stage-E certification target."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.diagnostic import DiagnosticGapItem, OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
    is_supported_effective_quant_class,
)
from mindie_agent.sim.catalog.model_validation import validate_plane1_executable_model
from mindie_agent.sim.ir.logical_graph import ParallelTopology
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    decode_json_object,
    encode_json,
    project_json,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.stack_contracts import (
    compute_model_checkpoint_fingerprint,
    evaluate_five_tuple_admission,
    load_five_tuple_ledger,
)


def _read_diagnostic(path: Path) -> OnboardingGapLedger:
    document = decode_json_object(path.read_text(encoding="utf-8"))
    if ("provenance_tier" in document and document["provenance_tier"] != ProvenanceTier.DIAGNOSTIC_UNSEALED
            or "production_prediction" in document and document["production_prediction"] is not False):
        raise ValueError("gap report requires unsealed diagnostic provenance")
    gaps = []
    for raw in wire_array(document["gaps"], "invalid_onboarding_gaps"):
        row = wire_mapping(raw, "invalid_onboarding_gap")
        match row:
            case {"category": str(category), "target": str(target), "detail": str(detail)}:
                blocking = True
                if "blocking" in row:
                    blocking = row["blocking"]
                if type(blocking) is not bool:
                    raise ValueError("gap blocking field must be boolean")
                gaps.append(DiagnosticGapItem(category, target, detail, blocking))
            case _:
                raise ValueError("gap category, target and detail must be strings")
    match document:
        case {"model_id": str(model), "hw_sku": str(sku), "runtime_stack": str(stack), "summary": str(summary)}:
            return OnboardingGapLedger(model, sku, stack, tuple(gaps), summary)
        case _:
            raise ValueError("gap report requires model_id, hw_sku, runtime_stack and summary")


def _single_die_topology(layers: int) -> str:
    topology = ParallelTopology(1, 1, 1, 1, False, pp_layer_partition=(layers,), rank_table=((0,),))
    return encode_json(project_json(topology))


def solve_minimal_dummy_delta(
    model: str | OnboardingGapLedger,
    hardware: str,
    quant: str,
    *,
    pin: StackReleasePin = StackReleasePin.ASCEND_V0340RC1,
) -> dict[str, object]:
    """Keep the native model identity and derive the smallest evidence starting point."""
    diagnostic = model if isinstance(model, OnboardingGapLedger) else None
    if diagnostic is not None:
        if hardware != diagnostic.hw_sku:
            raise ValueError("diagnostic hardware does not match the requested SKU")
        if diagnostic.runtime_stack not in ("vllm-ascend", pin.value):
            raise ValueError("diagnostic runtime stack does not match the requested pin")
    if hardware not in STAGE_E_ACTIVE_SKUS or not is_supported_effective_quant_class(quant):
        raise ValueError("certification planning requires an active SKU and canonical quant class")
    cannpin = f"{pin.value}+{STAGE_E_OFFICIAL_TRACK_PINS[pin]}"
    spec = load_model(diagnostic.model_id if diagnostic is not None else model)
    fingerprint = compute_model_checkpoint_fingerprint(spec)
    ledger = load_five_tuple_ledger()
    scopes = tuple(
        row.scope for row in ledger.entries
        if row.family == spec.name and row.model_checkpoint_fingerprint == fingerprint
        and row.effective_quant_class == quant and row.hw_sku == hardware
        and row.stack_pin_and_cann == cannpin and row.scope is not None
    )
    # Target the native checkpoint scope. The one-layer probe is the starting measurement.
    scope = min(scopes, key=lambda row: row.verified_layers) if scopes else CertificationScope(
        _single_die_topology(spec.layers), "decode", "eager", (), spec.layers, (1, 1), (128, 128), (1, 1),
    )
    key = FiveTupleKey(spec.name, fingerprint, quant, hardware, cannpin, scope)
    decision = evaluate_five_tuple_admission(
        key, ledger=ledger, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    blockers = [item.detail for item in diagnostic.gaps if item.blocking] if diagnostic is not None else []
    try:
        validate_plane1_executable_model(spec, effective_quant_class=quant)
    except ModelingError as exc:
        blockers.append(str(exc))
    probe_scope = scope if scopes else replace(scope, parallel_topology=_single_die_topology(1), verified_layers=1)
    return {
        "ok": True, "status": decision.status.value, "reason": decision.reason, "target": key.canonical_dict(),
        "ledger_sha256": ledger.ledger_sha256, "native_layers": spec.layers,
        "probe_layers": probe_scope.verified_layers, "probe_scope": probe_scope.canonical_dict(),
        "uncaptured_layers": max(0, scope.verified_layers - probe_scope.verified_layers),
        "topology": probe_scope.parallel_topology, "production_prediction": False, "blocking_gaps": blockers,
        "diagnostic": asdict(diagnostic) if diagnostic is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Catalog model ID or local HF config")
    source.add_argument("--gap-report", type=Path, help="JSON OnboardingGapLedger")
    parser.add_argument("--hardware")
    parser.add_argument("--quant", required=True)
    parser.add_argument("--pin", type=StackReleasePin, choices=STAGE_E_OFFICIAL_TRACK_PINS,
                        default=StackReleasePin.ASCEND_V0340RC1)
    parser.add_argument("--json", action="store_true", help="Print the full plan")
    args = parser.parse_args(argv)
    try:
        diagnostic = _read_diagnostic(args.gap_report) if args.gap_report is not None else None
        hardware = args.hardware or (diagnostic.hw_sku if diagnostic is not None else None)
        if hardware is None:
            raise ValueError("--hardware is required with --model")
        report = solve_minimal_dummy_delta(diagnostic if diagnostic is not None else args.model,
                                           hardware, args.quant, pin=args.pin)
    except TimeoutError as exc:
        report = {"ok": False, "error": str(exc)}
    except (OSError, KeyError, TypeError, ValueError, ModelingError) as exc:
        report = {"ok": False, "error": str(exc)}
    if args.json or not report["ok"]:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['status']} {report['reason']}. Probe {report['probe_layers']} layer(s) on {report['topology']}.")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
