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

"""Audit Stage-E certification evidence against the official shipping inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    CertificationStatus,
    is_archived_a2_sku,
    is_supported_effective_quant_class,
    is_valid_nonzero_sha256,
)
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger


def audit_tracks(path: Path | None = None) -> dict[str, object]:
    ledger = load_five_tuple_ledger(path)
    pin_labels = {f"{pin.value}+{cann}" for pin, cann in STAGE_E_OFFICIAL_TRACK_PINS.items()}
    findings: list[dict[str, object]] = []
    certified = 0
    for index, entry in enumerate(ledger.entries):
        problems = []
        if entry.stack_pin_and_cann not in pin_labels:
            problems.append("unofficial_stack_pin_or_cann")
        if entry.status == CertificationStatus.CERTIFIED:
            certified += 1
            if is_archived_a2_sku(entry.hw_sku):
                problems.append("archived_a2_certified")
            elif entry.hw_sku not in STAGE_E_ACTIVE_SKUS:
                problems.append("inactive_sku_certified")
            if not is_supported_effective_quant_class(entry.effective_quant_class):
                problems.append("unsupported_quant_certified")
            if not is_valid_nonzero_sha256(entry.model_checkpoint_fingerprint):
                problems.append("invalid_checkpoint_fingerprint")
        if problems:
            findings.append({"entry": index, "family": entry.family, "problems": problems})
    return {
        "ok": not findings, "payload_sha256": ledger.ledger_sha256, "entries": len(ledger.entries),
        "certified": certified, "official_tracks": sorted(pin_labels), "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit_tracks(args.ledger)
    except TimeoutError as exc:
        report = {"ok": False, "error": str(exc)}
    except (OSError, ValueError) as exc:
        report = {"ok": False, "error": str(exc)}
    if args.json or not report["ok"]:
        print(json.dumps(report, indent=2))
    else:
        print(f"STAGE_E_TRACK_AUDIT=PASS entries={report['entries']} certified={report['certified']}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
