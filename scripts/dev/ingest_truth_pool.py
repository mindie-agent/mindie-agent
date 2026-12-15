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

"""Ingest scoped truth-pool receipts into a separately published sealed ledger."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    ARCHIVED_A2_SKUS,
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    CertificationScope,
    CertificationStatus,
    FiveTupleKey,
    is_archived_a2_sku,
    is_supported_effective_quant_class,
    is_valid_nonzero_sha256,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    decode_json_object,
    normalize_json_object,
    plain_json_object,
    wire_array,
)
from mindie_agent.sim.schema.stack_admission import (
    FiveTupleLedgerEntry,
    SealedFiveTupleLedger,
    _decode_five_tuple_entry,
    _sha256_payload,
    load_five_tuple_ledger,
)

_PACKAGED_LEDGER = Path(__file__).resolve().parents[2] / "mindie_agent/sim/_data/certification/five_tuple_ledger.json"


def _receipt_key(entry: FiveTupleLedgerEntry) -> FiveTupleKey:
    if entry.hw_sku in ARCHIVED_A2_SKUS or is_archived_a2_sku(entry.hw_sku):
        raise ValueError("archived A2 receipts cannot be promoted to CERTIFIED")
    if entry.hw_sku not in STAGE_E_ACTIVE_SKUS:
        raise ValueError(f"receipt SKU is outside the active inventory: {entry.hw_sku}")
    if not is_supported_effective_quant_class(entry.effective_quant_class):
        raise ValueError(f"unsupported receipt quant class: {entry.effective_quant_class}")
    if entry.stack_pin_and_cann not in {f"{pin.value}+{cann}" for pin, cann in STAGE_E_OFFICIAL_TRACK_PINS.items()}:
        raise ValueError(f"receipt pin is outside the official shipping tracks: {entry.stack_pin_and_cann}")
    if not is_valid_nonzero_sha256(entry.model_checkpoint_fingerprint):
        raise ValueError("receipt checkpoint fingerprint must be a non-zero SHA-256 digest")
    if entry.status != CertificationStatus.CERTIFIED or not isinstance(entry.scope, CertificationScope):
        raise ValueError("truth-pool ingestion requires a scoped CERTIFIED receipt")
    return FiveTupleKey(
        entry.family, entry.model_checkpoint_fingerprint, entry.effective_quant_class,
        entry.hw_sku, entry.stack_pin_and_cann, entry.scope,
    )


def ingest_truth_pool(receipt: JsonObject, ledger: SealedFiveTupleLedger) -> JsonObject:
    """Apply new receipts by exact certification key using the canonical evidence validator."""
    raw_entries = wire_array(receipt["entries"], "invalid_truth_pool_entries") if "entries" in receipt else (receipt,)
    if not raw_entries:
        raise ValueError("truth pool contains no receipts")
    indexed = {(entry._identity(), entry.scope): entry for entry in ledger.entries}
    for raw in raw_entries:
        entry = _decode_five_tuple_entry(raw)
        key = _receipt_key(entry)
        identity = (key.family, key.model_checkpoint_fingerprint, key.effective_quant_class,
                    key.hw_sku, key.stack_pin_and_cann)
        index = identity, key.scope
        previous = indexed.get(index)
        if previous is not None and previous.status == CertificationStatus.CERTIFIED and previous != entry:
            raise ValueError(f"conflicting certification evidence for {key.key_sha256()}")
        indexed[index] = entry
    document = normalize_json_object({
        "schema": ledger.schema, "ledger_version": ledger.ledger_version,
        "entries": [asdict(entry) for entry in indexed.values()],
    })
    document["payload_sha256"] = _sha256_payload(document)
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--ledger", type=Path, help="Input sealed ledger. Defaults to the packaged ledger.")
    parser.add_argument("--out", type=Path, help="Write the updated ledger to a separate path")
    parser.add_argument("--json", action="store_true", help="Print the updated ledger")
    args = parser.parse_args(argv)
    try:
        source = args.ledger if args.ledger is not None else _PACKAGED_LEDGER
        if args.out is not None and args.out.resolve() in (source.resolve(), _PACKAGED_LEDGER):
            raise ValueError("--out must differ from the source ledger")
        receipt = decode_json_object(args.receipt.read_text(encoding="utf-8"))
        document = ingest_truth_pool(receipt, load_five_tuple_ledger(args.ledger))
        rendered = json.dumps(plain_json_object(document), indent=2, allow_nan=False) + "\n"
        if args.out is not None:
            atomic_write_text(args.out, rendered)
    except TimeoutError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    if args.json or args.out is None:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
