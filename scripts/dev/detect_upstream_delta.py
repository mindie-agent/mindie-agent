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

"""Compare local upstream metadata with the Stage-E shipping inventory."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_CANONICAL_QUANT_CLASSES,
    STAGE_E_OFFICIAL_TRACK_PINS,
    StackReleasePin,
    is_supported_effective_quant_class,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    decode_json_object,
    normalize_json_object,
    plain_json_object,
)

_REVISION = re.compile(r"(?:[0-9a-f]{7,40}|[0-9a-f]{64})")


def _checkout_revision(checkout: Path) -> str:
    result = run_owned(ProcessSpec(("git", "rev-parse", "--verify", "HEAD"), Deadline.from_timeout(5), cwd=checkout))
    if result.timed_out:
        raise TimeoutError("upstream checkout HEAD lookup timed out")
    if result.exit_code != 0 or result.stdout_truncated:
        raise ValueError("upstream checkout HEAD could not be resolved")
    return result.stdout.decode("ascii").strip()


def detect_upstream_delta(metadata: JsonObject) -> dict[str, object]:
    """Compare the declared track, revision, CANN, hardware and quantization."""
    pin_value = metadata["stack_pin"]
    revision = metadata["revision"]
    if not isinstance(pin_value, str) or not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ValueError("expected stack_pin and a lowercase hexadecimal revision")
    pin = StackReleasePin(pin_value)
    if pin not in STAGE_E_OFFICIAL_TRACK_PINS:
        raise ValueError(f"no official shipping track for {pin}")
    expected_revision = pin.value.rsplit("@", 1)[1]
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    hardware = metadata["hardware_sku"]
    quant = metadata["quant_class"]
    reported_cann = metadata["cann_version"]
    if not all(isinstance(value, str) and value.strip() for value in (hardware, quant, reported_cann)):
        raise ValueError("cann_version, hardware_sku and quant_class must be non-empty strings")
    checks = (
        ("revision", revision, expected_revision, revision.startswith(expected_revision)),
        ("cann_version", reported_cann, cann, reported_cann == cann),
        ("hardware_sku", hardware, sorted(STAGE_E_ACTIVE_SKUS), hardware in STAGE_E_ACTIVE_SKUS),
        ("quant_class", quant, sorted(STAGE_E_CANONICAL_QUANT_CLASSES), is_supported_effective_quant_class(quant)),
    )
    deltas = [
        {"field": field, "observed": actual, "expected": expected}
        for field, actual, expected, matches in checks if not matches
    ]
    return {"ok": not deltas, "stack_pin": pin.value, "metadata": plain_json_object(metadata), "deltas": deltas}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Pin metadata JSON or a local Git checkout")
    parser.add_argument("--pin", choices=STAGE_E_OFFICIAL_TRACK_PINS)
    parser.add_argument("--cann")
    parser.add_argument("--hardware")
    parser.add_argument("--quant")
    parser.add_argument("--json", action="store_true", help="Print the full report")
    parser.add_argument("--out", type=Path, help="Write the JSON report")
    args = parser.parse_args(argv)
    try:
        if args.manifest.is_dir():
            revision = _checkout_revision(args.manifest)
            inferred = next((pin for pin in STAGE_E_OFFICIAL_TRACK_PINS
                             if revision.startswith(pin.value.rsplit("@", 1)[1])), None)
            metadata = normalize_json_object({
                "stack_pin": args.pin or inferred, "revision": revision, "cann_version": args.cann,
                "hardware_sku": args.hardware, "quant_class": args.quant,
            })
        else:
            if any(value is not None for value in (args.pin, args.cann, args.hardware, args.quant)):
                raise ValueError("checkout options require a directory as --manifest")
            metadata = decode_json_object(args.manifest.read_text(encoding="utf-8"))
        report = detect_upstream_delta(metadata)
    except TimeoutError as exc:
        report = {"ok": False, "error": str(exc)}
    except (OSError, ValueError, KeyError) as exc:
        report = {"ok": False, "error": str(exc)}
    rendered = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
    if args.json or args.out is None:
        print(rendered, end="")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
