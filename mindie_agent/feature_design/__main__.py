# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""JSON filter for structural design, catalog inspection and Lean replay."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .api import (
    calibration_workorders,
    catalog,
    emit_lean_certificate,
    solve,
    solve_envelope,
    verify_with_lean,
    workorders_markdown,
)
from .domain import mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="request JSON (default stdin)")
    parser.add_argument("--output", type=Path, help="report JSON (default stdout)")
    parser.add_argument("--catalog", action="store_true", help="export framework control records")
    parser.add_argument("--certificate", type=Path, help="write a standalone Lean 4.14 source")
    parser.add_argument(
        "--envelope", action="store_true", help="use empirical SKU quantiles on a point request"
    )
    parser.add_argument(
        "--workorders", type=Path, help="write L0 workorders and the SKU inventory in JSON"
    )
    parser.add_argument(
        "--workorders-md", type=Path, help="write the L0 calibration table in Markdown"
    )
    parser.add_argument("--verify", action="store_true", help="check the generated theorem in Lean")
    parser.add_argument("--lean-timeout", type=int, help="time limit in seconds for --verify")
    args = parser.parse_args()
    if args.lean_timeout is not None and (not args.verify or args.lean_timeout <= 0):
        parser.error("--lean-timeout requires --verify and a positive number of seconds")
    try:
        if args.catalog:
            if (
                args.input
                or args.verify
                or args.certificate
                or args.envelope
                or args.workorders
                or args.workorders_md
            ):
                parser.error("catalog export takes no request or proof options")
            result: object = [asdict(x) for x in catalog()]
        else:
            payload = (
                json.loads(args.input.read_text(encoding="utf-8"))
                if args.input
                else json.load(sys.stdin)
            )
            request = mapping(payload, "request")
            emit_orders = args.workorders is not None or args.workorders_md is not None
            report = solve_envelope(request) if args.envelope or emit_orders else solve(request)
            if emit_orders:
                sku = str(mapping(report["hardware"], "hardware")["sku"])
                orders = calibration_workorders([report], inventory_skus=[sku])
                if args.workorders:
                    args.workorders.write_text(
                        json.dumps(orders, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                if args.workorders_md:
                    args.workorders_md.write_text(workorders_markdown(orders), encoding="utf-8")
            if args.certificate:
                args.certificate.write_text(emit_lean_certificate(report), encoding="utf-8")
            if args.verify:
                verdict = (
                    verify_with_lean(report)
                    if args.lean_timeout is None
                    else verify_with_lean(report, timeout=args.lean_timeout)
                )
                print(verdict, file=sys.stderr)
            result = report
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except TimeoutError:
        raise
    except (ValueError, KeyError, IndexError, OSError, RuntimeError) as exc:
        print(f"feature-design: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
