# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reject composite and per-operator payloads in bundled silicon primitive data."""

import json
import re
from collections.abc import Iterator
from pathlib import Path

_DIRECTORY = Path(__file__).resolve().parents[2] / "mindie_agent/sim/_data/primitives"
_SCHEMA = "mindie-l0-primitives/1"
_FORBIDDEN = re.compile(
    r"^(?:gemm_e2e|small_m_|l5_composite|aclnn|aclop)|"
    r"(?:^|_)(?:lookup_table|per_op_lut|operator_scales|mc2_contention|attainment_ratios_vs_ascendc_l0)$|"
    r"^bf16_llm_.*_curve$",
    re.IGNORECASE,
)


def _forbidden_keys(value: object, path: str) -> Iterator[str]:
    match value:
        case dict():
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if _FORBIDDEN.search(key):
                    yield f"{child_path}: forbidden operator or composite key"
                yield from _forbidden_keys(child, child_path)
        case list():
            for index, child in enumerate(value):
                yield from _forbidden_keys(child, f"{path}[{index}]")


def audit(directory: Path = _DIRECTORY) -> list[str]:
    findings = []
    files = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))}
    manifest = files.get("manifest.json", {})
    tables = manifest.get("tables", {})
    if not tables or set(files) != {"manifest.json", *(entry["file"] for entry in tables.values())}:
        findings.append("manifest.json: primitive table file set mismatch")
    for name, doc in files.items():
        if doc.get("schema_version") != _SCHEMA:
            findings.append(f"{name}: expected {_SCHEMA}")
        elif name != "manifest.json":
            ids = sorted(key.split("_", 1)[0] for key in doc.get("primitives", {}))
            if ids != [f"P{i:02d}" for i in range(1, 21)]:
                findings.append(f"{name}: expected P01 through P20")
            clock = doc.get("provenance", {}).get("silicon_fingerprint", {}).get("calibration_clock_mhz")
            if type(clock) is not int or clock <= 0:
                findings.append(f"{name}: calibration_clock_mhz must be a positive integer")
        findings.extend(_forbidden_keys(doc, name))
    return findings


def main() -> int:
    findings = audit()
    print(f"PRIMITIVES_PURITY_VERDICT={'FAIL' if findings else 'PASS'} findings={len(findings)}")
    for finding in findings:
        print(finding)
    return bool(findings)


if __name__ == "__main__":
    raise SystemExit(main())
