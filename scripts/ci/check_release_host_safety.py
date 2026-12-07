# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check simulator process ownership and verify the signed release receipt.

The release coordinator signs the exact receipt bytes with OpenSSH ssh-keygen
using namespace mindie-b4-release. The receipt is a JSON object with schema
mindie-sim.b4-release-receipt/1, commit_sha, r3_manifest_sha256, and a gates
object mapping each release gate to "pass". The receipt schema defines the
gate keys. The allowed signers use the principal mindie-b4-release.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "mindie_agent/sim"
HOST_TESTS = "tests/gates/test_release_host_safety.py"
R3_MANIFEST = ROOT / "tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json"
RECEIPT_NAMESPACE = "mindie-b4-release"
RECEIPT_SCHEMA = "mindie-sim.b4-release-receipt/1"
GATES = frozenset(f"B4-{number:02d}" for number in range(1, 14))
EXECUTOR = "ProcessPoolExecutor"


def bare_executor_lines(tree: ast.AST) -> set[int]:
    """Catch direct and aliased imports, qualified references, and literal getattr lookups."""
    lines = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.alias) and node.name == EXECUTOR
            or isinstance(node, ast.Name) and node.id == EXECUTOR
            or isinstance(node, ast.Attribute) and node.attr == EXECUTOR
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant) and node.args[1].value == EXECUTOR
            )
        ):
            lines.add(node.lineno)
    return lines


def static_findings(sim_root: Path = SIM) -> list[str]:
    paths = sorted(sim_root.rglob("*.py"))
    owner = sim_root / "sweep/mapreduce.py"
    if owner not in paths:
        raise ValueError("missing sim/sweep/mapreduce.py")
    findings = []
    for path in paths:
        if path == owner:
            continue
        relative = path.relative_to(sim_root)
        tree = ast.parse(path.read_bytes(), filename=str(path))
        findings.extend(f"{relative}:{line}: bare {EXECUTOR}" for line in sorted(bare_executor_lines(tree)))
    return findings


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate receipt field: {key}")
        result[key] = value
    return result


def verify_release_receipt(
    receipt: bytes, signature: bytes, allowed_signers: str, *, commit_sha: str, manifest: Path,
) -> None:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    if not receipt or not signature or not allowed_signers.strip():
        raise ValueError("Release receipt, detached signature, and trusted allowed signers are required")
    if re.fullmatch(r"[0-9a-f]{40}", commit_sha) is None:
        raise ValueError("expected a full release commit SHA")
    with TemporaryDirectory(prefix="mindie-b4-signature-") as directory:
        signers_path = Path(directory, "allowed_signers")
        signature_path = Path(directory, "receipt.sig")
        signers_path.write_text(allowed_signers.rstrip() + "\n", encoding="utf-8")
        signature_path.write_bytes(signature)
        outcome = run_owned(ProcessSpec(
            argv=("ssh-keygen", "-Y", "verify", "-f", str(signers_path), "-I", RECEIPT_NAMESPACE,
                  "-n", RECEIPT_NAMESPACE, "-s", str(signature_path)),
            deadline=Deadline.from_timeout(10), stdin_bytes=receipt,
        ))
    if outcome.exit_code != 0 or outcome.timed_out or outcome.output_errors:
        raise ValueError("Release receipt signature verification failed")

    document = json.loads(receipt, object_pairs_hook=_unique_object)
    if not isinstance(document, dict) or document.get("schema") != RECEIPT_SCHEMA:
        raise ValueError("invalid release receipt schema")
    if document.get("commit_sha") != commit_sha:
        raise ValueError("Release receipt commit SHA mismatch")
    if document.get("gates") != dict.fromkeys(GATES, "pass"):
        raise ValueError("Release receipt must record a pass for every gate")
    if document.get("r3_manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Release receipt R3 manifest digest mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-only", action="store_true", help="run the AST guard alone")
    mode.add_argument("--verify-release-receipt", metavar="COMMIT_SHA",
                      help="verify receipt and signature from B4_RELEASE_RECEIPT_B64 and B4_RELEASE_SIGNATURE_B64 "
                           "against B4_RELEASE_ALLOWED_SIGNERS")
    args = parser.parse_args(argv)
    try:
        if args.verify_release_receipt is not None:
            verify_release_receipt(
                base64.b64decode(re.sub(r"\s+", "", os.environ.get("B4_RELEASE_RECEIPT_B64", "")), validate=True),
                base64.b64decode(re.sub(r"\s+", "", os.environ.get("B4_RELEASE_SIGNATURE_B64", "")), validate=True),
                os.environ.get("B4_RELEASE_ALLOWED_SIGNERS", ""),
                commit_sha=args.verify_release_receipt, manifest=R3_MANIFEST,
            )
            print(f"Verified signed release receipt for {args.verify_release_receipt}")
            return 0
        findings = static_findings()
    except TimeoutError:
        raise
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"Release gate failed: {exc}", file=sys.stderr)
        return 1

    for finding in findings:
        print(finding, file=sys.stderr)
    print(f"Host safety check: {len(findings)} bare ProcessPoolExecutor references outside sim/sweep/mapreduce.py",
          flush=True)
    if findings or args.static_only:
        return int(bool(findings))

    # A skipped test cannot count as a pass for this release gate.
    import pytest

    class RequiredTests:
        skipped = False

        def pytest_collectreport(self, report):
            self.skipped |= report.skipped

        def pytest_runtest_logreport(self, report):
            self.skipped |= report.skipped

    required = RequiredTests()
    status = pytest.main([str(ROOT / HOST_TESTS), "-q", "--runxfail"], plugins=[required])
    if required.skipped:
        print("Host safety check failed: required tests were skipped", file=sys.stderr)
    return int(status or required.skipped)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
