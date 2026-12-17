# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lean must accept intact decisions and reject well-formed false arithmetical claims."""

from __future__ import annotations

import os
import shutil

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design.api import emit_lean_certificate, verify_with_lean
from mindie_agent.integrations.api import reconcile_feature_trace, verify_feature_trace

from .cases import obj, records
from .forgeries import CHANGES, POSITIVES, corrupt, decision
from .trace_cases import CASES, capture

LEAN = shutil.which("lean")
REQUIRE_LEAN = os.environ.get("MINDIE_REQUIRE_LEAN") == "1"


def _kernel() -> str:
    if not LEAN:
        if REQUIRE_LEAN:
            pytest.fail("MINDIE_REQUIRE_LEAN=1 requires Lean 4.14.0")
        pytest.skip("kernel acceptance needs Lean 4.14.0")
    return LEAN


@pytest.mark.parametrize("case", POSITIVES)
@pytest.mark.case_timeout(180)
def test_three_service_clocks_and_interval_selection(case: str) -> None:
    lean = _kernel()
    data = decision(case)
    assert "axiom audits" in verify_with_lean(data, lean=lean, timeout=150)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.case_timeout(180)
def test_reparse_and_kernel_check_the_same_device_window(case: str) -> None:
    _kernel()
    path, q, w = capture(case)
    data = reconcile_feature_trace(path, q, w)
    assert "axiom audits" in verify_feature_trace(path, q, w, data, timeout=150)


@pytest.mark.parametrize("kind", CHANGES)
@pytest.mark.case_timeout(180)
def test_reject_inconsistent_interval_or_trace_in_the_kernel(kind: str) -> None:
    lean = _kernel()
    data = corrupt(kind)
    src = emit_lean_certificate(data)
    result = run_owned(
        ProcessSpec(
            (lean, "-s131072", "--stdin"), Deadline.from_timeout(150), stdin_bytes=src.encode()
        )
    )
    output = result.stdout + result.stderr
    assert not result.timed_out and result.exit_code != 0 and b"decide" in output
    assert b"false" in output or b"proposition" in output


def test_reject_non_numeric_proof_input_prior_to_emission() -> None:
    data = decision("dense")
    records(obj(data["ledger"])["jobs"])[0]["fixed_ns"] = "0\n#check Nat"
    with pytest.raises(ValueError, match="natural number"):
        emit_lean_certificate(data)
