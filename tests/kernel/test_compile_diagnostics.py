# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for `mindie_agent.kernel.compile_diagnostics`, `build --explain-log`, and pure CLI validators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from mindie_agent.cli.kernel import parser as kernel_parser
from mindie_agent.cli.kernel_requests import (
    KERNEL_COMBO_VALIDATORS,
    resolve_build_request,
    resolve_kernel_request,
    resolve_verify_request,
)
from mindie_agent.cli.main import main
from mindie_agent.core.outcome import ExitCode
from mindie_agent.kernel.compile_diagnostics import (
    diagnose_compile_log,
    diagnose_compile_log_file,
)


@pytest.mark.tier0
def test_diagnose_compile_log_a5_regbase_pitfalls_real_bisheng_outputs() -> None:
    bisheng_log = """\
/work/gdn.asc:18:5: error: unknown type name 'CastTrait'
    CastTrait<float, half> ct;
    ^
/work/gdn.asc:19:5: error: no template named 'RegTensor'; did you mean 'AscendC::Reg::RegTensor'?
    RegTensor<float> vx;
    ^~~~~~~~~
/work/gdn.asc:20:5: error: unknown type name 'MaskReg'; did you mean 'AscendC::Reg::MaskReg'?
    MaskReg m;
    ^~~~~~~
/work/gdn.asc:21:5: error: use of undeclared identifier 'MulAddDst'
    MulAddDst<float, MaskMergeMode::ZEROING>(vacc, vx, vw, m);
    ^
/work/gdn.asc:31:27: error: reinterpret_cast from '__gm__ uint8_t *' (aka '__gm__ unsigned char *') to 'const uint16_t *' (aka 'const unsigned short *') is not allowed
    const uint16_t* bad = reinterpret_cast<const uint16_t*>(gm_ptr);
                          ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/work/gdn.asc:33:21: error: reinterpret_cast from '__ubuf__ uint8_t *' (aka '__ubuf__ unsigned char *') to 'float *' is not allowed
    float* bad_ub = reinterpret_cast<float*>(ub_ptr);
                    ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/work/gdn.asc:42:12: error: use of undeclared identifier 'expf'
    y[0] = expf(x[0]) + logf(x[0]) + sqrtf(x[0]);
           ^
/work/gdn.asc:42:25: error: use of undeclared identifier 'logf'
    y[0] = expf(x[0]) + logf(x[0]) + sqrtf(x[0]);
                        ^
/work/gdn.asc:42:38: error: use of undeclared identifier 'sqrtf'; did you mean 'sqrt'?
    y[0] = expf(x[0]) + logf(x[0]) + sqrtf(x[0]);
                                     ^~~~~
/work/gdn.asc:18:5: error: unknown type name 'CastTrait'
bisheng exited with code 1
"""
    report = diagnose_compile_log(bisheng_log, variant="gdn_regbase_v1")
    assert report.status == "diagnosed"
    assert report.diagnostic_only is True
    assert report.error_count == 9
    assert report.failed_stage == "compile"
    assert report.first_primary_error == "/work/gdn.asc:18:5: unknown type name 'CastTrait'"
    assert report.exit_code == 1
    assert report.variant == "gdn_regbase_v1"

    by_code = {f.code: f for f in report.findings}
    assert set(by_code) == {
        "A5_REGBASE_MISSING_MICROAPI_NAMESPACE",
        "A5_ADDRESS_SPACE_CAST_MISMATCH",
        "A5_DEVICE_UNDECLARED_HOST_CMATH",
    }

    ns = by_code["A5_REGBASE_MISSING_MICROAPI_NAMESPACE"]
    assert ns.category == "missing_microapi_namespace"
    assert "CastTrait" in ns.matched_pattern
    assert "RegTensor" in ns.matched_pattern
    assert "MaskReg" in ns.matched_pattern
    assert "MulAddDst" in ns.matched_pattern
    assert "using namespace AscendC::MicroAPI;" in ns.remediation
    assert "kernel_operator.h" in ns.remediation
    assert "/work/gdn.asc:18:5" in ns.locations

    addr = by_code["A5_ADDRESS_SPACE_CAST_MISMATCH"]
    assert addr.category == "address_space_cast_mismatch"
    assert "__gm__" in addr.matched_pattern and "__ubuf__" in addr.matched_pattern
    assert "reinterpret_cast<const __gm__ uint16_t*>" in addr.remediation
    assert "/work/gdn.asc:31:27" in addr.locations and "/work/gdn.asc:33:21" in addr.locations

    cmath = by_code["A5_DEVICE_UNDECLARED_HOST_CMATH"]
    assert cmath.category == "host_cmath_in_device_code"
    assert "expf" in cmath.matched_pattern and "logf" in cmath.matched_pattern and "sqrtf" in cmath.matched_pattern
    assert "AscendC::MicroAPI" in cmath.remediation
    assert len(report.remediation_hints) == 3


@pytest.mark.tier0
def test_diagnose_compile_log_stages_clean_and_unknown() -> None:
    extra_log = """\
/work/k.asc:6:26: error: expected namespace name
using namespace AscendC::MicroAPI;
                ~~~~~~~~~^
/work/k.asc:25:20: error: no matching function for call to 'UpdateMask'
    MaskReg mask = UpdateMask<float>(64U);
                   ^~~~~~~~~~~~~~~~~
/usr/local/Ascend/cann/asc/impl/reg_compute/maskreg.h:49:32: note: candidate function template not viable: expects an lvalue for 1st argument
fatal error: error in backend: Do not know how to split the result of this operator!
"""
    rep = diagnose_compile_log(extra_log)
    assert rep.status == "diagnosed"
    assert rep.error_count == 3
    assert rep.failed_stage == "backend_lowering"
    assert {f.code for f in rep.findings} == {
        "A5_REGBASE_OUTSIDE_SIMD_VF",
        "A5_MICROAPI_HOST_PASS_UNGUARDED",
        "A5_REGBASE_UPDATEMASK_LVALUE",
    }

    clean = diagnose_compile_log("/work/k.asc:10:1: warning: unused variable 'x'\n")
    assert clean.status == "clean" and clean.error_count == 0 and clean.findings == ()
    assert clean.failed_stage is None and clean.diagnostic_only is True

    unknown = diagnose_compile_log("/work/k.asc:99:12: error: expected ';' after expression\n")
    assert unknown.status == "no_known_patterns" and unknown.error_count == 1 and unknown.findings == ()
    assert unknown.failed_stage == "compile"

    link_rep = diagnose_compile_log("ld.lld: error: undefined symbol: kernel_entry\n")
    assert link_rep.status == "no_known_patterns" and link_rep.failed_stage == "link"

    pre_rep = diagnose_compile_log("/work/k.asc:1:10: fatal error: 'missing_hdr.h' file not found\n")
    assert pre_rep.status == "no_known_patterns" and pre_rep.failed_stage == "preprocess"

    for tool_log in (
        "bisheng: error: unknown argument: '-fbad-flag'\n",
        "/usr/local/Ascend/cann/bin/bisheng: error: no input files\n",
    ):
        tool_rep = diagnose_compile_log(tool_log)
        assert tool_rep.status == "no_known_patterns"
        assert tool_rep.error_count == 1
        assert tool_rep.findings == ()


@pytest.mark.tier0
def test_build_explain_log_cli_strict_offline_read_only(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure no CANN SDK environment exists; --explain-log must NEVER probe SDK or write cache.
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "nonexistent_cann_sdk"))
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(tmp_path / "nonexistent_cann_sdk"))

    log_file = tmp_path / "bisheng_fail.log"
    content = (
        "/work/gdn.asc:10:5: error: unknown type name 'CastTrait'\n"
        "/work/gdn.asc:14:27: error: reinterpret_cast from '__gm__ uint8_t *' to 'const uint16_t *' is not allowed\n"
    )
    log_file.write_text(content, encoding="utf-8")
    before_entries = sorted(p.name for p in tmp_path.iterdir())

    rc = main(["kernel", "build", "--explain-log", str(log_file), "--json"])
    assert rc == ExitCode.OK
    envelope = json.loads(capsys.readouterr().out)
    payload = envelope["payload"]
    assert payload["mode"] == "explain_log"
    assert payload["read_only"] is True
    assert payload["diagnostic_only"] is True
    assert payload["build_succeeded"] is False
    assert payload["status"] == "diagnosed"
    assert payload["error_count"] == 2
    assert payload["failed_stage"] == "compile"
    assert payload["raw_log_sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir()) == before_entries

    # Unknown compiler error preserves failure (DOMAIN_GATE_3) and never fakes diagnosis.
    unknown_log = tmp_path / "unknown.log"
    unknown_log.write_text("/work/gdn.asc:5:1: error: expected '}'\n", encoding="utf-8")
    assert main(["kernel", "build", "--explain-log", str(unknown_log), "--json"]) == ExitCode.DOMAIN_GATE_3
    unk = json.loads(capsys.readouterr().out)["payload"]
    assert unk["status"] == "no_known_patterns"
    assert unk["first_primary_error"] == "/work/gdn.asc:5:1: expected '}'"

    # Clean log stays diagnostic_only=True and build_succeeded=None (NEVER implies build success!).
    clean_log = tmp_path / "clean.log"
    clean_log.write_text("/work/gdn.asc:1:1: warning: unused parameter 'x'\n", encoding="utf-8")
    assert main(["kernel", "build", "--explain-log", str(clean_log), "--json"]) == ExitCode.OK
    clean_payload = json.loads(capsys.readouterr().out)["payload"]
    assert clean_payload["status"] == "clean"
    assert clean_payload["diagnostic_only"] is True
    assert clean_payload["build_succeeded"] is None

    # Direct file helper records sha256 and path.
    direct = diagnose_compile_log_file(log_file)
    assert direct.raw_log_sha256 == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert direct.raw_log_path == str(log_file)


@pytest.mark.tier0
def test_pure_kernel_combo_validators_reject_invalid_combinations() -> None:
    p = kernel_parser()
    assert ("kernel", "build") in KERNEL_COMBO_VALIDATORS
    assert ("kernel", "verify") in KERNEL_COMBO_VALIDATORS

    # Valid explain-log request passes pure zero-I/O validation.
    req = resolve_build_request(p.parse_args(["build", "--explain-log", "/tmp/err.log"]))
    assert req.build_action == "explain_log" and req.read_only is True

    # Invalid build combinations MUST be rejected purely without filesystem/SDK access:
    invalid_build_argvs = [
        ["build"],
        ["build", "--source", "k.asc", "--explain-log", "err.log"],
        ["build", "--explain-log", "err.log", "--kind", "shared"],
        ["build", "--explain-log", "err.log", "--output", "/cache"],
        ["build", "--explain-log", "err.log", "--sdk", "9.3.0"],
        ["build", "--explain-log", "err.log", "--mode", "sanitizer"],
        ["build", "--explain-log", "err.log", "--syntax-only"],
        ["build", "--explain-log", "err.log", "--ablate-all"],
        ["build", "--explain-log", "err.log", "--lease-host", "a5"],
        # Historical doc-drift bug: --kind shared --ablate-all MUST fail validation!
        ["build", "--source", "k.asc", "--kind", "shared", "--output", "/cache", "--ablate-all"],
        ["build", "--source", "k.asc", "--kind", "shared", "--output", "/cache", "--ablate", "mte2"],
        ["build", "--source", "k.asc", "--kind", "shared", "--output", "/cache", "--entry", "k"],
        ["build", "--source", "k.asc", "--syntax-only", "--mode", "sanitizer"],
        ["build", "--source", "k.asc", "--syntax-only", "--kind", "shared"],
        ["build", "--source", "k.asc", "--output", "/cache"],  # missing --entry/--abi for Direct-ELF
    ]
    for argv in invalid_build_argvs:
        ns = p.parse_args(argv)
        with pytest.raises(ValueError):
            resolve_kernel_request(ns)

    # Valid verify requests (both --bundle and --universal-bench accept --sanitizer-report & --require-sanitizer-check).
    v_bundle = resolve_verify_request(
        p.parse_args(
            [
                "verify",
                "--bundle",
                "/tmp/bundle",
                "--sanitizer-report",
                "/tmp/r1.json",
                "--require-sanitizer-check",
                "v1:probe:mssanitizer:memcheck:case0",
            ]
        )
    )
    assert v_bundle.target_kind == "bundle"
    assert v_bundle.require_sanitizer is True
    assert len(v_bundle.required_sanitizer_checks) == 1

    v_ub = resolve_verify_request(
        p.parse_args(
            [
                "verify",
                "--universal-bench",
                "/tmp/ub.json",
                "--sanitizer-report",
                "/tmp/r1.json",
                "--require-sanitizer",
            ]
        )
    )
    assert v_ub.target_kind == "universal_bench"
    assert v_ub.require_sanitizer is True

    invalid_verify_argvs = [
        ["verify"],
        ["verify", "--bundle", "/tmp/b", "--universal-bench", "/tmp/u.json"],
        ["verify", "--universal-bench", "/tmp/u.json", "--bench-mode", "steady"],
        ["verify", "--universal-bench", "/tmp/u.json", "--timings", "/tmp/t.json"],
        ["verify", "--bundle", "/tmp/b", "--baseline-trace", "/tmp/a.csv", "--candidate-trace", "/tmp/b.csv"],
        ["verify", "--bundle", "/tmp/b", "--bench-mode", "steady"],
        ["verify", "--bundle", "/tmp/b", "--require-sanitizer-check", "malformed_spec"],
        [
            "verify",
            "--bundle",
            "/tmp/b",
            "--require-sanitizer-check",
            "v1:k:mssanitizer:memcheck:c0",
            "--require-sanitizer-check",
            "v1:k:mssanitizer:memcheck:c0",
        ],
    ]
    for argv in invalid_verify_argvs:
        ns = p.parse_args(argv)
        with pytest.raises(ValueError):
            resolve_kernel_request(ns)
