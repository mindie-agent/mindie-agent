# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-log, process-isolation, dual-backend (`mssanitizer` | `npu-check`), and CLI tests."""

from __future__ import annotations

import hashlib
import json
import stat
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import Verdict
from mindie_agent.contracts.sanitizer import (
    SANITIZER_REPORT_SCHEMA,
    SanitizerImageIdentity,
)
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, pid_is_alive, run_owned
from mindie_agent.debugger.cli import DEBUGGER_COMBO_VALIDATORS
from mindie_agent.debugger.sanitize import (
    SanitizerRunConfig,
    load_and_reparse_sanitizer_report,
    parse_direct_elf_sanitizer_log,
    parse_mssanitizer_output,
    parse_npu_check_output,
    probe_sanitizer_capability,
    run_isolated_sanitizer,
    symbolize_findings,
)

# Real CANN 9.3.0 mssanitizer outputs captured verbatim on Ascend A5 (a5-dev/q4mxfp8v8, die 7).
_REAL_CLEAN_MEMCHECK_LOG = """\
=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
=================================================================

[W1217 20:53:57.614602044 FunctionLoader.cpp:44] Warning: LD_PRELOAD detected, FunctionLoader prefers RTLD_DEFAULT for symbol resolution. (function operator())
[mssanitizer] Start memcheck sanitizer on kernel OnesLike_FLOAT32_high_performance_7
[mssanitizer] Sanitizer finished on kernel OnesLike_FLOAT32_high_performance_7. No error detected.
[mssanitizer] Start memcheck sanitizer on kernel Mul_ee98c6628030785f610b924ab1557b31_high_performance_9
[mssanitizer] Sanitizer finished on kernel Mul_ee98c6628030785f610b924ab1557b31_high_performance_9. No error detected.
[mssanitizer] Start memcheck sanitizer on kernel Add_FLOAT32_high_performance_9
[mssanitizer] Sanitizer finished on kernel Add_FLOAT32_high_performance_9. No error detected.
[mssanitizer] Start memcheck sanitizer on kernel ReduceSum_float32_int64_high_performance_10285
[mssanitizer] Sanitizer finished on kernel ReduceSum_float32_int64_high_performance_10285. No error detected.
sum= 3072.0
"""

_REAL_CLEAN_SYNCCHECK_LOG = """\
=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
=================================================================

[W1217 20:59:28.886599442 FunctionLoader.cpp:44] Warning: LD_PRELOAD detected, FunctionLoader prefers RTLD_DEFAULT for symbol resolution. (function operator())
[mssanitizer] Start synccheck sanitizer on kernel vec_add_kernel
[mssanitizer] Sanitizer finished on kernel vec_add_kernel. No error detected.
vec_add_sum= 768.0
"""

_REAL_NOOP_ZERO_HIT_LOG = """\
=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
=================================================================

hello cpu noop
"""

_REAL_OOB_MEMCHECK_RC0_LOG = """\
=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
=================================================================

[W1217 20:57:55.682553667 FunctionLoader.cpp:44] Warning: LD_PRELOAD detected, FunctionLoader prefers RTLD_DEFAULT for symbol resolution. (function operator())
[mssanitizer] Start memcheck sanitizer on kernel oob_big_kernel
oob_big_done
====== ERROR: illegal write of size 256
======    at 0x1201a5a00200 on GM in oob_big_kernel
======    in block aiv(0) on device 0
======    code in pc current 0x268 (serialNo:15)
======    #0 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:476:5
======    #1 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:935:3
======    #4 /tmp/tmp0h41rb7a/internal:0:0
======    #5 /tmp/tmp0h41rb7a/kernel.ttadapter.mlir:13:5

[mssanitizer] Sanitizer finished on kernel oob_big_kernel. See all detected errors above.
"""

_REAL_RACECHECK_RC0_LOG = """\
=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
=================================================================

[W1217 20:58:08.456514228 FunctionLoader.cpp:44] Warning: LD_PRELOAD detected, FunctionLoader prefers RTLD_DEFAULT for symbol resolution. (function operator())
[mssanitizer] Start racecheck sanitizer on kernel race_kernel
race_done
====== ERROR: Potential RAW hazard detected at GM in race_kernel:
======    PIPE_MTE3 Write at RAW()+0x1201a1a00000 in block 0 (aiv) on device 0 at pc current 0x29c (serialNo:20)
======    #0 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:476:5
======    PIPE_MTE2 Read at RAW()+0x1201a1a00000 in block 1 (aiv) on device 0 at pc current 0x1bc (serialNo:34)
======    #0 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:368:5

====== ERROR: Potential WAW hazard detected at GM in race_kernel:
======    PIPE_MTE3 Write at WAW()+0x1201a1a00000 in block 0 (aiv) on device 0 at pc current 0x29c (serialNo:20)
======    #0 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:476:5

====== ERROR: Potential WAR hazard detected at GM in race_kernel:
======    PIPE_MTE2 Read at WAR()+0x1201a1a00000 in block 0 (aiv) on device 0 at pc current 0x1bc (serialNo:15)
======    #0 /workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:368:5

[mssanitizer] Sanitizer finished on kernel race_kernel. See all detected errors above.
"""

_REAL_UNUSED_AND_LEAK_LOG = """\
[mssanitizer] Start memcheck sanitizer on kernel oob_edge_kernel
[mssanitizer] Sanitizer finished on kernel oob_edge_kernel. No error detected.
oob_edge_done
====== WARNING: Unused memory of 2097152 byte(s)
======    at 0x1201a3000000 on GM
======    code in <unknown> (serialNo:21)

====== WARNING: Unused memory of 20971264 byte(s)
======    at 0x1201a1a00000 on GM
======    code in <unknown> (serialNo:1)

====== SUMMARY: 23068416byte(s) unused memory in 2 allocation(s)

====== ERROR: LeakCheck: detected memory leaks

======    Direct leak of 20971520 byte(s)
======      at 0x1201a1a00000 on GM
======      allocated in <unknown> (serialNo:1)

====== SUMMARY: 20971520 byte(s) leaked in 1 allocation(s)
"""


def _write_executable_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _align(value: int, step: int = 8) -> int:
    return (value + step - 1) & ~(step - 1)


def _build_device_elf(
    *,
    text_vma: int = 0,
    text_size: int = 0x100,
    func_symbols: tuple[tuple[str, int, int, int], ...] = (("qsa_decode_kernel", 0, 0xEC, 1),),
) -> bytes:
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")
    sym = struct.Struct("<IBBHQQ")

    text_bytes = b"\x00\x00\x60\x41" * (text_size // 4)
    strtab_parts = [b"\x00"]
    sym_entries = [sym.pack(0, 0, 0, 0, 0, 0)]
    for name, rel_addr, size, bind in func_symbols:
        name_off = sum(len(part) for part in strtab_parts)
        strtab_parts.append(name.encode("ascii") + b"\x00")
        sym_entries.append(sym.pack(name_off, (bind << 4) | 2, 0, 1, text_vma + rel_addr, size))
    strtab_bytes = b"".join(strtab_parts)
    symtab_bytes = b"".join(sym_entries)

    section_specs: list[tuple[str, int, int, int, bytes, int, int, int]] = [
        (".text", 1, 6, text_vma, text_bytes, 0, 4, 0),
        (".debug_line", 1, 0, 0, b"\x01\x02\x03\x04\x05\x06\x07\x08", 0, 1, 0),
    ]
    strtab_shndx = len(section_specs) + 2
    section_specs.append((".symtab", 2, 0, 0, symtab_bytes, strtab_shndx, 8, 24))
    section_specs.append((".strtab", 3, 0, 0, strtab_bytes, 0, 1, 0))

    shstr_parts = [b"\x00"]
    name_offsets: list[int] = []
    for sec_name, *_ in section_specs:
        name_offsets.append(sum(len(p) for p in shstr_parts))
        shstr_parts.append(sec_name.encode("ascii") + b"\x00")
    shstr_name_off = sum(len(p) for p in shstr_parts)
    shstr_parts.append(b".shstrtab\x00")
    shstr_bytes = b"".join(shstr_parts)

    phoff = elf_hdr.size
    cursor = _align(phoff + phdr.size, 16)
    body = bytearray(b"\x00" * cursor)
    placed_sections: list[bytes] = [shdr.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    text_file_off = 0
    for (sec_name, sh_type, sh_flags, sh_addr, payload, sh_link, sh_align, sh_entsize), name_off in zip(
        section_specs, name_offsets, strict=True
    ):
        cursor = _align(len(body), max(1, sh_align))
        body.extend(b"\x00" * (cursor - len(body)))
        if sec_name == ".text":
            text_file_off = cursor
        body.extend(payload)
        placed_sections.append(
            shdr.pack(name_off, sh_type, sh_flags, sh_addr, cursor, len(payload), sh_link, 0, sh_align, sh_entsize)
        )

    shstr_off = len(body)
    body.extend(shstr_bytes)
    shstr_shndx = len(placed_sections)
    placed_sections.append(shdr.pack(shstr_name_off, 3, 0, 0, shstr_off, len(shstr_bytes), 0, 0, 1, 0))
    shoff = _align(len(body), 8)
    body.extend(b"\x00" * (shoff - len(body)))
    for raw_shdr in placed_sections:
        body.extend(raw_shdr)

    body[0 : elf_hdr.size] = elf_hdr.pack(
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,
        0x1029,
        1,
        text_vma,
        phoff,
        shoff,
        0,
        elf_hdr.size,
        phdr.size,
        1,
        shdr.size,
        len(placed_sections),
        shstr_shndx,
    )
    body[phoff : phoff + phdr.size] = phdr.pack(
        1, 5, text_file_off, text_vma, text_vma, len(text_bytes), len(text_bytes), 0x1000
    )
    return bytes(body)


def _build_host_so() -> bytes:
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")

    dyn_payload = b"\x00" * 32
    shstr = b"\x00.dynamic\x00.shstrtab\x00"
    phoff = elf_hdr.size
    data_off = _align(phoff + 2 * phdr.size, 16)
    body = bytearray(b"\x00" * data_off)
    body.extend(dyn_payload)
    shstr_off = len(body)
    body.extend(shstr)
    shoff = _align(len(body), 8)
    body.extend(b"\x00" * (shoff - len(body)))

    sections = [
        shdr.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        shdr.pack(1, 6, 3, data_off, data_off, len(dyn_payload), 0, 0, 8, 16),
        shdr.pack(10, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0),
    ]
    for sec in sections:
        body.extend(sec)

    body[0 : elf_hdr.size] = elf_hdr.pack(
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,
        183,
        1,
        0,
        phoff,
        shoff,
        0,
        elf_hdr.size,
        phdr.size,
        2,
        shdr.size,
        len(sections),
        2,
    )
    body[phoff : phoff + phdr.size] = phdr.pack(1, 5, data_off, data_off, data_off, len(dyn_payload), len(dyn_payload), 0x1000)
    body[phoff + phdr.size : phoff + 2 * phdr.size] = phdr.pack(
        2, 6, data_off, data_off, data_off, len(dyn_payload), len(dyn_payload), 8
    )
    return bytes(body)


@pytest.mark.tier0
def test_parse_real_clean_memcheck_and_synccheck_logs() -> None:
    assert ("dbg", "sanitize") in DEBUGGER_COMBO_VALIDATORS
    report = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG,
        tool="memcheck",
        min_expected_hits=1,
        exit_code=0,
    )
    assert report.schema == SANITIZER_REPORT_SCHEMA
    assert report.backend == "mssanitizer"
    assert report.verdict is Verdict.PASS
    assert report.passed is True
    assert report.failure_reasons == ()
    assert report.verified_kernel_hits == 4
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.findings == ()

    filtered = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG,
        tool="memcheck",
        target_kernel="Add_FLOAT32",
        min_expected_hits=1,
        exit_code=0,
    )
    assert filtered.passed is True
    assert filtered.verified_kernel_hits == 1
    assert filtered.target_kernel == "Add_FLOAT32"

    sync_report = parse_mssanitizer_output(
        _REAL_CLEAN_SYNCCHECK_LOG,
        tool="synccheck",
        target_kernel="vec_add_kernel",
        min_expected_hits=1,
        exit_code=0,
    )
    assert sync_report.passed is True
    assert sync_report.verified_kernel_hits == 1


@pytest.mark.tier0
def test_anti_false_pass_rejects_zero_hits_and_tool_mismatch_on_rc0() -> None:
    noop_report = parse_mssanitizer_output(_REAL_NOOP_ZERO_HIT_LOG, tool="memcheck", min_expected_hits=1, exit_code=0)
    assert noop_report.passed is False and noop_report.verdict is Verdict.FAIL
    assert noop_report.verified_kernel_hits == 0
    assert noop_report.failure_reasons == ("zero_or_insufficient_kernel_hits",)

    missing_target = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG, tool="memcheck", target_kernel="non_existent_kernel_xyz", min_expected_hits=1, exit_code=0
    )
    assert missing_target.passed is False and missing_target.verified_kernel_hits == 0

    wrong_tool = parse_mssanitizer_output(_REAL_CLEAN_MEMCHECK_LOG, tool="synccheck", min_expected_hits=1, exit_code=0)
    assert wrong_tool.passed is False and wrong_tool.verified_kernel_hits == 0

    too_few = parse_mssanitizer_output(
        _REAL_CLEAN_SYNCCHECK_LOG, tool="synccheck", target_kernel="vec_add_kernel", min_expected_hits=3, exit_code=0
    )
    assert too_few.passed is False and too_few.verified_kernel_hits == 1


@pytest.mark.tier0
def test_anti_false_pass_rejects_real_oob_memcheck_racecheck_and_42_warnings_on_rc0() -> None:
    oob = parse_mssanitizer_output(
        _REAL_OOB_MEMCHECK_RC0_LOG, tool="memcheck", target_kernel="oob_big_kernel", min_expected_hits=1, exit_code=0
    )
    assert oob.passed is False and oob.verdict is Verdict.FAIL
    assert oob.exit_code == 0 and oob.verified_kernel_hits == 1 and oob.error_count == 1
    assert oob.failure_reasons == ("silent_rc0_hazard_detected",)
    assert oob.findings[0].pc_hex == "0x268"
    assert oob.findings[0].offset_hex == "0x1201a5a00200"

    race = parse_mssanitizer_output(
        _REAL_RACECHECK_RC0_LOG, tool="racecheck", target_kernel="race_kernel", min_expected_hits=1, exit_code=0
    )
    assert race.passed is False and race.error_count == 3
    assert [item.category for item in race.findings] == ["race_hazard", "race_hazard", "race_hazard"]

    warning_blocks = "\n".join(
        f"====== WARNING: out-of-bounds read of size 64 in qsa_decode_short\n"
        f"======    at offset=0x{0x400 + i * 64:x} pc=0x{0x1a0 + (i % 4) * 4:x}"
        for i in range(42)
    )
    qsa_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_decode_short\n"
        f"{warning_blocks}\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_decode_short. No error detected.\n"
    )
    report = parse_mssanitizer_output(qsa_log, tool="memcheck", target_kernel="qsa_decode_short", exit_code=0)
    assert report.passed is False and report.warning_count == 42 and report.dangerous_warning_count == 42
    assert report.failure_reasons == ("silent_rc0_hazard_detected",)


@pytest.mark.tier0
def test_unused_memory_vs_leak_and_unfinished_launch_and_direct_elf_strict() -> None:
    report_with_leak = parse_mssanitizer_output(
        _REAL_UNUSED_AND_LEAK_LOG, tool="memcheck", target_kernel="oob_edge_kernel", exit_code=0
    )
    assert report_with_leak.passed is False and report_with_leak.error_count == 1
    unused_only = _REAL_UNUSED_AND_LEAK_LOG.split("====== ERROR: LeakCheck", 1)[0]
    report_unused = parse_mssanitizer_output(unused_only, tool="memcheck", target_kernel="oob_edge_kernel", exit_code=0)
    assert report_unused.passed is True and report_unused.warning_count == 2 and report_unused.dangerous_warning_count == 0

    dangling_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_kernel\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_kernel. No error detected.\n"
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_kernel\n"
    )
    dangling = parse_mssanitizer_output(dangling_log, tool="memcheck", target_kernel="qsa_kernel", exit_code=0)
    assert dangling.passed is False and dangling.unfinished_kernel_launches == 1
    assert dangling.verdict is Verdict.UNCOLLECTED
    assert "unfinished_target_kernel_launches" in dangling.failure_reasons

    # Strict Direct-ELF pairing: starts == ends == harness_calls == expected_calls == verified_hits > 0
    direct_ok = (
        "[mssanitizer] Start memcheck sanitizer on kernel probe\n"
        "[mssanitizer] Sanitizer finished on kernel probe. No error detected.\n"
        "direct-elf kernel=probe calls=1\n"
    )
    assert parse_direct_elf_sanitizer_log(direct_ok, "probe", 1, 0).verdict is Verdict.PASS
    assert parse_direct_elf_sanitizer_log(direct_ok, "probe", 2, 0).verdict is Verdict.FAIL
    assert parse_direct_elf_sanitizer_log("", "probe", 1, None).verdict is Verdict.TOOL_UNAVAILABLE
    assert parse_direct_elf_sanitizer_log(direct_ok, "probe", 1, None).verdict is Verdict.UNCOLLECTED


@pytest.mark.tier0
def test_npu_check_parser_capability_probe_and_zero_silent_fallback(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    clean_npu = (
        "[npu-check] Start memcheck on kernel triton_fused_norm\n"
        "[npu-check] Finish memcheck on kernel triton_fused_norm. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    rep_ok = parse_npu_check_output(clean_npu, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_ok.backend == "npu-check"
    assert rep_ok.verdict is Verdict.PASS
    assert rep_ok.sync_completed is True
    assert rep_ok.verified_kernel_hits == 1

    # Missing sync completion -> UNCOLLECTED
    no_sync = "[npu-check] Start memcheck on kernel triton_fused_norm\n"
    rep_nosync = parse_npu_check_output(no_sync, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_nosync.verdict is Verdict.UNCOLLECTED and rep_nosync.sync_completed is False

    # rc=0 with npu-check error -> FAIL
    err_npu = (
        "[npu-check] Start memcheck on kernel triton_fused_norm\n"
        "[npu-check] ERROR: illegal write of size 64 at 0x100 pc=0x40\n"
        "[npu-check] Finish memcheck on kernel triton_fused_norm. 1 error detected.\n"
    )
    rep_err = parse_npu_check_output(err_npu, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_err.verdict is Verdict.FAIL and rep_err.error_count == 1
    assert "silent_rc0_hazard_detected" in rep_err.failure_reasons

    # MindStudio ====== ERROR block inside npu-check log -> FAIL
    ms_block_npu = (
        "[npu-check] Start memcheck on kernel triton_fused_norm\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in triton_fused_norm\n"
        "======    code in pc current 0x268 (serialNo:15)\n"
        "[npu-check] Finish memcheck on kernel triton_fused_norm. 0 errors detected.\n"
    )
    rep_ms_block = parse_npu_check_output(ms_block_npu, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_ms_block.verdict is Verdict.FAIL and rep_ms_block.error_count == 1

    # Contradictory summaries like "0 errors, 1 failed" and "passed with 1 error" MUST fail closed!
    for tricky_summary in ("0 errors, 1 failed", "passed with 1 error"):
        tricky_log = (
            "[npu-check] Start memcheck on kernel triton_fused_norm\n"
            f"[npu-check] Finish memcheck on kernel triton_fused_norm. {tricky_summary}\n"
        )
        rep_tricky = parse_npu_check_output(tricky_log, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
        assert rep_tricky.verdict is Verdict.FAIL and rep_tricky.passed is False

    # Mid-line truncated [npu-check] line after 1 clean finish MUST fail closed (UNCOLLECTED)!
    trunc_npu = clean_npu + "[npu-check] Start memcheck on ker\n"
    rep_trunc_npu = parse_npu_check_output(trunc_npu, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_trunc_npu.verdict is Verdict.UNCOLLECTED
    assert "malformed_or_truncated_sanitizer_marker" in rep_trunc_npu.failure_reasons

    # Unmatched Finish MUST NOT set saw_sync_completion=True and MUST fail closed (FAIL)!
    unmatched_npu = "[npu-check] Finish memcheck on kernel triton_fused_norm. 0 errors detected.\n"
    rep_unmatched = parse_npu_check_output(unmatched_npu, tool="memcheck", target_kernel="triton_fused_norm", exit_code=0)
    assert rep_unmatched.verdict is Verdict.FAIL
    assert rep_unmatched.sync_completed is False
    assert "unmatched_sanitizer_finish_marker" in rep_unmatched.failure_reasons

    # Mid-line truncated [mssanitizer] line & unmatched finish in NON-STRICT mode MUST also fail closed!
    trunc_ms = _REAL_CLEAN_SYNCCHECK_LOG + "[mssanitizer] Start synccheck sanitizer on ker\n"
    rep_trunc_ms = parse_mssanitizer_output(
        trunc_ms, tool="synccheck", target_kernel="vec_add_kernel", exit_code=0, execution_mode="python_script"
    )
    assert rep_trunc_ms.verdict is Verdict.UNCOLLECTED
    assert "malformed_or_truncated_sanitizer_marker" in rep_trunc_ms.failure_reasons

    unmatched_ms = _REAL_CLEAN_SYNCCHECK_LOG + "[mssanitizer] Sanitizer finished on kernel vec_add_kernel. No error detected.\n"
    rep_unmatched_ms = parse_mssanitizer_output(
        unmatched_ms, tool="synccheck", target_kernel="vec_add_kernel", exit_code=0, execution_mode="python_script"
    )
    assert rep_unmatched_ms.verdict is Verdict.FAIL
    assert "unmatched_sanitizer_finish_marker" in rep_unmatched_ms.failure_reasons

    # Zero silent fallback: missing npu-check binary returns TOOL_UNAVAILABLE (never runs mssanitizer).
    missing_bin = str(tmp_path / "does_not_exist_npu_check")
    probe = probe_sanitizer_capability("npu-check", "memcheck", sanitizer_bin=missing_bin, execution_mode="standalone_binary")
    assert probe.available is False and probe.supported is False

    out_report = tmp_path / "unavail_report.json"
    rc = main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "npu-check",
            "--tool",
            "memcheck",
            "--execution-mode",
            "standalone_binary",
            "--target-kernel",
            "triton_fused_norm",
            "--sanitizer-bin",
            missing_bin,
            "--report-out",
            str(out_report),
            "--json",
            "--",
            sys.executable,
            "-c",
            "print('hi')",
        ]
    )
    assert rc != ExitCode.OK
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["backend"] == "npu-check"
    assert payload["verdict"] == "tool_unavailable"
    assert out_report.is_file()
    # Re-parsing a TOOL_UNAVAILABLE report NEVER upgrades it to PASS!
    reparsed_unavail = load_and_reparse_sanitizer_report(out_report)
    assert reparsed_unavail.verdict is Verdict.TOOL_UNAVAILABLE and reparsed_unavail.passed is False

    # Working `npu-check` executable via `mindie dbg sanitize --backend npu-check` writes canonical report + raw log.
    fake_npu_check = _write_executable_script(
        tmp_path / "npu_check_bin.py",
        """\
import sys
if "--version" in sys.argv:
    print("npu-check 9.3.0")
    sys.exit(0)
print("[npu-check] Start memcheck on kernel triton_fused_norm")
print("[npu-check] Finish memcheck on kernel triton_fused_norm. 0 errors detected.")
print("[npu-check] Device sync completed: 0 errors.")
sys.exit(0)
""",
    )
    # Unsupported npu-check tool (`racecheck`) and mode (`python_script`) MUST fail as TOOL_UNAVAILABLE!
    race_probe = probe_sanitizer_capability(
        "npu-check", "racecheck", sanitizer_bin=str(fake_npu_check), execution_mode="standalone_binary"
    )
    assert race_probe.available is True and race_probe.supported is False
    py_probe = probe_sanitizer_capability(
        "npu-check", "memcheck", sanitizer_bin=str(fake_npu_check), execution_mode="python_script"
    )
    assert py_probe.available is True and py_probe.supported is False

    ok_report = tmp_path / "npu_check_ok.json"
    rc_ok = main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "npu-check",
            "--tool",
            "memcheck",
            "--execution-mode",
            "standalone_binary",
            "--sku",
            "Ascend950DT_9582",
            "--target-kernel",
            "triton_fused_norm",
            "--sanitizer-bin",
            str(fake_npu_check),
            "--log-dir",
            str(tmp_path / "npu_logs"),
            "--report-out",
            str(ok_report),
            "--json",
            "--",
            sys.executable,
            "-c",
            "print('ok')",
        ]
    )
    assert rc_ok == ExitCode.OK
    ok_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ok_payload["backend"] == "npu-check"
    assert ok_payload["verdict"] == "pass"
    assert ok_payload["output_truncated"] is False
    assert ok_payload["raw_log_sha256"] is not None
    reparsed_ok = load_and_reparse_sanitizer_report(ok_report)
    assert reparsed_ok.verdict is Verdict.PASS and reparsed_ok.verified_kernel_hits == 1


@pytest.mark.tier0
def test_load_and_reparse_ignores_forged_passed_and_detects_raw_log_tampering(tmp_path: Path) -> None:
    raw_log = tmp_path / "oob.log"
    raw_log.write_text(_REAL_OOB_MEMCHECK_RC0_LOG, encoding="utf-8")
    raw_sha = hashlib.sha256(raw_log.read_bytes()).hexdigest()

    forged_report = tmp_path / "forged_pass.json"
    forged_report.write_text(
        json.dumps(
            {
                "schema": SANITIZER_REPORT_SCHEMA,
                "backend": "mssanitizer",
                "tool": "memcheck",
                "execution_mode": "python_script",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.5,
                "verdict": "pass",
                "passed": True,
                "failure_reasons": [],
                "target_kernel": "oob_big_kernel",
                "verified_kernel_hits": 1,
                "error_count": 0,
                "warning_count": 0,
                "findings": [],
                "raw_log_path": str(raw_log),
                "raw_log_sha256": raw_sha,
            }
        ),
        encoding="utf-8",
    )
    reparsed = load_and_reparse_sanitizer_report(forged_report)
    assert reparsed.passed is False
    assert reparsed.verdict is Verdict.FAIL
    assert reparsed.error_count == 1
    assert "silent_rc0_hazard_detected" in reparsed.failure_reasons

    # Clean log tampered after recording SHA-256 MUST fail with raw_log_sha256_mismatch!
    clean_log = tmp_path / "clean.log"
    clean_log.write_text(_REAL_CLEAN_SYNCCHECK_LOG, encoding="utf-8")
    orig_sha = hashlib.sha256(clean_log.read_bytes()).hexdigest()
    tampered_report = tmp_path / "tampered.json"
    tampered_report.write_text(
        json.dumps(
            {
                "schema": SANITIZER_REPORT_SCHEMA,
                "backend": "mssanitizer",
                "tool": "synccheck",
                "execution_mode": "python_script",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.2,
                "verdict": "pass",
                "passed": True,
                "target_kernel": "vec_add_kernel",
                "raw_log_path": str(clean_log),
                "raw_log_sha256": orig_sha,
            }
        ),
        encoding="utf-8",
    )
    # Modify the raw log after report creation
    clean_log.write_text(_REAL_CLEAN_SYNCCHECK_LOG + "\nextra\n", encoding="utf-8")
    reparsed_tampered = load_and_reparse_sanitizer_report(tampered_report)
    assert reparsed_tampered.passed is False
    assert reparsed_tampered.verdict is Verdict.FAIL
    assert any("raw_log_sha256_mismatch" in r for r in reparsed_tampered.failure_reasons)

    # Finding 1: Truncated capture report (output_truncated=True) stays UNCOLLECTED through re-parse even if forged PASS!
    clean_log2 = tmp_path / "clean_trunc_capture.log"
    clean_log2.write_text(_REAL_CLEAN_SYNCCHECK_LOG, encoding="utf-8")
    clean_sha2 = hashlib.sha256(clean_log2.read_bytes()).hexdigest()
    trunc_cap_report = tmp_path / "trunc_capture.json"
    trunc_cap_report.write_text(
        json.dumps(
            {
                "schema": SANITIZER_REPORT_SCHEMA,
                "backend": "mssanitizer",
                "tool": "synccheck",
                "execution_mode": "python_script",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": True,
                "elapsed_s": 0.2,
                "verdict": "pass",
                "passed": True,
                "target_kernel": "vec_add_kernel",
                "raw_log_path": str(clean_log2),
                "raw_log_sha256": clean_sha2,
            }
        ),
        encoding="utf-8",
    )
    reparsed_trunc_cap = load_and_reparse_sanitizer_report(trunc_cap_report)
    assert reparsed_trunc_cap.passed is False
    assert reparsed_trunc_cap.verdict is Verdict.UNCOLLECTED
    assert reparsed_trunc_cap.output_truncated is True
    assert "sanitizer_output_truncated" in reparsed_trunc_cap.failure_reasons

    # Finding 4: target_kernel != identity.entry in report JSON MUST fail closed (ATTRIBUTION_UNKNOWN)!
    mismatch_report = tmp_path / "target_entry_mismatch.json"
    mismatch_report.write_text(
        json.dumps(
            {
                "schema": SANITIZER_REPORT_SCHEMA,
                "backend": "mssanitizer",
                "tool": "synccheck",
                "execution_mode": "python_script",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
                "elapsed_s": 0.2,
                "verdict": "pass",
                "passed": True,
                "target_kernel": "vec_add_kernel",
                "raw_log_path": str(clean_log2),
                "raw_log_sha256": clean_sha2,
                "identity": {"entry": "different_claimed_kernel"},
            }
        ),
        encoding="utf-8",
    )
    reparsed_mm = load_and_reparse_sanitizer_report(mismatch_report)
    assert reparsed_mm.passed is False
    assert reparsed_mm.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert any("target_kernel_entry_mismatch" in r for r in reparsed_mm.failure_reasons)

    # Finding 5: Forged npu-check report with unsupported tool (`racecheck`) or mode (`python_script`) -> TOOL_UNAVAILABLE!
    npu_log = tmp_path / "npu_clean.log"
    npu_log.write_text(
        "[npu-check] Start memcheck on kernel k_npu\n"
        "[npu-check] Finish memcheck on kernel k_npu. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n",
        encoding="utf-8",
    )
    npu_sha = hashlib.sha256(npu_log.read_bytes()).hexdigest()
    for bad_name, bad_tool, bad_mode in (
        ("npu_race", "racecheck", "standalone_binary"),
        ("npu_py", "memcheck", "python_script"),
    ):
        bad_npu_rep = tmp_path / f"{bad_name}.json"
        bad_npu_rep.write_text(
            json.dumps(
                {
                    "schema": SANITIZER_REPORT_SCHEMA,
                    "backend": "npu-check",
                    "tool": bad_tool,
                    "execution_mode": bad_mode,
                    "exit_code": 0,
                    "timed_out": False,
                    "output_truncated": False,
                    "elapsed_s": 0.1,
                    "verdict": "pass",
                    "passed": True,
                    "target_kernel": "k_npu",
                    "raw_log_path": str(npu_log),
                    "raw_log_sha256": npu_sha,
                }
            ),
            encoding="utf-8",
        )
        reparsed_bad_npu = load_and_reparse_sanitizer_report(bad_npu_rep)
        assert reparsed_bad_npu.passed is False
        assert reparsed_bad_npu.verdict is Verdict.TOOL_UNAVAILABLE


def test_timeout_isolation_kills_hung_process_group_and_grandchild(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "grandchild.pid"
    hanging_sanitizer = _write_executable_script(
        tmp_path / "hanging_mssanitizer.py",
        f"""\
import subprocess, sys, time
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
print("[mssanitizer] Start racecheck sanitizer on kernel hung_qsa_kernel", flush=True)
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(child_pid_file)!r}, "w", encoding="utf-8") as fh:
    fh.write(str(grandchild.pid))
time.sleep(60)
""",
    )
    log_dir = tmp_path / "logs"
    cfg = SanitizerRunConfig(
        backend="mssanitizer",
        tool="racecheck",
        command=(sys.executable, "-c", "print('noop')"),
        target_kernel="hung_qsa_kernel",
        min_expected_hits=1,
        timeout_s=1.8,
        cwd=tmp_path,
    )
    started = time.monotonic()
    report = run_isolated_sanitizer(cfg, log_dir=log_dir, sanitizer_bin=str(hanging_sanitizer))
    wall_s = time.monotonic() - started

    assert report.timed_out is True
    assert report.passed is False
    assert "sanitizer_timeout" in report.failure_reasons
    assert "zero_or_insufficient_kernel_hits" in report.failure_reasons
    assert wall_s < 8.0
    assert report.raw_log_path is not None and Path(report.raw_log_path).is_file()

    assert child_pid_file.is_file()
    grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        if not pid_is_alive(grandchild_pid):
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"grandchild pid {grandchild_pid} survived process-group kill"


def test_automatic_pc_symbolization_and_standalone_cli(tmp_path: Path) -> None:
    stripped_oob_sanitizer = _write_executable_script(
        tmp_path / "stripped_mssanitizer.py",
        """\
import sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
print("[mssanitizer] Start memcheck sanitizer on kernel qsa_decode_kernel")
print("====== ERROR: illegal write of size 256")
print("======    at 0x1201a5a00200 on GM in qsa_decode_kernel")
print("======    in block aiv(0) on device 0")
print("======    code in pc current 0xb4 (serialNo:13)")
print("[mssanitizer] Sanitizer finished on kernel qsa_decode_kernel. See all detected errors above.")
sys.exit(0)
""",
    )
    device_elf = tmp_path / "qsa_decode.elf"
    device_elf.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x200))

    real_json_symbolizer = _write_executable_script(
        tmp_path / "llvm_symbolizer_json.py",
        """\
import json, sys
assert "--output-style=JSON" in sys.argv
e_idx = sys.argv.index("-e")
module_path = sys.argv[e_idx + 1]
addrs = sys.argv[e_idx + 2 :]
is_aiv = "aiv" in module_path.lower()
payload = [
    {
        "Address": addr,
        "ModuleName": module_path,
        "Symbol": [
            {
                "Column": 5,
                "Discriminator": 0,
                "FileName": "/src/kernels/qsa_decode_aiv.asc" if is_aiv else "/src/kernels/qsa_decode.asc",
                "FunctionName": "qsa_decode_kernel",
                "Line": 312 if is_aiv else 214,
            }
        ],
    }
    for addr in addrs
]
print(json.dumps(payload))
""",
    )
    cfg = SanitizerRunConfig(
        tool="memcheck",
        command=(sys.executable, "-c", "pass"),
        target_kernel="qsa_decode_kernel",
        binary_path=device_elf,
        timeout_s=10.0,
    )
    report_sym = run_isolated_sanitizer(
        cfg,
        sanitizer_bin=str(stripped_oob_sanitizer),
        symbolizer_bin=str(real_json_symbolizer),
    )
    assert report_sym.passed is False
    assert report_sym.findings[0].source_location == "/src/kernels/qsa_decode.asc:214"

    # Fat .so disambiguation through debugger.exception_dump.PcSourceMapper
    fat_so = tmp_path / "qsa_decode_fat.so"
    fat_so.write_bytes(_build_host_so())
    aic_bytes = _build_device_elf(func_symbols=(("qsa_decode_kernel_mix_aic", 0, 0xEC, 1),))
    aiv_bytes = _build_device_elf(func_symbols=(("qsa_decode_kernel_mix_aiv", 0, 0xEC, 1),))
    fake_msobjdump = _write_executable_script(
        tmp_path / "fake_msobjdump.py",
        f"""\
import sys
from pathlib import Path
out_dir = Path(sys.argv[sys.argv.index("-o") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "qsa_decode_fat.so.0.mix_aic.o").write_bytes({aic_bytes!r})
(out_dir / "qsa_decode_fat.so.1.mix_aiv.o").write_bytes({aiv_bytes!r})
""",
    )
    fat_cfg = SanitizerRunConfig(
        tool="memcheck",
        command=(sys.executable, "-c", "pass"),
        target_kernel="qsa_decode_kernel",
        binary_path=fat_so,
        timeout_s=10.0,
    )
    report_fat = run_isolated_sanitizer(
        fat_cfg,
        sanitizer_bin=str(stripped_oob_sanitizer),
        symbolizer_bin=str(real_json_symbolizer),
        objdump_bin=str(fake_msobjdump),
    )
    assert report_fat.passed is False
    assert report_fat.findings[0].source_location == "/src/kernels/qsa_decode_aiv.asc:312"

    preserved = symbolize_findings(
        report_sym.findings,
        device_elf,
        symbolize_fn=lambda _p, _pc: "should_not_overwrite.asc:1",
    )
    assert preserved[0].source_location == "/src/kernels/qsa_decode.asc:214"

    # Standalone `python3 -m mindie_agent.debugger.sanitize` entrypoint
    clean_sanitizer = _write_executable_script(
        tmp_path / "clean_mssanitizer.py",
        """\
import sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
kernel = "vec_add_kernel"
if "--kernel-name" in sys.argv:
    requested = sys.argv[sys.argv.index("--kernel-name") + 1]
    if requested in kernel:
        print(f"[mssanitizer] Start memcheck sanitizer on kernel {kernel}")
        print(f"[mssanitizer] Sanitizer finished on kernel {kernel}. No error detected.")
else:
    print(f"[mssanitizer] Start memcheck sanitizer on kernel {kernel}")
    print(f"[mssanitizer] Sanitizer finished on kernel {kernel}. No error detected.")
sys.exit(0)
""",
    )
    repo_root = Path(__file__).resolve().parents[2]
    pass_run = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-m",
                "mindie_agent.debugger.sanitize",
                "--backend",
                "mssanitizer",
                "--tool",
                "memcheck",
                "--target-kernel",
                "vec_add_kernel",
                "--min-hits",
                "1",
                "--timeout",
                "15",
                "--sanitizer-bin",
                str(clean_sanitizer),
                "--json",
                "--",
                sys.executable,
                "-c",
                "print('ok')",
            ),
            deadline=Deadline.from_timeout(20.0),
            cwd=tmp_path,
            env_overrides=(("PYTHONPATH", str(repo_root)),),
        )
    )
    assert pass_run.exit_code == 0, pass_run.stderr.decode("utf-8", errors="replace")
    pass_payload = json.loads(pass_run.stdout.decode("utf-8"))
    assert pass_payload["schema"] == SANITIZER_REPORT_SCHEMA
    assert pass_payload["passed"] is True and pass_payload["verified_kernel_hits"] == 1


@pytest.mark.tier0
def test_config_and_parser_input_validation() -> None:
    bad_tool: object = "invalid"
    with pytest.raises(ValueError, match="unsupported sanitizer tool"):
        SanitizerRunConfig(tool=bad_tool, command=("echo", "hi"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty tuple"):
        SanitizerRunConfig(tool="memcheck", command=())
    with pytest.raises(ValueError, match="min_expected_hits"):
        SanitizerRunConfig(tool="memcheck", command=("echo", "hi"), min_expected_hits=0)
    with pytest.raises(ValueError, match="timeout_s"):
        SanitizerRunConfig(tool="memcheck", command=("echo", "hi"), timeout_s=0.0)
    with pytest.raises(ValueError, match="unsupported sanitizer tool"):
        parse_mssanitizer_output("", tool="initcheck")  # type: ignore[arg-type]
    # SanitizerImageIdentity validates SHA-256 format strictly.
    with pytest.raises(ValueError):
        SanitizerImageIdentity(source_sha256="not_a_sha")


@pytest.mark.tier0
def test_npu_check_cann93_argv_and_summary_parser_vetoes(tmp_path: Path) -> None:
    """Real CANN 9.3.0 `npu-check` uses `--tool <name>` (no `--kernel-name`/`--version`) and fail-closed summary."""
    # 1. Real CANN 9.3.0.P253 `trace_collection_failed` on rc=0 MUST return UNCOLLECTED (NEVER false PASS!).
    incomplete_log = """\
========= NPU-CHECK
========= ERROR SUMMARY: 0 errors
===== npu_check summary =====
tool=memcheck errors=0 warnings=0 analysis_complete=false allocations=4 frees=4 pending_device_operations=0 dropped_device_operations=0 unverified_lifetime_accesses=0 failed_launches=0 failed_synchronizations=0 inexact_device_operations=0 host_operations=0 incomplete_host_operations=0 unconfirmed_launches=true
callbacks=12 malformed_callbacks=0 framework_errors=1 dropped_messages=0 device_operations=0 memory_events=0 sync_events=0
status=incomplete aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=false report_truncated=false
framework error: trace_collection_failed
npu_check: analysis incomplete: some device accesses could not be checked
"""
    rep_inc = parse_npu_check_output(incomplete_log, tool="memcheck", exit_code=0)
    assert rep_inc.verdict is Verdict.UNCOLLECTED
    assert rep_inc.passed is False
    assert rep_inc.sync_completed is False
    assert "npu_check_analysis_incomplete" in rep_inc.failure_reasons
    assert "npu_check_framework_error:trace_collection_failed" in rep_inc.failure_reasons

    # 2. Clean complete CANN 9.3.0 summary with device_operations=2 -> PASS when target_kernel is None,
    #    but MUST fail closed (UNCOLLECTED, zero hits) when an unmatched target_kernel is requested!
    clean_log = """\
========= NPU-CHECK
========= ERROR SUMMARY: 0 errors
===== npu_check summary =====
tool=memcheck errors=0 warnings=0 analysis_complete=true allocations=4 frees=4 pending_device_operations=0 dropped_device_operations=0 unverified_lifetime_accesses=0 failed_launches=0 failed_synchronizations=0 inexact_device_operations=0 host_operations=0 incomplete_host_operations=0 unconfirmed_launches=false
callbacks=12 malformed_callbacks=0 framework_errors=0 dropped_messages=0 device_operations=2 memory_events=8 sync_events=0
status=ok aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=true report_truncated=false
"""
    rep_ok = parse_npu_check_output(clean_log, tool="memcheck", exit_code=0)
    assert rep_ok.verdict is Verdict.PASS
    assert rep_ok.passed is True
    assert rep_ok.verified_kernel_hits == 2
    assert rep_ok.sync_completed is True

    rep_missing_target = parse_npu_check_output(
        clean_log, tool="memcheck", target_kernel="nonexistent_kernel", exit_code=0
    )
    assert rep_missing_target.verdict is Verdict.UNCOLLECTED
    assert rep_missing_target.passed is False
    assert rep_missing_target.verified_kernel_hits == 0
    assert "zero_or_insufficient_kernel_hits" in rep_missing_target.failure_reasons

    # 3. Clean-exit rc=0 synccheck summary with duplicate_opens=1 / unconsumed_opens=1 -> FAIL!
    sync_err_log = """\
========= NPU-CHECK
========= ERROR SUMMARY: 2 errors
===== npu_check summary =====
tool=synccheck errors=2 warnings=0 analysis_complete=true matched_pairs=1 duplicate_opens=1 unmatched_closes=0 unconsumed_opens=1 pending_opens=0
callbacks=10 malformed_callbacks=0 framework_errors=0 dropped_messages=0 device_operations=1 memory_events=0 sync_events=4
status=ok aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=true report_truncated=false
"""
    rep_sync_fail = parse_npu_check_output(sync_err_log, tool="synccheck", exit_code=0)
    assert rep_sync_fail.verdict is Verdict.FAIL
    assert rep_sync_fail.passed is False
    assert "silent_rc0_hazard_detected" in rep_sync_fail.failure_reasons
    assert any(f.category == "sync_hazard" for f in rep_sync_fail.findings)

    # 4. Real executable verifies `--tool memcheck` (two tokens) and ZERO `--kernel-name` / `--version`.
    cann_root = tmp_path / "cann-9.3.0.P253"
    (cann_root / "aarch64-linux").mkdir(parents=True)
    (cann_root / "aarch64-linux" / "ascend_toolkit_install.info").write_text("version=9.3.0.P253\n", encoding="utf-8")
    strict_npu_check = _write_executable_script(
        cann_root / "bin" / "npu-check" if (cann_root / "bin").mkdir(parents=True, exist_ok=True) is None else cann_root / "npu-check",
        """\
import sys
args = sys.argv[1:]
assert "--version" not in args, f"npu-check rejects --version: {args}"
assert "--kernel-name" not in args, f"npu-check rejects --kernel-name: {args}"
assert not any(a.startswith("--tool=") for a in args), f"npu-check rejects --tool=: {args}"
assert args[:2] == ["--tool", "memcheck"], f"expected --tool memcheck, got {args}"
print("========= NPU-CHECK")
print("========= ERROR SUMMARY: 0 errors")
print("===== npu_check summary =====")
print("tool=memcheck errors=0 warnings=0 analysis_complete=true unconfirmed_launches=false")
print("callbacks=4 malformed_callbacks=0 framework_errors=0 dropped_messages=0 device_operations=1")
print("status=ok dropped_messages=0 analysis_complete=true report_truncated=false")
sys.exit(0)
""",
    )
    cfg = SanitizerRunConfig(
        backend="npu-check",
        tool="memcheck",
        command=(sys.executable, "-c", "print('ok')"),
        target_kernel=None,
        execution_mode="standalone_binary",
        sku="Ascend950DT_9582",
        timeout_s=15.0,
    )
    run_rep = run_isolated_sanitizer(cfg, sanitizer_bin=str(strict_npu_check))
    assert run_rep.verdict is Verdict.PASS
    assert run_rep.tool_version == "npu-check/cann-9.3.0.P253"

    cfg_unmatched = SanitizerRunConfig(
        backend="npu-check",
        tool="memcheck",
        command=(sys.executable, "-c", "print('ok')"),
        target_kernel="nonexistent_kernel",
        execution_mode="standalone_binary",
        sku="Ascend950DT_9582",
        timeout_s=15.0,
    )
    unmatched_rep = run_isolated_sanitizer(cfg_unmatched, sanitizer_bin=str(strict_npu_check))
    assert unmatched_rep.verdict is Verdict.UNCOLLECTED
    assert unmatched_rep.verified_kernel_hits == 0
    assert "zero_or_insufficient_kernel_hits" in unmatched_rep.failure_reasons


@pytest.mark.tier0
def test_boundary_counterexamples_three_tiers_and_rc0_sync_pairing_rejection() -> None:
    """Explicitly distinguish 3 OOB tiers and prove rc=0 sync pairing warnings are rejected as FAIL."""
    from mindie_agent.contracts.sanitizer import classify_memory_access_boundary

    in_bounds = classify_memory_access_boundary(logical_bytes=48, driver_alloc_bytes=64, access_offset=0, access_bytes=48)
    assert in_bounds.tier == "in_bounds"
    assert in_bounds.requires_logical_bounds_check is False

    # Tier (i): logical OOB inside aligned driver/slab allocation (e.g. logical=64B inside 256B alloc, accessing [64, 128))
    logical_oob = classify_memory_access_boundary(
        logical_bytes=64, driver_alloc_bytes=256, access_offset=64, access_bytes=64
    )
    assert logical_oob.tier == "logical_oob_within_aligned_alloc"
    assert logical_oob.expected_npu_check_detects is False
    assert logical_oob.expected_mssanitizer_detects is False
    assert logical_oob.requires_logical_bounds_check is True

    # Tier (ii): alignment padding region [48, 64) inside 32B-aligned 64B allocation
    align_pad = classify_memory_access_boundary(
        logical_bytes=48, driver_alloc_bytes=64, access_offset=48, access_bytes=16
    )
    assert align_pad.tier == "alignment_padding_region"
    assert align_pad.aligned_bytes == 64
    assert align_pad.expected_npu_check_detects is False
    assert align_pad.expected_mssanitizer_detects is False
    assert align_pad.requires_logical_bounds_check is True

    # Tier (iii): beyond driver allocation [64, 128) against 64B allocation -> caught by sanitizer memcheck
    driver_oob = classify_memory_access_boundary(
        logical_bytes=64, driver_alloc_bytes=64, access_offset=64, access_bytes=64
    )
    assert driver_oob.tier == "beyond_driver_allocation"
    assert driver_oob.expected_npu_check_detects is True
    assert driver_oob.expected_mssanitizer_detects is True

    # Real CANN 9.3.0 mssanitizer synccheck log on rc=0 with unpaired/redundant set_flag -> FAIL!
    real_rc0_sync_log = """\
[mssanitizer] Start synccheck sanitizer on kernel "sync_vec_kernel(unsigned char*, unsigned char*)"
====== WARNING: Unpaired set_flag instructions detected
======    in block aiv(0) on device 0
======    at /work/sync_probe.asc:18:5
====== WARNING: Redundant set_flag instructions detected
======    in block aiv(0) on device 0
======    at /work/sync_probe.asc:19:5
[mssanitizer] Sanitizer finished on kernel "sync_vec_kernel(unsigned char*, unsigned char*)". No error detected.
"""
    sync_res = parse_mssanitizer_output(
        real_rc0_sync_log,
        tool="synccheck",
        target_kernel="sync_vec_kernel",
        exit_code=0,
        execution_mode="standalone_binary",
    )
    assert sync_res.verdict is Verdict.FAIL
    assert sync_res.passed is False
    assert sync_res.exit_code == 0
    assert sync_res.dangerous_warning_count == 2
    assert "silent_rc0_hazard_detected" in sync_res.failure_reasons
    assert all(f.category == "sync_hazard" for f in sync_res.findings)


@pytest.mark.tier0
def test_r13_npu_check_exact_physical_symbol_vetoes_substring_prefix_spoof() -> None:
    """R13: target `foo` MUST NEVER be satisfied by `foo_other` in npu-check logs."""
    spoof_log = (
        "[npu-check] Start memcheck on kernel foo_other\n"
        "[npu-check] Finish memcheck on kernel foo_other. 0 errors detected.\n"
    )
    rep_spoof = parse_npu_check_output(spoof_log, tool="memcheck", target_kernel="foo", exit_code=0)
    assert rep_spoof.passed is False
    assert rep_spoof.verdict is Verdict.FAIL
    assert rep_spoof.start_count == 0
    assert rep_spoof.end_count == 0
    assert rep_spoof.verified_kernel_hits == 0
    assert rep_spoof.sync_completed is False
    assert any("observed_entry_mismatch:target=foo,observed=foo_other" in r for r in rep_spoof.failure_reasons)

    # Even with an explicit Device sync line, foo_other MUST NOT increment foo hits!
    spoof_with_sync = spoof_log + "[npu-check] Device sync completed: 0 errors.\n"
    rep_spoof_sync = parse_npu_check_output(spoof_with_sync, tool="memcheck", target_kernel="foo", exit_code=0)
    assert rep_spoof_sync.passed is False
    assert rep_spoof_sync.verified_kernel_hits == 0
    assert any("observed_entry_mismatch:target=foo,observed=foo_other" in r for r in rep_spoof_sync.failure_reasons)

    # When both foo_other and exact foo execute, ONLY exact foo counts toward target hits.
    mixed_log = (
        "[npu-check] Start memcheck on kernel foo_other\n"
        "[npu-check] Finish memcheck on kernel foo_other. 0 errors detected.\n"
        "[npu-check] Start memcheck on kernel foo\n"
        "[npu-check] Finish memcheck on kernel foo. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    rep_exact = parse_npu_check_output(mixed_log, tool="memcheck", target_kernel="foo", expected_calls=1, exit_code=0)
    assert rep_exact.verdict is Verdict.PASS
    assert rep_exact.start_count == 1
    assert rep_exact.end_count == 1
    assert rep_exact.verified_kernel_hits == 1

    # R13 sync evidence: Start+Finish WITHOUT explicit Device sync line and WITHOUT CANN 9.3 summary -> UNCOLLECTED!
    no_sync_finish_log = (
        "[npu-check] Start memcheck on kernel foo\n"
        "[npu-check] Finish memcheck on kernel foo. 0 errors detected.\n"
    )
    rep_no_sync_fin = parse_npu_check_output(no_sync_finish_log, tool="memcheck", target_kernel="foo", exit_code=0)
    assert rep_no_sync_fin.verdict is Verdict.UNCOLLECTED
    assert rep_no_sync_fin.passed is False
    assert rep_no_sync_fin.sync_completed is False
    assert "missing_stream_sync_completion" in rep_no_sync_fin.failure_reasons

    # Real CANN 9.3.0 npu-check OOB & synccheck Device Frames target-hit proof + clean summary parsing!
    real_cann93_oob = (
        "========= NPU-CHECK\n"
        "========= ERROR:[MEMCHECK] Invalid GM read of size 128 bytes\n"
        "=========     by aicore (18) type (AIV) block (0) pipe (PIPE_MTE2)\n"
        "=========     Address 0x120000017000 is out of bounds\n"
        "=========  Device Frames:\n"
        "=========     #0 CopyGmToUbufAlignV2<unsigned char> in /tmp/hdr.h:92:13\n"
        "=========     #4 mem_probe_kernel in /tmp/mem.asc:13:5\n"
        "\n"
        "========= MEMCHECK SUMMARY: 1 errors, 0 warnings, 0 infos, 0 leaks\n"
        "========= ERROR SUMMARY: 1 errors\n"
        "=========     MEMCHECK: 1 errors\n"
        "===== npu_check summary =====\n"
        "tool=memcheck allocations=4 frees=4 device_operations=4 synchronizations=1 errors=1 warnings=0\n"
        "callbacks=14 malformed_callbacks=0 framework_errors=0 dropped_messages=0\n"
        "status=complete aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=true report_truncated=false\n"
    )
    rep_real_oob = parse_npu_check_output(
        real_cann93_oob, tool="memcheck", target_kernel="mem_probe_kernel", exit_code=0
    )
    assert rep_real_oob.verdict is Verdict.FAIL
    assert rep_real_oob.sync_completed is True
    assert rep_real_oob.verified_kernel_hits == 1
    assert "malformed_or_truncated_sanitizer_marker" not in rep_real_oob.failure_reasons
    assert any(
        f.category in ("out_of_bounds", "illegal_read") and f.kernel_name == "mem_probe_kernel" and f.core_type == "AIV"
        for f in rep_real_oob.findings
    )
    # Wrong target_kernel against that OOB frame records zero target hits and observed_entry_mismatch!
    rep_wrong_tgt = parse_npu_check_output(real_cann93_oob, tool="memcheck", target_kernel="mem_probe", exit_code=0)
    assert rep_wrong_tgt.verified_kernel_hits == 0
    assert any("observed_entry_mismatch:target=mem_probe,observed=mem_probe_kernel" in r for r in rep_wrong_tgt.failure_reasons)


@pytest.mark.tier0
def test_r44_npu_check_capability_rejects_unspecified_sku_and_direct_elf(tmp_path: Path) -> None:
    """R44: npu-check capability rejects unspecified/empty SKU and unverified direct_elf mode."""
    npu_bin = _write_executable_script(
        tmp_path / "npu_check_cap.py",
        "import sys\nsys.exit(0)\n",
    )
    no_sku = probe_sanitizer_capability(
        "npu-check", "memcheck", sanitizer_bin=str(npu_bin), sku=None, execution_mode="standalone_binary"
    )
    assert no_sku.available is True and no_sku.supported is False
    assert "unspecified SKU" in no_sku.reason

    empty_sku = probe_sanitizer_capability(
        "npu-check", "memcheck", sanitizer_bin=str(npu_bin), sku="   ", execution_mode="standalone_binary"
    )
    assert empty_sku.available is True and empty_sku.supported is False

    direct_elf_probe = probe_sanitizer_capability(
        "npu-check",
        "memcheck",
        sanitizer_bin=str(npu_bin),
        sku="Ascend950DT_9582",
        execution_mode="direct_elf",
    )
    assert direct_elf_probe.available is True and direct_elf_probe.supported is False

    valid_probe = probe_sanitizer_capability(
        "npu-check",
        "memcheck",
        sanitizer_bin=str(npu_bin),
        sku="Ascend950DT_9582",
        execution_mode="standalone_binary",
    )
    assert valid_probe.available is True and valid_probe.supported is True

    # run_isolated_sanitizer MUST fail closed as TOOL_UNAVAILABLE when SKU is omitted for npu-check.
    unavail_no_sku = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="npu-check",
            tool="memcheck",
            command=(sys.executable, "-c", "print('noop')"),
            execution_mode="standalone_binary",
            sku=None,
        ),
        sanitizer_bin=str(npu_bin),
    )
    assert unavail_no_sku.verdict is Verdict.TOOL_UNAVAILABLE
    assert unavail_no_sku.passed is False


@pytest.mark.tier0
def test_r12_supplied_vs_measured_binary_mismatch_and_r11_never_infer_expected_calls(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R12: supplied artifact_sha256 contradicting binary fails closed; R11: expected_calls never inferred from JSON."""
    bin_a = tmp_path / "kernel_a.elf"
    bin_b = tmp_path / "kernel_b.elf"
    bin_a.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x100))
    bin_b.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x200))
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(bin_b.read_bytes()).hexdigest()
    assert sha_a != sha_b

    clean_san = _write_executable_script(
        tmp_path / "san_r12.py",
        """\
import os, subprocess, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
if "--" in sys.argv:
    child_cmd = sys.argv[sys.argv.index("--") + 1 :]
    if child_cmd and os.path.basename(child_cmd[0]).startswith("python"):
        child = subprocess.run(child_cmd, check=False)
        if child.returncode != 0:
            sys.exit(child.returncode)
print("[mssanitizer] Start memcheck sanitizer on kernel probe")
print("[mssanitizer] Sanitizer finished on kernel probe. No error detected.")
print("direct-elf kernel=probe calls=1")
sys.exit(0)
""",
    )

    # R12a: API rejects supplied identity A paired with binary B unconditionally!
    mismatch_cfg = SanitizerRunConfig(
        backend="mssanitizer",
        tool="memcheck",
        command=(sys.executable, "-c", "pass"),
        target_kernel="probe",
        expected_calls=1,
        execution_mode="direct_elf",
        binary_path=bin_b,
        identity=SanitizerImageIdentity(
            entry="probe",
            artifact_sha256=sha_a,
            release_artifact_sha256=sha_a,
            instrumentation_delta=("--cce-enable-sanitizer",),
        ),
    )
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(mismatch_cfg, sanitizer_bin=str(clean_san))

    # R12b: CLI `mindie dbg sanitize` rejects supplied --artifact-sha256 contradicting --binary!
    bad_report_out = tmp_path / "should_not_exist.json"
    rc_bad = main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "mssanitizer",
            "--tool",
            "memcheck",
            "--execution-mode",
            "direct_elf",
            "--target-kernel",
            "probe",
            "--expected-calls",
            "1",
            "--binary",
            str(bin_b),
            "--artifact-sha256",
            sha_a,
            "--release-artifact-sha256",
            sha_a,
            "--instrumentation-flag=--cce-enable-sanitizer",
            "--sanitizer-bin",
            str(clean_san),
            "--report-out",
            str(bad_report_out),
            "--json",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc_bad == ExitCode.USAGE_ERROR
    err_doc = json.loads(capsys.readouterr().out)
    assert "binary_identity_mismatch" in err_doc["message"]
    assert not bad_report_out.exists()

    # R12c: Matching supplied --artifact-sha256 == measured --binary with verified load receipt succeeds!
    good_report_out = tmp_path / "good_r12.json"
    load_receipt_emitter = (
        "import hashlib, json, os, pathlib, sys; "
        "sha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest(); "
        "pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text("
        "json.dumps({'entry': 'probe', 'loaded_artifact_sha256': sha}), encoding='utf-8')"
    )
    rc_ok = main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "mssanitizer",
            "--tool",
            "memcheck",
            "--execution-mode",
            "direct_elf",
            "--target-kernel",
            "probe",
            "--expected-calls",
            "1",
            "--binary",
            str(bin_b),
            "--artifact-sha256",
            sha_b,
            "--release-artifact-sha256",
            sha_a,
            "--instrumentation-flag=--cce-enable-sanitizer",
            "--sanitizer-bin",
            str(clean_san),
            "--log-dir",
            str(tmp_path / "r12_logs"),
            "--report-out",
            str(good_report_out),
            "--json",
            "--",
            sys.executable,
            "-c",
            load_receipt_emitter,
            str(bin_b),
        ]
    )
    assert rc_ok == ExitCode.OK
    ok_doc = json.loads(capsys.readouterr().out)["payload"]
    assert ok_doc["identity"]["artifact_sha256"] == sha_b

    # R11: load_and_reparse_sanitizer_report MUST NOT infer expected_calls from submitted report JSON!
    rep_no_caller_calls = load_and_reparse_sanitizer_report(good_report_out, strict_direct_elf=True)
    assert rep_no_caller_calls.verdict is Verdict.UNCOLLECTED
    assert rep_no_caller_calls.passed is False
    assert "missing_expected_calls_for_direct_elf" in rep_no_caller_calls.failure_reasons

    # Supplying authoritative expected_calls from plan/caller passes when matching (1) and fails when mismatching (2).
    rep_with_1 = load_and_reparse_sanitizer_report(good_report_out, strict_direct_elf=True, expected_calls=1)
    assert rep_with_1.verdict is Verdict.PASS
    rep_with_2 = load_and_reparse_sanitizer_report(good_report_out, strict_direct_elf=True, expected_calls=2)
    assert rep_with_2.verdict is Verdict.FAIL

    # R12d: standalone_binary rejects binary_path=bin_a when command[0] executes bin_b!
    bin_mismatch_standalone = SanitizerRunConfig(
        backend="mssanitizer",
        tool="memcheck",
        command=(str(bin_b),),
        target_kernel="probe",
        execution_mode="standalone_binary",
        binary_path=bin_a,
        identity=SanitizerImageIdentity(entry="probe", artifact_sha256=sha_a),
    )
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(bin_mismatch_standalone, sanitizer_bin=str(clean_san))

    # R12e: standalone_binary with binary_path=None & identity=None auto-measures command[0] when it is a regular file!
    auto_measured = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(bin_a),),
            target_kernel="probe",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
        ),
        sanitizer_bin=str(clean_san),
    )
    assert auto_measured.identity is not None
    assert auto_measured.identity.artifact_sha256 == sha_a
    assert auto_measured.identity.sku == "Ascend950DT_9582"

    # R12f: default execution_mode="unknown" MUST ALSO reject binary_path=bin_b when command[0] executes bin_a
    #       (both Python API and real `mindie dbg sanitize` CLI without --execution-mode)!
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(
            SanitizerRunConfig(
                backend="mssanitizer",
                tool="memcheck",
                command=(str(bin_a),),
                target_kernel="probe",
                expected_calls=1,
                binary_path=bin_b,
            ),
            sanitizer_bin=str(clean_san),
        )

    rc_unk_mismatch = main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "mssanitizer",
            "--tool",
            "memcheck",
            "--target-kernel",
            "probe",
            "--binary",
            str(bin_b),
            "--sanitizer-bin",
            str(clean_san),
            "--json",
            "--",
            str(bin_a),
        ]
    )
    assert rc_unk_mismatch == ExitCode.USAGE_ERROR
    assert "binary_identity_mismatch" in json.loads(capsys.readouterr().out)["message"]

    # Default execution_mode="unknown" with non-interpreter ELF command[0] and binary_path=None auto-measures bin_a!
    auto_unk = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(bin_a),),
            target_kernel="probe",
        ),
        sanitizer_bin=str(clean_san),
    )
    assert auto_unk.identity is not None and auto_unk.identity.artifact_sha256 == sha_a

    # Direct-ELF mode with non-interpreter command[0]=bin_a and binary_path=bin_b (not passed as arg) MUST fail closed!
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(
            SanitizerRunConfig(
                backend="mssanitizer",
                tool="memcheck",
                command=(str(bin_a),),
                target_kernel="probe",
                execution_mode="direct_elf",
                binary_path=bin_b,
            ),
            sanitizer_bin=str(clean_san),
        )


@pytest.mark.tier0
def test_r2_04_wrapper_arg_decoupling_and_post_run_binary_mutation_reparse_veto(tmp_path: Path) -> None:
    """R2-04: reject wrapper unused-arg bypass and persist binary_modified_during_sanitizer_run across reparse."""
    bin_a = tmp_path / "image_a.elf"
    bin_b = tmp_path / "image_b.elf"
    bin_a.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x100))
    bin_b.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x200))
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(bin_b.read_bytes()).hexdigest()
    assert sha_a != sha_b

    # Non-interpreter compiled-style wrapper binary receiving image_a as an unused arg.
    compiled_wrapper = tmp_path / "compiled_wrapper_bin"
    compiled_wrapper.write_bytes(b"\x7fELF" + b"\x00" * 60)
    compiled_wrapper.chmod(0o755)

    san_exec = _write_executable_script(
        tmp_path / "san_r2_04.py",
        """\
import os, subprocess, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
if "--" in sys.argv:
    child_cmd = sys.argv[sys.argv.index("--") + 1 :]
    if child_cmd and os.path.basename(child_cmd[0]).startswith("python"):
        res = subprocess.run(child_cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
print("[mssanitizer] Start memcheck sanitizer on kernel probe")
print("[mssanitizer] Sanitizer finished on kernel probe. No error detected.")
print("direct-elf kernel=probe calls=1")
sys.exit(0)
""",
    )

    # 1. Standalone mode MUST reject wrapper taking bin_a as an argument (no _command_args_reference_binary bypass!).
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(
            SanitizerRunConfig(
                backend="mssanitizer",
                tool="memcheck",
                command=(str(compiled_wrapper), str(bin_a)),
                target_kernel="probe",
                expected_calls=1,
                execution_mode="standalone_binary",
                binary_path=bin_a,
            ),
            sanitizer_bin=str(san_exec),
        )

    # 2. Direct-ELF compiled wrapper taking bin_a as an argument WITHOUT a load receipt MUST fail closed!
    with pytest.raises(ValueError, match="binary_identity_mismatch"):
        run_isolated_sanitizer(
            SanitizerRunConfig(
                backend="mssanitizer",
                tool="memcheck",
                command=(str(compiled_wrapper), str(bin_a)),
                target_kernel="probe",
                expected_calls=1,
                execution_mode="direct_elf",
                binary_path=bin_a,
            ),
            sanitizer_bin=str(san_exec),
        )

    # 3. Python wrapper taking bin_a as an unused arg without emitting a load receipt -> ATTRIBUTION_UNKNOWN + veto!
    unused_arg_wrapper = tmp_path / "unused_arg_wrapper.py"
    unused_arg_wrapper.write_text("import sys\n_unused = sys.argv[1]\n", encoding="utf-8")
    rep_no_rcpt_path = tmp_path / "rep_no_rcpt.json"
    rep_no_rcpt = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(sys.executable, str(unused_arg_wrapper), str(bin_a)),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="direct_elf",
            binary_path=bin_a,
        ),
        log_dir=tmp_path / "logs_no_rcpt",
        report_out=rep_no_rcpt_path,
        sanitizer_bin=str(san_exec),
    )
    assert rep_no_rcpt.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert rep_no_rcpt.passed is False
    assert "missing_wrapper_load_receipt" in rep_no_rcpt.producer_veto_reasons
    assert rep_no_rcpt.qualification_scope == "unqualified"
    reparsed_no_rcpt = load_and_reparse_sanitizer_report(
        rep_no_rcpt_path, strict_direct_elf=True, expected_calls=1
    )
    assert reparsed_no_rcpt.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert reparsed_no_rcpt.passed is False
    assert "missing_wrapper_load_receipt" in reparsed_no_rcpt.producer_veto_reasons

    # 4. Python wrapper taking bin_a as unused arg while loading bin_b (emits sha_b receipt) -> VETOED & persists on reparse!
    decoupled_wrapper = tmp_path / "decoupled_wrapper.py"
    decoupled_wrapper.write_text(
        "import hashlib, json, os, pathlib, sys\n"
        f"loaded_sha = hashlib.sha256(pathlib.Path({str(bin_b)!r}).read_bytes()).hexdigest()\n"
        "pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text(\n"
        "    json.dumps({'entry': 'probe', 'loaded_artifact_sha256': loaded_sha}), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    rep_decoupled_path = tmp_path / "rep_decoupled.json"
    rep_decoupled = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(sys.executable, str(decoupled_wrapper), str(bin_a)),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="direct_elf",
            binary_path=bin_a,
        ),
        log_dir=tmp_path / "logs_decoupled",
        report_out=rep_decoupled_path,
        sanitizer_bin=str(san_exec),
    )
    assert rep_decoupled.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert rep_decoupled.passed is False
    assert any("wrapper_load_receipt_mismatch" in r for r in rep_decoupled.producer_veto_reasons)
    reparsed_decoupled = load_and_reparse_sanitizer_report(
        rep_decoupled_path, strict_direct_elf=True, expected_calls=1
    )
    assert reparsed_decoupled.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert reparsed_decoupled.passed is False
    assert any("wrapper_load_receipt_mismatch" in r for r in reparsed_decoupled.producer_veto_reasons)

    # 5. Wrapper genuinely loading bin_a and emitting matching loaded_artifact_sha256 -> PASS!
    honest_wrapper = tmp_path / "honest_wrapper.py"
    honest_wrapper.write_text(
        "import hashlib, json, os, pathlib, sys\n"
        "loaded_sha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()\n"
        "pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text(\n"
        "    json.dumps({'entry': 'probe', 'loaded_artifact_sha256': loaded_sha}), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    rep_honest_path = tmp_path / "rep_honest.json"
    rep_honest = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(sys.executable, str(honest_wrapper), str(bin_a)),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="direct_elf",
            binary_path=bin_a,
        ),
        log_dir=tmp_path / "logs_honest",
        report_out=rep_honest_path,
        sanitizer_bin=str(san_exec),
    )
    assert rep_honest.verdict is Verdict.PASS
    assert rep_honest.passed is True
    assert rep_honest.producer_veto_reasons == ()
    assert rep_honest.qualification_scope == "target_entry_qualified"
    assert rep_honest.target_entry_qualified is True

    # 6. Post-run binary mutation during a clean sanitizer run MUST persist veto and NEVER regain PASS on reparse!
    mutated_bin = tmp_path / "mutated_standalone.elf"
    mutated_bin.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x100))
    mutating_san = _write_executable_script(
        tmp_path / "mutating_san.py",
        f"""\
import pathlib, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
pathlib.Path({str(mutated_bin)!r}).write_bytes(b"TAMPERED-MID-RUN")
print("[mssanitizer] Start memcheck sanitizer on kernel probe")
print("[mssanitizer] Sanitizer finished on kernel probe. No error detected.")
print("direct-elf kernel=probe calls=1")
sys.exit(0)
""",
    )
    rep_mut_path = tmp_path / "rep_mutated.json"
    rep_mut = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(mutated_bin),),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="standalone_binary",
            binary_path=mutated_bin,
        ),
        log_dir=tmp_path / "logs_mut",
        report_out=rep_mut_path,
        sanitizer_bin=str(mutating_san),
    )
    assert rep_mut.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert rep_mut.passed is False
    assert "binary_modified_during_sanitizer_run" in rep_mut.producer_veto_reasons
    saved_mut = json.loads(rep_mut_path.read_text(encoding="utf-8"))
    assert "binary_modified_during_sanitizer_run" in saved_mut["producer_veto_reasons"]

    # Re-parsing the clean raw log MUST NOT regain PASS!
    reparsed_mut = load_and_reparse_sanitizer_report(rep_mut_path, expected_calls=1)
    assert reparsed_mut.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert reparsed_mut.passed is False
    assert "binary_modified_during_sanitizer_run" in reparsed_mut.producer_veto_reasons
    assert "binary_modified_during_sanitizer_run" in reparsed_mut.failure_reasons
    assert reparsed_mut.qualification_scope == "unqualified"
    assert reparsed_mut.target_entry_qualified is False


@pytest.mark.tier0
def test_r2_29_explicit_qualification_scope_separates_process_clean_from_target_entry() -> None:
    """R2-29: explicitly distinguish process_level_clean_completion from target_entry_qualified."""
    clean_cann93 = (
        "========= NPU-CHECK\n"
        "========= ERROR SUMMARY: 0 errors\n"
        "===== npu_check summary =====\n"
        "tool=memcheck errors=0 warnings=0 analysis_complete=true allocations=2 frees=2 device_operations=2\n"
        "callbacks=8 malformed_callbacks=0 framework_errors=0 dropped_messages=0 unconfirmed_launches=false\n"
        "status=ok aclsan_unsubscribe=0 dropped_messages=0 analysis_complete=true report_truncated=false\n"
    )
    # 1. Process-level clean completion without target_kernel -> PASS, process_level_clean_completion=True, target_entry_qualified=False!
    proc_rep = parse_npu_check_output(clean_cann93, tool="memcheck", target_kernel=None, exit_code=0)
    assert proc_rep.verdict is Verdict.PASS
    assert proc_rep.passed is True
    assert proc_rep.qualification_scope == "process_level_clean_completion"
    assert proc_rep.process_level_clean_completion is True
    assert proc_rep.target_entry_qualified is False
    assert proc_rep.to_dict()["qualification_scope"] == "process_level_clean_completion"
    assert proc_rep.to_dict()["target_entry_qualified"] is False
    assert proc_rep.to_dict()["process_level_clean_completion"] is True

    # 2. Same clean CANN 9.3 summary with target_kernel asserted -> UNCOLLECTED, target_entry_qualified=False!
    target_rep = parse_npu_check_output(clean_cann93, tool="memcheck", target_kernel="mem_probe_kernel", exit_code=0)
    assert target_rep.verdict is Verdict.UNCOLLECTED
    assert target_rep.passed is False
    assert target_rep.verified_kernel_hits == 0
    assert target_rep.qualification_scope == "process_level_clean_completion"
    assert target_rep.process_level_clean_completion is True
    assert target_rep.target_entry_qualified is False
    assert "target_entry_not_qualified_by_process_summary" in target_rep.failure_reasons

    # 3. Explicit physical kernel markers with target_kernel -> target_entry_qualified=True!
    explicit_log = (
        "[npu-check] Start memcheck on kernel mem_probe_kernel\n"
        "[npu-check] Finish memcheck on kernel mem_probe_kernel. 0 errors detected.\n"
        "[npu-check] Device sync completed: 0 errors.\n"
    )
    qual_rep = parse_npu_check_output(explicit_log, tool="memcheck", target_kernel="mem_probe_kernel", exit_code=0)
    assert qual_rep.verdict is Verdict.PASS
    assert qual_rep.qualification_scope == "target_entry_qualified"
    assert qual_rep.target_entry_qualified is True
    assert qual_rep.process_level_clean_completion is True


def _build_nested_submissions_receipt(sha: str, depth: int = 20) -> dict[str, object]:
    node: dict[str, object] = {"entry": "probe", "loaded_artifact_sha256": sha}
    for _ in range(depth):
        node = {"submissions": [node]}
    return node


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("case_id", "payload_factory", "expected_reason"),
    [
        (
            "partial_submissions",
            lambda sha: {"submissions": [{"entry": "probe", "loaded_artifact_sha256": sha}, {"entry": "k_rogue"}]},
            "unattributed_submissions_item",
        ),
        (
            "partial_top_level_list",
            lambda sha: [{"entry": "probe", "loaded_artifact_sha256": sha}, {"entry": "k_rogue"}],
            "unattributed_list_item",
        ),
        (
            "partial_kernels_map",
            lambda sha: {"kernels": {"probe": {"loaded_artifact_sha256": sha}, "k_rogue": {"hits": 1}}},
            "unattributed_kernels_entry",
        ),
        (
            "root_sha_with_unattributed_submission",
            lambda sha: {"loaded_artifact_sha256": sha, "submissions": [{"entry": "k_rogue"}]},
            "unattributed_submissions_item",
        ),
        (
            "root_sha_with_unattributed_dispatch_slice",
            lambda sha: {
                "loaded_artifact_sha256": sha,
                "kernels": {
                    "probe": {
                        "loaded_artifact_sha256s": [sha],
                        "dispatch_slices": [
                            {"entry": "probe", "loaded_artifact_sha256": sha},
                            {"entry": "k_rogue", "loaded_artifact_sha256": None},
                        ],
                    }
                },
            },
            "unattributed_dispatch_slices_item",
        ),
        (
            "root_sha_with_empty_submissions",
            lambda sha: {"loaded_artifact_sha256": sha, "submissions": []},
            "empty_submissions",
        ),
        (
            "root_sha_with_empty_sha_list",
            lambda sha: {"loaded_artifact_sha256": sha, "loaded_artifact_sha256s": []},
            "empty_loaded_artifact_sha256s",
        ),
        (
            "root_sha_with_empty_kernels",
            lambda sha: {"loaded_artifact_sha256": sha, "kernels": {}},
            "empty_kernels",
        ),
        (
            "root_sha_with_empty_dispatch_slices",
            lambda sha: {"loaded_artifact_sha256": sha, "dispatch_slices": []},
            "empty_dispatch_slices",
        ),
        (
            "nonzero_unattributed_runtime_exec_hits",
            lambda sha: {
                "loaded_artifact_sha256": sha,
                "kernels": {"probe": {"unattributed_runtime_exec_hits": 1, "loaded_artifact_sha256s": [sha]}},
            },
            "unattributed_runtime_exec_hits=1",
        ),
        (
            "excessive_nesting_depth",
            _build_nested_submissions_receipt,
            "max_depth_exceeded",
        ),
    ],
)
def test_r2_04_wrapper_load_receipt_rejects_partial_attribution_and_empty_collections(
    tmp_path: Path,
    case_id: str,
    payload_factory: Callable[[str], object],
    expected_reason: str,
) -> None:
    """R2-04: every nested submission/list/kernel leaf MUST be independently attributed; empty collections MUST fail closed."""
    bin_a = tmp_path / f"{case_id}_image.elf"
    bin_a.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x100))
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    receipt_json = json.dumps(payload_factory(sha_a))

    san_exec = _write_executable_script(
        tmp_path / f"san_{case_id}.py",
        """\
import os, subprocess, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
if "--" in sys.argv:
    child_cmd = sys.argv[sys.argv.index("--") + 1 :]
    if child_cmd and os.path.basename(child_cmd[0]).startswith("python"):
        res = subprocess.run(child_cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
print("[mssanitizer] Start memcheck sanitizer on kernel probe")
print("[mssanitizer] Sanitizer finished on kernel probe. No error detected.")
print("direct-elf kernel=probe calls=1")
sys.exit(0)
""",
    )
    wrapper = tmp_path / f"wrapper_{case_id}.py"
    wrapper.write_text(
        "import os, pathlib\n"
        f"pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text({receipt_json!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )
    rep_path = tmp_path / f"rep_{case_id}.json"
    rep = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(sys.executable, str(wrapper), str(bin_a)),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="direct_elf",
            binary_path=bin_a,
        ),
        log_dir=tmp_path / f"logs_{case_id}",
        report_out=rep_path,
        sanitizer_bin=str(san_exec),
    )
    assert rep.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert rep.passed is False
    assert rep.qualification_scope == "unqualified"
    assert any(expected_reason in r for r in rep.producer_veto_reasons), rep.producer_veto_reasons

    reparsed = load_and_reparse_sanitizer_report(rep_path, strict_direct_elf=True, expected_calls=1)
    assert reparsed.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert reparsed.passed is False
    assert any(expected_reason in r for r in reparsed.producer_veto_reasons), reparsed.producer_veto_reasons


@pytest.mark.tier0
def test_r2_04_wrapper_load_receipt_accepts_fully_attributed_nested_kernel_receipt(tmp_path: Path) -> None:
    """R2-04: fully attributed nested mindie.kernel-hit-receipt/1 payload passes cleanly."""
    bin_a = tmp_path / "nested_ok.elf"
    bin_a.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x100))
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    nested_payload = json.dumps(
        {
            "schema": "mindie.kernel-hit-receipt/1",
            "loaded_artifact_sha256": sha_a,
            "loaded_artifact_sha256s": [sha_a],
            "kernels": {
                "probe_k": {
                    "unattributed_runtime_exec_hits": 0,
                    "loaded_artifact_sha256s": [sha_a],
                    "entries": ["probe"],
                    "submissions": [{"entry": "probe", "loaded_artifact_sha256": sha_a}],
                    "dispatch_slices": [{"entry": "probe", "loaded_artifact_sha256": sha_a, "hits": 1}],
                }
            },
        }
    )

    san_exec = _write_executable_script(
        tmp_path / "san_nested_ok.py",
        """\
import os, subprocess, sys
if "--version" in sys.argv:
    print("mssanitizer 9.3.0")
    sys.exit(0)
if "--" in sys.argv:
    child_cmd = sys.argv[sys.argv.index("--") + 1 :]
    if child_cmd and os.path.basename(child_cmd[0]).startswith("python"):
        res = subprocess.run(child_cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
print("[mssanitizer] Start memcheck sanitizer on kernel probe")
print("[mssanitizer] Sanitizer finished on kernel probe. No error detected.")
print("direct-elf kernel=probe calls=1")
sys.exit(0)
""",
    )
    wrapper = tmp_path / "wrapper_nested_ok.py"
    wrapper.write_text(
        "import os, pathlib\n"
        f"pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text({nested_payload!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )
    rep_path = tmp_path / "rep_nested_ok.json"
    rep = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(sys.executable, str(wrapper), str(bin_a)),
            target_kernel="probe",
            expected_calls=1,
            execution_mode="direct_elf",
            binary_path=bin_a,
        ),
        log_dir=tmp_path / "logs_nested_ok",
        report_out=rep_path,
        sanitizer_bin=str(san_exec),
    )
    assert rep.verdict is Verdict.PASS
    assert rep.passed is True
    assert rep.producer_veto_reasons == ()
    assert rep.qualification_scope == "target_entry_qualified"
    reparsed = load_and_reparse_sanitizer_report(rep_path, strict_direct_elf=True, expected_calls=1)
    assert reparsed.verdict is Verdict.PASS
    assert reparsed.passed is True
