# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-log and process-isolation tests for CANN 9.3.0 mssanitizer runner."""

from __future__ import annotations

import json
import stat
import struct
import sys
import time
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, pid_is_alive, run_owned
from mindie_agent.kernel.target_kit.sanitizer_runner import (
    SANITIZER_REPORT_SCHEMA,
    SanitizerRunConfig,
    parse_mssanitizer_output,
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


def test_parse_real_clean_memcheck_and_synccheck_logs() -> None:
    report = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG,
        tool="memcheck",
        min_expected_hits=1,
        exit_code=0,
    )
    assert report.schema == SANITIZER_REPORT_SCHEMA
    assert report.passed is True
    assert report.failure_reasons == ()
    assert report.verified_kernel_hits == 4
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.findings == ()

    # CANN 9.3.0 --kernel-name substring match verifies target kernel hit filtering.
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
    assert sync_report.error_count == 0
    assert sync_report.warning_count == 0


def test_anti_false_pass_rejects_zero_hits_and_tool_mismatch_on_rc0() -> None:
    noop_report = parse_mssanitizer_output(
        _REAL_NOOP_ZERO_HIT_LOG,
        tool="memcheck",
        min_expected_hits=1,
        exit_code=0,
    )
    assert noop_report.passed is False
    assert noop_report.verified_kernel_hits == 0
    assert noop_report.failure_reasons == ("zero_or_insufficient_kernel_hits",)

    missing_target = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG,
        tool="memcheck",
        target_kernel="non_existent_kernel_xyz",
        min_expected_hits=1,
        exit_code=0,
    )
    assert missing_target.passed is False
    assert missing_target.verified_kernel_hits == 0
    assert missing_target.failure_reasons == ("zero_or_insufficient_kernel_hits",)

    # Tool mismatch: memcheck log must never certify a synccheck run.
    wrong_tool = parse_mssanitizer_output(
        _REAL_CLEAN_MEMCHECK_LOG,
        tool="synccheck",
        min_expected_hits=1,
        exit_code=0,
    )
    assert wrong_tool.passed is False
    assert wrong_tool.verified_kernel_hits == 0
    assert wrong_tool.failure_reasons == ("zero_or_insufficient_kernel_hits",)

    # Insufficient hit count when min_expected_hits > observed hits.
    too_few = parse_mssanitizer_output(
        _REAL_CLEAN_SYNCCHECK_LOG,
        tool="synccheck",
        target_kernel="vec_add_kernel",
        min_expected_hits=3,
        exit_code=0,
    )
    assert too_few.passed is False
    assert too_few.verified_kernel_hits == 1
    assert too_few.failure_reasons == ("zero_or_insufficient_kernel_hits",)


def test_anti_false_pass_rejects_real_oob_memcheck_and_racecheck_on_rc0() -> None:
    oob = parse_mssanitizer_output(
        _REAL_OOB_MEMCHECK_RC0_LOG,
        tool="memcheck",
        target_kernel="oob_big_kernel",
        min_expected_hits=1,
        exit_code=0,
    )
    assert oob.passed is False
    assert oob.exit_code == 0
    assert oob.verified_kernel_hits == 1
    assert oob.error_count == 1
    assert oob.warning_count == 0
    assert oob.failure_reasons == ("silent_rc0_hazard_detected",)
    assert len(oob.findings) == 1
    f = oob.findings[0]
    assert f.severity == "error"
    assert f.category == "illegal_write"
    assert f.pc_hex == "0x268"
    assert f.offset_hex == "0x1201a5a00200"
    assert f.source_location == "/workspace/npuir/bishengir/lib/Template/include/RegBase/DMAUtils.h:476"

    race = parse_mssanitizer_output(
        _REAL_RACECHECK_RC0_LOG,
        tool="racecheck",
        target_kernel="race_kernel",
        min_expected_hits=1,
        exit_code=0,
    )
    assert race.passed is False
    assert race.exit_code == 0
    assert race.verified_kernel_hits == 1
    assert race.error_count == 3
    assert race.failure_reasons == ("silent_rc0_hazard_detected",)
    assert [item.category for item in race.findings] == ["race_hazard", "race_hazard", "race_hazard"]
    assert [item.pc_hex for item in race.findings] == ["0x29c", "0x29c", "0x1bc"]
    assert all(item.offset_hex == "0x1201a1a00000" for item in race.findings)


def test_anti_false_pass_catches_42_oob_warnings_rc0_trap_and_sync_warnings() -> None:
    # Directly mirrors the real qsa 3-row short request failure: rc=0 + 42 OOB warnings.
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
    report = parse_mssanitizer_output(
        qsa_log,
        tool="memcheck",
        target_kernel="qsa_decode_short",
        min_expected_hits=1,
        exit_code=0,
    )
    assert report.passed is False
    assert report.exit_code == 0
    assert report.verified_kernel_hits == 1
    assert report.error_count == 0
    assert report.warning_count == 42
    assert report.failure_reasons == ("silent_rc0_hazard_detected",)
    assert report.findings[0].category == "out_of_bounds"
    assert report.findings[0].offset_hex == "0x400"
    assert report.findings[0].pc_hex == "0x1a0"

    # Sync hazard warning on rc=0 must also fail closed.
    sync_warn_log = (
        "[mssanitizer] Start synccheck sanitizer on kernel qsa_decode_short\n"
        "====== WARNING: Redundant SetFlag/WaitFlag sync hazard detected in qsa_decode_short\n"
        "======    code in pc current 0x310 (serialNo:9)\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_decode_short. No error detected.\n"
    )
    sync_report = parse_mssanitizer_output(
        sync_warn_log,
        tool="synccheck",
        target_kernel="qsa_decode_short",
        exit_code=0,
    )
    assert sync_report.passed is False
    assert sync_report.warning_count == 1
    assert sync_report.findings[0].category == "sync_hazard"
    assert sync_report.findings[0].pc_hex == "0x310"
    assert sync_report.failure_reasons == ("silent_rc0_hazard_detected",)


def test_unused_memory_warning_vs_leak_error_distinction() -> None:
    # Informational unused-memory warning alone does not trigger hazard failure,
    # whereas LeakCheck ERROR in the real captured log fails closed.
    report_with_leak = parse_mssanitizer_output(
        _REAL_UNUSED_AND_LEAK_LOG,
        tool="memcheck",
        target_kernel="oob_edge_kernel",
        exit_code=0,
    )
    assert report_with_leak.passed is False
    assert report_with_leak.warning_count == 2
    assert report_with_leak.error_count == 1
    assert report_with_leak.failure_reasons == ("silent_rc0_hazard_detected",)
    assert [f.category for f in report_with_leak.findings] == [
        "unused_memory",
        "unused_memory",
        "memory_leak",
    ]

    unused_only = _REAL_UNUSED_AND_LEAK_LOG.split("====== ERROR: LeakCheck", 1)[0]
    report_unused = parse_mssanitizer_output(
        unused_only,
        tool="memcheck",
        target_kernel="oob_edge_kernel",
        exit_code=0,
    )
    assert report_unused.passed is True
    assert report_unused.warning_count == 2
    assert report_unused.error_count == 0


def test_nonzero_exit_and_summary_error_fail_closed() -> None:
    nonzero_clean = parse_mssanitizer_output(
        _REAL_CLEAN_SYNCCHECK_LOG,
        tool="synccheck",
        target_kernel="vec_add_kernel",
        exit_code=1,
    )
    assert nonzero_clean.passed is False
    assert nonzero_clean.failure_reasons == ("nonzero_exit_code",)

    nonzero_oob = parse_mssanitizer_output(
        _REAL_OOB_MEMCHECK_RC0_LOG,
        tool="memcheck",
        target_kernel="oob_big_kernel",
        exit_code=77,
    )
    assert nonzero_oob.passed is False
    assert nonzero_oob.failure_reasons == ("nonzero_exit_code", "sanitizer_hazard_detected")

    summary_only_error = (
        "[mssanitizer] Start memcheck sanitizer on kernel truncated_k\n"
        "[mssanitizer] Sanitizer finished on kernel truncated_k. See all detected errors above.\n"
    )
    summary_report = parse_mssanitizer_output(
        summary_only_error,
        tool="memcheck",
        target_kernel="truncated_k",
        exit_code=0,
    )
    assert summary_report.passed is False
    assert summary_report.failure_reasons == ("silent_rc0_hazard_detected",)


def test_unfinished_launch_and_hazard_dominating_clean_summary_fail_closed() -> None:
    # 1. One completed target launch followed by an unfinished second launch MUST FAIL even with rc=0!
    dangling_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_kernel\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_kernel. No error detected.\n"
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_kernel\n"
    )
    dangling = parse_mssanitizer_output(
        dangling_log,
        tool="memcheck",
        target_kernel="qsa_kernel",
        min_expected_hits=1,
        exit_code=0,
    )
    assert dangling.passed is False
    assert dangling.verified_kernel_hits == 1
    assert dangling.unfinished_kernel_launches == 1
    assert "unfinished_target_kernel_launches" in dangling.failure_reasons

    # 2. Hazard diagnostic (`====== ERROR: illegal write`) ALWAYS dominates a clean `No error detected.` finish line!
    contradictory_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_kernel\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in qsa_kernel\n"
        "======    in block aiv(0) on device 0\n"
        "======    code in pc current 0xb4 (serialNo:13)\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_kernel. No error detected.\n"
    )
    contradictory = parse_mssanitizer_output(
        contradictory_log,
        tool="memcheck",
        target_kernel="qsa_kernel",
        min_expected_hits=1,
        exit_code=0,
    )
    assert contradictory.passed is False
    assert contradictory.error_count == 1
    assert "silent_rc0_hazard_detected" in contradictory.failure_reasons
    assert contradictory.findings[0].core_type == "AIV"
    assert contradictory.findings[0].kernel_name == "qsa_kernel"


def test_timeout_isolation_kills_hung_process_group_and_grandchild(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "grandchild.pid"
    hanging_sanitizer = _write_executable_script(
        tmp_path / "hanging_mssanitizer.py",
        f"""\
import subprocess, sys, time
print("[mssanitizer] Start racecheck sanitizer on kernel hung_qsa_kernel", flush=True)
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(child_pid_file)!r}, "w", encoding="utf-8") as fh:
    fh.write(str(grandchild.pid))
time.sleep(60)
""",
    )
    log_dir = tmp_path / "logs"
    cfg = SanitizerRunConfig(
        tool="racecheck",
        command=(sys.executable, "-c", "print('noop')"),
        target_kernel="hung_qsa_kernel",
        min_expected_hits=1,
        timeout_s=1.8,
        cwd=tmp_path,
    )
    started = time.monotonic()
    report = run_isolated_sanitizer(
        cfg,
        log_dir=log_dir,
        sanitizer_bin=str(hanging_sanitizer),
    )
    wall_s = time.monotonic() - started

    assert report.timed_out is True
    assert report.passed is False
    assert "sanitizer_timeout" in report.failure_reasons
    assert "zero_or_insufficient_kernel_hits" in report.failure_reasons
    assert wall_s < 8.0
    assert report.raw_log_path is not None
    saved = Path(report.raw_log_path)
    assert saved.is_file()
    assert "hung_qsa_kernel" in saved.read_text(encoding="utf-8")

    # Verify the grandchild process spawned inside the sanitizer process group was killed.
    assert child_pid_file.is_file(), "hanging sanitizer did not spawn grandchild before timeout"
    grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        if not pid_is_alive(grandchild_pid):
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"grandchild pid {grandchild_pid} survived process-group kill"


def test_automatic_pc_symbolization_via_callback_and_llvm_symbolizer_executable(tmp_path: Path) -> None:
    stripped_oob_sanitizer = _write_executable_script(
        tmp_path / "stripped_mssanitizer.py",
        """\
import sys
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

    # 1. Callback symbolization path.
    def _resolve_pc(binary: Path, pc_hex: str) -> str | None:
        if binary == device_elf and pc_hex == "0xb4":
            return "qsa_decode.asc:188"
        return None

    cfg = SanitizerRunConfig(
        tool="memcheck",
        command=(sys.executable, "-c", "pass"),
        target_kernel="qsa_decode_kernel",
        binary_path=device_elf,
        timeout_s=10.0,
    )
    report_cb = run_isolated_sanitizer(
        cfg,
        log_dir=tmp_path / "cb_logs",
        sanitizer_bin=str(stripped_oob_sanitizer),
        symbolize_fn=_resolve_pc,
    )
    assert report_cb.passed is False
    assert report_cb.failure_reasons == ("silent_rc0_hazard_detected",)
    assert len(report_cb.findings) == 1
    assert report_cb.findings[0].pc_hex == "0xb4"
    assert report_cb.findings[0].source_location == "qsa_decode.asc:188"

    # 2. Direct-ELF through shared PcSourceMapper + real subprocess llvm-symbolizer JSON protocol path.
    real_json_symbolizer = _write_executable_script(
        tmp_path / "llvm_symbolizer_json.py",
        """\
import json, sys
# Verify expected CLI flags passed by PcSourceMapper.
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
    report_sym = run_isolated_sanitizer(
        cfg,
        sanitizer_bin=str(stripped_oob_sanitizer),
        symbolizer_bin=str(real_json_symbolizer),
    )
    assert report_sym.passed is False
    assert report_sym.findings[0].pc_hex == "0xb4"
    assert report_sym.findings[0].source_location == "/src/kernels/qsa_decode.asc:214"

    # 3. Fat `.so` with embedded AIC + AIV device ELFs extracts & disambiguates via PcSourceMapper!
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
    assert report_fat.findings[0].core_type == "AIV"
    assert report_fat.findings[0].source_location == "/src/kernels/qsa_decode_aiv.asc:312"

    # Standalone symbolize_findings preserves already-resolved locations.
    preserved = symbolize_findings(
        report_sym.findings,
        device_elf,
        symbolize_fn=lambda _p, _pc: "should_not_overwrite.asc:1",
    )
    assert preserved[0].source_location == "/src/kernels/qsa_decode.asc:214"


def test_cli_entrypoint_json_pass_and_zero_hit_fail(tmp_path: Path) -> None:
    clean_sanitizer = _write_executable_script(
        tmp_path / "clean_mssanitizer.py",
        """\
import sys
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
    env_overrides = (("PYTHONPATH", str(repo_root)),)

    pass_run = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-m",
                "mindie_agent.kernel.target_kit.sanitizer_runner",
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
            env_overrides=env_overrides,
        )
    )
    assert pass_run.exit_code == 0, pass_run.stderr.decode("utf-8", errors="replace")
    pass_payload = json.loads(pass_run.stdout.decode("utf-8"))
    assert pass_payload["schema"] == SANITIZER_REPORT_SCHEMA
    assert pass_payload["passed"] is True
    assert pass_payload["verified_kernel_hits"] == 1
    assert pass_payload["failure_reasons"] == []

    fail_run = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-m",
                "mindie_agent.kernel.target_kit.sanitizer_runner",
                "--tool",
                "memcheck",
                "--target-kernel",
                "non_existent_kernel_xyz",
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
            env_overrides=env_overrides,
        )
    )
    assert fail_run.exit_code == 1
    fail_payload = json.loads(fail_run.stdout.decode("utf-8"))
    assert fail_payload["passed"] is False
    assert fail_payload["verified_kernel_hits"] == 0
    assert fail_payload["failure_reasons"] == ["zero_or_insufficient_kernel_hits"]


    # CLI --min-hits 0 MUST be rejected (never allow passing an empty run).
    min_hits_zero_run = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-m",
                "mindie_agent.kernel.target_kit.sanitizer_runner",
                "--tool",
                "memcheck",
                "--min-hits",
                "0",
                "--sanitizer-bin",
                str(clean_sanitizer),
                "--",
                sys.executable,
                "-c",
                "print('ok')",
            ),
            deadline=Deadline.from_timeout(20.0),
            cwd=tmp_path,
            env_overrides=env_overrides,
        )
    )
    assert min_hits_zero_run.exit_code != 0
    assert b"min_expected_hits" in min_hits_zero_run.stderr


def test_config_and_parser_input_validation() -> None:
    bad_tool: object = "invalid"
    with pytest.raises(ValueError, match="unsupported sanitizer tool"):
        SanitizerRunConfig(tool=bad_tool, command=("echo", "hi"))
    with pytest.raises(ValueError, match="non-empty tuple"):
        SanitizerRunConfig(tool="memcheck", command=())
    with pytest.raises(ValueError, match="min_expected_hits"):
        SanitizerRunConfig(tool="memcheck", command=("echo", "hi"), min_expected_hits=0)
    with pytest.raises(ValueError, match="min_expected_hits"):
        SanitizerRunConfig(tool="memcheck", command=("echo", "hi"), min_expected_hits=-1)
    with pytest.raises(ValueError, match="min_expected_hits"):
        parse_mssanitizer_output("", tool="memcheck", min_expected_hits=0)
    with pytest.raises(ValueError, match="timeout_s"):
        SanitizerRunConfig(tool="memcheck", command=("echo", "hi"), timeout_s=0.0)
    with pytest.raises(ValueError, match="unsupported sanitizer tool"):
        parse_mssanitizer_output("", tool="initcheck")
