# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for `mindie_agent.debugger.exception_dump` and `mindie dbg exception`."""

from __future__ import annotations

import ast
import hashlib
import json
import stat
import struct
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.outcome import ExitCode
from mindie_agent.debugger.cli import DEBUGGER_COMBO_VALIDATORS, resolve_exception_request
from mindie_agent.debugger.exception_dump import (
    PcSourceMapper,
    diagnose_fault_log,
    diagnose_fault_log_file,
    extract_fault_pcs,
    find_text_base_offset,
    parse_llvm_symbolizer_json,
    symbolize_device_fault,
    symbolize_pcs,
)


def _align(value: int, step: int = 8) -> int:
    return (value + step - 1) & ~(step - 1)


def _build_device_elf(
    *,
    text_vma: int = 0,
    text_size: int = 0xF0,
    include_debug_line: bool = True,
    func_symbols: tuple[tuple[str, int, int, int], ...] = (("diag_probe_kernel", 0, 0xEC, 1),),
) -> bytes:
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")
    sym = struct.Struct("<IBBHQQ")

    text_bytes = b"\x00\x00\x60\x41" * (text_size // 4)
    strtab_parts = [b"\x00"]
    sym_entries = [sym.pack(0, 0, 0, 0, 0, 0)]

    synthetic_name = b".ParamSummary_diag_probe_kernel"
    synthetic_off = sum(len(part) for part in strtab_parts)
    strtab_parts.append(synthetic_name + b"\x00")
    sym_entries.append(sym.pack(synthetic_off, (0 << 4) | 1, 0, 1, text_vma + 0x10, 16))

    for name, rel_addr, size, bind in func_symbols:
        name_off = sum(len(part) for part in strtab_parts)
        strtab_parts.append(name.encode("ascii") + b"\x00")
        sym_entries.append(sym.pack(name_off, (bind << 4) | 2, 0, 1, text_vma + rel_addr, size))

    strtab_bytes = b"".join(strtab_parts)
    symtab_bytes = b"".join(sym_entries)

    section_specs: list[tuple[str, int, int, int, bytes, int, int, int]] = [
        (".text", 1, 6, text_vma, text_bytes, 0, 4, 0),
        (".ascend.meta.diag_probe_kernel", 7, 0, 0, b"\x10\x00\x0c\x00" + b"\x00" * 12, 0, 4, 0),
    ]
    if include_debug_line:
        section_specs.append((".debug_line", 1, 0, 0, b"\x01\x02\x03\x04\x05\x06\x07\x08", 0, 1, 0))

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

    header = elf_hdr.pack(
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
    program = phdr.pack(1, 5, text_file_off, text_vma, text_vma, len(text_bytes), len(text_bytes), 0x1000)
    body[0 : elf_hdr.size] = header
    body[phoff : phoff + phdr.size] = program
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


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.mark.tier0
def test_exception_dump_has_zero_kernel_imports() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src_file = repo_root / "mindie_agent" / "debugger" / "exception_dump.py"
    tree = ast.parse(src_file.read_text(encoding="utf-8"), filename=str(src_file))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    kernel_imports = [mod for mod in imported if mod.startswith("mindie_agent.kernel")]
    assert kernel_imports == []
    assert ("dbg", "exception") in DEBUGGER_COMBO_VALIDATORS


@pytest.mark.tier0
def test_extract_fault_pcs_handles_plog_507015_507035_and_mssanitizer() -> None:
    log_text = """
[ERROR] IDEDD(79960,python):2026-12-17 exception info dump args data, addr:0x120057200000; size:4194304 bytes
[ERROR] RUNTIME(79960,python):2026-12-17 ExecuteOpExceptionCallback, binHandle=0xaaaaddbe0bc0, retcode=507015
[ERROR] RUNTIME(79960,python):2026-12-17 aicore exception pc_start=0x124080000000, current_pc=0x1240800000d0, err_type=0x20
[ERROR] RUNTIME(79960,python):2026-12-17 rtStreamSynchronize:ErrCode=507035, desc=[vector core exception], InnerCode=0x715005e
[ERROR] RUNTIME(79960,python):2026-12-17 aiv exception pc_start[0x124080001000], current_pc[0x1240800010dc]
====== ERROR: illegal read of size 4
======    at 0x000000c4 (core_type=AIV, pc=0xc4, offset=0xc4)
[ERROR] RUNTIME(79960,python):2026-12-17 kernel fault at pc=0x0
"""
    records = extract_fault_pcs(log_text)
    assert len(records) == 4

    assert records[0].pc_hex == "0x1240800000d0"
    assert records[0].offset_bytes == 0xD0
    assert records[0].error_code == "507015"
    assert records[0].core_type == "AIC"
    assert records[0].address_kind == "pc_with_base"
    assert records[0].pc_start_hex == "0x124080000000"

    assert records[1].pc_hex == "0x1240800010dc"
    assert records[1].offset_bytes == 0xDC
    assert records[1].error_code == "507035"
    assert records[1].core_type == "AIV"

    assert records[2].pc_hex == "0xc4"
    assert records[2].offset_bytes == 0xC4
    assert records[2].error_code == "mssanitizer:illegal_read"
    assert records[2].core_type == "AIV"
    assert records[2].address_kind == "relative_offset"

    assert records[3].pc_hex == "0x0"
    assert records[3].offset_bytes is None
    assert records[3].error_code is None
    assert records[3].core_type is None


@pytest.mark.tier0
def test_extract_fault_pcs_ignores_gm_data_addr_preserves_pc_current_and_resets_context() -> None:
    log_text = """\
[ERROR] RUNTIME(1,python): retcode=507015
[ERROR] RUNTIME(1,python): aicore exception pc_start=0x124080000000, current_pc=0x124080000020

[mssanitizer] Start memcheck sanitizer on kernel oob_big_kernel
====== ERROR: illegal write of size 256
======    at 0x12400000 on GM in oob_big_kernel
======    in block aiv(0) on device 0
======    code in pc current 0xb4 (serialNo:15)

====== ERROR: illegal read of size 4
======    at 0x12500000 on GM in second_kernel
======    in block aic(0) on device 0
======    code in pc current 0x40 (serialNo:19)
[mssanitizer] Sanitizer finished on kernel oob_big_kernel. See all detected errors above.
"""
    records = extract_fault_pcs(log_text)
    assert [r.pc_hex for r in records] == ["0x124080000020", "0xb4", "0x40"]

    assert records[0].offset_bytes == 0x20
    assert records[0].error_code == "507015"
    assert records[0].core_type == "AIC"

    assert records[1].pc_hex == "0xb4"
    assert records[1].offset_bytes is None
    assert records[1].error_code == "mssanitizer:illegal_write"
    assert records[1].core_type == "AIV"
    assert records[1].entry_name == "oob_big_kernel"

    assert records[2].pc_hex == "0x40"
    assert records[2].offset_bytes is None
    assert records[2].error_code == "mssanitizer:illegal_read"
    assert records[2].core_type == "AIC"
    assert records[2].entry_name == "second_kernel"


@pytest.mark.tier0
def test_fat_binary_disambiguates_by_core_and_entry_and_reports_ambiguity(tmp_path: Path) -> None:
    fat_so = tmp_path / "mix_fat.so"
    fat_so.write_bytes(_build_host_so())
    aic_elf_bytes = _build_device_elf(
        text_vma=0x0,
        text_size=0x100,
        include_debug_line=True,
        func_symbols=(("my_mix_kernel_mix_aic", 0, 0xEC, 1),),
    )
    aiv_elf_bytes = _build_device_elf(
        text_vma=0x0,
        text_size=0x100,
        include_debug_line=True,
        func_symbols=(("my_mix_kernel_mix_aiv", 0, 0xEC, 1),),
    )

    objdump_cli = _write_executable(
        tmp_path / "mix_msobjdump.py",
        f"""
import sys
from pathlib import Path
args = sys.argv[1:]
out_dir = Path(args[args.index("-o") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "mix_fat.so.0.mix_aic.o").write_bytes({aic_elf_bytes!r})
(out_dir / "mix_fat.so.1.mix_aiv.o").write_bytes({aiv_elf_bytes!r})
""",
    )
    symbolizer_cli = _write_executable(
        tmp_path / "mix_llvm_symbolizer.py",
        """
import json, sys
args = sys.argv[1:]
e_idx = args.index("-e")
mod = args[e_idx + 1]
addrs = args[e_idx + 2:]
is_aiv = "aiv" in mod.lower()
rows = [
    {
        "Address": addr,
        "ModuleName": mod,
        "Symbol": [
            {
                "FileName": "/work/aiv_stage.asc" if is_aiv else "/work/aic_stage.asc",
                "FunctionName": "my_mix_kernel_mix_aiv" if is_aiv else "my_mix_kernel_mix_aic",
                "Line": 88 if is_aiv else 24,
                "Column": 5 if is_aiv else 3,
            }
        ],
    }
    for addr in addrs
]
print(json.dumps(rows))
""",
    )

    mapper = PcSourceMapper(symbolizer=str(symbolizer_cli), objdump=str(objdump_cli), timeout_s=10.0)

    ambig = mapper.symbolize_pcs(fat_so, [0xB4])
    assert len(ambig) == 1
    assert ambig[0].status == "ambiguous"
    assert ambig[0].ambiguous is True
    assert ambig[0].frames == ()
    assert len(ambig[0].candidates) == 2
    assert {c.frames[0].file for c in ambig[0].candidates} == {"/work/aic_stage.asc", "/work/aiv_stage.asc"}

    aiv_only = mapper.symbolize_pcs(fat_so, [0xB4], core_type="AIV")
    assert aiv_only[0].status == "resolved"
    assert aiv_only[0].ambiguous is False
    assert aiv_only[0].frames[0].file == "/work/aiv_stage.asc"
    assert aiv_only[0].frames[0].line == 88

    aic_only = mapper.symbolize_pcs(fat_so, [0xB4], entry_name="my_mix_kernel_mix_aic")
    assert aic_only[0].status == "resolved"
    assert aic_only[0].ambiguous is False
    assert aic_only[0].frames[0].file == "/work/aic_stage.asc"
    assert aic_only[0].frames[0].line == 24

    san_log = (
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x12400000 on GM in my_mix_kernel\n"
        "======    in block aiv(0) on device 0\n"
        "======    code in pc current 0xb4 (serialNo:15)\n"
    )
    diag = mapper.diagnose_fault_log(fat_so, san_log)
    assert diag.status == "resolved"
    assert diag.symbolization_incomplete is False
    assert len(diag.faults) == 1
    assert diag.faults[0].pc_hex == "0xb4"
    assert diag.faults[0].frames[0].file == "/work/aiv_stage.asc"
    assert diag.faults[0].frames[0].line == 88


@pytest.mark.tier0
def test_parse_llvm_symbolizer_json_array_and_ndjson_formats() -> None:
    cann93_array = json.dumps(
        [
            {
                "Address": "0xd0",
                "ModuleName": "direct_lineinfo.elf",
                "Symbol": [
                    {
                        "Column": 14,
                        "Discriminator": 0,
                        "FileName": "/tmp/mk_real_s2/probe/test_kernel.asc",
                        "FunctionName": "helper_accumulate",
                        "Line": 5,
                        "StartAddress": "0xd0",
                        "StartFileName": "",
                        "StartLine": 0,
                    },
                    {
                        "Column": 9,
                        "Discriminator": 0,
                        "FileName": "/tmp/mk_real_s2/probe/test_kernel.asc",
                        "FunctionName": "",
                        "Line": 11,
                        "StartAddress": "0xd0",
                        "StartFileName": "",
                        "StartLine": 0,
                    },
                ],
            }
        ]
    )
    parsed = parse_llvm_symbolizer_json(cann93_array)
    assert len(parsed) == 1
    addr, frames = parsed[0]
    assert addr == "0xd0"
    assert len(frames) == 2
    assert frames[0].function == "helper_accumulate"
    assert (frames[0].line, frames[0].column) == (5, 14)
    assert (frames[1].line, frames[1].column) == (11, 9)

    ndjson = "\n".join(
        [
            json.dumps({"Address": "0xc4", "Symbol": [{"FileName": "k.asc", "FunctionName": "k_main", "Line": 10, "Column": 4}]}),
            json.dumps({"Address": "0xe8", "Symbol": [{"FileName": "k.asc", "FunctionName": "k_main", "Line": 13, "Column": 1}]}),
        ]
    )
    parsed_nd = parse_llvm_symbolizer_json(ndjson)
    assert [row[0] for row in parsed_nd] == ["0xc4", "0xe8"]

    with pytest.raises(RuntimeError, match="failed"):
        parse_llvm_symbolizer_json(json.dumps([{"Address": "0x0", "Error": {"Message": "failed to read ELF"}}]))


@pytest.mark.tier0
def test_find_text_base_offset_symbolization_and_dbg_exception_cli(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    direct_bytes = _build_device_elf(text_vma=0x1000, text_size=0xF0, include_debug_line=True)
    direct_elf = tmp_path / "direct_vma1000.elf"
    direct_elf.write_bytes(direct_bytes)
    direct_sha = hashlib.sha256(direct_bytes).hexdigest()
    assert find_text_base_offset(direct_elf) == 0x1000

    noline_elf = tmp_path / "direct_noline.elf"
    noline_elf.write_bytes(_build_device_elf(text_vma=0x0, text_size=0xF0, include_debug_line=False))
    assert find_text_base_offset(noline_elf) == 0x0

    fat_so = tmp_path / "fat_kernel.so"
    fat_so.write_bytes(_build_host_so())
    embedded_bytes = _build_device_elf(text_vma=0x0, text_size=0x100, include_debug_line=True)

    objdump_cli = _write_executable(
        tmp_path / "msobjdump_cli.py",
        f"""
import sys
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "--extract-elf" and args[2] == "-o", args
out_dir = Path(args[3])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "fat_kernel.so.aicore.o").write_bytes({embedded_bytes!r})
""",
    )
    symbolizer_cli = _write_executable(
        tmp_path / "llvm_symbolizer_cli.py",
        """
import json, sys
args = sys.argv[1:]
assert "--inlining" in args and "--demangle" in args and "--output-style=JSON" in args
e_idx = args.index("-e")
addrs = args[e_idx + 2:]
rows = []
for addr in addrs:
    val = int(addr, 0)
    if val in (0x10D0, 0xD0):
        rows.append({
            "Address": addr,
            "ModuleName": args[e_idx + 1],
            "Symbol": [
                {"FileName": "/work/test_kernel.asc", "FunctionName": "helper_accumulate", "Line": 5, "Column": 14},
                {"FileName": "/work/test_kernel.asc", "FunctionName": "", "Line": 11, "Column": 9},
            ],
        })
    elif val == 0x10:
        rows.append({
            "Address": addr,
            "ModuleName": args[e_idx + 1],
            "Symbol": [
                {"FileName": "/work/test_kernel.asc", "FunctionName": ".ParamSummary_diag_probe_kernel", "Line": 9, "Column": 1},
            ],
        })
    else:
        rows.append({"Address": addr, "ModuleName": args[e_idx + 1], "Symbol": [{"FileName": "", "FunctionName": "", "Line": 0, "Column": 0}]})
print(json.dumps(rows))
""",
    )

    mapper = PcSourceMapper(symbolizer=str(symbolizer_cli), objdump=str(objdump_cli), timeout_s=10.0)
    faults = mapper.symbolize_pcs(direct_elf, ["0x1240800000d0", "0x124080009999"], pc_start=0x124080000000)
    assert len(faults) == 2
    assert faults[0].status == "resolved"
    assert faults[0].adjusted_offset_hex == "0x10d0"
    assert faults[0].image_sha256 == direct_sha
    assert faults[0].text_range_hex == ("0x1000", "0x10f0")
    assert faults[0].frames[1].function == "diag_probe_kernel"
    assert faults[1].status == "out_of_text_range"

    no_line_faults = symbolize_pcs(noline_elf, [0xD0], symbolizer=str(symbolizer_cli))
    assert no_line_faults[0].status == "no_debug_lineinfo"

    log_text = (
        "[ERROR] RUNTIME(123,python): ErrCode=507015, desc=[aicore exception]\n"
        "[ERROR] RUNTIME(123,python): aicore exception pc_start=0x124080000000, current_pc=0x1240800000d0\n"
    )
    fault_log = tmp_path / "fault.log"
    fault_log.write_text(log_text, encoding="utf-8")

    # End-to-end `mindie dbg exception` CLI succeeds with matching SHA-256 and returns full symbolization.
    rc = main(
        [
            "dbg",
            "exception",
            "--fault-log",
            str(fault_log),
            "--binary",
            str(direct_elf),
            "--expected-sha256",
            direct_sha,
            "--symbolizer",
            str(symbolizer_cli),
            "--objdump",
            str(objdump_cli),
            "--json",
        ]
    )
    assert rc == ExitCode.OK
    cli_payload = json.loads(capsys.readouterr().out)["payload"]
    assert cli_payload["status"] == "resolved"
    assert cli_payload["binary_sha256"] == direct_sha
    assert cli_payload["symbolization_incomplete"] is False
    assert cli_payload["faults"][0]["frames"][0]["function"] == "helper_accumulate"

    # Mismatched --expected-sha256 fails closed with binary_sha256_mismatch!
    bad_sha = "0" * 64
    rc_bad = main(
        [
            "dbg",
            "exception",
            "--fault-log",
            str(fault_log),
            "--binary",
            str(direct_elf),
            "--expected-sha256",
            bad_sha,
            "--symbolizer",
            str(symbolizer_cli),
            "--json",
        ]
    )
    assert rc_bad != ExitCode.OK
    bad_payload = json.loads(capsys.readouterr().out)["payload"]
    assert bad_payload["status"] == "unresolved"
    assert bad_payload["binary_identity_mismatch"] is True
    assert bad_payload["symbolization_incomplete"] is True
    assert bad_payload["faults"][0]["status"] == "binary_mismatch"

    # Fat .so extraction & empty PC status
    rep = symbolize_device_fault(fat_so, log_text, symbolizer=str(symbolizer_cli), objdump=str(objdump_cli))
    assert rep.status == "resolved" and rep.error_codes == ("507015",)
    empty_rep = diagnose_fault_log(direct_elf, "[ERROR] RUNTIME: ErrCode=507035 desc=[vector core exception]")
    assert empty_rep.status == "no_fault_pcs" and empty_rep.symbolization_incomplete is True

    file_rep = diagnose_fault_log_file(direct_elf, fault_log, symbolizer=str(symbolizer_cli))
    assert file_rep.status == "resolved" and file_rep.log_truncated is False

    # Pure request validator rejects invalid --pc-start / --expected-sha256 without I/O.
    from mindie_agent.debugger.cli import _build_exception_parser

    exc_parser = _build_exception_parser()
    with pytest.raises(ValueError, match="--pc-start"):
        resolve_exception_request(
            exc_parser.parse_args(["--fault-log", "a.log", "--binary", "b.elf", "--pc-start", "not_hex"])
        )
    with pytest.raises(ValueError):
        resolve_exception_request(
            exc_parser.parse_args(["--fault-log", "a.log", "--binary", "b.elf", "--expected-sha256", "short"])
        )


@pytest.mark.tier0
def test_versioned_register_decoder_dispatch_a3_stars_veto_and_no_fake_lines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Product+tool-version+register dispatch vetoes A3->910B Stars binding and never fabricates file:line."""
    from mindie_agent.debugger.exception_dump import decode_exception_registers

    # 1. Ascend950DT_9582 David V120 decodes sc/su/l1 + decimal extend info bits + bare_zero scenario.
    a5_log = (
        "[ERROR] RUNTIME(1,app): ErrCode=507015, chip=Ascend950DT_9582 V120\n"
        "aicore_error_code=0x0\n"
        "sc error info: 0x10\n"
        "The extend info: errcode:(0, 325, 0)\n"
        "AICORE_ERR_OCCUR_OST pc_start=0x10000, current_pc=0x10040, ost_pc=0x10080\n"
    )
    a5_reg = decode_exception_registers(a5_log, product="Ascend950DT_9582", tool_version="msaicerr/cann-9.3.0", tool_exit_code=106)
    assert a5_reg.decoder_family == "david_v120"
    assert a5_reg.conflict_detected is False
    assert "SC" in a5_reg.decoded_subunits and "VEC" in a5_reg.decoded_subunits
    assert "bare_zero_reconstructed_from_extend_info" in a5_reg.special_scenarios
    assert "outstanding_dual_pc" in a5_reg.special_scenarios
    assert a5_reg.runtime_error_codes == ("507015",)
    assert a5_reg.tool_exit_code == 106
    assert a5_reg.conclusion_code == 106
    assert a5_reg.conclusion_meaning == "aicore_error_analyzed_without_repro"

    # Dual PCs preserved by extract_fault_pcs.
    dual_pcs = extract_fault_pcs(a5_log)
    assert [r.pc_hex for r in dual_pcs] == ["0x10040", "0x10080"]
    assert all(r.pc_start_hex == "0x10000" for r in dual_pcs)

    # 2. Ascend910B4 Stars decodes ifu/ccu/biu + Stars bitmask cleanly.
    b4_log = "[ERROR] RUNTIME: ErrCode=507015 chip=Ascend910B4\nifu error info: 0x4\naicore_error_code=0x100000000\n"
    b4_reg = decode_exception_registers(b4_log, product="Ascend910B4")
    assert b4_reg.decoder_family == "stars_910b"
    assert b4_reg.degraded is False
    assert "IFU" in b4_reg.decoded_subunits and "MTE" in b4_reg.decoded_subunits

    # 3. HARD VETO: A3 SKUs & aliases (Ascend910_9362, Ascend910_9382, A3, Ascend910C, Ascend910_9372)
    #    MUST NEVER be force-bound to 910B Stars!
    for a3_sku, expected_family in (
        ("Ascend910_9362", "a3_9362_unverified"),
        ("Ascend910_9382", "a3_9382_unverified"),
        ("A3", "a3_unverified"),
        ("Ascend910C", "a3_unverified"),
        ("Ascend910_9372", "a3_unverified"),
    ):
        a3_reg = decode_exception_registers(
            "ifu error info: 0x4\naicore_error_code=0x800000\n",
            product=a3_sku,
        )
        assert a3_reg.decoder_family == expected_family
        assert a3_reg.decoder_family != "stars_910b"
        assert a3_reg.dispatch_basis == "a3_explicit_unverified"
        assert a3_reg.degraded is True
        assert a3_reg.decoded_subunits == ()
        assert ("ifu error info", "0x4") in a3_reg.raw_register_fields
        assert "0x800000" in a3_reg.raw_error_codes

    # 3b. Explicit unrecognized --product MUST NOT fall through to register_signature (no silent stars_910b override).
    unk_reg = decode_exception_registers(
        "ifu error info: 0x4\naicore_error_code=0x800000\n",
        product="AscendCustomFutureSKU",
    )
    assert unk_reg.decoder_family == "unrecognized"
    assert unk_reg.dispatch_basis == "unrecognized"
    assert unk_reg.degraded is True
    assert unk_reg.decoded_subunits == ()
    assert ("ifu error info", "0x4") in unk_reg.raw_register_fields

    # 4. Conflict between product and register signature -> conflict_preserved, degraded, zero guessed subunits.
    conflict_reg = decode_exception_registers("ifu error info: 0x4\n", product="Ascend950DT_9582")
    assert conflict_reg.conflict_detected is True
    assert conflict_reg.degraded is True
    assert conflict_reg.dispatch_basis == "conflict_preserved"
    assert conflict_reg.decoded_subunits == ()

    # 5. Version-scoped msaicerr 101-107 conclusion codes: uninterpreted when tool_version is unrecognized!
    unver = decode_exception_registers("msaicerr conclusion_code=105\n", tool_version="custom-tool/1.0")
    assert unver.conclusion_code == 105
    assert unver.conclusion_meaning is None
    assert unver.degraded is True

    # 6. Stripped device ELF without .debug_line + CLI read-only default: preserves raw PC, ZERO fake line numbers.
    stripped_elf = tmp_path / "stripped.elf"
    stripped_elf.write_bytes(_build_device_elf(text_vma=0x0, text_size=0x200, include_debug_line=False))
    fault_log = tmp_path / "a3_fault.log"
    fault_log.write_text(
        "[ERROR] RUNTIME: ErrCode=507015\n"
        "aicore exception pc_start=0x10000, current_pc=0x10040\n"
        "ifu error info: 0x4\n",
        encoding="utf-8",
    )
    rc = main(
        [
            "dbg",
            "exception",
            "--fault-log",
            str(fault_log),
            "--binary",
            str(stripped_elf),
            "--product",
            "Ascend910_9362",
            "--tool-version",
            "msaicerr/cann-9.3.0",
            "--tool-exit-code",
            "106",
            "--json",
        ]
    )
    assert rc == ExitCode.DOMAIN_GATE_3
    out = json.loads(capsys.readouterr().out)
    payload = out["payload"]
    assert payload["read_only"] is True
    assert payload["symbolization_incomplete"] is True
    assert payload["faults"][0]["pc_hex"] == "0x10040"
    assert payload["faults"][0]["load_base_hex"] == "0x10000"
    assert payload["faults"][0]["frames"] == []
    assert payload["register_decode"]["decoder_family"] == "a3_9362_unverified"
    assert payload["register_decode"]["degraded"] is True
    assert payload["register_decode"]["conclusion_meaning"] == "aicore_error_analyzed_without_repro"
