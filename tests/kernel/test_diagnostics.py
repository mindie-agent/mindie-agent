# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for PcSourceMapper, 5-PIPE ablation, biu_perf.db, and CycleRing diagnostics."""

from __future__ import annotations

import json
import stat
import struct
import sys
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.core.sqlite import open_database
from mindie_agent.kernel.diagnostics import (
    PcSourceMapper,
    PipeAblationSample,
    analyze_cycle_ring_records,
    analyze_cycle_spans,
    analyze_pipe_ablation,
    diagnose_fault_log,
    extract_fault_pcs,
    find_text_base_offset,
    parse_biu_perf_db,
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
    """Build a valid ELF64 ET_EXEC Ascend (0x1029) image with .text, optional .debug_line, and .symtab."""
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")
    sym = struct.Struct("<IBBHQQ")

    text_bytes = b"\x00\x00\x60\x41" * (text_size // 4)
    strtab_parts = [b"\x00"]
    sym_entries = [sym.pack(0, 0, 0, 0, 0, 0)]

    # Include a synthetic Ascend metadata symbol at offset 0x10 plus real STT_FUNC entries.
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
        # (name, sh_type, sh_flags, sh_addr, payload, sh_link, sh_align, sh_entsize)
        (".text", 1, 6, text_vma, text_bytes, 0, 4, 0),
        (".ascend.meta.diag_probe_kernel", 7, 0, 0, b"\x10\x00\x0c\x00" + b"\x00" * 12, 0, 4, 0),
    ]
    if include_debug_line:
        section_specs.append((".debug_line", 1, 0, 0, b"\x01\x02\x03\x04\x05\x06\x07\x08", 0, 1, 0))

    strtab_shndx = len(section_specs) + 2  # 0=NULL, 1..N=above, N+1=.symtab, N+2=.strtab, N+3=.shstrtab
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
        2,  # ET_EXEC
        0x1029,  # Ascend device machine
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
    """Build a minimal valid AArch64 ET_DYN shared object representing a fat .so container."""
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
        3,  # ET_DYN
        183,  # AArch64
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


def _create_biu_db(path: Path, schema_sql: str, insert_sql: str, rows: list[tuple[object, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = open_database(path)
    assert conn is not None
    with closing(conn):
        conn.execute(schema_sql)
        if rows:
            conn.executemany(insert_sql, rows)
        conn.commit()


# ---------------------------------------------------------------------------
# 1. PcSourceMapper, Fault Log Extraction & Symbolization Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_extract_fault_pcs_handles_plog_507015_507035_and_mssanitizer():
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

    assert records[1].pc_hex == "0x1240800010dc"
    assert records[1].offset_bytes == 0xDC
    assert records[1].error_code == "507035"
    assert records[1].core_type == "AIV"

    assert records[2].pc_hex == "0xc4"
    assert records[2].offset_bytes == 0xC4
    assert records[2].error_code == "mssanitizer:illegal_read"
    assert records[2].core_type == "AIV"

    assert records[3].pc_hex == "0x0"
    assert records[3].offset_bytes is None
    assert records[3].error_code is None
    assert records[3].core_type is None


@pytest.mark.tier0
def test_extract_fault_pcs_ignores_gm_data_addr_preserves_pc_current_and_resets_context():
    # Real CANN 9.3.0 mssanitizer memcheck log followed by a separate fault block.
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

    # GM data address 0x12400000 MUST NOT be captured as PC; pc current 0xb4 IS preserved.
    assert records[1].pc_hex == "0xb4"
    assert records[1].offset_bytes is None
    assert records[1].error_code == "mssanitizer:illegal_write"
    assert records[1].core_type == "AIV"
    assert records[1].entry_name == "oob_big_kernel"

    # Second fault block resets prior context cleanly (no AIV / illegal_write / oob_big_kernel bleed).
    assert records[2].pc_hex == "0x40"
    assert records[2].offset_bytes is None
    assert records[2].error_code == "mssanitizer:illegal_read"
    assert records[2].core_type == "AIC"
    assert records[2].entry_name == "second_kernel"


@pytest.mark.tier0
def test_fat_binary_disambiguates_by_core_and_entry_and_reports_ambiguity(tmp_path: Path):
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

    # 1. Without core_type or specific entry_name, conflicting AIC vs AIV resolutions MUST report ambiguous=True.
    ambig = mapper.symbolize_pcs(fat_so, [0xB4])
    assert len(ambig) == 1
    assert ambig[0].status == "ambiguous"
    assert ambig[0].ambiguous is True
    assert ambig[0].frames == ()
    assert len(ambig[0].candidates) == 2
    cand_files = {c.frames[0].file for c in ambig[0].candidates}
    assert cand_files == {"/work/aic_stage.asc", "/work/aiv_stage.asc"}

    # 2. Specifying core_type="AIV" filters cleanly to the AIV device ELF.
    aiv_only = mapper.symbolize_pcs(fat_so, [0xB4], core_type="AIV")
    assert aiv_only[0].status == "resolved"
    assert aiv_only[0].ambiguous is False
    assert aiv_only[0].frames[0].file == "/work/aiv_stage.asc"
    assert aiv_only[0].frames[0].line == 88

    # 3. Specifying entry_name="my_mix_kernel_mix_aic" filters cleanly to the AIC device ELF.
    aic_only = mapper.symbolize_pcs(fat_so, [0xB4], entry_name="my_mix_kernel_mix_aic")
    assert aic_only[0].status == "resolved"
    assert aic_only[0].ambiguous is False
    assert aic_only[0].frames[0].file == "/work/aic_stage.asc"
    assert aic_only[0].frames[0].line == 24

    # 4. Real mssanitizer log with `in block aiv(0)` + `pc current 0xb4` auto-disambiguates fat .so!
    san_log = (
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x12400000 on GM in my_mix_kernel\n"
        "======    in block aiv(0) on device 0\n"
        "======    code in pc current 0xb4 (serialNo:15)\n"
    )
    diag = mapper.diagnose_fault_log(fat_so, san_log)
    assert diag.status == "resolved"
    assert len(diag.faults) == 1
    assert diag.faults[0].pc_hex == "0xb4"
    assert diag.faults[0].ambiguous is False
    assert diag.faults[0].frames[0].file == "/work/aiv_stage.asc"
    assert diag.faults[0].frames[0].line == 88


def test_parse_llvm_symbolizer_json_array_and_ndjson_formats():
    # Verbatim CANN 9.3.0 llvm-symbolizer --inlining --demangle --output-style=JSON output
    cann93_array = json.dumps([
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
    ])
    parsed = parse_llvm_symbolizer_json(cann93_array)
    assert len(parsed) == 1
    addr, frames = parsed[0]
    assert addr == "0xd0"
    assert len(frames) == 2
    assert frames[0].function == "helper_accumulate"
    assert frames[0].file.endswith("test_kernel.asc")
    assert (frames[0].line, frames[0].column) == (5, 14)
    assert (frames[1].line, frames[1].column) == (11, 9)

    ndjson = "\n".join([
        json.dumps({"Address": "0xc4", "Symbol": [{"FileName": "k.asc", "FunctionName": "k_main", "Line": 10, "Column": 4}]}),
        json.dumps({"Address": "0xe8", "Symbol": [{"FileName": "k.asc", "FunctionName": "k_main", "Line": 13, "Column": 1}]}),
    ])
    parsed_nd = parse_llvm_symbolizer_json(ndjson)
    assert [row[0] for row in parsed_nd] == ["0xc4", "0xe8"]
    assert parsed_nd[1][1][0].line == 13

    with pytest.raises(RuntimeError, match="failed"):
        parse_llvm_symbolizer_json(json.dumps([{"Address": "0x0", "Error": {"Message": "failed to read ELF"}}]))


def test_find_text_base_offset_and_symbolize_device_and_fat_elf(tmp_path: Path):
    direct_elf = tmp_path / "direct_vma1000.elf"
    direct_elf.write_bytes(_build_device_elf(text_vma=0x1000, text_size=0xF0, include_debug_line=True))
    assert find_text_base_offset(direct_elf) == 0x1000

    noline_elf = tmp_path / "direct_noline.elf"
    noline_elf.write_bytes(_build_device_elf(text_vma=0x0, text_size=0xF0, include_debug_line=False))
    assert find_text_base_offset(noline_elf) == 0x0

    fat_so = tmp_path / "fat_kernel.so"
    fat_so.write_bytes(_build_host_so())
    embedded_bytes = _build_device_elf(text_vma=0x0, text_size=0x100, include_debug_line=True)

    # Real CLI executables exercising core.process.run_owned with CANN 9.3.0 CLI conventions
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

    # 1. Direct-ELF with .text VMA=0x1000, pc_start subtraction, and .symtab outer-frame enrichment
    faults = mapper.symbolize_pcs(direct_elf, ["0x1240800000d0", "0x124080009999"], pc_start=0x124080000000)
    assert len(faults) == 2
    assert faults[0].status == "resolved"
    assert faults[0].adjusted_offset_hex == "0x10d0"
    assert len(faults[0].frames) == 2
    assert faults[0].frames[0].function == "helper_accumulate"
    assert faults[0].frames[0].line == 5
    # Outer frame had empty FunctionName from llvm-symbolizer; enriched from ELF .symtab STT_FUNC!
    assert faults[0].frames[1].function == "diag_probe_kernel"
    assert faults[0].frames[1].line == 11
    assert faults[1].status == "out_of_text_range"

    # 2. Direct-ELF compiled WITHOUT -lineinfo explicitly reports no_debug_lineinfo
    no_line_faults = symbolize_pcs(noline_elf, [0xD0], symbolizer=str(symbolizer_cli))
    assert len(no_line_faults) == 1
    assert no_line_faults[0].status == "no_debug_lineinfo"
    assert "diag_probe_kernel" in no_line_faults[0].detail

    # 3. Fat .so extraction via msobjdump --extract-elf + synthetic symbol cleanup
    assert mapper.find_text_base_offset(fat_so) == 0
    log_text = (
        "[ERROR] RUNTIME(123,python): ErrCode=507015, desc=[aicore exception]\n"
        "[ERROR] RUNTIME(123,python): aicore exception pc_start=0x124080000000, current_pc=0x1240800000d0\n"
        "[ERROR] RUNTIME(123,python): aicore exception pc_start=0x124080000000, current_pc=0x124080000010\n"
    )
    report = symbolize_device_fault(
        fat_so,
        log_text,
        symbolizer=str(symbolizer_cli),
        objdump=str(objdump_cli),
    )
    assert report.status == "resolved"
    assert report.error_codes == ("507015",)
    assert len(report.faults) == 2
    assert report.faults[0].frames[0].function == "helper_accumulate"
    assert report.faults[0].frames[1].function == "diag_probe_kernel"
    assert report.faults[1].frames[0].function == "diag_probe_kernel"
    assert any("507015" in hint for hint in report.remediation_hints)

    # 4. Log with 507035 but zero PCs returns explicit no_fault_pcs status (never fake success)
    empty_report = diagnose_fault_log(direct_elf, "[ERROR] RUNTIME: ErrCode=507035 desc=[vector core exception]")
    assert empty_report.status == "no_fault_pcs"
    assert empty_report.error_codes == ("507035",)
    assert any("507035" in hint for hint in empty_report.remediation_hints)

    # 5. Fat .so with no embedded device ELF reports explicit no_device_elf
    empty_objdump_cli = _write_executable(
        tmp_path / "empty_msobjdump_cli.py",
        "import sys\nfrom pathlib import Path\nPath(sys.argv[4]).mkdir(parents=True, exist_ok=True)\n",
    )
    no_dev = symbolize_pcs(fat_so, [0xD0], symbolizer=str(symbolizer_cli), objdump=str(empty_objdump_cli))
    assert no_dev[0].status == "no_device_elf"


# ---------------------------------------------------------------------------
# 2. 5-PIPE Ablation Analyzer & OptimizationHint Engine Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pipe_ablation_detects_serial_pipes_and_all_combat_antipatterns():
    # Wave-1 serial megakernel: MTE2 (45us) + Cube (40us) + Fixpipe (10us) = 95us out of 100us baseline
    serial = analyze_pipe_ablation(
        [
            PipeAblationSample("baseline", 100.0, (99.5, 100.0, 100.5)),
            PipeAblationSample("mte2", 55.0),
            PipeAblationSample("cube", 60.0),
            PipeAblationSample("fixpipe", 90.0),
            PipeAblationSample("vec", 98.0),
            PipeAblationSample("mte3", 100.0),
        ],
        active_cores=8,
        total_cores=32,
        real_stride_ratio=1.65,
    )
    assert serial.dominant_pipe == "mte2"
    assert serial.total_exposed_us == pytest.approx(97.0)
    assert serial.unaccounted_residual_us == pytest.approx(3.0)
    assert serial.unaccounted_residual_share == pytest.approx(0.03)
    assert not hasattr(serial, "inferred_overlap_ratio")
    codes = {hint.code for hint in serial.hints}
    assert "SERIAL_PIPE_NO_OVERLAP" in codes
    assert "CORE_UNDERUTILIZATION_TRY_SPLIT_K" in codes
    assert "HBM_STRIDE_BANK_CONFLICT" in codes
    by_pipe = {row.pipe: row for row in serial.pipes}
    assert by_pipe["vec"].hidden_by_overlap is True
    assert by_pipe["mte3"].hidden_by_overlap is True
    assert by_pipe["mte2"].hidden_by_overlap is False


def test_pipe_ablation_detects_fixpipe_bottleneck_and_unaccounted_overhead():
    # Fixpipe bottleneck (>= 25% exposed share)
    fixpipe_report = analyze_pipe_ablation(
        [
            PipeAblationSample("baseline", 80.0),
            PipeAblationSample("mte2", 70.0),
            PipeAblationSample("cube", 60.0),
            PipeAblationSample("fixpipe", 52.0),
            PipeAblationSample("vec", 78.0),
            PipeAblationSample("mte3", 80.0),
        ]
    )
    assert fixpipe_report.dominant_pipe == "fixpipe"
    assert any(h.code == "FIXPIPE_L0C_BOTTLENECK" and h.severity == "high" for h in fixpipe_report.hints)

    # Exact 2-pipe overlap identity: T_A=60, T_B=50, overlap=30 => baseline=80, ablate A=50 (m=30), ablate B=60 (m=20)
    overlapped = analyze_pipe_ablation(
        [
            PipeAblationSample("baseline", 80.0),
            PipeAblationSample("mte2", 50.0),
            PipeAblationSample("cube", 60.0),
        ],
        l_star_us=45.0,
        barrier_count=4,
    )
    assert overlapped.total_exposed_us == pytest.approx(50.0)
    assert overlapped.unaccounted_residual_us == pytest.approx(30.0)
    assert overlapped.unaccounted_residual_share == pytest.approx(30.0 / 80.0)
    assert any(h.code == "UNACCOUNTED_SCALAR_OR_SYNC_OVERHEAD" and h.severity == "high" for h in overlapped.hints)

    # Pure scalar/sync overhead: residual share is 1.0 (honest unaccounted residual, NOT overlap!)
    scalar_only = analyze_pipe_ablation(
        [
            PipeAblationSample("baseline", 50.0, (49.0, 50.0, 51.0)),
            PipeAblationSample("mte2", 50.0, (50.0, 50.0, 50.0)),
            PipeAblationSample("vec", 50.0),
        ]
    )
    assert scalar_only.dominant_pipe == "scalar_or_sync"
    assert scalar_only.unaccounted_residual_share == pytest.approx(1.0)
    assert any(h.code == "UNACCOUNTED_SCALAR_OR_SYNC_OVERHEAD" for h in scalar_only.hints)

    # Recomputes median directly from samples_us and rejects fabricated mismatched median_us.
    recomputed = analyze_pipe_ablation(
        [
            PipeAblationSample("baseline", 100.0, (98.0, 100.0, 102.0)),
            PipeAblationSample("mte2", 60.0, (59.0, 60.0, 61.0)),
        ]
    )
    assert recomputed.baseline_us == pytest.approx(100.0)
    assert recomputed.pipes[0].ablated_us == pytest.approx(60.0)
    with pytest.raises(ValueError, match="disagrees with median"):
        PipeAblationSample("baseline", 50.0, (99.0, 100.0, 101.0))


def test_pipe_ablation_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        analyze_pipe_ablation([])
    with pytest.raises(ValueError, match="baseline"):
        analyze_pipe_ablation([PipeAblationSample("mte2", 10.0)])
    with pytest.raises(ValueError, match="at least one ablated pipe"):
        analyze_pipe_ablation([PipeAblationSample("baseline", 10.0)])
    with pytest.raises(ValueError, match="duplicate"):
        analyze_pipe_ablation([PipeAblationSample("baseline", 10.0), PipeAblationSample("mte2", 5.0), PipeAblationSample("mte2", 6.0)])
    with pytest.raises(ValueError, match="together"):
        analyze_pipe_ablation([PipeAblationSample("baseline", 10.0), PipeAblationSample("mte2", 5.0)], active_cores=4)
    with pytest.raises(ValueError, match="strictly positive"):
        PipeAblationSample("baseline", 0.0)


# ---------------------------------------------------------------------------
# 3. Real biu_perf.db SQLite Parser & CycleRing Analyzer Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_parse_biu_perf_db_real_cann93_schema_and_hints(tmp_path: Path):
    # 1. Same physical lane overlapping MTE2 intervals merge cleanly: [1000, 1500] U [1400, 1800] = 800 ticks (80% busy)
    db_path = tmp_path / "biu_perf.db"
    _create_biu_db(
        db_path,
        "CREATE TABLE BiuInstrStatus(group_id INTEGER, core_type TEXT, block_id INTEGER, "
        "instruction TEXT, timestamp INTEGER, duration INTEGER, checkpoint_info TEXT)",
        "INSERT INTO BiuInstrStatus VALUES(?, ?, ?, ?, ?, ?, ?)",
        [
            # Window: [1000, 2000] = 1000 ticks on lane (0, aic, 0)
            (0, "aic", 0, "MTE2", 1000, 500, None),
            (0, "aic", 0, "MTE2", 1400, 400, None),
            # CUBE spans [1200, 1400] => 200 ticks (20% busy)
            (0, "aic", 0, "CUBE", 1200, 200, None),
            # FIXP spans [1800, 2000] => 200 ticks (20% busy)
            (0, "aic", 0, "FIXP", 1800, 200, None),
        ],
    )
    summary = parse_biu_perf_db(db_path)
    assert summary.status == "parsed"
    assert summary.error == ""
    assert summary.table_name == "BiuInstrStatus"
    assert summary.total_events == 4
    assert summary.window_ticks == 1000
    assert summary.dominant_pipe == "MTE2"

    by_pipe = {row.pipe: row for row in summary.pipes}
    assert by_pipe["MTE2"].union_ticks == 800
    assert by_pipe["MTE2"].total_ticks == 900
    assert by_pipe["MTE2"].active_lanes == 1
    assert by_pipe["MTE2"].busy_ratio == pytest.approx(0.80)
    assert by_pipe["MTE2"].groups == (0,)
    assert by_pipe["CUBE"].busy_ratio == pytest.approx(0.20)
    assert any(h.code == "MTE2_MEMORY_BOUND_STARVING_CUBE" for h in summary.hints)

    # 2. Multi-core distinct lanes MUST NOT collapse across cores into one global union!
    # Core 0 busy [1000, 1500] (50%), Core 1 busy [1500, 2000] (50%) => mean utilization = 50% (NEVER 100%!)
    multicore_db = tmp_path / "biu_multicore.db"
    _create_biu_db(
        multicore_db,
        "CREATE TABLE BiuInstrStatus(group_id INTEGER, core_type TEXT, block_id INTEGER, "
        "instruction TEXT, timestamp INTEGER, duration INTEGER, checkpoint_info TEXT)",
        "INSERT INTO BiuInstrStatus VALUES(?, ?, ?, ?, ?, ?, ?)",
        [
            (0, "aic", 0, "MTE2", 1000, 500, None),
            (1, "aic", 1, "MTE2", 1500, 500, None),
        ],
    )
    mc_summary = parse_biu_perf_db(multicore_db)
    assert mc_summary.status == "parsed"
    assert mc_summary.window_ticks == 1000
    mc_mte2 = mc_summary.pipes[0]
    assert mc_mte2.active_lanes == 2
    assert mc_mte2.union_ticks == 1000
    assert mc_mte2.busy_ratio == pytest.approx(0.50)
    assert mc_mte2.groups == (0, 1)

    # 3. Missing timestamps MUST report status='unknown_window' and busy_ratio=None (never fabricate 100%!)
    no_ts_db = tmp_path / "biu_no_ts.db"
    _create_biu_db(
        no_ts_db,
        "CREATE TABLE BiuInstrStatus(instruction TEXT, duration INTEGER)",
        "INSERT INTO BiuInstrStatus VALUES(?, ?)",
        [("MTE2", 500), ("CUBE", 200)],
    )
    no_ts_summary = parse_biu_perf_db(no_ts_db)
    assert no_ts_summary.status == "unknown_window"
    assert no_ts_summary.window_ticks == 0
    assert no_ts_summary.hints == ()
    assert all(p.busy_ratio is None and p.union_ticks is None for p in no_ts_summary.pipes)

    # 4. Partial NULL timestamps MUST report status='incomplete_timestamps' and busy_ratio=None!
    partial_ts_db = tmp_path / "biu_partial_ts.db"
    _create_biu_db(
        partial_ts_db,
        "CREATE TABLE BiuInstrStatus(instruction TEXT, timestamp INTEGER, duration INTEGER)",
        "INSERT INTO BiuInstrStatus VALUES(?, ?, ?)",
        [("MTE2", 1000, 500), ("CUBE", None, 200)],
    )
    partial_summary = parse_biu_perf_db(partial_ts_db)
    assert partial_summary.status == "incomplete_timestamps"
    assert partial_summary.window_ticks == 0
    assert partial_summary.hints == ()
    assert all(p.busy_ratio is None and p.union_ticks is None for p in partial_summary.pipes)

    # 5. Alternative column names (pipe, cycles, start_tick) are also discovered cleanly
    alt_db = tmp_path / "biu_alt.db"
    _create_biu_db(
        alt_db,
        "CREATE TABLE BiuInstrStatus(pipe TEXT, cycles INTEGER, start_tick INTEGER)",
        "INSERT INTO BiuInstrStatus VALUES(?, ?, ?)",
        [("FIXP", 700, 100), ("CUBE", 150, 800)],
    )
    alt_summary = parse_biu_perf_db(alt_db)
    assert alt_summary.status == "parsed"
    assert alt_summary.dominant_pipe == "FIXP"
    assert any(h.code == "FIXPIPE_L0C_BOTTLENECK" for h in alt_summary.hints)


def test_parse_biu_perf_db_explicit_errors_never_fake_data(tmp_path: Path):
    missing = parse_biu_perf_db(tmp_path / "nonexistent.db")
    assert missing.status == "missing_db" and missing.error

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a valid sqlite database payload")
    corrupt_res = parse_biu_perf_db(corrupt)
    assert corrupt_res.status == "db_error" and corrupt_res.error

    no_table = tmp_path / "no_table.db"
    _create_biu_db(no_table, "CREATE TABLE OtherTable(id INTEGER)", "INSERT INTO OtherTable VALUES(?)", [(1,)])
    no_table_res = parse_biu_perf_db(no_table)
    assert no_table_res.status == "missing_table" and "BiuInstrStatus" in no_table_res.error

    bad_schema = tmp_path / "bad_schema.db"
    _create_biu_db(bad_schema, "CREATE TABLE BiuInstrStatus(foo TEXT, bar TEXT)", "INSERT INTO BiuInstrStatus VALUES(?, ?)", [("a", "b")])
    bad_schema_res = parse_biu_perf_db(bad_schema)
    assert bad_schema_res.status == "unsupported_schema" and bad_schema_res.error

    empty_db = tmp_path / "empty.db"
    _create_biu_db(
        empty_db,
        "CREATE TABLE BiuInstrStatus(group_id INTEGER, core_type TEXT, block_id INTEGER, instruction TEXT, timestamp INTEGER, duration INTEGER, checkpoint_info TEXT)",
        "INSERT INTO BiuInstrStatus VALUES(?,?,?,?,?,?,?)",
        [],
    )
    empty_res = parse_biu_perf_db(empty_db)
    assert empty_res.status == "empty_table" and empty_res.error


@pytest.mark.tier0
def test_analyze_cycle_spans_computes_work_wait_and_emits_stall_and_skew_hints():
    records = [
        # Lane 0: fast (10,000 ticks), phase 0 work=4000, phase 2 work=2000 + wait=4000 (66.7% wait!)
        {"start_tick": 1000, "end_tick": 5000, "phase_id": 0, "kind_id": 0, "lane_id": 0},
        {"start_tick": 5000, "end_tick": 7000, "phase_id": 2, "kind_id": 0, "lane_id": 0},
        # Overlapping wait intervals on same lane/phase must merge cleanly: [7000, 10000] U [9000, 11000] = 4000
        {"start_tick": 7000, "end_tick": 10000, "phase_id": 2, "kind_id": 1, "lane_id": 0},
        {"start_tick": 9000, "end_tick": 11000, "phase_id": 2, "kind_id": 1, "lane_id": 0},
        {"start_tick": 5000, "end_tick": 11000, "phase_id": 2, "kind_id": 2, "lane_id": 0},
        # Lane 1: straggler (18,000 ticks => 1.8x skew vs lane 0)
        {"start_tick": 1000, "end_tick": 19000, "phase_id": 0, "kind_id": 0, "lane_id": 1},
    ]
    summary = analyze_cycle_spans(records, cycle_hz=1_000_000_000, wait_threshold=0.25)
    assert analyze_cycle_ring_records is analyze_cycle_spans
    assert summary.record_count == 6
    assert summary.lane_count == 2
    assert summary.total_work_ticks == 24000
    assert summary.total_wait_ticks == 4000
    assert summary.total_async_ticks == 6000
    assert summary.worst_wait_phase == "gmm_window"

    by_phase = {row.phase_id: row for row in summary.phases}
    assert by_phase[2].phase_name == "gmm_window"
    assert by_phase[2].wait_ticks == 4000
    assert by_phase[2].wait_share == pytest.approx(4000 / 6000)
    assert by_phase[2].wait_us == pytest.approx(4.0)

    hint_codes = {hint.code for hint in summary.hints}
    assert "CYCLE_PHASE_WAIT_STALL" in hint_codes
    assert "LANE_LOAD_IMBALANCE" in hint_codes

    custom = analyze_cycle_spans(
        [{"start_tick": 0, "end_tick": 500, "phase_id": 7, "kind_id": 1, "lane_id": 0}],
        phase_names={7: "epilogue_sync"},
    )
    assert custom.phases[0].phase_name == "epilogue_sync"
    assert custom.worst_wait_phase == "epilogue_sync"


def test_analyze_cycle_spans_rejects_corrupt_records():
    with pytest.raises(ValueError, match="non-empty"):
        analyze_cycle_spans([])
    with pytest.raises(ValueError, match="backwards"):
        analyze_cycle_spans([{"start_tick": 20, "end_tick": 10, "phase_id": 0, "kind_id": 0, "lane_id": 0}])
    with pytest.raises(ValueError, match="kind_id"):
        analyze_cycle_spans([{"start_tick": 10, "end_tick": 20, "phase_id": 0, "kind_id": 9, "lane_id": 0}])
    with pytest.raises(ValueError, match="missing required field"):
        analyze_cycle_spans([{"start_tick": 10, "end_tick": 20, "phase_id": 0, "kind_id": 0}])
