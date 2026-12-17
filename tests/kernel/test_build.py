# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Offline ELF validation, source dependency closure and cache publication races."""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest
from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, ElfKind, FieldKind
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.kernel_bridge import BuildPaths, finish_stage
from mindie_agent.kernel.build import (
    BuildInputs,
    BuildRequest,
    build_key,
    parse_clangd,
    parse_elf64,
    publish,
    read_artifact,
    read_depfile,
    validate_device_elf,
    validate_entries,
)

from .records import ABI, MIX, artifact, digest, elf


@pytest.mark.tier0
def test_elf_kinds_and_entry_modes():
    for data, kind in (
        (elf(typ=1), ElfKind.RELOCATABLE),
        (elf(typ=3, machine=183, metadata=()), ElfKind.HOST),
        (elf(typ=3, machine=62, metadata=()), ElfKind.HOST),
    ):
        assert parse_elf64(data).kind is kind
        with pytest.raises(ValueError, match="linked device"):
            validate_device_elf(data, ("probe",))
    for names in (MIX, tuple(reversed(MIX)), (".ascend.meta.probe",)):
        info = validate_device_elf(elf(metadata=names), ("probe",), ABI)
        assert (info.kind, info.load_segments, info.machine, info.metadata) == (ElfKind.DEVICE, 1, 0x1029, names)
    assert validate_entries((*MIX, ".ascend.meta.side"), ("probe", "side")) == ("probe",)


@pytest.mark.parametrize("sections", [
    (), MIX[:1], MIX[1:], MIX * 2, (*MIX, ".ascend.meta.unknown"), (*MIX, ".ascend.meta.probe"),
])
def test_incomplete_unknown_or_ambiguous_mix(sections):
    with pytest.raises(ValueError):
        validate_device_elf(elf(metadata=sections), ("probe",), ABI)


@pytest.mark.parametrize(("offset", "fmt", "bad"), [
    (0, "B", 0), (4, "B", 1), (5, "B", 2), (16, "H", 3), (18, "H", 183), (24, "Q", 8),
    (32, "Q", 8), (40, "Q", 1<<63), (52, "H", 63), (54, "H", 2), (56, "H", 0),
    (58, "H", 3), (60, "H", 0), (62, "H", 0), (64, "I", 2), (68, "I", 4),
    (72, "Q", 1<<63), (96, "Q", 9), (112, "Q", 7),
    (-64, "I", 4096), (-60, "I", 8), (-40, "Q", 0), (-32, "Q", 1<<62),
    (-24, "I", 0xFFFF), (-16, "Q", 3),
])
def test_elf_rejects_corrupt_fields(offset, fmt, bad):
    image = bytearray(elf())
    struct.pack_into("<"+fmt, image, offset, bad)
    with pytest.raises(ValueError):
        parse_elf64(bytes(image))


def test_every_truncation_and_physical_abi():
    image = elf()
    for size in range(len(image)):
        with pytest.raises(ValueError):
            parse_elf64(image[:size])
    swapped = replace(ABI, fields=(*ABI.fields[:2], replace(ABI.fields[2], kind=FieldKind.POINTER)))
    with pytest.raises(ValueError, match="ABI"):
        validate_device_elf(image, ("probe",), swapped)
    note = parse_elf64(image).sections[2]
    truncated = bytearray(image)
    struct.pack_into("<H", truncated, note.offset + 2, 0xFFFF)
    with pytest.raises(ValueError, match="bounds"):
        validate_device_elf(bytes(truncated), ("probe",), ABI)
    table = parse_elf64(image).sections[-1]
    malformed = bytearray(image)
    malformed[table.offset + table.size - 1] = 1
    with pytest.raises(ValueError, match="string table"):
        parse_elf64(bytes(malformed))


def test_compiler_dependency_resolution_and_framing(tmp_path: Path):
    cc = shutil.which("c++")
    if cc is None:
        cc = shutil.which("clang++")
        if cc is None:
            pytest.skip("a host C++ preprocessor is required")
    a, b = tmp_path / "include a", tmp_path / "include b"
    for i, directory in enumerate((a, b)):
        directory.mkdir()
        (directory / "choice.h").write_text(f"#define SELECTED {i}\n")
    src = tmp_path / "unit.asc"
    src.write_text('#include HEADER\n__FILE__ SELECTED AMOUNT\n')
    choice = tmp_path / "nested.h"
    choice.write_text("#include <choice.h>\n")
    dep = tmp_path / "unit.d"

    def prepare(path=src, includes=(a, b), amount=3, cpath=a):
        flags = ("-x", "c++", "-DHEADER=\"nested.h\"", f"-DAMOUNT={amount}", *(f"-I{i}" for i in includes))
        completed = run_owned(ProcessSpec(
            (cc, "-E", "-MD", "-MF", str(dep), "-MT", "unit", *flags, str(path)),
            Deadline.from_timeout(5), cwd=tmp_path, env_overrides=(("CPATH", str(cpath)),),
        ))
        assert completed.exit_code == 0, completed.stderr
        return BuildInputs(path, completed.stdout, read_depfile(dep.read_text(), tmp_path), cc, "lld-19", "sdk-9",
                           ABI.digest, BuildMode.RELEASE, flags, ("-m", "aicorelinux"),
                           (("CPATH", str(cpath)),), ("probe",))

    base = prepare()
    key = build_key(base)
    assert choice in base.dependencies and a / "choice.h" in base.dependencies
    assert build_key(prepare()) == key
    moved = tmp_path / "moved.asc"
    moved.write_bytes(src.read_bytes())
    assert str(moved).encode() in prepare(moved).preprocessed
    assert prepare(includes=(), cpath=a).preprocessed != prepare(includes=(), cpath=b).preprocessed
    for other in (
        prepare(moved), prepare(includes=(b, a)), prepare(amount=4), prepare(cpath=b),
        replace(base, sdk="sdk-10"), replace(base, compiler="cc2"), replace(base, linker="lld-20"),
        replace(base, mode=BuildMode.SANITIZER), replace(base, abi_sha256=digest(b"new-abi")),
        replace(base, entries=("other",)), replace(base, link_flags=("-m", "cpu")),
    ):
        assert build_key(other) != key
    assert build_key(replace(base, compile_flags=("a", "bc"))) != build_key(replace(base, compile_flags=("ab", "c")))
    choice.write_text("#include <choice.h>\n// source-only change\n")
    assert build_key(base) != key
    with pytest.raises(ValueError):
        read_depfile("unit: missing.h", tmp_path)
    req = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "9.3")
    assert "--cce-enable-sanitizer" not in req.compile_flags
    assert "--cce-enable-sanitizer" in replace(req, mode=BuildMode.SANITIZER).compile_flags
    with pytest.raises(ValueError):
        replace(req, flags=("-o",))


def test_private_cache_publish_race_and_revalidation(tmp_path: Path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    barrier = Barrier(6)
    expected = artifact()

    def writer(_):
        with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as d:
            stage = Path(d)
            (stage / "kernel.elf").write_bytes(elf())
            (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(expected))
            barrier.wait(timeout=5)
            result = publish(stage, cache, expected)
            assert read_artifact(result.directory, expected.build_key) == expected
            return result.cache_hit

    with ThreadPoolExecutor(6) as pool:
        hits = tuple(pool.map(writer, range(6)))
    assert hits.count(False) == 1 and hits.count(True) == 5
    folder = cache / expected.build_key
    assert list(cache.iterdir()) == [folder]
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as path:
        stage = Path(path)
        conflict = replace(artifact(18), build_key=expected.build_key)
        (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(conflict))
        (stage / "kernel.elf").write_bytes(elf(18))
        with pytest.raises(ValueError, match="non-deterministic"):
            publish(stage, cache, conflict)
    if os.name == "posix":
        (folder / "kernel.elf").chmod(0o666)
        with pytest.raises(ValueError, match="untrusted"):
            read_artifact(folder, expected.build_key)
        (folder / "kernel.elf").chmod(0o600)
    (folder / "kernel.elf").write_bytes(elf(18))
    with pytest.raises(ValueError, match="digest"):
        read_artifact(folder, expected.build_key)


def test_lease_publication_rejects_untrusted_and_mixed_stages(tmp_path: Path):
    abi = tmp_path / "abi.json"
    abi.write_bytes(KERNEL_CODEC.dumps(ABI))
    job = BuildPaths("probe.asc", ("probe",), str(abi), "9.3", str(tmp_path), BuildMode.RELEASE)
    cache = tmp_path / "release"
    cache.mkdir(mode=0o700)
    stage = cache / (".stage-" + "1" * 32)
    stage.mkdir(mode=0o700)
    image = artifact()
    (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(image))
    (stage / "kernel.elf").write_bytes(elf())
    (stage / "unit.d").write_text("kernel: probe.asc\n")
    (stage / "unrelated").touch()
    with pytest.raises(ValueError, match="unexpected file"):
        finish_stage(job, stage.name, image, False)
    assert not (cache / image.build_key).exists()
    (stage / "unrelated").unlink()
    with pytest.raises(ValueError, match="requested mode"):
        finish_stage(job, stage.name, replace(image, mode=BuildMode.SANITIZER), False)
    assert not finish_stage(job, stage.name, image, False)
    assert not stage.exists() and read_artifact(cache / image.build_key, image.build_key) == image

    stage.mkdir(mode=0o700)
    (stage / "expanded.d").write_text("kernel: probe.asc\n")
    if os.name == "posix":
        stage.chmod(0o755)
        with pytest.raises(ValueError, match="private"):
            finish_stage(job, stage.name, image, True)
        assert stage.is_dir()
        stage.chmod(0o700)
    assert finish_stage(job, stage.name, image, True)
    assert not stage.exists() and (cache / image.build_key / "unit.d").is_file()


def test_clangd_diagnostic_has_measured_latency():
    report = parse_clangd("example.asc:32:6: warning: unaligned access", cold_ms=1980, warm_ms=238)
    assert report.cold_ms == 1980 and report.warm_ms == 238 and report.findings[0].line == 32
    with pytest.raises(ValueError):
        parse_clangd("", cold_ms=float("nan"), warm_ms=0)


def test_firewall_rejects_asc_and_generated_templates():
    ci = Path(__file__).resolve().parents[2] / "scripts" / "ci"
    program = """
import json
from pathlib import Path
from check_cann_firewall import Budget, Firewall
fw = Firewall(json.loads(Path("cann_license_firewall.json").read_bytes()))
fw.content("clean.py", b"pass", Budget(), 0, {})
for name in ("kernel.asc", "a/MIX.ASC", "probe.asc.in", "code.asc.j2", "a.asc.jinja2", "probe.asc.tmpl"):
    try:
        fw.content(name, b"text", Budget(), 0, {})
    except ValueError as exc:
        assert "Unapproved native content" in str(exc)
    else:
        raise AssertionError(name)
print(json.dumps(fw.members))
"""
    proc = run_owned(ProcessSpec((sys.executable, "-c", program), Deadline.from_timeout(5), cwd=ci))
    assert proc.exit_code == 0, proc.stderr
    assert json.loads(proc.stdout) == 7
