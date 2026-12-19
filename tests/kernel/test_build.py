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
from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, BuildPurpose, ElfKind, FieldKind
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.kernel_bridge import BuildPaths, finish_stage
from mindie_agent.kernel.build import (
    A5_NPU_ARCH,
    DIRECT_ELF_LINK_FLAGS,
    BuildInputs,
    BuildKind,
    BuildRequest,
    BuildResult,
    PipeAblationKind,
    SharedLibArtifact,
    SharedLibRequest,
    ablation_request,
    build_key,
    build_pipe_ablation_matrix,
    compile_device,
    compile_shared_lib,
    detect_sdk_identity,
    direct_elf_compile_command,
    direct_elf_link_command,
    parse_clangd,
    parse_elf64,
    publish,
    publish_shared_lib,
    read_artifact,
    read_depfile,
    read_shared_lib_artifact,
    syntax_precheck,
    validate_device_elf,
    validate_entries,
)
from mindie_agent.kernel.target_kit import native_source_dir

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
    req = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "9.3", sku="Ascend950DT_9582")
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
        finish_stage(job, stage.name, replace(image, mode=BuildMode.SANITIZER, purpose=BuildPurpose.SANITIZER), False)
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
    unmeasured = parse_clangd("example.asc:32:6: warning: unaligned access", cold_ms=1980, warm_ms=None)
    assert unmeasured.cold_ms == 1980 and unmeasured.warm_ms is None
    with pytest.raises(ValueError):
        parse_clangd("", cold_ms=float("nan"), warm_ms=0)
    with pytest.raises(ValueError):
        parse_clangd("", cold_ms=10.0, warm_ms=float("nan"))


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


@pytest.mark.tier0
def test_bisheng_flag_allowlist_and_injection_rejection(tmp_path: Path):
    src = tmp_path / "kernel.asc"
    src.write_text("// stub\n", encoding="utf-8")
    req = BuildRequest(
        src,
        ("probe",),
        ABI,
        BuildMode.RELEASE,
        "cann-9.3.0",
        sku="Ascend950DT_9582",
        flags=(
            "-lineinfo",
            "-mllvm",
            "-cce-aicore-sync-bar-all=false",
            "-mllvm",
            "-simplifycfg-hoist-common=false",
            "-mllvm",
            "-cce-aicore-merge-function=false",
            "-x",
            "asc",
        ),
    )
    cflags = req.compile_flags
    assert "--npu-arch=dav-3510" in cflags
    assert "--cce-aicore-only" in cflags
    assert "-lineinfo" in cflags
    assert "-cce-aicore-sync-bar-all=false" in cflags
    assert "-simplifycfg-hoist-common=false" in cflags
    assert "-cce-aicore-merge-function=false" in cflags

    # Switching to an A3 canonical SKU emits --npu-arch=dav-c220 and rejects conflicting A5 flags.
    a3_req = replace(req, sku="Ascend910_9362", flags=("--npu-arch=dav-c220", "-lineinfo"))
    assert "--npu-arch=dav-c220" in a3_req.compile_flags
    assert "--npu-arch=dav-3510" not in a3_req.compile_flags
    with pytest.raises(ValueError, match="conflicts with canonical SKU"):
        replace(req, flags=("--npu-arch=dav-c220", "-lineinfo"))

    # BuildKind.SHARED_LIB omits --cce-aicore-only and adds -fPIC/-shared.
    so_req = replace(req, flags=("-lineinfo",), build_kind=BuildKind.SHARED_LIB)
    assert "--cce-aicore-only" not in so_req.compile_flags
    assert "-fPIC" in so_req.compile_flags and "-shared" in so_req.compile_flags
    with pytest.raises(ValueError, match="DEVICE_ELF"):
        compile_device(so_req, tmp_path / "cache")

    # Reject dangling/unknown/injection flags and malformed macros.
    for bad_flags in (
        ("-o",),
        ("-mllvm",),
        ("-mllvm", "-arbitrary-unsafe-pass=1"),
        ("-cce-aicore-sync-bar-all=false",),
        ("-x",),
        ("-x", "sh"),
        ("asc",),
        ("-fplugin=/tmp/evil.so",),
        ("-O2;rm -rf /",),
    ):
        with pytest.raises(ValueError, match="unsupported external compiler flag"):
            replace(req, flags=bad_flags)
    for bad_macro in ("1BAD=1", "OK=1\n#include <evil>", "BAD\x00=1"):
        with pytest.raises(ValueError, match="invalid compiler definition"):
            replace(req, macros=(bad_macro,))


def test_pipe_ablation_matrix_and_macro_guard(tmp_path: Path):
    src = tmp_path / "vec.asc"
    src.write_text("// stub\n", encoding="utf-8")
    base_req = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend950DT_9582")

    assert PipeAblationKind.NONE.macro is None
    assert PipeAblationKind.DROP_MTE2.macro == "MINDIE_DROP_PIPE_MTE2=1"
    assert PipeAblationKind.DROP_CUBE.macro == "MINDIE_DROP_PIPE_CUBE=1"
    assert PipeAblationKind.DROP_FIXPIPE.macro == "MINDIE_DROP_PIPE_FIXPIPE=1"
    assert PipeAblationKind.DROP_VEC.macro == "MINDIE_DROP_PIPE_VEC=1"
    assert PipeAblationKind.DROP_MTE3.macro == "MINDIE_DROP_PIPE_MTE3=1"

    assert ablation_request(base_req, PipeAblationKind.NONE) == base_req
    vec_req = ablation_request(base_req, PipeAblationKind.DROP_VEC)
    assert vec_req.macros == ("MINDIE_DROP_PIPE_VEC=1",)
    with pytest.raises(ValueError, match="MINDIE_DROP_PIPE_"):
        ablation_request(vec_req, PipeAblationKind.DROP_CUBE)

    # Real cache publication per ablation variant (distinct build keys & real validated ELFs).
    cache_root = tmp_path / "cache"
    cache = cache_root / base_req.mode.value
    cache.mkdir(mode=0o700, parents=True)

    def real_publish_builder(req: BuildRequest, root: Path, _timeout_s: float) -> BuildResult:
        tag = 11 + len(req.macros) * 7 + (sum(ord(c) for c in "".join(req.macros)) % 53)
        raw_elf = elf(tag)
        bkey = digest(("|".join(req.compile_flags)).encode("utf-8"))
        art = replace(artifact(tag), build_key=bkey, artifact_sha256=digest(raw_elf))
        target = root / req.mode.value / bkey
        if target.exists():
            return BuildResult(read_artifact(target, bkey), target, True)
        with tempfile.TemporaryDirectory(dir=root / req.mode.value, prefix=".stage-") as d:
            stage = Path(d)
            (stage / "kernel.elf").write_bytes(raw_elf)
            (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(art))
            return publish(stage, root / req.mode.value, art)

    matrix = build_pipe_ablation_matrix(
        base_req,
        cache_root,
        ablations=(
            PipeAblationKind.NONE,
            PipeAblationKind.DROP_MTE2,
            PipeAblationKind.DROP_CUBE,
            PipeAblationKind.DROP_FIXPIPE,
            PipeAblationKind.DROP_VEC,
            PipeAblationKind.DROP_MTE3,
            PipeAblationKind.DROP_VEC,
        ),
        builder=real_publish_builder,
    )
    assert len(matrix.variants) == 6
    assert matrix.baseline.ablation is PipeAblationKind.NONE
    keys = {v.result.artifact.build_key for v in matrix.variants}
    assert len(keys) == 6
    for kind in PipeAblationKind:
        v = matrix.get(kind)
        assert v.elf if hasattr(v, "elf") else v.result.elf.is_file()
        assert read_artifact(v.result.directory, v.result.artifact.build_key) == v.result.artifact


def test_shared_lib_cache_publish_race_and_validation(tmp_path: Path):
    src = tmp_path / "kernel.asc"
    src.write_text("// stub\n", encoding="utf-8")
    req = SharedLibRequest(src, "cann-9.3.0", sku="Ascend950DT_9582", flags=("-lineinfo", "-fPIC", "-shared", "-x", "asc"))
    assert "-shared" not in req.preprocess_flags
    assert "-shared" in req.compile_flags and "-fPIC" in req.compile_flags

    with pytest.raises(ValueError, match="Ascend C or C\\+\\+"):
        SharedLibRequest(tmp_path / "bad.py", "cann-9.3.0", sku="Ascend950DT_9582")
    with pytest.raises(ValueError, match="--cce-aicore-only"):
        SharedLibRequest(src, "cann-9.3.0", sku="Ascend950DT_9582", flags=("--cce-aicore-only",))

    host_so = elf(11, typ=3, machine=183, metadata=())
    expected = SharedLibArtifact(digest(b"shared-key"), digest(host_so), BuildMode.RELEASE, "cann-9.3.0")
    cache = tmp_path / "so_cache"
    cache.mkdir(mode=0o700)
    barrier = Barrier(6)

    def writer(_: int) -> bool:
        with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as d:
            stage = Path(d)
            (stage / "kernel.so").write_bytes(host_so)
            (stage / "manifest.json").write_bytes(expected.to_bytes())
            barrier.wait(timeout=5)
            res = publish_shared_lib(stage, cache, expected)
            assert res.library.is_file()
            assert read_shared_lib_artifact(res.directory, expected.build_key) == expected
            return res.cache_hit

    with ThreadPoolExecutor(6) as pool:
        hits = tuple(pool.map(writer, range(6)))
    assert hits.count(False) == 1 and hits.count(True) == 5

    # Rejects device ET_EXEC placed where host ET_DYN shared library is expected.
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as d:
        stage = Path(d)
        dev_elf = elf(11)
        bad_art = SharedLibArtifact(digest(b"dev-not-so"), digest(dev_elf), BuildMode.RELEASE, "cann-9.3.0")
        (stage / "kernel.so").write_bytes(dev_elf)
        (stage / "manifest.json").write_bytes(bad_art.to_bytes())
        with pytest.raises(ValueError, match="ET_DYN"):
            publish_shared_lib(stage, cache, bad_art)

    # Rejects digest tampering.
    published = cache / expected.build_key
    (published / "kernel.so").write_bytes(elf(18, typ=3, machine=183, metadata=()))
    with pytest.raises(ValueError, match="digest"):
        read_shared_lib_artifact(published, expected.build_key)


@pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("clang++") is None,
    reason="a host C++ compiler is required",
)
def test_syntax_precheck_and_native_headers_cpp20_verification(tmp_path: Path):
    cc = shutil.which("clang++") or shutil.which("c++")
    assert cc is not None
    inc = native_source_dir()

    # 1. Valid source using all 3 upgraded native headers passes syntax_precheck quickly.
    good = tmp_path / "good_probe.cpp"
    good.write_text(
        '#include <cmath>\n'
        '#include <limits>\n'
        '#include "a5_tile_primitives.hpp"\n'
        '#include "cycle_timer.hpp"\n'
        '#include "schedule_skeletons.hpp"\n'
        "using namespace mindie_kernel;\n"
        "using namespace mindie_kernel::a5;\n"
        "using namespace mindie_kernel::schedules;\n"
        "static_assert(Ascend950DT::aic == 32 && Ascend950DT::aiv == 64 && Ascend950DT::ub_bytes == 248ULL * 1024ULL);\n"
        "static_assert(Ascend950DT::ub_physical_bytes == 256ULL * 1024ULL && Ascend950DT::l0c_bytes == 256ULL * 1024ULL);\n"
        "static_assert(Ascend950DT::l2_bytes == 128ULL * 1024ULL * 1024ULL);\n"
        "static_assert(Ascend950DT::has_l0c2ub && Ascend950DT::has_ub2l1 && Ascend950DT::has_mx_mma && Ascend950DT::has_simt && Ascend950DT::has_buf_mutex && Ascend950DT::max_buf_mutex == 32);\n"
        "static_assert(Ascend910C::aic == 24 && Ascend910C::aiv == 48 && Ascend910C::ub_bytes == 192ULL * 1024ULL && Ascend910C::l2_bytes == 192ULL * 1024ULL * 1024ULL);\n"
        "static_assert(Ascend910_9362::aic == 20 && Ascend910_9362::aiv == 40 && Ascend910_9362::ub_bytes == 192ULL * 1024ULL && Ascend910_9362::l2_bytes == 168ULL * 1024ULL * 1024ULL);\n"
        "static_assert(!Ascend910C::has_l0c2ub && !Ascend910C::has_ub2l1 && !Ascend910C::has_mx_mma && !Ascend910C::has_simt && !Ascend910C::has_buf_mutex);\n"
        "static_assert(SramBudget<Ascend950DT, 248ULL * 1024ULL, 512ULL * 1024ULL, 64ULL * 1024ULL, 64ULL * 1024ULL, 256ULL * 1024ULL>::ok);\n"
        "static_assert(TripletUbBudget<Ascend910C, 32ULL * 1024ULL, 32ULL * 1024ULL, 32ULL * 1024ULL, 2U>::ok);\n"
        "static_assert(ceil_div_u64(UINT64_MAX, 2ULL) == (UINT64_MAX / 2ULL) + 1ULL);\n"
        "static_assert(ceil_div_u64(UINT64_MAX, 1ULL) == UINT64_MAX);\n"
        "static_assert(ceil_div_u64(42ULL, 0ULL) == 0ULL);\n"
        "static_assert(mx_scale_bank_offset(64ULL, 0U) == 0ULL);\n"
        "int main() {\n"
        "  int pipe_hits = 0;\n"
        "  MINDIE_IF_PIPE_MTE2(pipe_hits += 1);\n"
        "  MINDIE_IF_PIPE_CUBE(pipe_hits += 2);\n"
        "  MINDIE_IF_PIPE_FIXPIPE(pipe_hits += 4);\n"
        "  MINDIE_IF_PIPE_VEC(pipe_hits += 8);\n"
        "  MINDIE_IF_PIPE_MTE3(pipe_hits += 16);\n"
        "#if MINDIE_DROP_PIPE_VEC && MINDIE_DROP_PIPE_CUBE\n"
        "  if (pipe_hits != (1 + 4 + 16)) return 10;\n"
        "#else\n"
        "  if (pipe_hits != 31) return 11;\n"
        "#endif\n"
        "  CrossCoreFlagWithReverse fl_db;\n"
        "  if (fl_db.max_in_flight != 2U || fl_db.local_slot() != 0U) return 12;\n"
        "  if (!fl_db.record_send() || fl_db.local_slot() != 1U) return 12;\n"
        "  if (!fl_db.record_send() || fl_db.can_send() || !fl_db.needs_reverse_wait()) return 12;\n"
        "  CrossCoreFlagWithReverse fl(0, 1, CrossCoreFlagWithReverse::MAX_REVERSE_DEPTH);\n"
        "  for (uint32_t i = 0; i < 15; ++i) { if (!fl.record_send()) return 12; }\n"
        "  if (fl.can_send() || !fl.needs_reverse_wait() || fl.record_send()) return 13;\n"
        "  if (!fl.record_ack() || !fl.record_send()) return 14;\n"
        "  CompactLayout3Tuple<2> lay{{{64, 128}}, {{128, 1}}, {{50, 100}}};\n"
        "  uint64_t lin = 0;\n"
        "  if (!lay.checked_linear_offset({{49, 99}}, &lin) || lin != 49 * 128 + 99) return 15;\n"
        "  if (lay.in_logical_bounds({{50, 0}}) || !lay.in_physical_bounds({{50, 0}})) return 16;\n"
        "  if (lay.valid_tile_extent(0, 48, 16) != 2) return 17;\n"
        "  float buf[16] = {};\n"
        "  TileView<AddrSpace::GM, float> tv(buf, 16);\n"
        "  auto sub = tv.subtile(4, 8);\n"
        "  if (sub.data() != buf + 4 || sub.byte_size() != 32 || !tv.subtile(12, 8).empty()) return 18;\n"
        "  // Per-lane partitioned ring buffer: 4 lanes x 4 records/lane.\n"
        "  CycleRingRecord ring[16] = {};\n"
        "  DeviceCycleRecorder rec_aic(ring, 4, 0, 0, 3);\n"
        "  DeviceCycleRecorder rec_aiv0(ring, 4, 0, 1, 3);\n"
        "  DeviceCycleRecorder rec_aiv1(ring, 4, 0, 2, 3);\n"
        "  DeviceCycleRecorder rec_c1(ring, 4, 1, 0, 3);\n"
        "  { ScopedCycleSpan<DeviceCycleRecorder> sp(rec_aic, 1, CycleSpanKind::WORK); }\n"
        "  { ScopedCycleSpan<DeviceCycleRecorder> sp(rec_aiv0, 2, CycleSpanKind::WAIT); }\n"
        "  { ScopedCycleSpan<DeviceCycleRecorder> sp(rec_aiv1, 3, CycleSpanKind::WORK); }\n"
        "  { ScopedCycleSpan<DeviceCycleRecorder> sp(rec_c1, 4, CycleSpanKind::WORK); }\n"
        "#if MINDIE_CYCLE_TIMER_ENABLE\n"
        "  if (rec_aic.count() != 1 || ring[0].phase_id != 1 || ring[0].lane_id != 0) return 19;\n"
        "  if (rec_aiv0.count() != 1 || ring[4].phase_id != 2 || ring[4].lane_id != 1) return 19;\n"
        "  if (rec_aiv1.count() != 1 || ring[8].phase_id != 3 || ring[8].lane_id != 2) return 19;\n"
        "  if (rec_c1.count() != 1 || ring[12].phase_id != 4 || ring[12].lane_id != 3) return 19;\n"
        "#else\n"
        "  if (rec_aic.count() != 0 || rec_aiv0.count() != 0 || rec_aiv1.count() != 0 || rec_c1.count() != 0) return 20;\n"
        "#endif\n"
        "  int db_sum = 0;\n"
        "  DoubleBufferPipeSkeleton<2>::run(4, [&](uint32_t, uint32_t){}, [&](uint32_t s, uint32_t){ db_sum += int(s); });\n"
        "  if (db_sum != 6) return 21;\n"
        "  uint32_t next_q = 0, dyn_sum = 0;\n"
        "  uint32_t done = PersistentTileQueueSkeleton::run_dynamic(5, [&]() { return next_q++; }, [&](uint32_t t){ dyn_sum += t; });\n"
        "  if (done != 5 || dyn_sum != 10) return 22;\n"
        "  ControlledSplitKSchedule sk_small(1, 4, 4096, 128, 32, 16, 2);\n"
        "  const uint32_t splits = sk_small.compute_split_k();\n"
        "  if (splits != 8 || sk_small.total_partial_tasks(0) != 32ULL) return 23;\n"
        "  uint32_t covered = 0;\n"
        "  sk_small.run_partial(0, 1, 0, [&](const SplitKSlice& sl) {\n"
        "    if (sl.mn_tile == 0) covered += (sl.k_end - sl.k_begin);\n"
        "  });\n"
        "  if (covered != 4096) return 24;\n"
        "  uint32_t reduced_tiles = 0, reduced_splits = 0;\n"
        "  sk_small.run_reduce(0, 1, 0, [&](uint64_t, uint32_t sp) { ++reduced_tiles; reduced_splits = sp; });\n"
        "  if (reduced_tiles != 4 || reduced_splits != 8) return 24;\n"
        "  ControlledSplitKSchedule sk_wide(100000U, 100000U, 4096, 128, 32, 16, 2);\n"
        "  if (sk_wide.mn_tile_count() != 10000000000ULL) return 24;\n"
        "  ControlledSplitKSchedule sk_large(8, 8, 4096, 128, 32, 16, 2);\n"
        "  if (sk_large.compute_split_k() != 1) return 25;\n"
        "  // PartialOLseAccumulator: NaN-poisoned destination & empty masked partitions.\n"
        "  PartialOLseAccumulator acc;\n"
        "  const float qnan = std::numeric_limits<float>::quiet_NaN();\n"
        "  const float ninf = -std::numeric_limits<float>::infinity();\n"
        "  float o_acc[2] = {qnan, qnan};\n"
        "  float o1[2] = {1.0f, 3.0f};\n"
        "  float o2[2] = {5.0f, 7.0f};\n"
        "  auto fn_exp = [](float v) { return std::exp(v); };\n"
        "  auto fn_log = [](float v) { return std::log(v); };\n"
        "  // Empty masked partition first clears NaN cleanly without marking initialized.\n"
        "  acc.merge_partial(o_acc, o1, ninf, 2, fn_exp, fn_log);\n"
        "  if (acc.initialized || o_acc[0] != 0.0f || o_acc[1] != 0.0f || acc.lse != PartialOLseAccumulator::kNegInfSentinel) return 26;\n"
        "  // Re-poison and merge first valid partial: direct copy avoids 0*NaN.\n"
        "  o_acc[0] = qnan; o_acc[1] = qnan;\n"
        "  acc.merge_partial(o_acc, o1, 2.0f, 2, fn_exp, fn_log);\n"
        "  if (!acc.initialized || o_acc[0] != 1.0f || o_acc[1] != 3.0f) return 26;\n"
        "  // Empty masked partition after valid partial leaves state unchanged.\n"
        "  acc.merge_partial(o_acc, o2, ninf, 2, fn_exp, fn_log);\n"
        "  if (o_acc[0] != 1.0f || o_acc[1] != 3.0f || acc.lse != 2.0f) return 26;\n"
        "  acc.merge_partial(o_acc, o2, 3.0f, 2, fn_exp, fn_log);\n"
        "  float w1 = std::exp(2.0f - 3.0f) / (std::exp(2.0f - 3.0f) + 1.0f);\n"
        "  float w2 = 1.0f - w1;\n"
        "  if (std::fabs(o_acc[0] - (w1 * 1.0f + w2 * 5.0f)) > 1e-5f) return 26;\n"
        "  if (std::fabs(acc.lse - (3.0f + std::log(std::exp(-1.0f) + 1.0f))) > 1e-5f) return 27;\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    ok_diag = syntax_precheck(good, includes=(inc,), compiler=cc)
    assert not [f for f in ok_diag.findings if f.severity in ("error", "fatal error")]
    assert 0.0 <= ok_diag.cold_ms < 5000.0
    assert ok_diag.warm_ms is None
    warm_diag = syntax_precheck(good, includes=(inc,), compiler=cc, measure_warm=True)
    assert warm_diag.warm_ms is not None and 0.0 <= warm_diag.warm_ms < 5000.0

    # 2. SRAM overflow static_assert is caught cleanly by syntax_precheck (both A3 192 KiB and A5 248 KiB usable UB)!
    for label, profile, bytes_expr in (
        ("a3_ub", "Ascend910C", "256ULL * 1024ULL"),
        ("a5_usable_ub", "Ascend950DT", "250ULL * 1024ULL"),
    ):
        overflow = tmp_path / f"sram_overflow_{label}.cpp"
        overflow.write_text(
            '#include "a5_tile_primitives.hpp"\n'
            f"using Bad = mindie_kernel::a5::SramBudget<mindie_kernel::a5::{profile}, {bytes_expr}>;\n"
            "static_assert(Bad::ok);\n",
            encoding="utf-8",
        )
        ov_diag = syntax_precheck(overflow, includes=(inc,), compiler=cc)
        assert any(f.severity == "error" and "SRAM overflow" in f.message for f in ov_diag.findings), (label, ov_diag)

    with pytest.raises(FileNotFoundError):
        syntax_precheck(tmp_path / "does_not_exist.asc", compiler=cc)
    with pytest.raises(ValueError, match="unsupported external compiler flag"):
        syntax_precheck(good, flags=("-o",), compiler=cc)

    # 3. Compile & execute in BOTH release (TIMER=0) and instrumented+ablated (TIMER=1, DROP_VEC=1, DROP_CUBE=1) modes!
    for label, extra in (
        ("release", ("-DMINDIE_CYCLE_TIMER_ENABLE=0",)),
        ("inst_ablated", ("-DMINDIE_CYCLE_TIMER_ENABLE=1", "-DMINDIE_DROP_PIPE_VEC=1", "-DMINDIE_DROP_PIPE_CUBE=1")),
    ):
        exe = tmp_path / f"probe_{label}"
        comp = run_owned(ProcessSpec(
            (cc, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(inc), *extra, str(good), "-o", str(exe)),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        ))
        assert comp.exit_code == 0, comp.stderr
        run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(10), cwd=tmp_path))
        assert run.exit_code == 0, (label, run.exit_code, run.stderr)


def test_detect_sdk_identity_reads_install_metadata_and_rejects_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Resolved bisheng inside a CANN install reads ascend_toolkit_install.info first.
    install_a = tmp_path / "cann-9.3.0.P253"
    bin_a = install_a / "tools" / "bisheng_compiler" / "bin"
    bin_a.mkdir(parents=True)
    bisheng_a = bin_a / "bisheng"
    bisheng_a.write_text("#!/bin/sh\necho 'clang version 15.0.5'\n", encoding="utf-8")
    os.chmod(bisheng_a, 0o755)
    (install_a / "aarch64-linux").mkdir()
    (install_a / "aarch64-linux" / "ascend_toolkit_install.info").write_text(
        "package_name=Ascend-cann-toolkit\nversion=9.3.0.P253\n",
        encoding="utf-8",
    )
    (install_a / "compiler").mkdir()
    (install_a / "compiler" / "version.info").write_text("Version=9.3.0\n", encoding="utf-8")
    latest_link = tmp_path / "latest"
    latest_link.symlink_to(install_a)
    monkeypatch.setenv("PATH", str(latest_link / "tools" / "bisheng_compiler" / "bin"))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(latest_link))
    monkeypatch.delenv("ASCEND_TOOLKIT_HOME", raising=False)
    assert detect_sdk_identity() == "cann-9.3.0.P253"

    # 2. Falls back to compiler/version.info when ascend_toolkit_install.info is absent.
    (install_a / "aarch64-linux" / "ascend_toolkit_install.info").unlink()
    assert detect_sdk_identity() == "cann-9.3.0"

    # 3. Falls back to bisheng --version when no version.info exists under install root.
    (install_a / "compiler" / "version.info").unlink()
    bisheng_a.write_text(
        "#!/bin/sh\necho '2026-12-01 clang version 15.0.5 (clang-5c68a1cb1231)'\n",
        encoding="utf-8",
    )
    os.chmod(bisheng_a, 0o755)
    assert detect_sdk_identity() == "bisheng-15.0.5-5c68a1cb1231"

    # 4. Rejects directory named 'latest' or missing metadata instead of returning 'latest'/'cann-unknown'.
    empty_latest = tmp_path / "unversioned" / "latest"
    empty_latest.mkdir(parents=True)
    monkeypatch.setenv("PATH", str(empty_latest))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(empty_latest))
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(empty_latest))
    with pytest.raises(ValueError, match="versioned CANN SDK identity"):
        detect_sdk_identity(compiler="nonexistent_bisheng_tool_xyz")


def test_compile_shared_lib_verifies_compile_dependencies_against_preprocess(tmp_path: Path) -> None:
    src = tmp_path / "kernel.cpp"
    hdr = tmp_path / "dep.hpp"
    extra_hdr = tmp_path / "injected.hpp"
    hdr.write_text("#define X 1\n", encoding="utf-8")
    extra_hdr.write_text("#define Y 2\n", encoding="utf-8")
    src.write_text('#include "dep.hpp"\nint f() { return X; }\n', encoding="utf-8")
    host_so_hex = elf(11, typ=3, machine=183, metadata=()).hex()

    def _make_driver(name: str, *, tamper_compile_dep: bool) -> Path:
        driver = tmp_path / name
        driver.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    print('driver version 1.0.0')\n"
            "    sys.exit(0)\n"
            "mf = Path(args[args.index('-MF') + 1])\n"
            "is_pre = '-E' in args\n"
            f"src_p = {str(src)!r}\n"
            f"hdr_p = {str(hdr)!r}\n"
            f"extra_p = {str(extra_hdr)!r}\n"
            "if is_pre:\n"
            "    mf.write_text(f'kernel: {src_p} {hdr_p}\\n', encoding='utf-8')\n"
            "    print('int f() { return 1; }')\n"
            "    sys.exit(0)\n"
            f"if {tamper_compile_dep!r}:\n"
            "    mf.write_text(f'kernel: {src_p} {hdr_p} {extra_p}\\n', encoding='utf-8')\n"
            "else:\n"
            "    mf.write_text(f'kernel: {src_p} {hdr_p}\\n', encoding='utf-8')\n"
            "out = Path(args[args.index('-o') + 1])\n"
            f"out.write_bytes(bytes.fromhex({host_so_hex!r}))\n",
            encoding="utf-8",
        )
        os.chmod(driver, 0o755)
        return driver

    req = SharedLibRequest(src, "cann-9.3.0", sku="Ascend950DT_9582", includes=(tmp_path,))
    ok_driver = _make_driver("cc_ok", tamper_compile_dep=False)
    res = compile_shared_lib(req, tmp_path / "cache_ok", compiler=str(ok_driver))
    assert not res.cache_hit and res.library.is_file()
    res_hit = compile_shared_lib(req, tmp_path / "cache_ok", compiler=str(ok_driver))
    assert res_hit.cache_hit and res_hit.artifact == res.artifact

    bad_driver = _make_driver("cc_bad", tamper_compile_dep=True)
    with pytest.raises(ValueError, match="compiler inputs changed during shared-library build"):
        compile_shared_lib(req, tmp_path / "cache_bad", compiler=str(bad_driver))


def test_motif_safe_force_overwrite_skus_dma_contracts_and_triton_bench(tmp_path: Path) -> None:
    import ast

    from mindie_agent.kernel.motif_generator import (
        MOTIF_MANIFEST_FILENAME,
        MOTIF_MANIFEST_SCHEMA,
        MotifKind,
        generate_motif_project,
        resolve_arch_target,
    )

    # 1. Unified canonical SKU & alias table + calibrated constants (P1-01 + P1-15).
    for alias in ("A5", "Ascend950DT", "Ascend950DT_9582"):
        a5 = resolve_arch_target(alias)
        assert a5.sku == "Ascend950DT_9582" and a5.npu_arch == "dav-3510"
        assert (a5.aic_count, a5.aiv_count) == (32, 64)
        assert (a5.ub_bytes, a5.ub_physical_bytes, a5.l0c_bytes) == (248 * 1024, 256 * 1024, 256 * 1024)
        assert a5.l2_bytes == 128 * 1024 * 1024 and a5.hbm_peak_gbps == 4000.0
    for alias in ("A3", "Ascend910C", "Ascend910_9382", "Ascend910_9392"):
        a3_82 = resolve_arch_target(alias)
        assert a3_82.sku == "Ascend910_9382" and a3_82.npu_arch == "dav-c220"
        assert (a3_82.aic_count, a3_82.aiv_count, a3_82.l2_bytes) == (24, 48, 192 * 1024 * 1024)
    a3_62 = resolve_arch_target("Ascend910_9362")
    assert a3_62.sku == "Ascend910_9362" and (a3_62.aic_count, a3_62.aiv_count, a3_62.l2_bytes) == (
        20, 40, 168 * 1024 * 1024,
    )

    # 2. Safe --force overwrite: rejects symlinks and unowned non-empty workspace directories (P0-01).
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    precious = workspace / "important.py"
    precious.write_text("KEEP = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ownership marker"):
        generate_motif_project(MotifKind.PAGED_GATHER_ATTN, workspace, force=True)
    assert precious.is_file() and precious.read_text(encoding="utf-8") == "KEEP = True\n"

    sym_live = tmp_path / "sym_live"
    sym_live.symlink_to(workspace)
    with pytest.raises(ValueError, match="symlink"):
        generate_motif_project(MotifKind.PAGED_GATHER_ATTN, sym_live, force=True)
    assert precious.is_file()

    sym_dangling = tmp_path / "sym_dangling"
    sym_dangling.symlink_to(tmp_path / "does_not_exist_target")
    with pytest.raises(ValueError, match="symlink"):
        generate_motif_project(MotifKind.PAGED_GATHER_ATTN, sym_dangling, force=False)

    # Owned motif directory writes manifest, replaces cleanly on --force, and never rmtrees extra user files.
    owned = tmp_path / "owned_motif"
    res1 = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, owned, sku="A5")
    manifest = json.loads((owned / MOTIF_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["schema"] == MOTIF_MANIFEST_SCHEMA and "kernel.asc" in manifest["managed_files"]
    user_note = owned / "notes.txt"
    user_note.write_text("my notes\n", encoding="utf-8")
    res2 = generate_motif_project(MotifKind.TRITON_VECTOR_FUSION, owned, sku="A3", force=True)
    assert res2.sku == "Ascend910_9382"
    assert not (owned / "kernel.asc").exists() and (owned / "kernel.py").is_file()
    assert user_note.is_file() and user_note.read_text(encoding="utf-8") == "my notes\n"
    assert res1.entry_symbol == "mix_1c2v_gemm_epilogue_kernel"

    # 3. Verify generated AscendC DMA safety, local_step ping-pong, credits<=2, per-lane ring (P0-09, P0-10).
    mix_dir = tmp_path / "mix_check"
    mix_res = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, mix_dir, sku="A5")
    mix_src = mix_res.kernel_source.read_text(encoding="utf-8")
    assert "kMaxFftsCredits = 2U" in mix_src
    assert "const uint32_t slot = local_step & 1U;" in mix_src
    assert "const uint32_t slot = t & 1U;" not in mix_src
    assert "sub0_blocks" in mix_src and "if (sub_bytes > 0U)" in mix_src
    assert "CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 0U, 3U);" in mix_src
    assert "CycleRecorder rec(cycle_ring_gm, ring_capacity, blk_idx, 1U + (sub & 1U), 3U);" in mix_src
    assert "253952ULL" in mix_src  # 248 KiB usable UB on A5

    paged_dir = tmp_path / "paged_check"
    paged_src = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, paged_dir, sku="A5").kernel_source.read_text(
        encoding="utf-8"
    )
    assert "(out_row_bytes_u64 & 31ULL) != 0ULL" in paged_src
    assert "out_ub[d] = 0.0F;" in paged_src
    assert "approx_log_f32(split_sum)" in paged_src

    rec_dir = tmp_path / "rec_check"
    rec_src = generate_motif_project(MotifKind.STATEFUL_RECURRENCE, rec_dir, sku="A3").kernel_source.read_text(
        encoding="utf-8"
    )
    assert "heads_span_bytes > state_slot_stride_bytes" in rec_src
    assert "state_slot_stride_bytes,\n                &head_rel" in rec_src
    assert "decay_scale * state_f[i] + tok_ub[ping][i]" in rec_src

    # 4. Verify generated Triton kernel & bench (P1-06).
    triton_dir = tmp_path / "triton_check"
    tres = generate_motif_project(MotifKind.TRITON_VECTOR_FUSION, triton_dir, sku="A5")
    k_src = tres.kernel_source.read_text(encoding="utf-8")
    b_src = tres.bench_script.read_text(encoding="utf-8")
    ast.parse(k_src, filename=str(tres.kernel_source))
    ast.parse(b_src, filename=str(tres.bench_script))
    assert "y.stride(-1) != 1" in k_src
    assert "run_universal_abba_bench" in b_src
    assert "math.isfinite" in b_src
    assert "TARGET_HBM_PEAK_GBPS = 4000.0" in b_src


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="a host C++ compiler is required",
)
def test_native_launcher_requires_host_args_and_validates_module_generation(tmp_path: Path) -> None:
    import ctypes

    cc = shutil.which("g++") or shutil.which("clang++")
    assert cc is not None
    src = native_source_dir() / "acl_graph_elf_launcher.cpp"
    text = src.read_text(encoding="utf-8")
    assert "aclrtLaunchKernelWithHostArgs" in text
    assert '"aclrtLaunchKernel"' not in text
    assert "acquire_module" in text and "release_module" in text

    out_so = tmp_path / "liblauncher.so"
    comp = run_owned(ProcessSpec(
        (cc, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(src), "-ldl", "-o", str(out_so)),
        Deadline.from_timeout(30),
        cwd=tmp_path,
    ))
    assert comp.exit_code == 0, comp.stderr
    lib = ctypes.CDLL(str(out_so))
    for sym in (
        "mindie_elf_runtime_available",
        "mindie_elf_launch_checked",
        "mindie_elf_launch_replicated_checked",
        "mindie_elf_module_refcount",
        "mindie_elf_pin_module",
        "mindie_elf_unpin_module",
        "mindie_elf_unload",
    ):
        assert hasattr(lib, sym), f"missing symbol {sym}"
    lib.mindie_elf_module_refcount.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_module_refcount.restype = ctypes.c_int32
    assert lib.mindie_elf_module_refcount(999999) == 0
    lib.mindie_elf_launch_checked.argtypes = (
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    )
    lib.mindie_elf_launch_checked.restype = ctypes.c_int32
    buf = ctypes.create_string_buffer(8)
    # expected_module_generation == 0 rejected with -1; unknown/unloaded module or missing runtime rejected cleanly.
    assert lib.mindie_elf_launch_checked(ctypes.c_void_p(0x1000), 0, 1, buf, 8, None) == -1
    assert lib.mindie_elf_launch_checked(ctypes.c_void_p(0x1000), 42, 1, buf, 8, None) in (-2, -6)


@pytest.mark.tier0
def test_a5_direct_elf_build_commands_flags_and_raw_diagnostic_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "regbase.asc"
    src.write_text("// stub\n", encoding="utf-8")
    req = BuildRequest(src, ("a5_regbase_vector_kernel",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend950DT_9582")
    obj = tmp_path / "regbase.o"
    dep = tmp_path / "regbase.d"
    elf_out = tmp_path / "regbase.elf"

    assert A5_NPU_ARCH == "dav-3510"
    assert DIRECT_ELF_LINK_FLAGS == ("-m", "aicorelinux", "-Ttext", "0", "--no-mmap-output-file")

    cc_cmd = direct_elf_compile_command(req, obj, dep_path=dep)
    assert cc_cmd[0] == "bisheng"
    assert "--npu-arch=dav-3510" in cc_cmd
    assert "--cce-aicore-only" in cc_cmd
    assert "-std=c++20" in cc_cmd
    assert "-O2" in cc_cmd
    assert "-cce-aicore-dcpreload-args=false" in cc_cmd
    assert ("-MD", "-MF", str(dep), "-MT", "kernel") == cc_cmd[cc_cmd.index("-MD") : cc_cmd.index("-MD") + 5]
    assert cc_cmd[-2:] == ("-o", str(obj))

    ld_cmd = direct_elf_link_command(obj, elf_out)
    assert ld_cmd == (
        "ld.lld",
        "-m",
        "aicorelinux",
        "-Ttext",
        "0",
        "--no-mmap-output-file",
        str(obj),
        "-o",
        str(elf_out),
    )

    # Explicit -std= / -O flags avoid duplicate conflicting defaults.
    override_req = replace(req, flags=("-std=c++17", "-O3", "-lineinfo"))
    assert override_req.compile_flags.count("-std=c++17") == 1
    assert "-std=c++20" not in override_req.compile_flags
    assert override_req.compile_flags.count("-O3") == 1
    assert "-O2" not in override_req.compile_flags

    # Shared-lib requests reject direct_elf_compile_command explicitly.
    with pytest.raises(ValueError, match="DEVICE_ELF"):
        direct_elf_compile_command(replace(req, build_kind=BuildKind.SHARED_LIB), obj)

    # parse_clangd preserves raw_output for downstream A5 compile-error diagnostics.
    raw = "regbase.asc:7:5: error: unknown type name 'MaskReg'; did you mean 'AscendC::Reg::MaskReg'?\n"
    parsed = parse_clangd(raw, cold_ms=12.5)
    assert parsed.raw_output == raw
    assert len(parsed.findings) == 1 and parsed.findings[0].severity == "error"

    # Real failing bisheng CLI executable through kernel_bridge --syntax-only surfaces remediation hints.
    from mindie_agent.integrations.kernel_bridge import build_shared_or_ablation_kernel

    diag_bin = tmp_path / "diag_bin"
    diag_bin.mkdir()
    bisheng_driver = diag_bin / "bisheng"
    bisheng_driver.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write(\n"
        "    'regbase.asc:10:5: error: unknown type name \\'CastTrait\\'\\n'\n"
        "    'regbase.asc:14:27: error: reinterpret_cast from \\'__gm__ uint8_t *\\' to \\'const uint16_t *\\' is not allowed\\n'\n"
        "    'regbase.asc:20:12: error: use of undeclared identifier \\'expf\\'\\n'\n"
        ")\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    os.chmod(bisheng_driver, 0o755)
    monkeypatch.setenv("PATH", str(diag_bin) + os.pathsep + os.environ.get("PATH", ""))
    ok, payload = build_shared_or_ablation_kernel(
        source=src,
        sdk=None,
        output=None,
        mode=BuildMode.RELEASE,
        kind="elf",
        entries=(),
        abi=None,
        includes=(),
        defines=(),
        flags=(),
        ablate=(),
        ablate_all=False,
        syntax_only=True,
        sku="Ascend950DT_9582",
    )
    assert ok is False
    assert payload["error_count"] == 3
    diag_doc = payload["compile_diagnosis"]
    assert isinstance(diag_doc, dict) and diag_doc["status"] == "diagnosed"
    hints = payload["remediation_hints"]
    assert isinstance(hints, list) and len(hints) == 3
    assert any("AscendC::MicroAPI" in str(h) for h in hints)
    assert any("__gm__" in str(h) for h in hints)
    assert any("expf" in str(h) or "<cmath>" in str(h) for h in hints)
