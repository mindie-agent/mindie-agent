# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline zero-mock tests for Gap ④ (Overlay Stacker + Hit Receipt) and Gap ⑤ (Motif Generator)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import KERNEL_CODEC, ParameterABI
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.motif_generator import (
    MAX_TRITON_SAFE_BLOCK_SIZE,
    SUPPORTED_MOTIFS,
    MotifKind,
    generate_motif_project,
    resolve_arch_target,
)
from mindie_agent.kernel.target_kit.overlay_stacker import (
    HIT_RECEIPT_SCHEMA,
    OVERLAY_MANIFEST_SCHEMA,
    SAFE_ROLLBACK_COMMAND,
    KernelHitTracker,
    OverlayLayerSpec,
    build_symlink_overlay,
    default_layer_env_flag,
    verify_hit_receipt,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_base_package(root: Path, pkg_name: str = "demo_engine") -> Path:
    pkg = root / pkg_name
    (pkg / "attn").mkdir(parents=True)
    (pkg / "moe").mkdir(parents=True)
    (pkg / "untouched").mkdir(parents=True)
    (pkg / "__init__.py").write_text('ENGINE_VERSION = "base-1.0"\n', encoding="utf-8")
    (pkg / "attn" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "attn" / "paged.py").write_text(
        'def run_attn(x):\n    return ("base_attn", x)\n', encoding="utf-8"
    )
    (pkg / "moe" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "moe" / "dispatch.py").write_text(
        'def run_moe(x):\n    return ("base_moe", x)\n', encoding="utf-8"
    )
    (pkg / "untouched" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "untouched" / "helper.py").write_text(
        'def unchanged_value():\n    return 42\n', encoding="utf-8"
    )
    return pkg


def test_symlink_overlay_two_layer_composition_toggles_rollback_and_receipt(tmp_path: Path) -> None:
    base_site = tmp_path / "base_site"
    base_pkg = _make_base_package(base_site, "demo_engine")
    before_hashes = {
        p.relative_to(base_pkg).as_posix(): _sha256(p)
        for p in sorted(base_pkg.rglob("*.py"))
    }

    patches_root = tmp_path / "patches"
    (patches_root / "layer_attn").mkdir(parents=True)
    (patches_root / "layer_moe").mkdir(parents=True)

    attn_patch = patches_root / "layer_attn" / "paged.py"
    attn_patch.write_text(
        "import sitecustomize\n"
        "def run_attn(x):\n"
        "    sitecustomize.record_kernel_hit('k_paged_attn', shape=(1, len(x)), backend='direct_elf')\n"
        "    return ('patched_attn', x)\n",
        encoding="utf-8",
    )
    moe_patch = patches_root / "layer_moe" / "dispatch.py"
    moe_patch.write_text(
        "import sitecustomize\n"
        "def run_moe(x):\n"
        "    sitecustomize.record_kernel_hit('k_moe_glue', shape=(len(x), 64), backend='triton_ascend', phase='runtime_exec')\n"
        "    return ('patched_moe', x)\n",
        encoding="utf-8",
    )

    layer_a = OverlayLayerSpec(
        layer_id="attn_v1",
        package_name="demo_engine",
        source_root=patches_root / "layer_attn",
        patched_files={"attn/paged.py": Path("paged.py")},
        description="Custom paged attention kernel",
    )
    layer_b = OverlayLayerSpec(
        layer_id="moe_v2",
        package_name="demo_engine",
        source_root=patches_root / "layer_moe",
        patched_files={"moe/dispatch.py": moe_patch},
        description="Custom MoE glue kernel",
    )

    overlay_dir = tmp_path / "overlay_out"
    comp = build_symlink_overlay(base_pkg, (layer_a, layer_b), overlay_dir)

    assert comp.overlay_root == overlay_dir.resolve()
    assert comp.pythonpath_entry == str(overlay_dir.resolve())
    assert comp.layers == ("attn_v1", "moe_v2")
    assert comp.rollback_command == SAFE_ROLLBACK_COMMAND
    assert "MINDIE_PREV_PYTHONPATH" in comp.rollback_command
    assert "unset PYTHONPATH" not in comp.rollback_command
    assert len(comp.overlay_sha256) == 64
    assert comp.manifest_path.is_file()
    assert (overlay_dir / "sitecustomize.py").is_file()

    # Untouched subtree/files are symlinks; patched files are real copies.
    assert (overlay_dir / "demo_engine" / "untouched").is_symlink()
    assert (overlay_dir / "demo_engine" / "__init__.py").is_symlink()
    assert not (overlay_dir / "demo_engine" / "attn" / "paged.py").is_symlink()
    assert not (overlay_dir / "demo_engine" / "moe" / "dispatch.py").is_symlink()

    # Manifest schema, SHA-256s, and safe rollback command match.
    manifest = json.loads(comp.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == OVERLAY_MANIFEST_SCHEMA
    assert manifest["rollback_command"] == SAFE_ROLLBACK_COMMAND
    assert manifest["overlay_sha256"] == comp.overlay_sha256
    assert comp.file_hashes["attn/paged.py"] == _sha256(attn_patch)
    assert comp.file_hashes["moe/dispatch.py"] == _sha256(moe_patch)

    # Non-empty out_dir refuses silent overwrite without force=True; force=True succeeds on owned overlay.
    with pytest.raises(FileExistsError):
        build_symlink_overlay(base_pkg, (layer_a, layer_b), overlay_dir, force=False)
    rebuilt = build_symlink_overlay(base_pkg, (layer_a, layer_b), overlay_dir, force=True)
    assert rebuilt.file_hashes == comp.file_hashes
    assert rebuilt.overlay_sha256 == comp.overlay_sha256

    # 1) Normal Python subprocess startup (NO manual sitecustomize import/reload!) with BOTH layers ON.
    receipt_both = tmp_path / "receipt_both.json"
    probe_code = (
        "import json, demo_engine\n"
        "from demo_engine.attn.paged import run_attn\n"
        "from demo_engine.moe.dispatch import run_moe\n"
        "from demo_engine.untouched.helper import unchanged_value\n"
        "print(json.dumps({\n"
        "    'attn': run_attn([1, 2]),\n"
        "    'moe': run_moe([3, 4, 5]),\n"
        "    'unchanged': unchanged_value(),\n"
        "}))\n"
    )
    proc_both = run_owned(
        ProcessSpec(
            (sys.executable, "-c", probe_code),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(receipt_both)),
                ("MINDIE_KERNEL_RUN_ID", "run-both-01"),
            ),
        )
    )
    assert proc_both.exit_code == 0, proc_both.stderr
    out_both = json.loads(proc_both.stdout.decode("utf-8"))
    assert out_both == {"attn": ["patched_attn", [1, 2]], "moe": ["patched_moe", [3, 4, 5]], "unchanged": 42}

    ver_both = verify_hit_receipt(
        receipt_both,
        ("k_paged_attn", "k_moe_glue"),
        min_hits=1,
        expected_run_id="run-both-01",
        expected_overlay_sha256=comp.overlay_sha256,
    )
    assert ver_both.passed and ver_both.error is None
    assert ver_both.observed_hits == {"k_paged_attn": 1, "k_moe_glue": 1}

    # Wrong run_id or wrong overlay_sha256 MUST fail receipt verification.
    ver_wrong_run = verify_hit_receipt(receipt_both, ("k_paged_attn",), expected_run_id="other-run")
    assert not ver_wrong_run.passed and ver_wrong_run.error is not None and "run_id mismatch" in ver_wrong_run.error
    ver_wrong_sha = verify_hit_receipt(receipt_both, ("k_paged_attn",), expected_overlay_sha256="deadbeef")
    assert not ver_wrong_sha.passed and ver_wrong_sha.error is not None and "overlay_sha256 mismatch" in ver_wrong_sha.error

    # Zero-hit subsequent run on SAME receipt_both path MUST overwrite stale passing receipt!
    proc_zero = run_owned(
        ProcessSpec(
            (sys.executable, "-c", "import demo_engine; print('zero-hit-ok')"),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(receipt_both)),
                ("MINDIE_KERNEL_RUN_ID", "run-zero-02"),
            ),
        )
    )
    assert proc_zero.exit_code == 0, proc_zero.stderr
    zero_doc = json.loads(receipt_both.read_text(encoding="utf-8"))
    assert zero_doc["run_id"] == "run-zero-02"
    assert zero_doc["total_hits"] == 0
    assert zero_doc["status"] == "completed_zero_hits"
    ver_after_zero = verify_hit_receipt(receipt_both, ("k_paged_attn",), min_hits=1)
    assert not ver_after_zero.passed

    # 2) Per-layer env toggle during normal startup: disable attn_v1, keep moe_v2 active.
    receipt_partial = tmp_path / "receipt_partial.json"
    assert default_layer_env_flag("attn_v1") == "MINDIE_OVERLAY_ATTN_V1"
    proc_partial = run_owned(
        ProcessSpec(
            (sys.executable, "-c", probe_code),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),
                ("MINDIE_OVERLAY_ATTN_V1", "0"),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(receipt_partial)),
                ("MINDIE_KERNEL_RUN_ID", "run-partial-03"),
            ),
        )
    )
    assert proc_partial.exit_code == 0, proc_partial.stderr
    out_partial = json.loads(proc_partial.stdout.decode("utf-8"))
    assert out_partial == {"attn": ["base_attn", [1, 2]], "moe": ["patched_moe", [3, 4, 5]], "unchanged": 42}

    # verify_hit_receipt catches missing k_paged_attn (silent fallback / disabled layer).
    ver_partial = verify_hit_receipt(receipt_partial, ("k_paged_attn", "k_moe_glue"), min_hits=1)
    assert not ver_partial.passed
    assert ver_partial.missing_kernels == ("k_paged_attn",)
    assert ver_partial.observed_hits.get("k_moe_glue") == 1

    # 3) Rollback (unset overlay from PYTHONPATH, only base_site) restores original base behavior.
    proc_rollback = run_owned(
        ProcessSpec(
            (sys.executable, "-c", probe_code),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(("PYTHONPATH", str(base_site)),),
        )
    )
    assert proc_rollback.exit_code == 0, proc_rollback.stderr
    out_rollback = json.loads(proc_rollback.stdout.decode("utf-8"))
    assert out_rollback == {"attn": ["base_attn", [1, 2]], "moe": ["base_moe", [3, 4, 5]], "unchanged": 42}

    # Base package remained 100% untouched (zero mutation).
    after_hashes = {
        p.relative_to(base_pkg).as_posix(): _sha256(p)
        for p in sorted(base_pkg.rglob("*.py"))
    }
    assert after_hashes == before_hashes


def test_symlink_overlay_conflict_detection_and_validation(tmp_path: Path) -> None:
    base_pkg = _make_base_package(tmp_path / "base", "demo_engine")
    src_a = tmp_path / "a.py"
    src_b = tmp_path / "b.py"
    src_a.write_text("X = 1\n", encoding="utf-8")
    src_b.write_text("X = 2\n", encoding="utf-8")

    layer_one = OverlayLayerSpec(
        layer_id="layer_one",
        package_name="demo_engine",
        source_root=tmp_path,
        patched_files={"attn/paged.py": src_a},
    )
    layer_two = OverlayLayerSpec(
        layer_id="layer_two",
        package_name="demo_engine",
        source_root=tmp_path,
        patched_files={"./attn/paged.py": src_b},
    )

    with pytest.raises(ValueError, match=r"layer_one.*layer_two|layer_two.*layer_one"):
        build_symlink_overlay(base_pkg, (layer_one, layer_two), tmp_path / "out_conflict")

    # Duplicate layer_id rejected.
    with pytest.raises(ValueError, match="duplicate overlay layer_id"):
        build_symlink_overlay(base_pkg, (layer_one, layer_one), tmp_path / "out_dup")

    # Path traversal rejected.
    with pytest.raises(ValueError, match="escapes package root"):
        OverlayLayerSpec(
            layer_id="bad_path",
            package_name="demo_engine",
            source_root=tmp_path,
            patched_files={"../escape.py": src_a},
        )

    # Mixed package names rejected.
    other_pkg = OverlayLayerSpec(
        layer_id="other_pkg",
        package_name="different_engine",
        source_root=tmp_path,
        patched_files={"attn/paged.py": src_b},
    )
    with pytest.raises(ValueError, match="same package_name"):
        build_symlink_overlay(base_pkg, (layer_one, other_pkg), tmp_path / "out_pkg_mismatch")


def test_kernel_hit_tracker_thread_safety_schema_and_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = tmp_path / "hits.json"
    monkeypatch.setenv("MINDIE_KERNEL_RECEIPT_PATH", str(receipt))
    tracker = KernelHitTracker(register_atexit=False, run_id="run-ts-1", overlay_sha256="sha-abc")

    def worker(idx: int) -> None:
        for step in range(25):
            tracker.record(
                "kernel_a",
                shape=(idx + 1, 128),
                backend="direct_elf",
                phase="graph_capture" if (step % 2 == 0) else "runtime_exec",
            )
        tracker.record("kernel_b", shape=(64, 4096), backend="triton_ascend", phase="runtime_exec")
        tracker.record("capture_only_k", shape=(1, 16), backend="direct_elf", phase="graph_capture")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))

    written = tracker.write_receipt()
    assert written == receipt and receipt.is_file()
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    assert doc["schema"] == HIT_RECEIPT_SCHEMA
    assert doc["run_id"] == "run-ts-1"
    assert doc["overlay_sha256"] == "sha-abc"
    assert doc["worker_rank"] == 0
    assert doc["total_hits"] == 108
    assert doc["total_runtime_exec_hits"] == 52
    assert doc["kernels"]["kernel_a"]["hits"] == 100
    assert doc["kernels"]["kernel_a"]["graph_capture_hits"] == 52
    assert doc["kernels"]["kernel_a"]["runtime_exec_hits"] == 48
    assert doc["kernels"]["kernel_a"]["eager_hits"] == 48
    assert doc["kernels"]["kernel_b"]["hits"] == 4
    assert doc["kernels"]["kernel_b"]["runtime_exec_hits"] == 4

    ok = verify_hit_receipt(
        receipt,
        ("kernel_a", "kernel_b"),
        min_hits=4,
        expected_run_id="run-ts-1",
        expected_overlay_sha256="sha-abc",
    )
    assert ok.passed and ok.error is None
    assert ok.to_dict()["passed"] is True

    # Capture-only hits MUST NOT satisfy serving runtime_exec proof!
    cap_fail = verify_hit_receipt(receipt, ("capture_only_k",), min_hits=1)
    assert not cap_fail.passed
    assert cap_fail.missing_kernels == ("capture_only_k",)
    assert cap_fail.error is not None and "capture-only" in cap_fail.error

    under = verify_hit_receipt(receipt, ("kernel_a", "kernel_b"), min_hits=10)
    assert not under.passed
    assert under.under_threshold_kernels == {"kernel_b": 4}
    assert under.missing_kernels == ()

    missing = verify_hit_receipt(receipt, ("kernel_a", "never_ran"), min_hits=1)
    assert not missing.passed
    assert missing.missing_kernels == ("never_ran",)

    absent = verify_hit_receipt(tmp_path / "does_not_exist.json", ("kernel_a",))
    assert not absent.passed and absent.error is not None and "not found" in absent.error

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    bad_json = verify_hit_receipt(corrupt, ("kernel_a",))
    assert not bad_json.passed and bad_json.error is not None and "invalid" in bad_json.error

    # Multi-rank isolation: distinct worker ranks write separate files & verify across expected_ranks.
    ranks_dir = tmp_path / "multi_rank_receipts"
    ranks_dir.mkdir()
    t0 = KernelHitTracker(
        receipt_path=ranks_dir,
        register_atexit=False,
        run_id="run-mr-9",
        overlay_sha256="sha-mr",
        worker_rank=0,
    )
    t1 = KernelHitTracker(
        receipt_path=ranks_dir,
        register_atexit=False,
        run_id="run-mr-9",
        overlay_sha256="sha-mr",
        worker_rank=1,
    )
    t0.record("k_ep", shape=(32, 2048), backend="direct_elf", phase="runtime_exec")
    p0 = t0.flush()
    assert p0 is not None and p0.is_file()
    # Missing rank 1 fails expected_ranks=(0, 1).
    missing_rank = verify_hit_receipt(
        ranks_dir,
        ("k_ep",),
        expected_run_id="run-mr-9",
        expected_overlay_sha256="sha-mr",
        expected_ranks=(0, 1),
    )
    assert not missing_rank.passed
    assert missing_rank.missing_ranks == (1,)

    # Zero-hit flush on rank 1 writes explicit zero-hit receipt -> still fails verification!
    p1 = t1.flush()
    assert p1 is not None and p1 != p0 and p1.is_file()
    zero_rank1 = verify_hit_receipt(
        ranks_dir,
        ("k_ep",),
        expected_run_id="run-mr-9",
        expected_overlay_sha256="sha-mr",
        expected_ranks=(0, 1),
    )
    assert not zero_rank1.passed
    assert zero_rank1.observed_ranks == (0, 1)
    assert "rank1=0<1" in (zero_rank1.error or "")

    # Once rank 1 executes runtime_exec hit, both ranks pass together!
    t1.record("k_ep", shape=(32, 2048), backend="direct_elf", phase="runtime_exec")
    t1.flush()
    both_ranks = verify_hit_receipt(
        ranks_dir,
        ("k_ep",),
        expected_run_id="run-mr-9",
        expected_overlay_sha256="sha-mr",
        expected_ranks=(0, 1),
    )
    assert both_ranks.passed and both_ranks.error is None
    assert both_ranks.observed_ranks == (0, 1)
    assert both_ranks.observed_hits == {"k_ep": 2}


def test_generate_all_four_motif_projects_layouts_and_invariants(tmp_path: Path) -> None:
    assert len(SUPPORTED_MOTIFS) == 9
    assert resolve_arch_target("Ascend950DT_9582").npu_arch == "dav-3510"
    assert resolve_arch_target("Ascend910_9392").npu_arch == "dav-c220"
    with pytest.raises(ValueError, match="unsupported target SKU"):
        resolve_arch_target("UnknownSKU_9999")
    with pytest.raises(ValueError, match="unsupported motif"):
        generate_motif_project("nonexistent_motif", tmp_path / "bad")

    # 1-4: Tier-1 Direct-ELF .asc motifs (including A5 dav-3510 RegBase + Direct-ELF).
    tier1_motifs = (
        (MotifKind.MIX_1C2V_GEMM_EPILOGUE, "mix_1c2v_gemm_epilogue_kernel", "KERNEL_TYPE_MIX_AIC_1_2"),
        (MotifKind.PAGED_GATHER_ATTN, "paged_gather_attn_kernel", "emit_partial_lse"),
        (MotifKind.STATEFUL_RECURRENCE, "stateful_recurrence_kernel", "commit_mask_gm"),
        (MotifKind.A5_REGBASE_VECTOR, "a5_regbase_vector_kernel", "using namespace AscendC::MicroAPI;"),
    )
    for motif, expected_entry, expected_token in tier1_motifs:
        out = tmp_path / motif.value
        res = generate_motif_project(motif, out, sku="Ascend950DT_9582")
        assert res.motif is motif
        assert res.npu_arch == "dav-3510"
        assert res.entry_symbol == expected_entry
        assert res.kernel_source == out.resolve() / "kernel.asc"
        assert res.build_script == out.resolve() / "build.sh"
        assert res.abi_path == out.resolve() / "abi.json"
        assert res.bench_script is None
        assert res.readme_path.is_file()
        assert os.stat(res.build_script).st_mode & stat.S_IXUSR

        asc_text = res.kernel_source.read_text(encoding="utf-8")
        assert "Mulan PSL v2" in asc_text
        assert expected_entry in asc_text
        assert expected_token in asc_text
        assert "MINDIE_IF_PIPE_MTE2" in asc_text
        assert "MINDIE_IF_PIPE_VEC" in asc_text
        assert "MINDIE_CYCLE_TIMER_ENABLE" in asc_text
        assert "static_cast<uint64_t>" in asc_text

        build_text = res.build_script.read_text(encoding="utf-8")
        assert "--npu-arch=" in build_text and "dav-3510" in build_text
        assert "--cce-aicore-only -std=c++20 -O2 -lineinfo" in build_text
        assert "-mllvm -cce-aicore-dcpreload-args=false" in build_text
        assert "ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file" in build_text
        assert "-fPIC -shared" in build_text

        # abi.json must decode cleanly via KERNEL_CODEC as ParameterABI.
        abi = KERNEL_CODEC.loads(res.abi_path.read_bytes(), expect=ParameterABI)
        assert isinstance(abi, ParameterABI) and abi.size % 8 == 0
        assert json.loads(res.abi_path.read_text(encoding="utf-8"))["size"] == abi.size

        # Overwrite guard.
        with pytest.raises(FileExistsError):
            generate_motif_project(motif, out, force=False)
        rebuilt = generate_motif_project(motif, out, force=True)
        assert rebuilt.entry_symbol == expected_entry

    # Verify A5 RegBase + Direct-ELF starter invariants and A3 SKU rejection.
    regbase_src = (tmp_path / MotifKind.A5_REGBASE_VECTOR.value / "kernel.asc").read_text(encoding="utf-8")
    assert '#include "kernel_operator.h"' in regbase_src
    assert "#include <c_api/asc_simd.h>" in regbase_src
    assert "using namespace AscendC;" in regbase_src
    assert "#if defined(__CCE_AICORE__)\nusing namespace AscendC::MicroAPI;\n#endif" in regbase_src
    assert "__simd_vf__" in regbase_src
    assert "asc_vf_call<vf_regbase_affine_tile>" in regbase_src
    assert "reinterpret_cast<const __gm__ float*>" in regbase_src
    assert "reinterpret_cast<__ubuf__ float*>" in regbase_src
    assert "MulAddDst<float, MaskMergeMode::ZEROING>" in regbase_src
    assert "Exp<float, MaskMergeMode::ZEROING>" in regbase_src
    assert "UpdateMask<float>(vl)" in regbase_src
    assert "asc_sync_wait(PIPE_V, PIPE_MTE2, ev)" in regbase_src
    assert "asc_sync_wait(PIPE_MTE3, PIPE_V, ev)" in regbase_src
    assert "asc_sync_notify(PIPE_V, PIPE_MTE2, ev)" in regbase_src
    assert "asc_sync_notify(PIPE_MTE3, PIPE_V, ev)" in regbase_src
    assert "#include <cmath>" not in regbase_src
    assert "expf(" not in regbase_src and "logf(" not in regbase_src and "sqrtf(" not in regbase_src
    with pytest.raises(ValueError, match="requires Ascend A5"):
        generate_motif_project(MotifKind.A5_REGBASE_VECTOR, tmp_path / "a3_regbase_fail", sku="A3")

    # 5: Tier-2 Triton-Ascend vector fusion motif.
    triton_out = tmp_path / MotifKind.TRITON_VECTOR_FUSION.value
    tres = generate_motif_project("triton_vector_fusion", triton_out, sku="Ascend950DT_9582")
    assert tres.motif is MotifKind.TRITON_VECTOR_FUSION
    assert tres.kernel_source == triton_out.resolve() / "kernel.py"
    assert tres.bench_script == triton_out.resolve() / "bench.py"
    assert tres.build_script is None
    assert tres.abi_path is None
    assert tres.readme_path.is_file()

    k_src = tres.kernel_source.read_text(encoding="utf-8")
    b_src = tres.bench_script.read_text(encoding="utf-8")
    # Both generated Python files must parse cleanly as valid Python ASTs.
    ast.parse(k_src, filename=str(tres.kernel_source))
    ast.parse(b_src, filename=str(tres.bench_script))
    assert f"MAX_SAFE_BLOCK_SIZE = {MAX_TRITON_SAFE_BLOCK_SIZE}" in k_src
    assert "@triton.jit" in k_src
    assert "NPUGraph" in b_src
    assert "reference_rmsnorm_silu" in b_src


def test_overlay_sitecustomize_rejects_invalid_toggle_and_guards_base_dir(tmp_path: Path) -> None:
    base_site = tmp_path / "base_site"
    base_pkg = _make_base_package(base_site, "demo_engine")
    init_patch = tmp_path / "patched_init.py"
    init_patch.write_text('ENGINE_VERSION = "patched-2.0"\n', encoding="utf-8")
    patch_file = tmp_path / "patched_paged.py"
    patch_file.write_text("def run_attn(x): return ('patched_nested', x)\n", encoding="utf-8")

    init_layer = OverlayLayerSpec(
        layer_id="init_guard",
        package_name="demo_engine",
        source_root=tmp_path,
        patched_files={"__init__.py": init_patch},
    )
    attn_layer = OverlayLayerSpec(
        layer_id="attn_guard",
        package_name="demo_engine",
        source_root=tmp_path,
        patched_files={"attn/paged.py": patch_file},
    )

    # P0-01: out_dir equal to, enclosing, OR inside base_package_dir must be rejected.
    with pytest.raises(ValueError, match="base_package_dir"):
        build_symlink_overlay(base_pkg, (attn_layer,), base_pkg, force=True)
    with pytest.raises(ValueError, match="base_package_dir"):
        build_symlink_overlay(base_pkg, (attn_layer,), base_site, force=True)
    with pytest.raises(ValueError, match="base_package_dir"):
        build_symlink_overlay(base_pkg, (attn_layer,), base_pkg / "attn", force=True)
    # Original base_pkg/attn MUST remain untouched!
    assert (base_pkg / "attn" / "paged.py").is_file()

    # P0-01: symlink out_dir must be rejected even with force=True (victim dir survives!).
    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    (victim_dir / "precious.txt").write_text("keep-me\n", encoding="utf-8")
    symlink_out = tmp_path / "symlink_out"
    os.symlink(victim_dir, symlink_out)
    with pytest.raises(ValueError, match="symlink"):
        build_symlink_overlay(base_pkg, (attn_layer,), symlink_out, force=True)
    assert (victim_dir / "precious.txt").read_text(encoding="utf-8") == "keep-me\n"

    # P0-01: non-empty directory WITHOUT overlay_manifest.json ownership marker must be rejected under force=True!
    unowned_dir = tmp_path / "unowned_workspace"
    unowned_dir.mkdir()
    (unowned_dir / "user_code.py").write_text("KEEP = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ownership marker"):
        build_symlink_overlay(base_pkg, (attn_layer,), unowned_dir, force=True)
    assert (unowned_dir / "user_code.py").read_text(encoding="utf-8") == "KEEP = True\n"

    # Also reject wrong-schema manifest under force=True!
    (unowned_dir / "overlay_manifest.json").write_text('{"schema": "other.tool/1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        build_symlink_overlay(base_pkg, (attn_layer,), unowned_dir, force=True)
    assert (unowned_dir / "user_code.py").is_file()

    comp = build_symlink_overlay(base_pkg, (init_layer, attn_layer), tmp_path / "ov")

    # P1-23 + P2-08: Invalid toggle value MUST abort normal Python startup BEFORE user code executes!
    # Notice: NO manual `import sitecustomize` or `importlib.reload(sitecustomize)` in user code!
    proc_invalid = run_owned(
        ProcessSpec(
            (sys.executable, "-c", "print('USER_CODE_SHOULD_NOT_RUN')"),
            Deadline.from_timeout(10),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),
                ("MINDIE_OVERLAY_ATTN_GUARD", "maybe"),
            ),
        )
    )
    assert proc_invalid.exit_code != 0
    assert b"invalid overlay toggle" in proc_invalid.stderr
    assert b"USER_CODE_SHOULD_NOT_RUN" not in proc_invalid.stdout

    # P1-23 + P2-08: Normal Python startup with __init__.py toggled OFF while nested submodule stays ON!
    startup_probe = (
        "import json, demo_engine, demo_engine.attn.paged as paged\n"
        "print(json.dumps({\n"
        "    'version': demo_engine.ENGINE_VERSION,\n"
        "    'init_file': demo_engine.__file__,\n"
        "    'pkg_path': list(demo_engine.__path__),\n"
        "    'paged_file': paged.__file__,\n"
        "    'attn_out': paged.run_attn([9]),\n"
        "}))\n"
    )
    # All layers ON at normal startup:
    proc_on = run_owned(
        ProcessSpec(
            (sys.executable, "-c", startup_probe),
            Deadline.from_timeout(10),
            cwd=tmp_path,
            env_overrides=(("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),),
        )
    )
    assert proc_on.exit_code == 0, proc_on.stderr
    on_data = json.loads(proc_on.stdout.decode("utf-8"))
    assert on_data["version"] == "patched-2.0"
    assert on_data["attn_out"] == ["patched_nested", [9]]

    # __init__.py layer toggled OFF, nested attn/paged.py layer stays ON at normal startup:
    proc_init_off = run_owned(
        ProcessSpec(
            (sys.executable, "-c", startup_probe),
            Deadline.from_timeout(10),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", os.pathsep.join((comp.pythonpath_entry, str(base_site)))),
                ("MINDIE_OVERLAY_INIT_GUARD", "0"),
            ),
        )
    )
    assert proc_init_off.exit_code == 0, proc_init_off.stderr
    init_off = json.loads(proc_init_off.stdout.decode("utf-8"))
    assert init_off["version"] == "base-1.0"
    assert Path(init_off["init_file"]).resolve() == (base_pkg / "__init__.py").resolve()
    assert Path(init_off["pkg_path"][0]).resolve() == (comp.overlay_root / "demo_engine").resolve()
    assert init_off["attn_out"] == ["patched_nested", [9]]
    assert Path(init_off["paged_file"]).resolve() == (comp.overlay_root / "demo_engine" / "attn" / "paged.py").resolve()


def test_kernel_hit_tracker_atexit_flush_in_subprocess(tmp_path: Path) -> None:
    receipt = tmp_path / "atexit_receipt.json"
    repo_root = Path(__file__).resolve().parents[2]
    code_exec = (
        "from mindie_agent.kernel.target_kit.overlay_stacker import get_default_tracker\n"
        "t = get_default_tracker()\n"
        "t.record('mix_1c2v_gemm_epilogue', shape=(16, 4096), backend='direct_elf', phase='runtime_exec')\n"
        "t.record('mix_1c2v_gemm_epilogue', shape=(16, 4096), backend='direct_elf', phase='runtime_exec')\n"
    )
    proc = run_owned(
        ProcessSpec(
            (sys.executable, "-c", code_exec),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", str(repo_root)),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(receipt)),
                ("MINDIE_KERNEL_RUN_ID", "subproc-run-1"),
            ),
        )
    )
    assert proc.exit_code == 0, proc.stderr
    ver = verify_hit_receipt(receipt, ("mix_1c2v_gemm_epilogue",), min_hits=2, expected_run_id="subproc-run-1")
    assert ver.passed and ver.observed_hits == {"mix_1c2v_gemm_epilogue": 2}

    # Zero-hit subprocess using the SAME receipt path MUST overwrite the stale passing receipt on atexit!
    code_zero = (
        "from mindie_agent.kernel.target_kit.overlay_stacker import get_default_tracker\n"
        "_ = get_default_tracker()\n"
    )
    proc_zero = run_owned(
        ProcessSpec(
            (sys.executable, "-c", code_zero),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", str(repo_root)),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(receipt)),
                ("MINDIE_KERNEL_RUN_ID", "subproc-run-2"),
            ),
        )
    )
    assert proc_zero.exit_code == 0, proc_zero.stderr
    ver_zero = verify_hit_receipt(receipt, ("mix_1c2v_gemm_epilogue",), min_hits=1)
    assert not ver_zero.passed
    assert json.loads(receipt.read_text(encoding="utf-8"))["total_hits"] == 0

    # Capture-only subprocess MUST fail verify_hit_receipt!
    cap_receipt = tmp_path / "capture_only_receipt.json"
    code_cap = (
        "from mindie_agent.kernel.target_kit.overlay_stacker import get_default_tracker\n"
        "t = get_default_tracker()\n"
        "t.record('mix_1c2v_gemm_epilogue', shape=(16, 4096), backend='direct_elf', in_graph_capture=True)\n"
    )
    proc_cap = run_owned(
        ProcessSpec(
            (sys.executable, "-c", code_cap),
            Deadline.from_timeout(15),
            cwd=tmp_path,
            env_overrides=(
                ("PYTHONPATH", str(repo_root)),
                ("MINDIE_KERNEL_RECEIPT_PATH", str(cap_receipt)),
            ),
        )
    )
    assert proc_cap.exit_code == 0, proc_cap.stderr
    ver_cap = verify_hit_receipt(cap_receipt, ("mix_1c2v_gemm_epilogue",), min_hits=1)
    assert not ver_cap.passed
    assert ver_cap.error is not None and "capture-only" in ver_cap.error


def test_motif_asc_avoids_multi3_libcall_and_supports_a3_sku(tmp_path: Path) -> None:
    from mindie_agent.cli.main import main as cli_main
    from mindie_agent.core.outcome import ExitCode

    res = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, tmp_path / "a3_paged", sku="Ascend910_9392")
    assert res.npu_arch == "dav-c220"
    asc_text = res.kernel_source.read_text(encoding="utf-8")
    assert "checked_mul_u64" in asc_text
    assert "UINT64_MAX /" not in asc_text
    assert "196608ULL" in asc_text  # 192 KiB UB budget for Ascend 910C
    assert "dav-c220" in res.build_script.read_text(encoding="utf-8")

    # P1-01 & P2-08: advertised CLI alias --sku A3 must succeed end-to-end
    cli_a3_dir = tmp_path / "cli_a3_paged"
    assert cli_main(["kernel", "init", "--motif", "paged_gather_attn", "--sku", "A3", "--out", str(cli_a3_dir), "--json"]) == ExitCode.OK
    assert (cli_a3_dir / ".mindie_motif_manifest.json").is_file()

    # P0-01: --force MUST refuse unowned non-empty directory and symlink output paths
    unowned = tmp_path / "user_workspace"
    unowned.mkdir()
    (unowned / "keep_me.txt").write_text("precious\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest|owned|refusing"):
        generate_motif_project(MotifKind.PAGED_GATHER_ATTN, unowned, force=True)
    assert (unowned / "keep_me.txt").read_text(encoding="utf-8") == "precious\n"

    sym_target = tmp_path / "symlink_out"
    sym_target.symlink_to(unowned)
    with pytest.raises(ValueError, match="symlink"):
        generate_motif_project(MotifKind.PAGED_GATHER_ATTN, sym_target, force=True)

    # P1-06: generated Triton starter validates contiguous output stride and emits mindie-universal-bench/1
    triton_dir = tmp_path / "triton_check"
    tres = generate_motif_project(MotifKind.TRITON_VECTOR_FUSION, triton_dir, sku="A5")
    assert "y.stride(-1) != 1" in tres.kernel_source.read_text(encoding="utf-8")
    assert tres.bench_script is not None
    bench_src = tres.bench_script.read_text(encoding="utf-8")
    assert "run_universal_abba_bench" in bench_src and "source_sha256" in bench_src


def test_real_math_motif_starters_abi_contracts_and_verify_refs(tmp_path: Path) -> None:
    """Verify P1.1 real-math upgrades, zero host <cmath>, clean ABIs, and positive/negative Python references."""
    import importlib.util

    def _load_py_module(path: Path, mod_name: str):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # 1. Motif 1: mix_1c2v_gemm_epilogue (block-32 grouped-scale GEMM + SiLU/gated epilogue + tail bounds; P1-8 ablation disabled).
    mix_dir = tmp_path / "mix_real_math"
    mix_res = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, mix_dir, sku="A5")
    mix_src = mix_res.kernel_source.read_text(encoding="utf-8")
    assert "kScaleGroupSize = 32U" in mix_src
    assert "compute_block32_gemm_tile" in mix_src
    assert '#error "mix_1c2v_gemm_epilogue scalar starter does not support hardware 5-pipe ablation attribution' in mix_src
    mix_kernel_body = mix_src.split('extern "C"', 1)[1]
    assert "MINDIE_IF_PIPE_" not in mix_kernel_body
    assert "AscendC Cube MMA" in mix_src
    assert "bit_cast_f32_to_u32" in mix_src
    assert "union {" not in mix_src
    assert "approx_silu_f32" in mix_src
    assert "gm_row < m_dim && gm_col < n_dim" in mix_src
    assert '-Wdeprecated-declarations' in mix_src
    assert "#include <cmath>" not in mix_src
    assert "expf(" not in mix_src and "logf(" not in mix_src and "sqrtf(" not in mix_src
    mix_manifest = json.loads((mix_dir / ".mindie_motif_manifest.json").read_text(encoding="utf-8"))
    assert mix_manifest["ablation_attribution_supported"] is False
    assert "ablation_attribution_supported: false" in mix_res.readme_path.read_text(encoding="utf-8")

    assert mix_res.abi_path is not None
    mix_abi = KERNEL_CODEC.loads(mix_res.abi_path.read_bytes(), expect=ParameterABI)
    assert isinstance(mix_abi, ParameterABI)
    assert mix_abi.size == 104 and len(mix_abi.fields) == 16
    assert tuple(f.name for f in mix_abi.fields[:5]) == ("lhs_gm", "rhs_gm", "scale_a_gm", "scale_b_gm", "gate_gm")

    mix_ref_path = mix_dir / "verify_ref.py"
    assert mix_ref_path.is_file()
    ast.parse(mix_ref_path.read_text(encoding="utf-8"), filename=str(mix_ref_path))
    mix_proc = run_owned(ProcessSpec((sys.executable, str(mix_ref_path)), Deadline.from_timeout(15), cwd=mix_dir))
    assert mix_proc.exit_code == 0, mix_proc.stderr
    mix_mod = _load_py_module(mix_ref_path, "mix_verify_ref_test")
    mix_summary = mix_mod.self_test()
    assert mix_summary["m_dim"] == 11 and mix_summary["n_dim"] == 13 and mix_summary["k_dim"] == 48
    assert mix_summary["wrong_scale_delta"] > 1e-3

    # 2. Motif 2: paged_gather_attn (ABI v2: device tiling meta + per-lane OR status + Split-KV).
    paged_dir = tmp_path / "paged_real_math"
    paged_res = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, paged_dir, sku="A5")
    paged_src = paged_res.kernel_source.read_text(encoding="utf-8")
    assert "dyn_header_gm" in paged_src
    assert "tiling_meta_gm" in paged_src
    assert "tiling_out_gm" in paged_src
    assert "kv_scale_gm" in paged_src
    assert "kv_scale_alloc_bytes" in paged_src
    assert "status_out_gm" in paged_src
    assert "status_lane_capacity" in paged_src
    assert "kErrInvalidPageId" in paged_src
    assert "kErrPageTooLarge" in paged_src
    assert "kErrScaleOutOfBounds" in paged_src
    assert "kErrSplitOverflow" in paged_src
    assert "report_paged_lane_status" in paged_src
    assert "causal_mask_enable" in paged_src
    assert "approx_exp_f32" in paged_src
    assert "approx_log_f32(split_sum)" in paged_src
    assert "checked_offset_u64" in paged_src
    assert "union {" not in paged_src
    assert "#include <cmath>" not in paged_src
    assert "expf(" not in paged_src and "logf(" not in paged_src and "sqrtf(" not in paged_src

    assert paged_res.abi_path is not None
    paged_abi = KERNEL_CODEC.loads(paged_res.abi_path.read_bytes(), expect=ParameterABI)
    assert isinstance(paged_abi, ParameterABI)
    assert paged_abi.size == 168 and len(paged_abi.fields) == 28
    assert "kv_scale_alloc_bytes" in {f.name for f in paged_abi.fields}
    assert "status_out_gm" in {f.name for f in paged_abi.fields}
    assert "dyn_header_gm" in {f.name for f in paged_abi.fields}
    assert "tiling_out_gm" in {f.name for f in paged_abi.fields}
    assert "status_lane_capacity" in {f.name for f in paged_abi.fields}
    assert tuple(f.name for f in paged_abi.fields[:7]) == (
        "q_gm",
        "kv_pool_gm",
        "kv_scale_gm",
        "page_table_gm",
        "dyn_header_gm",
        "tiling_meta_gm",
        "tiling_out_gm",
    )

    paged_ref_path = paged_dir / "verify_ref.py"
    assert paged_ref_path.is_file()
    ast.parse(paged_ref_path.read_text(encoding="utf-8"), filename=str(paged_ref_path))
    paged_proc = run_owned(ProcessSpec((sys.executable, str(paged_ref_path)), Deadline.from_timeout(15), cwd=paged_dir))
    assert paged_proc.exit_code == 0, paged_proc.stderr
    paged_mod = _load_py_module(paged_ref_path, "paged_verify_ref_test")
    paged_summary = paged_mod.self_test()
    assert paged_summary["causal_lse_delta"] > 1e-3
    assert paged_summary["invalid_page_rejected"] is True
    assert paged_summary["oversized_page_rejected"] is True
    assert paged_summary["checked_launcher_verified"] is True

    # 3. Motif 3: stateful_recurrence (ABI v2: multi-candidate + per-head conv + shadow batch guard + per-lane OR status).
    rec_dir = tmp_path / "rec_real_math"
    rec_res = generate_motif_project(MotifKind.STATEFUL_RECURRENCE, rec_dir, sku="A5")
    rec_src = rec_res.kernel_source.read_text(encoding="utf-8")
    assert "num_candidates" in rec_src
    assert "accept_len_gm" in rec_src
    assert "conv_history_gm" in rec_src
    assert "conv_alloc_bytes" in rec_src
    assert "status_out_gm" in rec_src
    assert "status_lane_capacity" in rec_src
    assert "step_epoch" in rec_src
    assert "report_recurrence_lane_status" in rec_src
    assert "cand_states_gm" in rec_src
    assert "kMaxStatePayloadBytes = 16U * 1024U;" in rec_src
    assert "state_bytes < kTokenUbBytes" not in rec_src
    assert "owner_v_head" not in rec_src
    assert "kErrPayloadTooLarge" in rec_src
    assert "kErrDuplicateSlot" in rec_src
    assert "kErrConvOutOfBounds" in rec_src
    assert "accepted_conv_ub" in rec_src
    assert "effective_accept_len" in rec_src
    assert "accepted_ub" in rec_src
    assert "asc_sync_notify(PIPE_MTE3, PIPE_S, ev)" in rec_src
    assert "union {" not in rec_src
    assert "#include <cmath>" not in rec_src
    assert "expf(" not in rec_src and "logf(" not in rec_src and "sqrtf(" not in rec_src

    assert rec_res.abi_path is not None
    rec_abi = KERNEL_CODEC.loads(rec_res.abi_path.read_bytes(), expect=ParameterABI)
    assert isinstance(rec_abi, ParameterABI)
    assert rec_abi.size == 184 and len(rec_abi.fields) == 28
    assert "stateful_recurrence_prepare_shadow_kernel" in rec_src
    assert "stateful_recurrence_commit_shadow_kernel" in rec_src
    assert "shadow_state_pool_gm" in {f.name for f in rec_abi.fields}
    assert "shadow_conv_pool_gm" in {f.name for f in rec_abi.fields}
    assert "phase1_verified_epoch" in {f.name for f in rec_abi.fields}
    assert "commit_phase" in {f.name for f in rec_abi.fields}
    assert "accept_len_gm" in {f.name for f in rec_abi.fields}
    assert "conv_history_gm" in {f.name for f in rec_abi.fields}
    assert "conv_alloc_bytes" in {f.name for f in rec_abi.fields}
    assert "status_out_gm" in {f.name for f in rec_abi.fields}
    assert "step_epoch" in {f.name for f in rec_abi.fields}
    assert "status_lane_capacity" in {f.name for f in rec_abi.fields}

    rec_ref_path = rec_dir / "verify_ref.py"
    assert rec_ref_path.is_file()
    ast.parse(rec_ref_path.read_text(encoding="utf-8"), filename=str(rec_ref_path))
    rec_proc = run_owned(ProcessSpec((sys.executable, str(rec_ref_path)), Deadline.from_timeout(15), cwd=rec_dir))
    assert rec_proc.exit_code == 0, rec_proc.stderr
    rec_mod = _load_py_module(rec_ref_path, "rec_verify_ref_test")
    rec_summary = rec_mod.self_test()
    assert rec_summary == {
        "rollback_clean": True,
        "partial_accept_exact": True,
        "sentinels_intact": True,
        "conv_continuity_exact": True,
        "chunking_invariance_exact": True,
        "oversized_rejected": True,
        "duplicate_slot_rejected": True,
        "checked_launcher_verified": True,
    }


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="requires host C++20 compiler (clang++ or g++)",
)
def test_generated_motifs_compile_cpp20_strict_and_verify_host_parity(tmp_path: Path) -> None:
    """Compile all 4 AscendC motifs with strict C++20 -Wall -Wextra -Werror and verify host parity."""
    import importlib.util

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None

    # Clean-room host C++20 compilation & execution header strictly inside tmp_path.
    inc_dir = tmp_path / "host_asc_inc"
    (inc_dir / "c_api").mkdir(parents=True)
    (inc_dir / "c_api" / "asc_simd.h").write_text(
        "#pragma once\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#include <cstring>\n"
        "#define __global__\n"
        "#define __aicore__\n"
        "#define __gm__\n"
        "#define __ubuf__\n"
        "#define __cbuf__\n"
        "#define __simd_vf__\n"
        "#define KERNEL_TYPE_AIV_ONLY 0\n"
        "#define KERNEL_TYPE_MIX_AIC_1_2 1\n"
        "#define KERNEL_TASK_TYPE_DEFAULT(x) (void)(x)\n"
        "enum pipe_t { PIPE_ALL = 0, PIPE_S, PIPE_V, PIPE_M, PIPE_MTE2, PIPE_MTE3, PIPE_FIX };\n"
        "enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1 };\n"
        "enum cache_scope_t { ENTIRE_DATA_CACHE = 0 };\n"
        "enum cache_mode_t { CACHELINE_OUT = 0 };\n"
        "inline uint32_t g_host_blk_idx = 0U;\n"
        "inline uint32_t g_host_blk_num = 1U;\n"
        "inline uint32_t g_host_subblock_id = 0U;\n"
        "alignas(64) inline uint8_t g_host_ub_mem[256U * 1024U] = {};\n"
        "inline uint8_t* mindie_host_ub_base() { return g_host_ub_mem; }\n"
        "inline uint32_t get_block_idx() { return g_host_blk_idx; }\n"
        "inline uint32_t get_block_num() { return g_host_blk_num; }\n"
        "inline uint32_t get_subblockid() { return g_host_subblock_id; }\n"
        "inline uint64_t get_sys_cnt() { return 1ULL; }\n"
        "inline void pipe_barrier(pipe_t) {}\n"
        "inline void asc_sync_pipe(pipe_t) {}\n"
        "inline void asc_sync_notify(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_wait(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_block_arrive(pipe_t, int64_t) {}\n"
        "inline void asc_sync_block_wait(pipe_t, int64_t) {}\n"
        "inline void dcci(void*, cache_scope_t, cache_mode_t) {}\n"
        "inline void asc_copy_gm2ub(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm_align(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_gm2l1(void*, const void*, uint32_t) {}\n"
        "inline void asc_copy_gm2l1(void*, const void*, uint32_t, uint32_t, uint8_t, uint64_t, uint32_t) {}\n",
        encoding="utf-8",
    )
    (inc_dir / "kernel_operator.h").write_text(
        "#pragma once\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "namespace AscendC {\n"
        "namespace MicroAPI {\n"
        "enum class MaskMergeMode { ZEROING };\n"
        "struct MaskReg { uint32_t lanes; };\n"
        "template <typename T> struct RegTensor { T v[64]; };\n"
        "template <typename T> inline MaskReg UpdateMask(uint32_t& vl) { return MaskReg{vl}; }\n"
        "template <typename T> inline void DataCopy(RegTensor<T>& dst, const T* src) {\n"
        "    for (uint32_t i = 0U; i < 64U; ++i) { dst.v[i] = src[i]; }\n"
        "}\n"
        "template <typename T> inline void DataCopy(T* dst, const RegTensor<T>& src, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst[i] = src.v[i]; }\n"
        "}\n"
        "template <typename T, MaskMergeMode> inline void MulAddDst(RegTensor<T>& acc, const RegTensor<T>& a, const RegTensor<T>& b, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { acc.v[i] += a.v[i] * b.v[i]; }\n"
        "}\n"
        "template <typename T, MaskMergeMode> inline void Exp(RegTensor<T>& dst, const RegTensor<T>& src, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst.v[i] = std::exp(src.v[i]); }\n"
        "}\n"
        "template <typename T> inline void Muls(RegTensor<T>& dst, const RegTensor<T>& src, T s, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst.v[i] = src.v[i] * s; }\n"
        "}\n"
        "}  // namespace MicroAPI\n"
        "}  // namespace AscendC\n"
        "template <auto Fn, typename... Args> inline void asc_vf_call(Args... args) { Fn(args...); }\n",
        encoding="utf-8",
    )

    motifs: dict[MotifKind, Path] = {}
    for kind in (
        MotifKind.MIX_1C2V_GEMM_EPILOGUE,
        MotifKind.PAGED_GATHER_ATTN,
        MotifKind.STATEFUL_RECURRENCE,
        MotifKind.A5_REGBASE_VECTOR,
    ):
        res = generate_motif_project(kind, tmp_path / f"proj_{kind.value}", sku="A5")
        motifs[kind] = res.kernel_source

    # 1. Strict C++20 -Wall -Wextra -Werror compile-check across all 4 motifs and valid ablation modes.
    compile_matrix: tuple[tuple[Path, tuple[str, ...]], ...] = (
        (motifs[MotifKind.MIX_1C2V_GEMM_EPILOGUE], ("-D__DAV_C310_CUBE__", "-D__DAV_C310__")),
        (motifs[MotifKind.MIX_1C2V_GEMM_EPILOGUE], ("-D__DAV_C310_VEC__",)),
        (
            motifs[MotifKind.MIX_1C2V_GEMM_EPILOGUE],
            (
                "-D__DAV_C310_CUBE__",
                "-DMINDIE_CYCLE_TIMER_ENABLE=1",
                "-DMINDIE_DROP_PIPE_MTE2=0",
                "-DMINDIE_DROP_PIPE_CUBE=0",
                "-DMINDIE_DROP_PIPE_FIXPIPE=0",
                "-DMINDIE_DROP_PIPE_VEC=0",
                "-DMINDIE_DROP_PIPE_MTE3=0",
            ),
        ),
        (motifs[MotifKind.PAGED_GATHER_ATTN], ()),
        (motifs[MotifKind.PAGED_GATHER_ATTN], ("-DMINDIE_CYCLE_TIMER_ENABLE=1", "-DMINDIE_DROP_PIPE_VEC=1")),
        (motifs[MotifKind.STATEFUL_RECURRENCE], ()),
        (motifs[MotifKind.STATEFUL_RECURRENCE], ("-DMINDIE_CYCLE_TIMER_ENABLE=1", "-DMINDIE_DROP_PIPE_VEC=1")),
        (motifs[MotifKind.STATEFUL_RECURRENCE], ("-DMINDIE_DROP_PIPE_MTE3=1",)),
        (motifs[MotifKind.A5_REGBASE_VECTOR], ("-D__DAV_C310_VEC__", "-D__CCE_AICORE__")),
        (motifs[MotifKind.A5_REGBASE_VECTOR], ("-D__DAV_C310_VEC__", "-D__CCE_AICORE__", "-DMINDIE_CYCLE_TIMER_ENABLE=1")),
    )
    for idx, (src_path, extra_flags) in enumerate(compile_matrix):
        obj_out = tmp_path / f"strict_{idx}.o"
        comp = run_owned(
            ProcessSpec(
                (
                    compiler,
                    "-x",
                    "c++",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(inc_dir),
                    *extra_flags,
                    "-c",
                    str(src_path),
                    "-o",
                    str(obj_out),
                ),
                Deadline.from_timeout(30),
                cwd=tmp_path,
            )
        )
        assert comp.exit_code == 0, f"compile failed for {src_path.parent.name} {extra_flags}: {comp.stderr.decode()}"

    # 2. Host C++20 execution parity for stateful_recurrence:
    #    - P0-5: 16 KiB boundary + valid-to-invalid transitions over REUSED FINITE outputs with observable status_out_gm!
    #    - P0-6: exact split-vs-batched chunking invariance with distinct sibling value heads + 2-invocation parity!
    rec_driver = tmp_path / "rec_host_parity.cpp"
    rec_driver.write_text(
        f'#include "{motifs[MotifKind.STATEFUL_RECURRENCE]}"\n'
        "#include <cmath>\n"
        "#include <cstdio>\n"
        "#include <vector>\n"
        "static uint32_t run_all_blocks(\n"
        "    uint32_t blk_num, uint8_t* pool, float* tin, float* tout, uint8_t* cstates, float* conv,\n"
        "    int32_t* sids, uint32_t* acc, uint32_t* cmask, uint32_t* status_lanes,\n"
        "    uint64_t slot_stride, uint64_t head_stride, uint64_t alloc_bytes, uint64_t conv_alloc_bytes,\n"
        "    uint32_t nreq, uint32_t nhead, uint32_t ncand, uint32_t cw, uint32_t gqa, uint32_t payload_bytes,\n"
        "    float decay, uint64_t step_epoch = 1ULL\n"
        ") {\n"
        "    std::vector<uint8_t> shadow_pool(alloc_bytes > 0ULL ? static_cast<size_t>(alloc_bytes) : 1U, 0U);\n"
        "    std::vector<float> shadow_conv(conv_alloc_bytes > 0ULL ? static_cast<size_t>(conv_alloc_bytes / 4ULL) : 1U, 0.0F);\n"
        "    float* shadow_conv_ptr = conv != nullptr ? shadow_conv.data() : nullptr;\n"
        "    auto reduce_lanes = [&]() -> uint32_t {\n"
        "        uint32_t reduced = 0U;\n"
        "        for (uint32_t b = 0U; b < blk_num; ++b) {\n"
        "            const uint32_t base = b * kStatusLaneStrideU32;\n"
        "            reduced |= status_lanes[base + 0U];\n"
        "            const uint64_t obs_ep = static_cast<uint64_t>(status_lanes[base + 2U]) |\n"
        "                (static_cast<uint64_t>(status_lanes[base + 3U]) << 32U);\n"
        "            if (status_lanes[base + 5U] != 1U || obs_ep != step_epoch || status_lanes[base + 4U] != b) {\n"
        "                reduced |= kErrEpochMismatch;\n"
        "            }\n"
        "        }\n"
        "        return reduced;\n"
        "    };\n"
        "    // Phase 1: Prepare shadow write-set strictly in shadow_pool / shadow_conv (live pool & conv read-only!).\n"
        "    for (uint32_t i = 0U; i < blk_num * kStatusLaneStrideU32; ++i) { status_lanes[i] = 0U; }\n"
        "    g_host_blk_num = blk_num;\n"
        "    for (uint32_t b = 0U; b < blk_num; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_prepare_shadow_kernel(\n"
        "            pool, shadow_pool.data(), tin, tout, cstates, conv, shadow_conv_ptr, sids, acc, cmask, nullptr, status_lanes,\n"
        "            slot_stride, head_stride, alloc_bytes, conv_alloc_bytes, step_epoch, 0ULL,\n"
        "            nreq, nhead, ncand, cw, gqa, payload_bytes, blk_num, 0U, kPhasePrepareShadow, decay\n"
        "        );\n"
        "    }\n"
        "    const uint32_t p1_status = reduce_lanes();\n"
        "    if (p1_status != 0U) {\n"
        "        return p1_status;\n"
        "    }\n"
        "    // Phase 2: Commit shadow -> live state ONLY AFTER complete multi-lane Phase 1 verification succeeded.\n"
        "    for (uint32_t i = 0U; i < blk_num * kStatusLaneStrideU32; ++i) { status_lanes[i] = 0U; }\n"
        "    for (uint32_t b = 0U; b < blk_num; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_commit_shadow_kernel(\n"
        "            pool, shadow_pool.data(), tin, tout, cstates, conv, shadow_conv_ptr, sids, acc, cmask, nullptr, status_lanes,\n"
        "            slot_stride, head_stride, alloc_bytes, conv_alloc_bytes, step_epoch, step_epoch,\n"
        "            nreq, nhead, ncand, cw, gqa, payload_bytes, blk_num, 0U, kPhaseCommitShadow, decay\n"
        "        );\n"
        "    }\n"
        "    return reduce_lanes();\n"
        "}\n"
        "int main() {\n"
        "    // (A) Exact 16 KiB boundary (4096 fp32) executes cleanly across 2 candidates with status == 0.\n"
        "    constexpr uint32_t kElems16k = 4096U;\n"
        "    std::vector<float> pool16(2U * kElems16k, 0.0F);\n"
        "    for (uint32_t i = 0U; i < kElems16k; ++i) { pool16[i] = 0.001F * static_cast<float>(i % 97U); }\n"
        "    std::vector<float> tin16(2U * kElems16k, 0.0F);\n"
        "    for (uint32_t c = 0U; c < 2U; ++c) {\n"
        "        for (uint32_t i = 0U; i < kElems16k; ++i) {\n"
        "            tin16[c * kElems16k + i] = 0.1F * static_cast<float>(c + 1U) + 0.0005F * static_cast<float>(i % 53U);\n"
        "        }\n"
        "    }\n"
        "    std::vector<float> tout16(2U * kElems16k, NAN);\n"
        "    std::vector<float> cstates16(2U * kElems16k, NAN);\n"
        "    int32_t sid16[1] = {0};\n"
        "    uint32_t acc16[1] = {2U};\n"
        "    uint32_t cm16[1] = {1U};\n"
        "    std::vector<uint32_t> status_lanes(4U * kStatusLaneStrideU32, 0U);\n"
        "    uint32_t status = run_all_blocks(\n"
        "        1U, reinterpret_cast<uint8_t*>(pool16.data()), tin16.data(), tout16.data(),\n"
        "        reinterpret_cast<uint8_t*>(cstates16.data()), nullptr, sid16, acc16, cm16, status_lanes.data(),\n"
        "        kElems16k * 4ULL, kElems16k * 4ULL, pool16.size() * 4ULL, 0ULL, 1U, 1U, 2U, 0U, 1U, kElems16k * 4U, 0.75F, 1ULL\n"
        "    );\n"
        "    if (status != 0U) { return 10; }\n"
        "    float st_end = 0.001F * static_cast<float>(4095U % 97U);\n"
        "    st_end = 0.75F * st_end + (0.1F + 0.0005F * static_cast<float>(4095U % 53U));\n"
        "    st_end = 0.75F * st_end + (0.2F + 0.0005F * static_cast<float>(4095U % 53U));\n"
        "    if (std::fabs(pool16[4095] - st_end) > 1e-4F || std::isnan(tout16[kElems16k + 4095U])) { return 11; }\n\n"
        "    // (B) Valid-to-invalid transition over REUSED FINITE output buffer (>16 KiB -> kErrPayloadTooLarge = 2).\n"
        "    constexpr uint32_t kElemsOver = 4104U;\n"
        "    std::vector<float> pool_over(kElemsOver, 3.25F);\n"
        "    std::vector<float> tin_over(kElemsOver, 1.0F);\n"
        "    std::vector<float> tout_over(kElemsOver, 12.5F);  // Reused finite output buffer (NOT NaN!)\n"
        "    status = run_all_blocks(\n"
        "        1U, reinterpret_cast<uint8_t*>(pool_over.data()), tin_over.data(), tout_over.data(),\n"
        "        nullptr, nullptr, sid16, acc16, cm16, status_lanes.data(),\n"
        "        kElemsOver * 4ULL, kElemsOver * 4ULL, pool_over.size() * 4ULL, 0ULL, 1U, 1U, 1U, 0U, 1U, kElemsOver * 4U, 0.75F, 2ULL\n"
        "    );\n"
        "    if (status != kErrPayloadTooLarge || tout_over[0] != 12.5F || pool_over[0] != 3.25F) { return 12; }\n\n"
        "    // (C) Valid-to-invalid transition over REUSED FINITE outputs: duplicate positive slot_ids, OOB slot (zero partial commit!), OOB conv.\n"
        "    std::vector<float> pool_dup(4U * 8U, 5.5F);\n"
        "    std::vector<float> tin_dup(2U * 8U, 2.0F);\n"
        "    std::vector<float> tout_dup(2U * 8U, 0.0F);\n"
        "    int32_t ok_sids[2] = {0, 1};\n"
        "    uint32_t dup_acc[2] = {1U, 1U};\n"
        "    uint32_t dup_cm[2] = {1U, 1U};\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(pool_dup.data()), tin_dup.data(), tout_dup.data(),\n"
        "        nullptr, nullptr, ok_sids, dup_acc, dup_cm, status_lanes.data(),\n"
        "        32ULL, 32ULL, pool_dup.size() * 4ULL, 0ULL, 2U, 1U, 1U, 0U, 1U, 32U, 0.8F, 3ULL\n"
        "    );\n"
        "    if (status != 0U || !std::isfinite(tout_dup[0])) { return 130; }\n"
        "    const float saved_finite_out = tout_dup[0];\n"
        "    const float saved_slot0 = pool_dup[0];\n"
        "    const float saved_slot1 = pool_dup[8];\n"
        "    int32_t dup_sids[2] = {1, 1};\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(pool_dup.data()), tin_dup.data(), tout_dup.data(),\n"
        "        nullptr, nullptr, dup_sids, dup_acc, dup_cm, status_lanes.data(),\n"
        "        32ULL, 32ULL, pool_dup.size() * 4ULL, 0ULL, 2U, 1U, 1U, 0U, 1U, 32U, 0.8F, 4ULL\n"
        "    );\n"
        "    if (status != kErrDuplicateSlot || tout_dup[0] != saved_finite_out || pool_dup[8] != saved_slot1) { return 13; }\n"
        "    int32_t oob_sids[2] = {9, 0};\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(pool_dup.data()), tin_dup.data(), tout_dup.data(),\n"
        "        nullptr, nullptr, oob_sids, dup_acc, dup_cm, status_lanes.data(),\n"
        "        32ULL, 32ULL, pool_dup.size() * 4ULL, 0ULL, 2U, 1U, 1U, 0U, 1U, 32U, 0.8F, 5ULL\n"
        "    );\n"
        "    // Shadow write-set batch guard: req0 OOB MUST prevent req1 (slot 0) from partially committing!\n"
        "    if (status != kErrSlotOutOfBounds || pool_dup[0] != saved_slot0) { return 14; }\n"
        "    std::vector<float> tiny_conv(8U, 0.0F);\n"
        "    int32_t slot1_only[1] = {1};\n"
        "    status = run_all_blocks(\n"
        "        1U, reinterpret_cast<uint8_t*>(pool_dup.data()), tin_dup.data(), tout_dup.data(),\n"
        "        nullptr, tiny_conv.data(), slot1_only, dup_acc, dup_cm, status_lanes.data(),\n"
        "        32ULL, 32ULL, pool_dup.size() * 4ULL, 32ULL, 1U, 1U, 1U, 1U, 1U, 32U, 0.8F, 6ULL\n"
        "    );\n"
        "    if (status != kErrConvOutOfBounds) { return 15; }\n\n"
        "    // (D) P0-6 exact split-vs-batched chunking invariance with distinct sibling value heads (owner=2, sibling=4 then 0, 0).\n"
        "    constexpr uint32_t kC_Elems = 8U, kC_Heads = 2U;\n"
        "    std::vector<float> b_pool(1U * kC_Heads * kC_Elems, 0.0F);\n"
        "    std::vector<float> b_conv(1U * kC_Heads * 1U * kC_Elems, 0.0F);\n"
        "    std::vector<float> b_tin(1U * kC_Heads * 2U * kC_Elems, 0.0F);\n"
        "    for (uint32_t i = 0U; i < kC_Elems; ++i) {\n"
        "        b_tin[(0U * 2U + 0U) * kC_Elems + i] = 2.0F;  // head 0 cand 0\n"
        "        b_tin[(0U * 2U + 1U) * kC_Elems + i] = 0.0F;  // head 0 cand 1\n"
        "        b_tin[(1U * 2U + 0U) * kC_Elems + i] = 4.0F;  // head 1 cand 0\n"
        "        b_tin[(1U * 2U + 1U) * kC_Elems + i] = 0.0F;  // head 1 cand 1\n"
        "    }\n"
        "    std::vector<float> b_tout(b_tin.size(), NAN);\n"
        "    int32_t c_sid[1] = {0};\n"
        "    uint32_t c_acc2[1] = {2U}, c_acc1[1] = {1U}, c_acc0[1] = {0U}, c_cm1[1] = {1U};\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(b_pool.data()), b_tin.data(), b_tout.data(),\n"
        "        nullptr, b_conv.data(), c_sid, c_acc2, c_cm1, status_lanes.data(),\n"
        "        kC_Heads * kC_Elems * 4ULL, kC_Elems * 4ULL, b_pool.size() * 4ULL, b_conv.size() * 4ULL,\n"
        "        1U, kC_Heads, 2U, 1U, 2U, kC_Elems * 4U, 0.5F, 7ULL\n"
        "    );\n"
        "    if (status != 0U) { return 16; }\n"
        "    std::vector<float> s_pool(1U * kC_Heads * kC_Elems, 0.0F);\n"
        "    std::vector<float> s_conv(1U * kC_Heads * 1U * kC_Elems, 0.0F);\n"
        "    // Split step 1: accept_len=1 with rejected 2nd candidate [99, -99]\n"
        "    std::vector<float> s_tin1(1U * kC_Heads * 2U * kC_Elems, 0.0F);\n"
        "    for (uint32_t i = 0U; i < kC_Elems; ++i) {\n"
        "        s_tin1[(0U * 2U + 0U) * kC_Elems + i] = 2.0F;\n"
        "        s_tin1[(0U * 2U + 1U) * kC_Elems + i] = 99.0F;\n"
        "        s_tin1[(1U * 2U + 0U) * kC_Elems + i] = 4.0F;\n"
        "        s_tin1[(1U * 2U + 1U) * kC_Elems + i] = -99.0F;\n"
        "    }\n"
        "    std::vector<float> s_tout1(s_tin1.size(), NAN);\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(s_pool.data()), s_tin1.data(), s_tout1.data(),\n"
        "        nullptr, s_conv.data(), c_sid, c_acc1, c_cm1, status_lanes.data(),\n"
        "        kC_Heads * kC_Elems * 4ULL, kC_Elems * 4ULL, s_pool.size() * 4ULL, s_conv.size() * 4ULL,\n"
        "        1U, kC_Heads, 2U, 1U, 2U, kC_Elems * 4U, 0.5F, 8ULL\n"
        "    );\n"
        "    if (status != 0U) { return 161; }\n"
        "    // Intervening rollback (accept_len=0) MUST NOT alter s_pool or s_conv.\n"
        "    std::vector<float> rb_tin(1U * kC_Heads * 1U * kC_Elems, 7.0F);\n"
        "    std::vector<float> rb_tout(rb_tin.size(), NAN);\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(s_pool.data()), rb_tin.data(), rb_tout.data(),\n"
        "        nullptr, s_conv.data(), c_sid, c_acc0, c_cm1, status_lanes.data(),\n"
        "        kC_Heads * kC_Elems * 4ULL, kC_Elems * 4ULL, s_pool.size() * 4ULL, s_conv.size() * 4ULL,\n"
        "        1U, kC_Heads, 1U, 1U, 2U, kC_Elems * 4U, 0.5F, 9ULL\n"
        "    );\n"
        "    if (status != 0U) { return 162; }\n"
        "    // Split step 2: cand2 = [0, 0] with accept_len=1.\n"
        "    std::vector<float> s_tin2(1U * kC_Heads * 1U * kC_Elems, 0.0F);\n"
        "    std::vector<float> s_tout2(s_tin2.size(), NAN);\n"
        "    status = run_all_blocks(\n"
        "        2U, reinterpret_cast<uint8_t*>(s_pool.data()), s_tin2.data(), s_tout2.data(),\n"
        "        nullptr, s_conv.data(), c_sid, c_acc1, c_cm1, status_lanes.data(),\n"
        "        kC_Heads * kC_Elems * 4ULL, kC_Elems * 4ULL, s_pool.size() * 4ULL, s_conv.size() * 4ULL,\n"
        "        1U, kC_Heads, 1U, 1U, 2U, kC_Elems * 4U, 0.5F, 10ULL\n"
        "    );\n"
        "    if (status != 0U) { return 17; }\n"
        "    for (size_t i = 0; i < b_pool.size(); ++i) {\n"
        "        if (std::fabs(b_pool[i] - s_pool[i]) > 1e-6F) { return 18; }\n"
        "    }\n"
        "    for (size_t i = 0; i < b_conv.size(); ++i) {\n"
        "        if (std::fabs(b_conv[i] - s_conv[i]) > 1e-6F) { return 19; }\n"
        "    }\n"
        "    // Sibling head (head 1) MUST be 4.0 (NOT 3.0) and owner head (head 0) MUST be 2.0.\n"
        "    if (std::fabs(s_pool[0] - 2.0F) > 1e-6F || std::fabs(s_pool[kC_Elems] - 4.0F) > 1e-6F) { return 20; }\n\n"
        "    // (E) Two consecutive invocations across rollback(0), partial(1), full(3) with per-value-head conv_w=2.\n"
        "    constexpr uint32_t kSlots = 6U, kReqs = 3U, kHeads = 4U, kGqa = 2U, kCands = 3U, kCw = 2U, kElems = 8U;\n"
        "    std::vector<float> pool(kSlots * kHeads * kElems, 0.0F);\n"
        "    for (uint32_t s = 0U; s < kSlots; ++s)\n"
        "        for (uint32_t h = 0U; h < kHeads; ++h)\n"
        "            for (uint32_t i = 0U; i < kElems; ++i)\n"
        "                pool[(s * kHeads + h) * kElems + i] = static_cast<float>(s * 10U + h) + 0.1F * static_cast<float>(i);\n"
        "    std::vector<float> conv(kSlots * kHeads * kCw * kElems, 0.0F);\n"
        "    for (uint32_t s = 0U; s < kSlots; ++s)\n"
        "        for (uint32_t h = 0U; h < kHeads; ++h)\n"
        "            for (uint32_t t = 0U; t < kCw; ++t)\n"
        "                for (uint32_t i = 0U; i < kElems; ++i)\n"
        "                    conv[((s * kHeads + h) * kCw + t) * kElems + i] = 0.05F * static_cast<float>((h + 1U) * (t + 1U)) + 0.01F * static_cast<float>(s);\n"
        "    std::vector<float> tin1(kReqs * kHeads * kCands * kElems, 0.0F);\n"
        "    std::vector<float> tin2(kReqs * kHeads * kCands * kElems, 0.0F);\n"
        "    for (uint32_t r = 0U; r < kReqs; ++r)\n"
        "        for (uint32_t h = 0U; h < kHeads; ++h)\n"
        "            for (uint32_t c = 0U; c < kCands; ++c)\n"
        "                for (uint32_t i = 0U; i < kElems; ++i) {\n"
        "                    const uint32_t off = (((r * kHeads + h) * kCands + c) * kElems + i);\n"
        "                    tin1[off] = 0.2F * static_cast<float>(r + 1U) + 0.1F * static_cast<float>(c + 1U) + 0.01F * static_cast<float>(h + i);\n"
        "                    tin2[off] = -0.15F * static_cast<float>(r + 1U) + 0.07F * static_cast<float>(c + 1U) + 0.02F * static_cast<float>(h + i);\n"
        "                }\n"
        "    std::vector<float> tout(tin1.size(), NAN), cstates(tin1.size(), NAN);\n"
        "    int32_t sids[3] = {1, 3, 4};\n"
        "    uint32_t acc1[3] = {0U, 1U, 3U};\n"
        "    uint32_t acc2[3] = {1U, 2U, 0U};\n"
        "    uint32_t cm[3] = {1U, 1U, 1U};\n"
        "    status = run_all_blocks(\n"
        "        4U, reinterpret_cast<uint8_t*>(pool.data()), tin1.data(), tout.data(),\n"
        "        reinterpret_cast<uint8_t*>(cstates.data()), conv.data(), sids, acc1, cm, status_lanes.data(),\n"
        "        kHeads * kElems * 4ULL, kElems * 4ULL, pool.size() * 4ULL, conv.size() * 4ULL,\n"
        "        kReqs, kHeads, kCands, kCw, kGqa, kElems * 4U, 0.8F, 11ULL\n"
        "    );\n"
        "    if (status != 0U) { return 21; }\n"
        "    status = run_all_blocks(\n"
        "        4U, reinterpret_cast<uint8_t*>(pool.data()), tin2.data(), tout.data(),\n"
        "        reinterpret_cast<uint8_t*>(cstates.data()), conv.data(), sids, acc2, cm, status_lanes.data(),\n"
        "        kHeads * kElems * 4ULL, kElems * 4ULL, pool.size() * 4ULL, conv.size() * 4ULL,\n"
        "        kReqs, kHeads, kCands, kCw, kGqa, kElems * 4U, 0.8F, 12ULL\n"
        "    );\n"
        "    if (status != 0U) { return 22; }\n"
        "    std::printf(\"{\\\"pool\\\":[ \");\n"
        "    for (size_t i = 0; i < pool.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(pool[i]));\n"
        "    std::printf(\"],\\\"conv\\\":[ \");\n"
        "    for (size_t i = 0; i < conv.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(conv[i]));\n"
        "    std::printf(\"],\\\"tout\\\":[ \");\n"
        "    for (size_t i = 0; i < tout.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(tout[i]));\n"
        "    std::printf(\"]}\\n\");\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    rec_exe = tmp_path / "rec_host_parity"
    rec_comp = run_owned(
        ProcessSpec(
            (
                compiler,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DMINDIE_HOST_CPP20_SIM",
                "-I",
                str(inc_dir),
                str(rec_driver),
                "-o",
                str(rec_exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert rec_comp.exit_code == 0, rec_comp.stderr.decode()
    rec_run = run_owned(ProcessSpec((str(rec_exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert rec_run.exit_code == 0, f"rc={rec_run.exit_code} stderr={rec_run.stderr.decode()}"
    cpp_out = json.loads(rec_run.stdout.decode("utf-8"))

    # Verify host C++20 2-invocation output matches verify_ref.py bit-closely on BOTH state AND per-head conv_state!
    rec_ref_path = motifs[MotifKind.STATEFUL_RECURRENCE].with_name("verify_ref.py")
    spec = importlib.util.spec_from_file_location("host_rec_ref_check", rec_ref_path)
    assert spec is not None and spec.loader is not None
    rec_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec_ref)

    num_slots, num_heads, gqa_ratio, num_cands, conv_w, elems = 6, 4, 2, 3, 2, 8
    init_pool = [
        [[float(s * 10 + h) + 0.1 * i for i in range(elems)] for h in range(num_heads)]
        for s in range(num_slots)
    ]
    conv_hist = [
        [[[0.05 * (h + 1) * (t + 1) + 0.01 * s for _ in range(elems)] for t in range(conv_w)] for h in range(num_heads)]
        for s in range(num_slots)
    ]
    tin1 = [
        [[[0.2 * (r + 1) + 0.1 * (c + 1) + 0.01 * (h + i) for i in range(elems)] for c in range(num_cands)] for h in range(num_heads)]
        for r in range(3)
    ]
    tin2 = [
        [[[-0.15 * (r + 1) + 0.07 * (c + 1) + 0.02 * (h + i) for i in range(elems)] for c in range(num_cands)] for h in range(num_heads)]
        for r in range(3)
    ]
    p1, _t1, _c1, cv1 = rec_ref.reference_stateful_recurrence(
        init_pool, tin1, [1, 3, 4], conv_history=conv_hist, accept_lens=[0, 1, 3], gqa_ratio=gqa_ratio, decay_scale=0.8
    )
    p2, t2, _c2, cv2 = rec_ref.reference_stateful_recurrence(
        p1, tin2, [1, 3, 4], conv_history=cv1, accept_lens=[1, 2, 0], gqa_ratio=gqa_ratio, decay_scale=0.8
    )
    assert cv2 is not None
    flat_p2 = [v for slot in p2 for head in slot for v in head]
    flat_cv2 = [v for slot in cv2 for head in slot for tap in head for v in tap]
    flat_t2 = [v for req in t2 for head in req for cand in head for v in cand]
    assert max(abs(a - b) for a, b in zip(cpp_out["pool"], flat_p2, strict=True)) < 1e-4
    assert max(abs(a - b) for a, b in zip(cpp_out["conv"], flat_cv2, strict=True)) < 1e-5
    assert max(abs(a - b) for a, b in zip(cpp_out["tout"], flat_t2, strict=True)) < 1e-4

    # 3. Host C++20 verification of ABI v2 paged_gather_attn: reused finite errors, dual-core OR status,
    #    dynamic tail clearing (long -> short -> empty -> long), and split overflow!
    paged_driver = tmp_path / "paged_host_bounds.cpp"
    paged_driver.write_text(
        f'#include "{motifs[MotifKind.PAGED_GATHER_ATTN]}"\n'
        "#include <cmath>\n"
        "#include <vector>\n"
        "static uint32_t reduce_lanes(const std::vector<uint32_t>& lanes, uint32_t n) {\n"
        "    uint32_t mask = 0U;\n"
        "    for (uint32_t i = 0U; i < n; ++i) { mask |= lanes[i * kStatusLaneStrideU32]; }\n"
        "    return mask;\n"
        "}\n"
        "int main() {\n"
        "    constexpr uint32_t kD = 8U, kPs = 2U, kPages = 2U, kMaxRows = 2U, kMaxSplits = 2U;\n"
        "    constexpr uint32_t kPlane = kPs * kD * 4U;\n"
        "    constexpr uint32_t kPayload = 2U * kPlane;\n"
        "    std::vector<float> q(kMaxRows * kD, 0.25F);\n"
        "    std::vector<float> kv_f(kPages * 2U * kPs * kD, 0.5F);\n"
        "    std::vector<float> scales(kPages * 2U, 1.0F);\n"
        "    int32_t ok_ptable[2] = {1, 0};\n"
        "    uint64_t dyn_hdr[6] = {1ULL, 2ULL, 1ULL, 1ULL, 1ULL, 0ULL};\n"
        "    int32_t tmeta[10] = {1, 2, 0, 0, 1,  1, 2, 0, 0, 1};\n"
        "    std::vector<uint32_t> tout(kMaxRows * kMaxSplits * kTilingSlotStrideU32, 0xDEADBEEFU);\n"
        "    std::vector<float> out_o(kMaxRows * kD, NAN);\n"
        "    float out_lse[2] = {NAN, NAN};\n"
        "    std::vector<uint32_t> status_lanes(2U * kStatusLaneStrideU32, 0U);\n"
        "    auto run2 = [&](int32_t* pt, int32_t* tm, uint64_t scale_bytes, uint32_t payload, uint64_t stride, uint64_t kv_bytes) -> uint32_t {\n"
        "        std::fill(status_lanes.begin(), status_lanes.end(), 0U);\n"
        "        g_host_blk_num = 2U;\n"
        "        for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "            g_host_blk_idx = b;\n"
        "            paged_gather_attn_kernel(\n"
        "                q.data(), reinterpret_cast<uint8_t*>(kv_f.data()), scales.data(), pt, dyn_hdr, tm, tout.data(),\n"
        "                out_o.data(), out_lse, nullptr, status_lanes.data(),\n"
        "                stride, kv_bytes, scale_bytes, 2U, 0U, kMaxRows, kMaxSplits, 1U, kPs, payload, kPlane, 2U, 1U, 0U, kD, 0.35F, 1U\n"
        "            );\n"
        "        }\n"
        "        return reduce_lanes(status_lanes, 2U);\n"
        "    };\n"
        "    // First run a VALID query so out_o and out_lse hold real FINITE results.\n"
        "    uint32_t status = run2(ok_ptable, tmeta, scales.size() * 4ULL, kPayload, kPayload, kv_f.size() * 4ULL);\n"
        "    if (status != 0U || !std::isfinite(out_o[0]) || !std::isfinite(out_lse[0])) { return 20; }\n"
        "    // Valid split 0 is published on row 0; unused split slot 1 MUST be zeroed (not 0xDEADBEEF!).\n"
        "    if (tout[0U] != 1U || tout[kTilingSlotStrideU32 + 0U] != 0U) { return 201; }\n"
        "    const float saved_o = out_o[0];\n"
        "    const float saved_lse = out_lse[0];\n"
        "    // Reuse FINITE buffers with out-of-range positive page_id on row 0 AND split overflow on row 1 (dual-core OR!).\n"
        "    // R18: BOTH failed rows MUST invalidate their split slots (never leave valid metadata paired with stale output!).\n"
        "    int32_t bad_ptable[2] = {2, 0};\n"
        "    int32_t bad_tmeta[10] = {1, 2, 0, 0, 1,  1, 2, 0, 0, 5};\n"
        "    dyn_hdr[0] = 2ULL;\n"
        "    status = run2(bad_ptable, bad_tmeta, scales.size() * 4ULL, kPayload, kPayload, kv_f.size() * 4ULL);\n"
        "    if (status != (kErrInvalidPageId | kErrSplitOverflow) || out_o[0] != saved_o || out_lse[0] != saved_lse) { return 21; }\n"
        "    if (tout[0U] != 0U || tout[kMaxSplits * kTilingSlotStrideU32] != 0U) { return 211; }\n"
        "    // Reuse FINITE buffers with undersized scale allocation -> status reports kErrScaleOutOfBounds (8) & invalidates row.\n"
        "    dyn_hdr[0] = 3ULL;\n"
        "    status = run2(ok_ptable, tmeta, 8ULL, kPayload, kPayload, kv_f.size() * 4ULL);\n"
        "    if (status != kErrScaleOutOfBounds || out_o[0] != saved_o || out_lse[0] != saved_lse || tout[0U] != 0U) { return 22; }\n"
        "    // Run a clean step so split slots become valid again, then trigger init_err (>32 KiB page) -> MUST invalidate ALL rows!\n"
        "    dyn_hdr[0] = 4ULL;\n"
        "    if (run2(ok_ptable, tmeta, scales.size() * 4ULL, kPayload, kPayload, kv_f.size() * 4ULL) != 0U || tout[0U] != 1U) { return 225; }\n"
        "    dyn_hdr[0] = 5ULL;\n"
        "    status = run2(ok_ptable, tmeta, scales.size() * 4ULL, 32800U, 32800ULL, 65600ULL);\n"
        "    if ((status & kErrPageTooLarge) == 0U || out_o[0] != saved_o || out_lse[0] != saved_lse) { return 23; }\n"
        "    if (tout[0U] != 0U || tout[kMaxSplits * kTilingSlotStrideU32] != 0U) { return 231; }\n"
        "    // Dynamic long(2) -> short(1) -> empty(0): inactive tail rows MUST be cleared every step!\n"
        "    dyn_hdr[0] = 6ULL; dyn_hdr[1] = 1ULL;\n"
        "    status = run2(ok_ptable, tmeta, scales.size() * 4ULL, kPayload, kPayload, kv_f.size() * 4ULL);\n"
        "    if (status != 0U || out_o[kD] != 0.0F || out_lse[1] > -1e30F) { return 24; }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    paged_exe = tmp_path / "paged_host_bounds"
    paged_comp = run_owned(
        ProcessSpec(
            (
                compiler,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DMINDIE_HOST_CPP20_SIM",
                "-I",
                str(inc_dir),
                str(paged_driver),
                "-o",
                str(paged_exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert paged_comp.exit_code == 0, paged_comp.stderr.decode()
    paged_run = run_owned(ProcessSpec((str(paged_exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert paged_run.exit_code == 0, f"rc={paged_run.exit_code}"

    # 4. P1-8: Scalar mix_1c2v_gemm_epilogue starter MUST reject EVERY hardware 5-pipe ablation macro at compile time,
    #    while normal (all drop macros = 0) produces fresh workspace & valid AIC output cleanly.
    for drop_macro in (
        "-DMINDIE_DROP_PIPE_MTE2=1",
        "-DMINDIE_DROP_PIPE_CUBE=1",
        "-DMINDIE_DROP_PIPE_FIXPIPE=1",
        "-DMINDIE_DROP_PIPE_VEC=1",
        "-DMINDIE_DROP_PIPE_MTE3=1",
    ):
        for role_flag in ("-D__DAV_C310_CUBE__", "-D__DAV_C310_VEC__"):
            reject_obj = tmp_path / f"mix_reject_{drop_macro[2:].replace('=', '_')}_{role_flag[2:]}.o"
            mrej = run_owned(
                ProcessSpec(
                    (
                        compiler,
                        "-x",
                        "c++",
                        "-std=c++20",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        role_flag,
                        "-D__DAV_C310__",
                        drop_macro,
                        "-I",
                        str(inc_dir),
                        "-c",
                        str(motifs[MotifKind.MIX_1C2V_GEMM_EPILOGUE]),
                        "-o",
                        str(reject_obj),
                    ),
                    Deadline.from_timeout(30),
                    cwd=tmp_path,
                )
            )
            assert mrej.exit_code != 0, f"mix_1c2v should have rejected {drop_macro} under {role_flag}"
            assert b"does not support hardware 5-pipe ablation attribution" in mrej.stderr

    mix_driver = tmp_path / "mix_scalar_ok.cpp"
    mix_driver.write_text(
        f'#include "{motifs[MotifKind.MIX_1C2V_GEMM_EPILOGUE]}"\n'
        "#include <cmath>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    std::vector<uint8_t> lhs(8U * 32U, 1U), rhs(8U * 32U, 1U);\n"
        "    std::vector<float> sa(8U, 1.0F), sb(8U, 1.0F), ws(2U * 64U, -77.0F), out(64U, 0.0F);\n"
        "    g_host_blk_idx = 0U; g_host_blk_num = 1U;\n"
        "    mix_1c2v_gemm_epilogue_kernel(\n"
        "        lhs.data(), rhs.data(), sa.data(), sb.data(), nullptr, ws.data(), out.data(), nullptr,\n"
        "        lhs.size(), rhs.size(), 8U, 8U, 32U, 8U, 8U, 0U\n"
        "    );\n"
        "    if (std::fabs(ws[0] - 32.0F) > 1e-4F) { return 31; }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    mix_exe = mix_driver.with_suffix("")
    mcomp = run_owned(
        ProcessSpec(
            (
                compiler,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-D__DAV_C310_CUBE__",
                "-D__DAV_C310__",
                "-DMINDIE_HOST_CPP20_SIM",
                "-DMINDIE_DROP_PIPE_CUBE=0",
                "-DMINDIE_DROP_PIPE_FIXPIPE=0",
                "-I",
                str(inc_dir),
                str(mix_driver),
                "-o",
                str(mix_exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert mcomp.exit_code == 0, mcomp.stderr.decode()
    mrun = run_owned(ProcessSpec((str(mix_exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert mrun.exit_code == 0, f"mix scalar execution failed rc={mrun.exit_code}"


def _write_motif_host_headers(inc_dir: Path) -> None:
    (inc_dir / "c_api").mkdir(parents=True, exist_ok=True)
    (inc_dir / "c_api" / "asc_simd.h").write_text(
        "#pragma once\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#include <cstring>\n"
        "#define __global__\n"
        "#define __aicore__\n"
        "#define __gm__\n"
        "#define __ubuf__\n"
        "#define __cbuf__\n"
        "#define __simd_vf__\n"
        "#define KERNEL_TYPE_AIV_ONLY 0\n"
        "#define KERNEL_TYPE_MIX_AIC_1_2 1\n"
        "#define KERNEL_TASK_TYPE_DEFAULT(x) (void)(x)\n"
        "enum pipe_t { PIPE_ALL = 0, PIPE_S, PIPE_V, PIPE_M, PIPE_MTE2, PIPE_MTE3, PIPE_FIX };\n"
        "enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1 };\n"
        "enum cache_scope_t { ENTIRE_DATA_CACHE = 0 };\n"
        "enum cache_mode_t { CACHELINE_OUT = 0 };\n"
        "inline uint32_t g_host_blk_idx = 0U;\n"
        "inline uint32_t g_host_blk_num = 1U;\n"
        "inline uint32_t g_host_subblock_id = 0U;\n"
        "alignas(64) inline uint8_t g_host_ub_mem[256U * 1024U] = {};\n"
        "inline uint8_t* mindie_host_ub_base() { return g_host_ub_mem; }\n"
        "inline uint32_t get_block_idx() { return g_host_blk_idx; }\n"
        "inline uint32_t get_block_num() { return g_host_blk_num; }\n"
        "inline uint32_t get_subblockid() { return g_host_subblock_id; }\n"
        "inline uint64_t get_sys_cnt() { return 1ULL; }\n"
        "inline void pipe_barrier(pipe_t) {}\n"
        "inline void asc_sync_pipe(pipe_t) {}\n"
        "inline void asc_sync_notify(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_wait(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_block_arrive(pipe_t, int64_t) {}\n"
        "inline void asc_sync_block_wait(pipe_t, int64_t) {}\n"
        "inline void dcci(void*, cache_scope_t, cache_mode_t) {}\n"
        "inline void asc_copy_gm2ub(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm_align(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n",
        encoding="utf-8",
    )


def test_r17_generated_status_verification_rejects_failing_lane_zeroed_buffer_and_scalar_reader(
    tmp_path: Path,
) -> None:
    """R17 + R2-06: Strict device-buffer vs host-reference separation, descriptor-bound block_dim, and zero understated lanes."""
    import importlib.util

    def _load(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    class _DevStatusBuf:
        def __init__(self, words: list[int], ptr: int) -> None:
            self.words = list(words)
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return len(self.words)

        def cpu(self):
            return self

        def reshape(self, *_shape):
            return self

        def tolist(self) -> list[int]:
            return list(self.words)

        def zero_(self) -> None:
            for i in range(len(self.words)):
                self.words[i] = 0

    paged_dir = tmp_path / "r17_paged"
    rec_dir = tmp_path / "r17_rec"
    generate_motif_project(MotifKind.PAGED_GATHER_ATTN, paged_dir, sku="A5")
    generate_motif_project(MotifKind.STATEFUL_RECURRENCE, rec_dir, sku="A5")
    paged_ref = _load(paged_dir / "verify_ref.py", "r17_paged_ref")
    rec_ref = _load(rec_dir / "verify_ref.py", "r17_rec_ref")

    for mod in (paged_ref, rec_ref):
        stride = mod.STATUS_LANE_STRIDE_U32
        dev_zero = _DevStatusBuf([0] * (2 * stride), ptr=0x9000)

        # 1. Omitting active_lanes or expected_epoch MUST raise TypeError (zero silent defaults!).
        with pytest.raises(TypeError):
            mod.reduce_status_lanes_or(dev_zero)
        with pytest.raises(TypeError):
            mod.reduce_status_lanes_or(dev_zero, active_lanes=2)
        with pytest.raises(TypeError):
            mod.check_post_replay_status(dev_zero, active_lanes=2, expected_epoch=1)

        # 2. R2-06: Plain host Sequence MUST be rejected by production device-status verifiers (use reduce_host_status_reference instead!).
        host_zero = [0] * (2 * stride)
        assert mod.reduce_host_status_reference(host_zero, active_lanes=2, expected_epoch=3) == mod.ERR_EPOCH_MISMATCH
        with pytest.raises(TypeError, match="device buffer"):
            mod.reduce_status_lanes_or(host_zero, active_lanes=2, expected_epoch=3)
        with pytest.raises(TypeError, match="device buffer"):
            mod.verify_device_status_buffer(
                host_zero,
                active_lanes=2,
                expected_epoch=3,
                expected_ptr=0x9000,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
        with pytest.raises(TypeError, match="device buffer"):
            mod.check_post_replay_status(
                host_zero,
                active_lanes=2,
                expected_epoch=3,
                expected_ptr=0x9000,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )

        # 3. Zeroed unwritten device buffer MUST fail with ERR_EPOCH_MISMATCH!
        assert mod.reduce_status_lanes_or(dev_zero, active_lanes=2, expected_epoch=3) == mod.ERR_EPOCH_MISMATCH

        # 4. Lane 0 OK + Lane 1 FAIL MUST be caught by device verifier, host reference, AND custom raw-slot read_status!
        lane0_ok_lane1_err = [0] * (2 * stride)
        lane0_ok_lane1_err[0], lane0_ok_lane1_err[2], lane0_ok_lane1_err[4], lane0_ok_lane1_err[5] = 0, 5, 0, 1
        lane0_ok_lane1_err[stride + 0], lane0_ok_lane1_err[stride + 2], lane0_ok_lane1_err[stride + 4], lane0_ok_lane1_err[stride + 5] = (
            mod.ERR_INVALID_ARGS, 5, 1, 1,
        )
        dev_fail = _DevStatusBuf(lane0_ok_lane1_err, ptr=0x9100)
        assert mod.reduce_host_status_reference(lane0_ok_lane1_err, active_lanes=2, expected_epoch=5) == mod.ERR_INVALID_ARGS
        assert mod.reduce_status_lanes_or(dev_fail, active_lanes=2, expected_epoch=5) == mod.ERR_INVALID_ARGS
        with pytest.raises(RuntimeError, match="ERR_INVALID_ARGS"):
            mod.verify_device_status_buffer(
                dev_fail,
                active_lanes=2,
                expected_epoch=5,
                expected_ptr=0x9100,
                expected_addr_gen=1,
                actual_addr_gen=1,
                read_status=lambda b: b.tolist(),
            )
        # Wrong expected_ptr MUST raise RuntimeError (pointer aliasing/swap detection!).
        with pytest.raises(RuntimeError, match="pointer mismatch"):
            mod.verify_device_status_buffer(
                dev_fail,
                active_lanes=2,
                expected_epoch=5,
                expected_ptr=0x9999,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )

        # 5. R2-06: Understating active_lanes=1 against a 2-lane buffer MUST raise ValueError (cannot hide failing lane 1!).
        with pytest.raises(ValueError, match="exceeds active_lanes=1"):
            mod.reduce_host_status_reference(lane0_ok_lane1_err, active_lanes=1, expected_epoch=5)
        with pytest.raises(ValueError, match="exceeds active_lanes=1"):
            mod.reduce_status_lanes_or(dev_fail, active_lanes=1, expected_epoch=5)

        # 6. Scalar int return from read_status MUST raise TypeError (cannot bypass lane/epoch reduction!).
        with pytest.raises(TypeError, match="raw per-lane uint32 slot sequence"):
            mod.reduce_status_lanes_or(dev_fail, active_lanes=2, expected_epoch=5, read_status=lambda _b: 0)

    # 7. Descriptor-derived active_lanes on launch_checked catches lane 1 failure WITHOUT explicit active_lanes!
    status_dev = _DevStatusBuf([0] * (2 * paged_ref.STATUS_LANE_STRIDE_U32), ptr=0x9200)

    def _lane1_fail_kernel(**_kw: object) -> None:
        status_dev.words[0], status_dev.words[2], status_dev.words[4], status_dev.words[5] = 0, 12, 0, 1
        s = paged_ref.STATUS_LANE_STRIDE_U32
        status_dev.words[s + 0], status_dev.words[s + 2], status_dev.words[s + 4], status_dev.words[s + 5] = (
            paged_ref.ERR_INVALID_PAGE_ID, 12, 1, 1,
        )

    _lane1_fail_kernel.block_dim = 2  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="ERR_INVALID_PAGE_ID"):
        paged_ref.launch_checked(
            _lane1_fail_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 2},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=lambda _s: None,
        )

    # 8. R2-06: Passing plain host list as status_out to launch_checked MUST raise TypeError!
    with pytest.raises(TypeError, match="device buffer"):
        paged_ref.launch_checked(
            _lane1_fail_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=[0] * (2 * paged_ref.STATUS_LANE_STRIDE_U32),
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 2},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=lambda _s: None,
        )

    # 9. R2-06: Bare callable without bound block_dim MUST raise ValueError EVEN IF caller passes active_lanes=2!
    def _bare_kernel(**_kw: object) -> None:
        pass

    with pytest.raises(ValueError, match="bound launch descriptor"):
        paged_ref.launch_checked(
            _bare_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 2},
            active_lanes=2,
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=lambda _s: None,
        )

    # 10. R2-06: Understating block_dim=1 against 2-lane status_dev MUST raise ValueError!
    def _understated_kernel(**_kw: object) -> None:
        pass

    _understated_kernel.block_dim = 1  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="requires exact 8 words"):
        paged_ref.launch_checked(
            _understated_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 1},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=lambda _s: None,
        )

    # 11. Conflicting kernel.block_dim vs launch_kwargs['block_dim'] MUST raise ValueError!
    with pytest.raises(ValueError, match="disagrees with launch_kwargs lanes"):
        paged_ref.launch_checked(
            _lane1_fail_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "block_dim": 4, "status_lane_capacity": 2},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=lambda _s: None,
        )

    # 12. R2-27: Omitting wait_metadata_ready on paged_ref.launch_checked raises TypeError; None raises ValueError!
    with pytest.raises(TypeError):
        paged_ref.launch_checked(
            _lane1_fail_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 2},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
        )
    with pytest.raises(ValueError, match="wait_metadata_ready"):
        paged_ref.launch_checked(
            _lane1_fail_kernel,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1]],
            status_out=status_dev,
            launch_kwargs={"status_out_gm": 0x9200, "status_lane_capacity": 2},
            expected_epoch=12,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=12,
            wait_metadata_ready=None,
        )


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="requires host C++20 compiler",
)
def test_r18_paged_gather_invalidates_row_slots_on_late_split_and_init_errors_cpp20(tmp_path: Path) -> None:
    """R18: Invalid page on split 1 invalidates BOTH split 0 and split 1; init_err invalidates all owned rows."""
    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None
    inc_dir = tmp_path / "r18_inc"
    _write_motif_host_headers(inc_dir)
    paged_res = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, tmp_path / "r18_paged", sku="A5")

    driver = tmp_path / "r18_driver.cpp"
    driver.write_text(
        f'#include "{paged_res.kernel_source}"\n'
        "#include <vector>\n"
        "int main() {\n"
        "    constexpr uint32_t kD = 8U, kPs = 2U, kPages = 4U, kMaxRows = 2U, kMaxSplits = 2U;\n"
        "    constexpr uint32_t kPlane = kPs * kD * 4U;\n"
        "    constexpr uint32_t kPayload = 2U * kPlane;\n"
        "    std::vector<float> q(kMaxRows * kD, 0.25F), kv(kPages * 2U * kPs * kD, 0.5F), sc(kPages * 2U, 1.0F);\n"
        "    int32_t pt_ok[4] = {0, 1, 2, 3};\n"
        "    int32_t pt_bad_split1[4] = {0, 99, 2, 3};  // Row 0 split 0 valid (page 0), split 1 INVALID (page 99)!\n"
        "    uint64_t hdr[6] = {1ULL, 2ULL, 1ULL, 1ULL, 1ULL, 0ULL};\n"
        "    int32_t tm[10] = {1, 4, 0, 0, 2,  1, 4, 0, 0, 2};\n"
        "    std::vector<uint32_t> tout(kMaxRows * kMaxSplits * kTilingSlotStrideU32, 0xDEADBEEFU);\n"
        "    std::vector<float> out_o(kMaxRows * kD, 0.0F), out_lse(kMaxRows, 0.0F);\n"
        "    std::vector<uint32_t> st(2U * kStatusLaneStrideU32, 0U);\n"
        "    auto run = [&](int32_t* pt) -> uint32_t {\n"
        "        std::fill(st.begin(), st.end(), 0U);\n"
        "        g_host_blk_num = 2U;\n"
        "        for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "            g_host_blk_idx = b;\n"
        "            paged_gather_attn_kernel(\n"
        "                q.data(), reinterpret_cast<uint8_t*>(kv.data()), sc.data(), pt, hdr, tm, tout.data(),\n"
        "                out_o.data(), out_lse.data(), nullptr, st.data(),\n"
        "                kPayload, kv.size() * 4ULL, sc.size() * 4ULL, 2U, 0U, kMaxRows, kMaxSplits, 2U, kPs, kPayload, kPlane, 2U, 1U, 0U, kD, 0.35F, 0U\n"
        "            );\n"
        "        }\n"
        "        return st[0] | st[kStatusLaneStrideU32];\n"
        "    };\n"
        "    // 1. Valid step: row 0 splits 0 & 1 and row 1 splits 0 & 1 are ALL valid.\n"
        "    if (run(pt_ok) != 0U) { return 1; }\n"
        "    for (uint32_t s = 0U; s < 4U; ++s) { if (tout[s * kTilingSlotStrideU32] != 1U) { return 2; } }\n"
        "    // 2. Late invalid page on row 0 split 1 MUST invalidate BOTH split 0 and split 1 of row 0!\n"
        "    hdr[0] = 2ULL; hdr[4] = 2ULL;\n"
        "    if (run(pt_bad_split1) != kErrInvalidPageId) { return 3; }\n"
        "    if (tout[0 * kTilingSlotStrideU32] != 0U || tout[1 * kTilingSlotStrideU32] != 0U) { return 4; }\n"
        "    // Row 1 had valid inputs and remains valid for epoch 2.\n"
        "    if (tout[2 * kTilingSlotStrideU32] != 1U || tout[3 * kTilingSlotStrideU32] != 1U) { return 5; }\n"
        "    // 3. Init error (ready_event_seq == 0 -> kErrEpochMismatch) MUST invalidate ALL owned rows (including row 1)!\n"
        "    hdr[0] = 3ULL; hdr[4] = 0ULL;\n"
        "    if ((run(pt_ok) & kErrEpochMismatch) == 0U) { return 6; }\n"
        "    for (uint32_t s = 0U; s < 4U; ++s) { if (tout[s * kTilingSlotStrideU32] != 0U) { return 7; } }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "r18_exe"
    comp = run_owned(
        ProcessSpec(
            (compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DMINDIE_HOST_CPP20_SIM", "-I", str(inc_dir), str(driver), "-o", str(exe)),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode()
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert run.exit_code == 0, f"R18 failed rc={run.exit_code}"


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="requires host C++20 compiler",
)
def test_r19_stateful_recurrence_rejects_invalid_accept_len_zero_partial_commit_cpp20(tmp_path: Path) -> None:
    """R19: Invalid accept_len (accept_lens=[1, 3] or [1, -1] with num_candidates=2) aborts entire batch with ZERO partial commit."""
    import importlib.util

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None
    inc_dir = tmp_path / "r19_inc"
    _write_motif_host_headers(inc_dir)
    rec_dir = tmp_path / "r19_rec"
    rec_res = generate_motif_project(MotifKind.STATEFUL_RECURRENCE, rec_dir, sku="A5")

    # 1. Python reference rejects [1, 3] and [1, -1] without clamping or mutating live state!
    spec = importlib.util.spec_from_file_location("r19_rec_ref", rec_dir / "verify_ref.py")
    assert spec is not None and spec.loader is not None
    rec_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec_ref)
    pool = [[[1.0] * 8], [[2.0] * 8]]
    tin = [[[[3.0] * 8, [4.0] * 8]], [[[5.0] * 8, [6.0] * 8]]]
    for bad_acc in ([1, 3], [1, -1]):
        with pytest.raises(ValueError, match="refusing silent clamping"):
            rec_ref.reference_stateful_recurrence(pool, tin, [0, 1], accept_lens=bad_acc)
    assert pool == [[[1.0] * 8], [[2.0] * 8]]

    # 2. C++20 device kernel rejects [1, 3] and [1, -1] BEFORE touching request 0's live state or conv!
    driver = tmp_path / "r19_driver.cpp"
    driver.write_text(
        f'#include "{rec_res.kernel_source}"\n'
        "#include <vector>\n"
        "int main() {\n"
        "    constexpr uint32_t kElems = 8U;\n"
        "    std::vector<float> pool(2U * kElems, 7.25F);\n"
        "    std::vector<float> shadow_pool(2U * kElems, -5.0F);\n"
        "    std::vector<float> conv(2U * kElems, 1.5F);\n"
        "    std::vector<float> shadow_conv(2U * kElems, -6.0F);\n"
        "    std::vector<float> tin(2U * 2U * kElems, 3.0F);\n"
        "    std::vector<float> tout(2U * 2U * kElems, -1.0F);\n"
        "    int32_t sids[2] = {0, 1};\n"
        "    uint32_t cm[2] = {1U, 1U};\n"
        "    std::vector<uint32_t> st(2U * kStatusLaneStrideU32, 0U);\n"
        "    auto run_acc = [&](uint32_t a0, uint32_t a1, uint64_t ep) -> uint32_t {\n"
        "        uint32_t acc[2] = {a0, a1};\n"
        "        std::fill(st.begin(), st.end(), 0U);\n"
        "        g_host_blk_num = 2U;\n"
        "        for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "            g_host_blk_idx = b;\n"
        "            stateful_recurrence_prepare_shadow_kernel(\n"
        "                reinterpret_cast<uint8_t*>(pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "                tin.data(), tout.data(), nullptr, conv.data(), shadow_conv.data(),\n"
        "                sids, acc, cm, nullptr, st.data(),\n"
        "                kElems * 4ULL, kElems * 4ULL, pool.size() * 4ULL, conv.size() * 4ULL, ep, 0ULL,\n"
        "                2U, 1U, 2U, 1U, 1U, kElems * 4U, 2U, 0U, kPhasePrepareShadow, 0.8F\n"
        "            );\n"
        "        }\n"
        "        return st[0] | st[kStatusLaneStrideU32];\n"
        "    };\n"
        "    // accept_lens = [1, 3] with num_candidates = 2 -> kErrInvalidArgs, ZERO mutation to slot 0!\n"
        "    if (run_acc(1U, 3U, 1ULL) != kErrInvalidArgs) { return 1; }\n"
        "    for (float v : pool) { if (v != 7.25F) { return 2; } }\n"
        "    for (float v : conv) { if (v != 1.5F) { return 3; } }\n"
        "    // accept_lens = [1, -1] (0xFFFFFFFFU) -> kErrInvalidArgs, ZERO mutation to slot 0!\n"
        "    if (run_acc(1U, static_cast<uint32_t>(-1), 2ULL) != kErrInvalidArgs) { return 4; }\n"
        "    for (float v : pool) { if (v != 7.25F) { return 5; } }\n"
        "    for (float v : conv) { if (v != 1.5F) { return 6; } }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "r19_exe"
    comp = run_owned(
        ProcessSpec(
            (compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DMINDIE_HOST_CPP20_SIM", "-I", str(inc_dir), str(driver), "-o", str(exe)),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode()
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert run.exit_code == 0, f"R19 failed rc={run.exit_code}"


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="requires host C++20 compiler",
)
def test_r20_stateful_recurrence_vec_ablation_poisoned_ub_zero_nan_cpp20(tmp_path: Path) -> None:
    """R20: Under MINDIE_DROP_PIPE_VEC=1 with NaN-poisoned UB and accept_len > 0, live state receives deterministic 0.0F (zero UB!)."""
    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None
    inc_dir = tmp_path / "r20_inc"
    _write_motif_host_headers(inc_dir)
    rec_res = generate_motif_project(MotifKind.STATEFUL_RECURRENCE, tmp_path / "r20_rec", sku="A5")

    driver = tmp_path / "r20_driver.cpp"
    driver.write_text(
        f'#include "{rec_res.kernel_source}"\n'
        "#include <cmath>\n"
        "#include <cstring>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    // Poison EVERY byte of simulated UB with quiet NaN (0x7FC00000) before kernel launch!\n"
        "    constexpr uint32_t kNanBits = 0x7FC00000U;\n"
        "    for (size_t off = 0; off + 4U <= sizeof(g_host_ub_mem); off += 4U) {\n"
        "        std::memcpy(g_host_ub_mem + off, &kNanBits, 4U);\n"
        "    }\n"
        "    constexpr uint32_t kElems = 8U, kCw = 2U;\n"
        "    std::vector<float> pool(2U * kElems, 5.0F);\n"
        "    std::vector<float> shadow_pool(2U * kElems, NAN);\n"
        "    std::vector<float> conv(2U * kCw * kElems, 2.0F);\n"
        "    std::vector<float> shadow_conv(2U * kCw * kElems, NAN);\n"
        "    std::vector<float> tin(1U * 2U * kElems, 1.25F);\n"
        "    std::vector<float> tout(1U * 2U * kElems, NAN);\n"
        "    std::vector<float> cstates(1U * 2U * kElems, NAN);\n"
        "    int32_t sids[1] = {0};\n"
        "    uint32_t acc[1] = {2U};  // accept_len > 0 exercises MTE3 shadow+live commit under VEC ablation!\n"
        "    uint32_t cm[1] = {1U};\n"
        "    std::vector<uint32_t> st(kStatusLaneStrideU32, 0U);\n"
        "    g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "    // Phase 1 writes deterministic 0.0F to shadow pools while live pool stays 5.0F.\n"
        "    stateful_recurrence_prepare_shadow_kernel(\n"
        "        reinterpret_cast<uint8_t*>(pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "        tin.data(), tout.data(), reinterpret_cast<uint8_t*>(cstates.data()),\n"
        "        conv.data(), shadow_conv.data(), sids, acc, cm, nullptr, st.data(),\n"
        "        kElems * 4ULL, kElems * 4ULL, pool.size() * 4ULL, conv.size() * 4ULL, 1ULL, 0ULL,\n"
        "        1U, 1U, 2U, kCw, 1U, kElems * 4U, 1U, 0U, kPhasePrepareShadow, 0.8F\n"
        "    );\n"
        "    if (st[0] != 0U) { return 1; }\n"
        "    for (uint32_t i = 0U; i < kElems; ++i) {\n"
        "        if (pool[i] != 5.0F || !std::isfinite(shadow_pool[i]) || shadow_pool[i] != 0.0F) { return 11; }\n"
        "    }\n"
        "    // Phase 2 commits deterministic 0.0F from shadow -> live state & conv.\n"
        "    std::fill(st.begin(), st.end(), 0U);\n"
        "    stateful_recurrence_commit_shadow_kernel(\n"
        "        reinterpret_cast<uint8_t*>(pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "        tin.data(), tout.data(), reinterpret_cast<uint8_t*>(cstates.data()),\n"
        "        conv.data(), shadow_conv.data(), sids, acc, cm, nullptr, st.data(),\n"
        "        kElems * 4ULL, kElems * 4ULL, pool.size() * 4ULL, conv.size() * 4ULL, 1ULL, 1ULL,\n"
        "        1U, 1U, 2U, kCw, 1U, kElems * 4U, 1U, 0U, kPhaseCommitShadow, 0.8F\n"
        "    );\n"
        "    if (st[0] != 0U) { return 12; }\n"
        "    // Slot 0 live state & conv MUST be finite deterministic 0.0F (NEVER poisoned UB NaN!).\n"
        "    for (uint32_t i = 0U; i < kElems; ++i) {\n"
        "        if (!std::isfinite(pool[i]) || pool[i] != 0.0F) { return 2; }\n"
        "    }\n"
        "    for (uint32_t i = 0U; i < kCw * kElems; ++i) {\n"
        "        if (!std::isfinite(conv[i]) || conv[i] != 0.0F) { return 3; }\n"
        "    }\n"
        "    // Untouched slot 1 remains intact at 5.0F / 2.0F; all outputs finite.\n"
        "    for (uint32_t i = kElems; i < 2U * kElems; ++i) { if (pool[i] != 5.0F) { return 4; } }\n"
        "    for (float v : tout) { if (!std::isfinite(v)) { return 5; } }\n"
        "    for (float v : cstates) { if (!std::isfinite(v)) { return 6; } }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "r20_exe"
    comp = run_owned(
        ProcessSpec(
            (
                compiler,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DMINDIE_HOST_CPP20_SIM",
                "-DMINDIE_DROP_PIPE_VEC=1",
                "-I",
                str(inc_dir),
                str(driver),
                "-o",
                str(exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode()
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert run.exit_code == 0, f"R20 failed rc={run.exit_code}"


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="requires host C++20 compiler",
)
def test_r2_07_stateful_recurrence_two_phase_shadow_commit_veto_cpp20(tmp_path: Path) -> None:
    """R2-07: True two-phase shadow-write-set commit on device & Python launcher (addr_gen/lane veto leaves live state 100% untouched)."""
    import importlib.util

    from mindie_agent.contracts.kernel import (
        Access,
        BlockKernelDispatch,
        DispatchRole,
        MatchStatus,
        Port,
        RegionSpec,
        Role,
        StateCommit,
    )
    from mindie_agent.contracts.reconciliation import ExpectedRegionSpec, ObservedKernelRecord
    from mindie_agent.kernel.tiling_meta import account_layer_tiling_overhead

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None
    inc_dir = tmp_path / "r2_07_inc"
    _write_motif_host_headers(inc_dir)
    rec_dir = tmp_path / "r2_07_rec"
    rec_res = generate_motif_project(MotifKind.STATEFUL_RECURRENCE, rec_dir, sku="A5")

    # 1. C++20 device-kernel veto:
    #    - Phase 1 alone NEVER touches live pool/conv even on a valid batch!
    #    - Phase 2 with unverified epoch (0 or mismatched) aborts with kErrShadowBatchAborted | kErrEpochMismatch and ZERO live writes!
    #    - Phase 1 with aliased shadow == live rejects with kErrInvalidArgs!
    #    - Valid Phase 1 -> Phase 2 commits shadow -> live accurately while preserving rollback/untouched slots!
    driver = tmp_path / "r2_07_driver.cpp"
    driver.write_text(
        f'#include "{rec_res.kernel_source}"\n'
        "#include <cmath>\n"
        "#include <cstring>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    constexpr uint32_t kSlots = 3U, kElems = 8U, kCw = 1U;\n"
        "    std::vector<float> live_pool(kSlots * kElems, 10.0F);\n"
        "    std::vector<float> orig_pool = live_pool;\n"
        "    std::vector<float> shadow_pool(kSlots * kElems, -99.0F);\n"
        "    std::vector<float> live_conv(kSlots * kCw * kElems, 1.0F);\n"
        "    std::vector<float> orig_conv = live_conv;\n"
        "    std::vector<float> shadow_conv(kSlots * kCw * kElems, -88.0F);\n"
        "    std::vector<float> tin(2U * kElems, 2.5F);\n"
        "    std::vector<float> tout(2U * kElems, NAN);\n"
        "    int32_t sids[2] = {0, 2};\n"
        "    uint32_t acc[2] = {1U, 0U};  // slot 0 accepted, slot 2 rollback\n"
        "    uint32_t cm[2] = {1U, 1U};\n"
        "    std::vector<uint32_t> st(2U * kStatusLaneStrideU32, 0U);\n"
        "    g_host_blk_num = 2U;\n"
        "    // (a) Aliased shadow_state_pool_gm == state_pool_gm MUST fail with kErrInvalidArgs and zero live writes.\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_prepare_shadow_kernel(\n"
        "            reinterpret_cast<uint8_t*>(live_pool.data()), reinterpret_cast<uint8_t*>(live_pool.data()),\n"
        "            tin.data(), tout.data(), nullptr, live_conv.data(), shadow_conv.data(),\n"
        "            sids, acc, cm, nullptr, st.data(),\n"
        "            kElems * 4ULL, kElems * 4ULL, live_pool.size() * 4ULL, live_conv.size() * 4ULL, 10ULL, 0ULL,\n"
        "            2U, 1U, 1U, kCw, 1U, kElems * 4U, 2U, 0U, kPhasePrepareShadow, 0.5F\n"
        "        );\n"
        "    }\n"
        "    if (((st[0] | st[kStatusLaneStrideU32]) & kErrInvalidArgs) == 0U) { return 1; }\n"
        "    if (live_pool != orig_pool || live_conv != orig_conv) { return 2; }\n"
        "    // (b) Valid Phase 1 writes ONLY to shadow_pool/shadow_conv; live_pool & live_conv stay 100% untouched!\n"
        "    std::fill(st.begin(), st.end(), 0U);\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_prepare_shadow_kernel(\n"
        "            reinterpret_cast<uint8_t*>(live_pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "            tin.data(), tout.data(), nullptr, live_conv.data(), shadow_conv.data(),\n"
        "            sids, acc, cm, nullptr, st.data(),\n"
        "            kElems * 4ULL, kElems * 4ULL, live_pool.size() * 4ULL, live_conv.size() * 4ULL, 11ULL, 0ULL,\n"
        "            2U, 1U, 1U, kCw, 1U, kElems * 4U, 2U, 0U, kPhasePrepareShadow, 0.5F\n"
        "        );\n"
        "    }\n"
        "    if ((st[0] | st[kStatusLaneStrideU32]) != 0U) { return 3; }\n"
        "    if (live_pool != orig_pool || live_conv != orig_conv) { return 4; }\n"
        "    // Expected slot 0 shadow value: decay(0.5)*10.0 + (raw_tok(2.5) + conv_tap(1.0)*0.5) = 5.0 + 3.0 = 8.0\n"
        "    if (std::fabs(shadow_pool[0] - 8.0F) > 1e-5F || std::fabs(shadow_conv[0] - 2.5F) > 1e-5F) { return 5; }\n"
        "    // (c) Phase 2 called with unverified phase1_verified_epoch=10 (!= step_epoch=11) MUST abort with ZERO live writes!\n"
        "    std::fill(st.begin(), st.end(), 0U);\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_commit_shadow_kernel(\n"
        "            reinterpret_cast<uint8_t*>(live_pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "            tin.data(), tout.data(), nullptr, live_conv.data(), shadow_conv.data(),\n"
        "            sids, acc, cm, nullptr, st.data(),\n"
        "            kElems * 4ULL, kElems * 4ULL, live_pool.size() * 4ULL, live_conv.size() * 4ULL, 11ULL, 10ULL,\n"
        "            2U, 1U, 1U, kCw, 1U, kElems * 4U, 2U, 0U, kPhaseCommitShadow, 0.5F\n"
        "        );\n"
        "    }\n"
        "    const uint32_t bad_p2 = st[0] | st[kStatusLaneStrideU32];\n"
        "    if ((bad_p2 & (kErrShadowBatchAborted | kErrEpochMismatch)) != (kErrShadowBatchAborted | kErrEpochMismatch)) { return 6; }\n"
        "    if (live_pool != orig_pool || live_conv != orig_conv) { return 7; }\n"
        "    // (d) Verified Phase 2 (phase1_verified_epoch == step_epoch == 11) commits slot 0 and keeps slots 1 & 2 intact!\n"
        "    std::fill(st.begin(), st.end(), 0U);\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        stateful_recurrence_commit_shadow_kernel(\n"
        "            reinterpret_cast<uint8_t*>(live_pool.data()), reinterpret_cast<uint8_t*>(shadow_pool.data()),\n"
        "            tin.data(), tout.data(), nullptr, live_conv.data(), shadow_conv.data(),\n"
        "            sids, acc, cm, nullptr, st.data(),\n"
        "            kElems * 4ULL, kElems * 4ULL, live_pool.size() * 4ULL, live_conv.size() * 4ULL, 11ULL, 11ULL,\n"
        "            2U, 1U, 1U, kCw, 1U, kElems * 4U, 2U, 0U, kPhaseCommitShadow, 0.5F\n"
        "        );\n"
        "    }\n"
        "    if ((st[0] | st[kStatusLaneStrideU32]) != 0U) { return 8; }\n"
        "    for (uint32_t i = 0U; i < kElems; ++i) {\n"
        "        if (std::fabs(live_pool[i] - 8.0F) > 1e-5F || std::fabs(live_conv[i] - 2.5F) > 1e-5F) { return 9; }\n"
        "        if (live_pool[kElems + i] != 10.0F || live_pool[2U * kElems + i] != 10.0F) { return 10; }\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "r2_07_exe"
    comp = run_owned(
        ProcessSpec(
            (compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DMINDIE_HOST_CPP20_SIM", "-I", str(inc_dir), str(driver), "-o", str(exe)),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode()
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(15), cwd=tmp_path))
    assert run.exit_code == 0, f"R2-07 C++20 failed rc={run.exit_code}"

    # 2. Python launch_checked two-phase commit + addr_gen/lane veto + launch_budget accounting!
    spec = importlib.util.spec_from_file_location("r2_07_rec_ref", rec_dir / "verify_ref.py")
    assert spec is not None and spec.loader is not None
    rec_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec_ref)

    class _DevStatus:
        def __init__(self, lanes: int, ptr: int) -> None:
            self.words = [0] * (lanes * rec_ref.STATUS_LANE_STRIDE_U32)
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return len(self.words)

        def cpu(self):
            return self

        def reshape(self, *_shape):
            return self

        def tolist(self) -> list[int]:
            return list(self.words)

        def zero_(self) -> None:
            for i in range(len(self.words)):
                self.words[i] = 0

    live_state = [10.0, 20.0]
    shadow_state = [0.0, 0.0]
    phases_executed: list[int] = []
    status_dev = _DevStatus(2, ptr=0xA100)

    def _prepare_kernel(**kw: object) -> None:
        phases_executed.append(int(kw["commit_phase"]))  # type: ignore[arg-type]
        shadow_state[0] = 7.75
        ep = int(kw["step_epoch"])  # type: ignore[arg-type]
        for lane in range(2):
            base = lane * rec_ref.STATUS_LANE_STRIDE_U32
            status_dev.words[base : base + 6] = [0, 0xFFFFFFFF, ep, 0, lane, 1]

    def _commit_kernel(**kw: object) -> None:
        phases_executed.append(int(kw["commit_phase"]))  # type: ignore[arg-type]
        assert int(kw["phase1_verified_epoch"]) == int(kw["step_epoch"])  # type: ignore[arg-type]
        live_state[0] = shadow_state[0]
        ep = int(kw["step_epoch"])  # type: ignore[arg-type]
        for lane in range(2):
            base = lane * rec_ref.STATUS_LANE_STRIDE_U32
            status_dev.words[base : base + 6] = [0, 0xFFFFFFFF, ep, 0, lane, 1]

    _prepare_kernel.block_dim = 2  # type: ignore[attr-defined]
    _commit_kernel.block_dim = 2  # type: ignore[attr-defined]
    base_kw = {
        "state_pool_gm": 0x10000,
        "shadow_state_pool_gm": 0x20000,
        "conv_history_gm": 0x30000,
        "shadow_conv_pool_gm": 0x40000,
        "status_out_gm": 0xA100,
        "status_lane_capacity": 2,
        "step_epoch": 1,
    }

    # (a) Mismatched actual_addr_gen aborts AFTER Phase 1 WITHOUT running Phase 2 -> live_state untouched!
    with pytest.raises(RuntimeError, match="generation mismatch"):
        rec_ref.launch_checked(
            _prepare_kernel,
            commit_kernel=_commit_kernel,
            num_slots=2,
            num_heads=1,
            state_elems=8,
            tok_elems=8,
            slot_ids=[0],
            status_out=status_dev,
            launch_kwargs={**base_kw, "step_epoch": 1},
            expected_epoch=1,
            expected_addr_gen=5,
            actual_addr_gen=6,
            launch_budget=2,
        )
    assert phases_executed == [rec_ref.PHASE_PREPARE_SHADOW]
    assert shadow_state[0] == 7.75 and live_state == [10.0, 20.0]

    # (b) launch_budget=1 is rejected BEFORE Phase 1!
    phases_executed.clear()
    with pytest.raises(ValueError, match="launch_budget"):
        rec_ref.launch_checked(
            _prepare_kernel,
            commit_kernel=_commit_kernel,
            num_slots=2,
            num_heads=1,
            state_elems=8,
            tok_elems=8,
            slot_ids=[0],
            status_out=status_dev,
            launch_kwargs={**base_kw, "step_epoch": 2},
            expected_epoch=2,
            expected_addr_gen=5,
            actual_addr_gen=5,
            launch_budget=1,
        )
    assert phases_executed == []

    # (c) Valid two-phase execution records BOTH launches and commits shadow -> live!
    launch_records: list[str] = []
    rec_ref.launch_checked(
        _prepare_kernel,
        commit_kernel=_commit_kernel,
        num_slots=2,
        num_heads=1,
        state_elems=8,
        tok_elems=8,
        slot_ids=[0],
        status_out=status_dev,
        launch_kwargs={**base_kw, "step_epoch": 3},
        expected_epoch=3,
        expected_addr_gen=5,
        actual_addr_gen=5,
        launch_budget=2,
        launch_records=launch_records,
    )
    assert phases_executed == [rec_ref.PHASE_PREPARE_SHADOW, rec_ref.PHASE_COMMIT_SHADOW]
    assert len(launch_records) == 2 and live_state == [7.75, 20.0]

    # (d) Overhead accounting confirms two-phase launches require launch_budget >= 2!
    observed_2phase = tuple(
        ObservedKernelRecord(
            name=f"stateful_recurrence_{rec}_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=1000 + idx * 50000,
            duration_us=40.0,
            region_id="stateful_rec_r2_07",
        )
        for idx, rec in enumerate(launch_records)
    )
    dispatches_2phase = (
        BlockKernelDispatch(name="stateful_recurrence_prepare_shadow_kernel", role=DispatchRole.CORE),
        BlockKernelDispatch(name="stateful_recurrence_commit_shadow_kernel", role=DispatchRole.POSTLOG),
    )

    def _make_rec_region(budget: int) -> RegionSpec:
        return RegionSpec(
            expected=ExpectedRegionSpec(
                region_id="stateful_rec_r2_07",
                kind="linear_attention",
                stage=0,
                layer=0,
                op_ids=("stateful_recurrence_prepare_shadow", "stateful_recurrence_commit_shadow"),
            ),
            role=Role.MAIN,
            phase="decode",
            ports=(
                Port(name="state_pool", access=Access.READ_WRITE, value="state", dtype="fp32", layout="contiguous"),
                Port(name="shadow_pool", access=Access.READ_WRITE, value="shadow", dtype="fp32", layout="contiguous"),
                Port(name="out", access=Access.WRITE, value="out", dtype="fp32", layout="contiguous"),
            ),
            precision="fp32",
            rounding_points=("fp32_recurrence_accum",),
            effects=(
                StateCommit(port="shadow_pool", op_id="stateful_recurrence_prepare_shadow"),
                StateCommit(port="state_pool", op_id="stateful_recurrence_commit_shadow"),
            ),
            launch_budget=budget,
        )

    rep_budget1 = account_layer_tiling_overhead(
        region_spec=_make_rec_region(1),
        sublayer_kind="sequence_mixing",
        dispatches=dispatches_2phase,
        observed_kernels=observed_2phase,
        overhead_items=(),
        core_us=80.0,
        total_layer_us=80.0,
    )
    assert rep_budget1.launch_status is MatchStatus.EXCESS and rep_budget1.passed is False
    rep_budget2 = account_layer_tiling_overhead(
        region_spec=_make_rec_region(2),
        sublayer_kind="sequence_mixing",
        dispatches=dispatches_2phase,
        observed_kernels=observed_2phase,
        overhead_items=(),
        core_us=80.0,
        total_layer_us=80.0,
    )
    assert rep_budget2.launch_status is MatchStatus.MATCHED and rep_budget2.passed is True

