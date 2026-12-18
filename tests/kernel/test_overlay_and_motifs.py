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
    assert len(SUPPORTED_MOTIFS) == 4
    assert resolve_arch_target("Ascend950DT_9582").npu_arch == "dav-3510"
    assert resolve_arch_target("Ascend910_9392").npu_arch == "dav-c220"
    with pytest.raises(ValueError, match="unsupported target SKU"):
        resolve_arch_target("UnknownSKU_9999")
    with pytest.raises(ValueError, match="unsupported motif"):
        generate_motif_project("nonexistent_motif", tmp_path / "bad")

    # 1-3: Tier-1 Direct-ELF .asc motifs.
    tier1_motifs = (
        (MotifKind.MIX_1C2V_GEMM_EPILOGUE, "mix_1c2v_gemm_epilogue_kernel", "KERNEL_TYPE_MIX_AIC_1_2"),
        (MotifKind.PAGED_GATHER_ATTN, "paged_gather_attn_kernel", "emit_partial_lse"),
        (MotifKind.STATEFUL_RECURRENCE, "stateful_recurrence_kernel", "commit_mask_gm"),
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
        assert "ld.lld -m aicorelinux -Ttext 0" in build_text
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

    # 4: Tier-2 Triton-Ascend vector fusion motif.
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

