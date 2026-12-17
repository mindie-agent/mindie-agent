# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based business invariants for platform, timeouts, SQLite DrvFS, KB paths, DSH, updater, and GC.

Covers:
- P3: Timeout budget arithmetic (outer >= sum(inner) + grace) & TimeoutError-before-OSError AST + runtime.
- P4: WSL2 DrvFS /mnt/<drive> refusal never downgrades to DELETE or creates .sqlite3 files.
- P5 / P2.4: to_win_extended_path POSIX non-leak & CJK/space/#/% round-trip safety.
- RT-LIVE-013: Win11 MAX_PATH < 260 corpora feed path storage under realistic Windows user root.
- UX #15 / RT-LIVE-021: DSH flow/block/mapping YAML merge yields valid YAML preserving plugin IDs.
- RT-LIVE-006: update check --channel-url cache-key isolation across distinct URLs without --force.
- P8: Runtime generation GC never deletes .inuse-locked slots and retains <= 2 unlocked generations.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import random
import socket
import subprocess
import sys
import tarfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

import mindie_agent
import pytest
import yaml
from mindie_agent.core.locks import (
    GenerationLease,
    acquire_generation_lease,
    is_generation_in_use,
)
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    EffectState,
    ExitCode,
    OutcomeState,
    TimeoutBudgetError,
)
from mindie_agent.core.platform import (
    PlatformKind,
    is_wsl_drvfs,
    sqlite_file_uri,
    strip_extended_path_prefix,
    to_win_extended_path,
)
from mindie_agent.core.process import (
    BoundedPipeCapture,
    ProcessSpec,
    _write_stdin_stream,
    new_cancellation_token,
    run_owned,
)
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import doctor as install_doctor
from mindie_agent.install import hosts as install_hosts
from mindie_agent.install import installer as install_installer
from mindie_agent.install import shim as install_shim
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.install.hosts import _merge_dsh_profile_patch
from mindie_agent.install.updater import (
    cas_switch_pointers,
    check_for_update,
    gc_retired_slots,
    ingest_corpora_archive,
    read_pointers,
    rollback_pointers,
    slot_python_path,
)
from mindie_agent.knowledge.distill import _allocate_unit_id_within_budget
from mindie_agent.knowledge.snapshot import (
    COMPACT_FEED_MANIFEST_NAME,
    SnapshotManager,
    build_snapshot,
    compact_feed_relpath,
    extract_corpora_archive_compact,
)
from mindie_agent.knowledge.sync import run_sync
from mindie_agent.knowledge.uri import (
    MAX_CORPUS_RELPATH_BYTES,
    canonical_unit_relpath,
    validate_unit_path_budget,
)
from mindie_agent.mcp.schemas import (
    MAX_WATCHDOG_HARD_S,
    build_tool_metadata,
    compute_watchdog_budget_s,
)

from ._pbt import (
    for_all,
    gen_dsh_yaml,
    gen_timeout_budget,
    gen_win_or_posix_path,
)

_TRY_NODE_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)

_DSH_STANDARD_PATCH = (
    "- insert:\n"
    "    - id: mindie-agent-skill\n"
    '      name: "@deepseek-ai/dsh-skill-filesystem"\n'
    "      config:\n"
    "        providerName: mindie-agent\n"
    "        includeDefaultRoots: false\n"
    "        watch: false\n"
    "    - id: mindie-agent-host\n"
    '      name: "./index.mjs"\n'
    "      inject:\n"
    "        - agents\n"
)


def _handler_type_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.Tuple):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_handler_type_names(elt))
        return out
    return set()


def _scan_timeout_before_oserror(src_root: Path) -> list[str]:
    violations: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, _TRY_NODE_TYPES):
                continue
            seen_timeout = False
            for handler in node.handlers:
                names = _handler_type_names(handler.type)
                if "TimeoutError" in names:
                    if "OSError" not in names:
                        seen_timeout = True
                elif "OSError" in names and not seen_timeout:
                    rel = py_path.relative_to(src_root).as_posix()
                    violations.append(f"{rel}:{handler.lineno}")
    return violations


def _collect_yaml_ids(obj: Any) -> list[str]:
    ids: list[str] = []
    if isinstance(obj, dict):
        val = obj.get("id")
        if isinstance(val, str):
            ids.append(val)
        for v in obj.values():
            ids.extend(_collect_yaml_ids(v))
    elif isinstance(obj, list):
        for item in obj:
            ids.extend(_collect_yaml_ids(item))
    return ids


def _make_channel_json(version: str, revision: int, base_dir: Path) -> str:
    wh_url = (base_dir / f"mindie-agent-{version}-wheelhouse.tar.gz").as_uri()
    sums_url = (base_dir / "SHA256SUMS").as_uri()
    corp_url = (base_dir / f"mindie-corpora-{version}.tar.gz").as_uri()
    doc = {
        "schema": "mindie-release-channel/1",
        "version": version,
        "revision": revision,
        "published_at": "2026-11-30T00:00:00Z",
        "package": {
            "wheelhouse_url": wh_url,
            "wheelhouse_sha256": "a" * 64,
            "wheelhouse_bytes": 1024,
            "sha256sums_url": sums_url,
        },
        "corpora": {
            "repo": "Ascend/MindIE-Agent",
            "snapshot_tag": f"v{version}",
            "bundle_url": corp_url,
            "bundle_sha256": "b" * 64,
            "bundle_bytes": 2048,
        },
        "host_compat": {hid: ">=0.1.0" for hid in ALL_HOST_IDS},
    }
    return json.dumps(doc, indent=2) + "\n"


def _make_corpora_tarball(dest: Path, rel_unit_path: str, unit_id: str) -> tuple[Path, str]:
    manifest = {
        "schema": "mindie-corpus/3",
        "corpus_version": "0.2.0",
        "nodes_dir": "nodes",
        "vocab_dir": "vocab",
        "evidence_dir": "evidence",
    }
    vocab_manifest = {"schema": "mindie-vocab/1", "version": "1", "files": []}
    unit_md = (
        "---\n"
        "schema: mindie-graded-unit/1\n"
        f"id: {unit_id}\n"
        "revision: 1\n"
        "tier: L1\n"
        "category: axiom\n"
        "evidence_strength: software_contract\n"
        "status: active\n"
        "title: Win11 MAX_PATH boundary check\n"
        "summary: Validates compact feeds/r/<sha16> storage stays under 260 chars.\n"
        "conditions: {}\n"
        "triggers:\n"
        "  keywords: [ascend, maxpath]\n"
        "  error_signatures: []\n"
        "inherits_from: []\n"
        "replaced_by: []\n"
        "provenance:\n"
        "  source_type: software_spec\n"
        "  source_locator: pbt-maxpath\n"
        "  evidence_refs: []\n"
        "---\n"
        "Always keep corpus relative paths within MAX_CORPUS_RELPATH_BYTES.\n"
    )
    entries = {
        "corpus-manifest.json": (json.dumps(manifest) + "\n").encode("utf-8"),
        "vocab/vocab-manifest.json": (json.dumps(vocab_manifest) + "\n").encode("utf-8"),
        "evidence/.gitkeep": b"",
        rel_unit_path: unit_md.encode("utf-8"),
    }
    with tarfile.open(dest, "w:gz") as tf:
        for arcname, payload in sorted(entries.items()):
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(payload))
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, sha


def _gen_drvfs_case(rng: random.Random) -> dict[str, Any]:
    drive = rng.choice(("c", "c", "d", "d", "e", "f", "z"))
    depth = rng.randint(1, 4)
    segs = [
        rng.choice(("Users", "work", "mindie-agent", "state", "sub dir", "kb", "cache"))
        for _ in range(depth)
    ]
    db_name = f"db_{rng.randint(1, 999)}.sqlite3"
    return {
        "drive": drive,
        "segments": segs,
        "db_name": db_name,
        "fs_type": rng.choice(("9p", "drvfs")),
        "unreadable_mountinfo": rng.random() < 0.35,
    }


def _gen_corpora_path_case(rng: random.Random) -> dict[str, Any]:
    domains = (
        "infer-observability",
        "infer-distributed",
        "infer-ops-compat",
        "agent-engineering",
        "vllm-ascend",
    )
    sub_pool = (
        "modeling",
        "validation",
        "profiling-database",
        "axis-density-and-optix",
        "strict-bucketing",
        "pd-disaggregation",
        "mooncake-connectors",
        "multi-node-ray",
        "device-mounts",
    )
    depth = rng.randint(3, 5)
    parts = [rng.choice(domains), *rng.sample(sub_pool, k=depth - 1)]
    node_path = "/".join(parts)
    # Leave room for "nodes/<node_path>/unit-<slug>.md" <= 180 bytes.
    overhead = len(f"nodes/{node_path}/unit-.md".encode())
    avail_slug = min(90, MAX_CORPUS_RELPATH_BYTES - overhead)
    slug_len = rng.randint(max(6, avail_slug - 12), max(6, avail_slug))
    slug_base = f"ascend-sop-{rng.randint(100, 999)}-" + ("x" * max(0, slug_len - 15))
    slug = slug_base[:slug_len].rstrip("-") or "ascend-sop"
    if len(slug) < 3:
        slug = "sop"
    unit_id = f"unit-{slug}"
    sha64 = "".join(rng.choices("0123456789abcdef", k=64))
    win_user = rng.choice(("Administrator", "tester", "dev", "ascend-ops"))
    long_title = " ".join(rng.choices(("Ascend", "CANN", "HCCL", "ACLGraph", "Profiler", "MoE", "Workflow"), k=28))
    return {
        "node_path": node_path,
        "unit_id": unit_id,
        "sha64": sha64,
        "win_user": win_user,
        "long_title": long_title,
    }


def _gen_channel_pair(rng: random.Random) -> dict[str, Any]:
    minor_a = rng.randint(3, 7)
    minor_b = rng.choice([m for m in range(3, 10) if m != minor_a])
    rev_a = rng.randint(1, 5)
    rev_b = rng.randint(6, 12)
    return {
        "ver_a": f"0.{minor_a}.0",
        "rev_a": rev_a,
        "ver_b": f"0.{minor_b}.0",
        "rev_b": rev_b,
        "tag_a": f"mirror-a-{rng.randint(10, 99)}",
        "tag_b": f"mirror-b-{rng.randint(10, 99)}",
    }


def _no_shrink(_value: Any) -> tuple[Any, ...]:
    return ()


def _gen_gc_sequence(rng: random.Random) -> dict[str, Any]:
    n_steps = rng.randint(6, 16)
    ops = [
        rng.choice(("install", "install", "install", "rollback", "lock_inuse", "unlock_inuse", "gc"))
        for _ in range(n_steps)
    ]
    return {"ops": ops, "pick_seed": rng.randint(1, 10_000)}


@pytest.mark.tier1
def test_pbt_p3_timeout_budget_and_timeout_before_oserror(tmp_path: Path) -> None:
    """P3: Enforce outer >= sum(inner) + grace, MCP watchdog ceiling, and TimeoutError before OSError."""
    # 1. Static AST invariant across all src/mindie_agent/**/*.py (0 violations).
    pkg_root = Path(mindie_agent.__file__).resolve().parent
    violations = _scan_timeout_before_oserror(pkg_root)
    assert violations == [], f"except OSError without preceding TimeoutError: {violations[:10]}"

    # 2. Runtime propagation: TimeoutError (an OSError subclass) must never be swallowed in core.process/sqlite.
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(0.02)
        with (
            reader.makefile("rb", buffering=0) as stream,
            pytest.raises(TimeoutError, match="timed out"),
        ):
            BoundedPipeCapture().drain_stream(stream, 1024)

        # With the peer idle and the send buffer full, a real write times out.
        writer.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        writer.setblocking(False)
        with pytest.raises(BlockingIOError):
            while True:
                writer.send(b"x" * 8192)
        writer.settimeout(0.02)
        with (
            writer.makefile("wb", buffering=0) as stream,
            pytest.raises(TimeoutError, match="timed out"),
        ):
            _write_stdin_stream(stream, b"payload")

    expired_db = tmp_path / "expired_open.sqlite3"
    with pytest.raises(TimeoutError):
        open_database(expired_db, deadline=Deadline(time.monotonic() - 1.0, cleanup_grace_s=0.0))
    assert not expired_db.exists()

    tok = new_cancellation_token()
    tok.cancel("pbt_cancelled")
    cancelled_db = tmp_path / "cancelled_open.sqlite3"
    with pytest.raises(TimeoutError):
        open_database(cancelled_db, cancel_token=tok)
    assert not cancelled_db.exists()

    # 3. Seeded timeout arithmetic & MCP watchdog budget ceiling invariants.
    meta_by_family = {
        fam: build_tool_metadata(fam, dialect="opencode" if fam == "opencode" else "default")
        for fam in ("canonical", "claude_wb", "codex", "agy", "kimi")
    }
    bash_metas = [
        (fam, next(m for m in metas.values() if m.canonical_op == "bash"))
        for fam, metas in meta_by_family.items()
    ]

    def _prop(sample: dict[str, Any]) -> None:
        inners: list[float] = sample["inner_budgets"]
        grace: float = sample["cleanup_grace"]
        outer: float = sample["outer_timeout"]
        expected_ok = (outer >= sum(inners) + grace) and (grace >= 5.0)

        if expected_ok:
            Deadline.assert_budget_invariant(outer, inners, cleanup_grace_s=grace)
        else:
            with pytest.raises(TimeoutBudgetError):
                Deadline.assert_budget_invariant(outer, inners, cleanup_grace_s=grace)

        outer_dl = Deadline.from_timeout(outer, cleanup_grace_s=grace)
        if outer > grace + 0.05:
            child = outer_dl.sub_deadline(max(0.1, inners[0]), cleanup_grace_s=grace)
            assert child.deadline_monotonic <= outer_dl.deadline_monotonic - grace + 1e-6
        elif outer <= grace:
            with pytest.raises(TimeoutBudgetError):
                outer_dl.sub_deadline(max(0.1, inners[0]), cleanup_grace_s=grace)

        raw_t = sample["raw_host_timeout"]
        for fam, meta in bash_metas:
            soft_s, hard_s = compute_watchdog_budget_s(
                meta,
                {"timeout": raw_t},
                family=fam,
            )
            assert 0.0 < soft_s <= hard_s <= MAX_WATCHDOG_HARD_S
            assert hard_s + 30.0 <= 660.0

    for_all(gen_timeout_budget, _prop, examples=50, name="p3_timeout_budget_arithmetic")


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="WSL mountinfo uses POSIX paths")
def test_pbt_p4_wsl2_drvfs_refusal_never_downgrades_or_creates_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P4: Under WSL2 DrvFS, open_database always raises DrvFSUnsupportedError with 0 files created."""
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    # SqlitePolicy strictly rejects DELETE journal mode upfront (never downgrades from WAL).
    with pytest.raises(ValueError, match="journal_mode"):
        open_database(tmp_path / "never.sqlite3", policy=SqlitePolicy(journal_mode="DELETE"))  # type: ignore[arg-type]

    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        drive: str = sample["drive"]
        segs: list[str] = sample["segments"]
        db_name: str = sample["db_name"]
        fs_type: str = sample["fs_type"]

        # Virtual /mnt/<drive>/... path
        mnt_db = Path(f"/mnt/{drive}", *segs, db_name)
        # Real writable tmp_path directory masquerading as a 9p/drvfs mount to verify 0 file creation
        sim_mount = tmp_path / f"sim_mnt_{idx}" / drive
        sim_mount.mkdir(parents=True, exist_ok=True)
        sim_db = sim_mount.joinpath(*segs, db_name)

        mountinfo = tmp_path / f"mountinfo_{idx}"
        targets = (mnt_db,)
        if not sample["unreadable_mountinfo"]:
            sim_real = sim_mount.resolve().as_posix().replace(" ", r"\040")
            mounts = (("/", "ext4"), (f"/mnt/{drive}", fs_type), (sim_real, fs_type))
            mountinfo.write_text(
                "".join(
                    f"{n} 0 0:{n} / {mount} rw - {fs} none rw\n"
                    for n, (mount, fs) in enumerate(mounts, 1)
                ),
                encoding="utf-8",
            )
            targets = (mnt_db, sim_db)

        for target_db in targets:
            if sample["unreadable_mountinfo"]:
                from mindie_agent.core.platform import PlatformProbeError
                with pytest.raises(PlatformProbeError, match="WSL_MOUNT_TYPE_UNKNOWN"):
                    is_wsl_drvfs(target_db, mountinfo_path=mountinfo)
                with pytest.raises(PlatformProbeError, match="WSL_MOUNT_TYPE_UNKNOWN"):
                    open_database(target_db, mountinfo_path=mountinfo)
            else:
                assert is_wsl_drvfs(target_db, mountinfo_path=mountinfo) is True
                with pytest.raises(DrvFSUnsupportedError) as exc_info:
                    open_database(target_db, mountinfo_path=mountinfo)
                assert exc_info.value.error_code == "DRVFS_UNSUPPORTED"
                assert exc_info.value.exit_code == ExitCode.PRECONDITION_DENIED
                assert exc_info.value.reportable is False
                assert exc_info.value.effect_state == EffectState.NOT_APPLIED
                assert open_database(target_db, policy=SqlitePolicy(readonly=True), mountinfo_path=mountinfo) is None

        assert list(sim_mount.iterdir()) == []

    for_all(_gen_drvfs_case, _prop, examples=40, name="p4_wsl2_drvfs_refusal")


@pytest.mark.tier0
def test_pbt_p5_to_win_extended_path_posix_non_leak_and_cjk_spaces() -> None:
    """P5 / P2.4: POSIX paths never receive \\\\?\\ prefixes; CJK/space/#/% segments survive round-trip."""
    cwd_before = {p.name for p in Path.cwd().iterdir()}

    def _prop(sample: dict[str, Any]) -> None:
        raw: str = sample["path"]
        kind: str = sample["kind"]
        segs: list[str] = sample["segments"]

        if os.name == "posix":
            out_default = to_win_extended_path(raw, force=False)
            assert out_default == raw, f"POSIX default call mutated path: {raw!r} -> {out_default!r}"
            if kind == "posix":
                out_force = to_win_extended_path(raw, force=True)
                assert out_force == raw
                assert not out_force.startswith("\\\\?\\")
                assert not out_force.startswith("\\")
                assert strip_extended_path_prefix(out_force) == raw
                for seg in segs:
                    assert seg in out_force
                uri = sqlite_file_uri(raw)
                assert uri.startswith("file:///")
                decoded = urllib.parse.unquote(urllib.parse.urlsplit(uri).path)
                assert decoded == os.path.abspath(raw)
                for seg in segs:
                    assert seg in decoded
            else:
                out_force = to_win_extended_path(raw, force=True)
                assert out_force.startswith("\\\\?\\")
                if kind == "win_unc":
                    assert out_force.startswith("\\\\?\\UNC\\")
                # Idempotent under repeated force=True.
                assert to_win_extended_path(out_force, force=True) == out_force
                stripped = strip_extended_path_prefix(out_force)
                assert not stripped.startswith("\\\\?\\")
                for seg in segs:
                    assert seg in out_force
                    assert seg in stripped

    for_all(gen_win_or_posix_path, _prop, examples=50, name="p5_to_win_extended_path_posix")

    cwd_after = {p.name for p in Path.cwd().iterdir()}
    leaked_backslash = [name for name in (cwd_after - cwd_before) if "\\" in name]
    assert leaked_backslash == [], f"Leaked backslash directories into CWD: {leaked_backslash}"


@pytest.mark.tier1
def test_pbt_rt_live_013_win11_max_path_corpora_feed_storage(tmp_path: Path) -> None:
    """RT-LIVE-013: Deeply nested corpora feed paths under a Win11 user profile stay < 260 chars."""

    def _prop(sample: dict[str, Any]) -> None:
        node_path: str = sample["node_path"]
        unit_id: str = sample["unit_id"]
        sha16: str = sample["sha64"][:16]
        win_user: str = sample["win_user"]

        rel_path = canonical_unit_relpath(node_path, unit_id)
        assert len(rel_path.encode("utf-8")) <= MAX_CORPUS_RELPATH_BYTES

        win_feeds_rel = f"r\\{sha16}\\" + rel_path.replace("/", "\\")
        full_win_path = (
            f"C:\\Users\\{win_user}\\AppData\\Local\\mindie-agent\\kb\\feeds\\{win_feeds_rel}"
        )
        assert len(full_win_path) < 260, (
            f"Win11 MAX_PATH violation ({len(full_win_path)} >= 260): {full_win_path}"
        )
        parent_dir = full_win_path.rsplit("\\", 1)[0]
        assert len(parent_dir) < 248, f"Win11 directory MAX_PATH violation ({len(parent_dir)} >= 248)"

        # Distill auto-allocated unit IDs also obey the <= 180B corpus path budget & < 260 Win11 ceiling.
        alloc_id = _allocate_unit_id_within_budget(sample["long_title"], node_path)
        alloc_rel = canonical_unit_relpath(node_path, alloc_id)
        alloc_win = (
            f"C:\\Users\\{win_user}\\AppData\\Local\\mindie-agent\\kb\\feeds\\r\\{sha16}\\"
            + alloc_rel.replace("/", "\\")
        )
        assert len(alloc_win) < 260

        # Over-budget (> 180 B) unit paths are rejected fail-closed.
        over_unit_id = "unit-" + ("a" * 119)
        if len(f"nodes/{node_path}/{over_unit_id}.md".encode()) > MAX_CORPUS_RELPATH_BYTES:
            with pytest.raises(ValueError, match="exceeds"):
                validate_unit_path_budget(node_path, over_unit_id)

        # Paths >= 240 chars are safely extended with \\?\ on Windows.
        if len(full_win_path) >= 240:
            ext = to_win_extended_path(full_win_path, force=True)
            assert ext == f"\\\\?\\{full_win_path}"

    for_all(_gen_corpora_path_case, _prop, examples=40, name="rt_live_013_win11_max_path_budget")

    # End-to-end verification of actual on-disk feed layout produced by sync.run_sync & updater.ingest_corpora_archive.
    deep_node = "infer-observability/modeling/profiling-database/axis-density/strict-bucketing"
    max_slug_len = MAX_CORPUS_RELPATH_BYTES - len(f"nodes/{deep_node}/unit-.md".encode())
    boundary_uid = "unit-" + ("s" * max_slug_len)
    boundary_rel = canonical_unit_relpath(deep_node, boundary_uid)
    assert len(boundary_rel) == MAX_CORPUS_RELPATH_BYTES

    tar_path, tar_sha = _make_corpora_tarball(
        tmp_path / "mindie-corpora-boundary.tar.gz", boundary_rel, boundary_uid
    )
    (tmp_path / "SHA256SUMS").write_text(f"{tar_sha}  {tar_path.name}\n", encoding="utf-8")

    # Path 1: knowledge.sync.run_sync (compact hash-bucketed layout on disk, logical relpath preserved)
    compact_rel = compact_feed_relpath(boundary_rel)
    assert len(compact_rel) <= 80
    kb_sync_root = tmp_path / "kb_sync"
    receipt = run_sync(kb_root=kb_sync_root, offline_bundle=tar_path)
    assert receipt.ok is True, receipt.message
    sync_rel_root = kb_sync_root / "feeds" / "r" / tar_sha[:16]
    stored_sync = sync_rel_root / compact_rel
    assert stored_sync.is_file()
    assert not (sync_rel_root / boundary_rel).exists(), "raw 180-byte logical path must never be written to disk"
    assert (sync_rel_root / COMPACT_FEED_MANIFEST_NAME).is_file()
    sync_rel_under_feeds = stored_sync.relative_to(kb_sync_root / "feeds").as_posix().replace("/", "\\")
    win_sync_path = f"C:\\Users\\testuser\\AppData\\Local\\mindie-agent\\kb\\feeds\\{sync_rel_under_feeds}"
    assert len(win_sync_path) < 260, f"run_sync path {len(win_sync_path)} >= 260: {win_sync_path}"
    mgr_sync = SnapshotManager(kb_root=kb_sync_root)
    snap_sync = mgr_sync.current()
    indexed_u = snap_sync.units[snap_sync.id_to_idx[boundary_uid]]
    assert indexed_u.relative_path == boundary_rel
    assert "MAX_CORPUS_RELPATH_BYTES" in mgr_sync.read_unit_body(snap_sync, indexed_u)

    # Path 2: install.updater.ingest_corpora_archive (compact layout + doctor count + body read)
    data_home = tmp_path / "data_ingest"
    rel_dir = ingest_corpora_archive(tar_path, data_home=data_home, expected_sha256=tar_sha)
    stored_ingest = rel_dir / compact_rel
    assert stored_ingest.is_file()
    assert not (rel_dir / boundary_rel).exists()
    ingest_rel_under_feeds = (
        stored_ingest.relative_to(data_home / "kb" / "feeds").as_posix().replace("/", "\\")
    )
    win_ingest_path = f"C:\\Users\\testuser\\AppData\\Local\\mindie-agent\\kb\\feeds\\{ingest_rel_under_feeds}"
    assert len(win_ingest_path) < 260, f"ingest_corpora_archive path {len(win_ingest_path)} >= 260"
    kb_chk = install_doctor._check_kb_corpora(data_home / "kb")
    assert kb_chk.status == "ok" and "units=1" in kb_chk.details
    mgr_ingest = SnapshotManager(kb_root=data_home / "kb")
    snap_ingest = mgr_ingest.current()
    ingested_u = snap_ingest.units[snap_ingest.id_to_idx[boundary_uid]]
    assert ingested_u.relative_path == boundary_rel
    assert "MAX_CORPUS_RELPATH_BYTES" in mgr_ingest.read_unit_body(snap_ingest, ingested_u)


@pytest.mark.tier0
def test_pbt_ux_15_dsh_yaml_merge_preserves_plugins_and_valid_yaml() -> None:
    """UX #15 / RT-LIVE-021: Merging MindIE-Agent into flow/block/mapping/empty DSH YAML yields valid YAML."""

    def _prop(sample: dict[str, Any]) -> None:
        merged = _merge_dsh_profile_patch(sample["yaml_text"], _DSH_STANDARD_PATCH)
        parsed = yaml.safe_load(merged)
        assert isinstance(parsed, list), (
            f"Expected top-level list YAML for style={sample['style']!r}, got {type(parsed).__name__}"
        )
        all_ids = _collect_yaml_ids(parsed)
        for existing_id in sample["existing_ids"]:
            assert existing_id in all_ids, (
                f"Lost existing plugin id {existing_id!r} after merge (style={sample['style']!r})"
            )
        assert "mindie-agent-skill" in all_ids
        assert "mindie-agent-host" in all_ids

        # Re-merging must remain yaml.safe_load-valid and idempotent.
        merged_again = _merge_dsh_profile_patch(merged, _DSH_STANDARD_PATCH)
        parsed_again = yaml.safe_load(merged_again)
        assert isinstance(parsed_again, list), (
            f"Expected top-level list YAML on re-merge for style={sample['style']!r}, got {type(parsed_again).__name__}"
        )
        all_ids_again = _collect_yaml_ids(parsed_again)
        for existing_id in sample["existing_ids"]:
            assert existing_id in all_ids_again
        assert all_ids_again.count("mindie-agent-skill") == 1
        assert all_ids_again.count("mindie-agent-host") == 1

    for_all(gen_dsh_yaml, _prop, examples=40, name="ux_15_dsh_yaml_merge", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_rt_live_006_update_check_channel_url_cache_isolation(tmp_path: Path) -> None:
    """RT-LIVE-006: Caching check_for_update for url_a must NEVER poison a subsequent check for url_b."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"upd_{idx}"
        data_home = case_dir / "data"
        cache_home = case_dir / "cache"
        chan_dir_a = case_dir / sample["tag_a"]
        chan_dir_b = case_dir / sample["tag_b"]
        chan_dir_a.mkdir(parents=True, exist_ok=True)
        chan_dir_b.mkdir(parents=True, exist_ok=True)

        chan_a = chan_dir_a / "release-channel.json"
        chan_b = chan_dir_b / "release-channel.json"
        chan_a.write_text(_make_channel_json(sample["ver_a"], sample["rev_a"], chan_dir_a), encoding="utf-8")
        chan_b.write_text(_make_channel_json(sample["ver_b"], sample["rev_b"], chan_dir_b), encoding="utf-8")

        url_a = chan_a.as_uri()
        url_b = chan_b.as_uri()
        assert url_a != url_b

        t0 = 1_800_000_000.0 + idx * 100.0
        res_a = check_for_update(
            channel_url=url_a,
            data_home=data_home,
            cache_home=cache_home,
            allow_file_url=True,
            force=False,
            now_epoch=t0,
        )
        assert res_a.ok is True
        assert res_a.from_cache is False
        assert res_a.available_version == sample["ver_a"]
        assert res_a.available_revision == sample["rev_a"]

        # Switching to url_b != url_a without --force MUST NOT reuse url_a's cached state or manifest.
        res_b = check_for_update(
            channel_url=url_b,
            data_home=data_home,
            cache_home=cache_home,
            allow_file_url=True,
            force=False,
            now_epoch=t0 + 1.0,
        )
        assert res_b.ok is True
        assert res_b.from_cache is False, "Channel cache for url_a poisoned url_b"
        assert res_b.available_version == sample["ver_b"], (
            f"Expected {sample['ver_b']!r} from url_b, got {res_b.available_version!r}"
        )
        assert res_b.available_revision == sample["rev_b"]

    for_all(
        _gen_channel_pair,
        _prop,
        examples=30,
        name="rt_live_006_channel_url_cache_isolation",
        shrink=_no_shrink,
    )


@pytest.mark.tier1
def test_pbt_p8_generation_gc_respects_inuse_and_two_slot_ceiling(tmp_path: Path) -> None:
    """P8: Generation GC never deletes .inuse-locked slots and retains <= 2 unlocked slots (Active + Rollback)."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        data_home = tmp_path / f"gc_{idx}"
        runtimes_dir = data_home / "runtime" / "runtimes"
        trash_dir = data_home / "runtime" / ".trash"
        runtimes_dir.mkdir(parents=True, exist_ok=True)

        picker = random.Random(sample["pick_seed"])
        held_leases: dict[str, list[GenerationLease]] = {}
        gen_seq = 0

        def _create_slot(ver_minor: int) -> str:
            nonlocal gen_seq
            gen_seq += 1
            slot_id = f"linux-x86_64-py311-0.{ver_minor}.0-{gen_seq:08x}"
            sdir = runtimes_dir / slot_id
            py_path = slot_python_path(sdir, platform_kind=PlatformKind.LINUX)
            py_path.parent.mkdir(parents=True, exist_ok=True)
            py_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            return slot_id

        def _assert_invariants(last_retired: tuple[str, ...] = ()) -> None:
            ptrs = read_pointers(data_home, strict=False)
            live_dirs = {p.name for p in runtimes_dir.iterdir() if p.is_dir()}
            locked_slots = {sid for sid, ls in held_leases.items() if ls}

            # 1. No .inuse-locked generation is EVER deleted or retired.
            for sid in locked_slots:
                assert sid in live_dirs, f".inuse-locked slot {sid!r} was deleted!"
                assert sid not in last_retired, f".inuse-locked slot {sid!r} appeared in gc.retired!"
                assert is_generation_in_use(runtimes_dir / sid) is True

            # 2. Active & Rollback pointers are always preserved on disk.
            protected = set()
            if ptrs is not None:
                if ptrs.current:
                    assert ptrs.current in live_dirs
                    protected.add(ptrs.current)
                if ptrs.previous:
                    assert ptrs.previous in live_dirs
                    protected.add(ptrs.previous)

            # 3. Unlocked generations strictly <= 2 (Active + Rollback) after GC.
            unlocked_dirs = live_dirs - locked_slots
            assert len(unlocked_dirs) <= 2, (
                f"Expected <= 2 unlocked generations, found {len(unlocked_dirs)}: {sorted(unlocked_dirs)}"
            )
            assert unlocked_dirs <= protected

        try:
            for step_i, op in enumerate(sample["ops"], start=1):
                if op == "install":
                    slot_id = _create_slot(2 + step_i)
                    ptrs = cas_switch_pointers(
                        data_home=data_home,
                        new_current=slot_id,
                        channel_revision=step_i,
                    )
                    rep = gc_retired_slots(data_home=data_home, pointers=ptrs)
                    _assert_invariants(rep.retired)
                elif op == "rollback":
                    ptrs_before = read_pointers(data_home, strict=False)
                    if ptrs_before is not None and ptrs_before.previous:
                        rb = rollback_pointers(data_home=data_home, platform_kind=PlatformKind.LINUX)
                        assert rb.exit_code == ExitCode.OK, rb.message
                        assert rb.current_slot_id == ptrs_before.previous
                        assert rb.previous_slot_id == ptrs_before.current
                        _assert_invariants()
                elif op == "lock_inuse":
                    live = sorted(p.name for p in runtimes_dir.iterdir() if p.is_dir())
                    if live:
                        chosen = picker.choice(live)
                        lease = acquire_generation_lease(runtimes_dir / chosen)
                        held_leases.setdefault(chosen, []).append(lease)
                        assert is_generation_in_use(runtimes_dir / chosen) is True
                elif op == "unlock_inuse":
                    locked_keys = sorted(k for k, v in held_leases.items() if v)
                    if locked_keys:
                        chosen = picker.choice(locked_keys)
                        held_leases[chosen].pop().close()
                        rep = gc_retired_slots(data_home=data_home)
                        _assert_invariants(rep.retired)
                elif op == "gc":
                    rep = gc_retired_slots(data_home=data_home)
                    _assert_invariants(rep.retired)
        finally:
            for leases in held_leases.values():
                for lease in leases:
                    lease.close()
            held_leases.clear()

        # After releasing all .inuse leases, final GC must converge to <= 2 total slots & clean .trash.
        final_rep = gc_retired_slots(data_home=data_home)
        _assert_invariants(final_rep.retired)
        remaining_total = [p.name for p in runtimes_dir.iterdir() if p.is_dir()]
        assert len(remaining_total) <= 2
        if trash_dir.is_dir():
            assert list(trash_dir.iterdir()) == []

    for_all(_gen_gc_sequence, _prop, examples=35, name="p8_generation_gc_invariants")


@pytest.mark.tier0
def test_pbt_rt_p2_004_compact_kb_extraction_max_relpath_and_digest_parity(tmp_path: Path) -> None:
    """RT-P2-004: All extracted compact KB paths are <= 80 chars (<= 96) with exact snapshot_digest parity."""
    slug_chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    case_idx = 0

    def _gen_corpus_case(rng: random.Random) -> dict[str, Any]:
        nonlocal case_idx
        case_idx += 1
        unit_specs: list[tuple[str, str, str]] = []
        n_units = rng.randint(1, 3)
        for u_i in range(n_units):
            depth = rng.randint(2, 6)
            segs = [
                "c" + "".join(rng.choices(slug_chars, k=rng.randint(6, 14)))
                for _ in range(depth)
            ]
            node_path = "/".join(segs)
            overhead = len(f"nodes/{node_path}/unit-.md".encode())
            if overhead >= MAX_CORPUS_RELPATH_BYTES - 8:
                segs = segs[:2]
                node_path = "/".join(segs)
                overhead = len(f"nodes/{node_path}/unit-.md".encode())
            avail = max(4, min(48, MAX_CORPUS_RELPATH_BYTES - overhead))
            slug = f"u{u_i}" + "".join(rng.choices(slug_chars, k=rng.randint(3, avail - 2)))
            uid = f"unit-{slug}"[: 5 + avail]
            rel_path = canonical_unit_relpath(node_path, uid)
            body = f"Body payload case={case_idx} idx={u_i} seed={rng.randint(1, 99999)}.\n"
            unit_specs.append((rel_path, uid, body))
        ev_depth = rng.randint(2, 6)
        ev_rel = "evidence/" + "/".join(
            "ev" + "".join(rng.choices(slug_chars, k=rng.randint(10, 22))) for _ in range(ev_depth)
        ) + "/trace-artifact-very-long-name.json"
        return {
            "idx": case_idx,
            "units": unit_specs,
            "evidence_rel": ev_rel,
            "wrapped": rng.choice([True, False]),
        }

    def _prop(sample: dict[str, Any]) -> None:
        base = tmp_path / f"compact_case_{sample['idx']}"
        raw_root = base / "raw"
        compact_root = base / "compact"
        tar_path = base / "corpora.tar.gz"
        base.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema": "mindie-corpus/3",
            "corpus_version": "0.2.0",
            "nodes_dir": "nodes",
            "vocab_dir": "vocab",
            "evidence_dir": "evidence",
        }
        vocab_manifest = {"schema": "mindie-vocab/1", "version": "1", "files": []}
        entries: dict[str, bytes] = {
            "corpus-manifest.json": (json.dumps(manifest) + "\n").encode("utf-8"),
            "vocab/vocab-manifest.json": (json.dumps(vocab_manifest) + "\n").encode("utf-8"),
            sample["evidence_rel"]: b'{"ok":true}\n',
        }
        for rel_path, uid, body in sample["units"]:
            md = (
                "---\n"
                "schema: mindie-graded-unit/1\n"
                f"id: {uid}\n"
                "revision: 1\n"
                "tier: L1\n"
                "category: axiom\n"
                "evidence_strength: software_contract\n"
                "status: active\n"
                f"title: Compact test {uid}\n"
                "summary: Verifies compact hash-bucketed feed parity.\n"
                "conditions: {}\n"
                "triggers:\n"
                "  keywords: [ascend, compact]\n"
                "  error_signatures: []\n"
                "inherits_from: []\n"
                "replaced_by: []\n"
                "provenance:\n"
                "  source_type: software_spec\n"
                "  source_locator: pbt-compact\n"
                "  evidence_refs: []\n"
                "---\n"
                + body
            )
            entries[rel_path] = md.encode("utf-8")

        prefix = "corpora/" if sample["wrapped"] else ""
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel_p, payload in sorted(entries.items()):
                info = tarfile.TarInfo(name=prefix + rel_p)
                info.size = len(payload)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(payload))
                raw_target = raw_root / rel_p
                raw_target.parent.mkdir(parents=True, exist_ok=True)
                raw_target.write_bytes(payload)

        extract_corpora_archive_compact(tar_path, compact_root)
        assert (compact_root / COMPACT_FEED_MANIFEST_NAME).is_file()

        for root_dir, _, filenames in os.walk(compact_root, followlinks=False):
            for fname in filenames:
                rel_disk = (Path(root_dir) / fname).relative_to(compact_root).as_posix()
                assert len(rel_disk) <= 80, f"Extracted compact path exceeded 80 chars ({len(rel_disk)}): {rel_disk}"
                assert len(rel_disk) <= 96

        snap_raw = build_snapshot(feeds_root=raw_root)
        snap_compact = build_snapshot(feeds_root=compact_root)
        assert snap_compact.snapshot_digest == snap_raw.snapshot_digest
        assert len(snap_compact.units) == len(sample["units"])

        mgr = SnapshotManager.from_snapshot(snap_compact)
        for rel_path, uid, body in sample["units"]:
            indexed = snap_compact.units[snap_compact.id_to_idx[uid]]
            assert indexed.relative_path == rel_path
            assert mgr.read_unit_body(snap_compact, indexed) == body

    for_all(_gen_corpus_case, _prop, examples=20, name="rt_p2_004_compact_kb_paths")


@pytest.mark.tier0
def test_pbt_rt_p2_002_link_removal_preserves_target(tmp_path: Path) -> None:
    """Removing a directory link preserves the target and its contents."""
    case_idx = 0
    link_modes = ("symlink", "junction") if sys.platform == "win32" else ("symlink",)

    def _gen_link_case(rng: random.Random) -> tuple[str, str, int]:
        return rng.choice(link_modes), rng.choice(("installer", "hosts")), rng.randint(1, 4)

    def _prop(sample: tuple[str, str, int]) -> None:
        nonlocal case_idx
        case_idx += 1
        mode, api, file_count = sample
        base = tmp_path / f"link_case_{case_idx}"
        target = base / "precious_target"
        target.mkdir(parents=True)
        before = {f"keep_{i}.txt": f"preserve-{i}\n" for i in range(file_count)}
        for name, text in before.items():
            (target / name).write_text(text, encoding="utf-8")
        link = base / "mindie-skill-link"
        if mode == "junction":
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
                check=True, capture_output=True, timeout=5,
            )
        else:
            link.symlink_to(target, target_is_directory=True)
        assert link.samefile(target)

        if api == "installer":
            assert install_installer._is_symlink_leaf(link)
            assert not install_installer._dir_has_entries(link)
            assert not install_installer._try_rmdir_if_empty(link, dry_run=False)
            assert install_installer._safe_rm_path(link, dry_run=True)
            assert link.samefile(target)
            assert install_installer._safe_rm_path(link, dry_run=False)
        else:
            assert install_hosts._remove_tree_safe(link, dry_run=True) == [link]
            assert link.samefile(target)
            assert install_hosts._remove_tree_safe(link, dry_run=False) == [link]
        assert not os.path.lexists(link)
        assert {path.name: path.read_text(encoding="utf-8") for path in target.iterdir()} == before

    for_all(_gen_link_case, _prop, examples=24, name="rt_p2_002_link_junction_safe_rm")


@pytest.mark.tier1
def test_pbt_rt_p2_003_8host_lifecycle_clean_and_preexisting_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-P2-003/002: All 8 hosts satisfy apply -> healthy -> uninstall -> not_installed with or without user configs."""
    data_home = tmp_path / "shared_data"
    shim_res = install_shim.write_shim_and_wrapper(data_home=data_home)
    case_idx = 0

    def _seed_user_config(hid: str, cfg_dir: Path, home_dir: Path) -> Path:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        if hid == "codex":
            p = cfg_dir / "config.toml"
            p.write_text('[mcp_servers.user_custom]\ncommand = "echo"\nargs = ["ok"]\n', encoding="utf-8")
            (cfg_dir / "mcp.json").write_text(
                json.dumps({"mcpServers": {"user_custom": {"command": "echo"}}}, indent=2) + "\n",
                encoding="utf-8",
            )
            return p
        if hid == "cc":
            p = cfg_dir / ".claude.json"
            p.write_text(
                json.dumps({"theme": "dark", "mcpServers": {"user_custom": {"command": "echo"}}}, indent=2) + "\n",
                encoding="utf-8",
            )
            return p
        if hid == "agy":
            p = cfg_dir / "mcp_config.json"
            p.write_text(
                json.dumps({"mcpServers": {"user_custom": {"command": "echo"}}}, indent=2) + "\n",
                encoding="utf-8",
            )
            return p
        if hid == "dsh":
            p = cfg_dir / "profiles" / "headless" / "cordis.patch.yml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("- insert:\n    - id: user-existing-plugin\n      name: user-plugin\n", encoding="utf-8")
            web_p = cfg_dir / "profiles" / "web" / "cordis.patch.yml"
            web_p.parent.mkdir(parents=True, exist_ok=True)
            web_p.write_text("- insert:\n    - id: user-web-plugin\n      name: user-web\n", encoding="utf-8")
            return p
        if hid == "oc":
            p = cfg_dir / "opencode.json"
            p.write_text(
                json.dumps(
                    {
                        "plugins": ["/opt/user-plugin"],
                        "mcp": {"servers": {"user_custom": {"type": "local", "command": ["echo"]}}},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return p
        if hid == "omp":
            p = cfg_dir / "plugins" / "omp-plugins.lock.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps({"plugins": {"user_custom": {"path": "/opt/user-omp"}}}, indent=2) + "\n",
                encoding="utf-8",
            )
            return p
        if hid == "zcode":
            p = cfg_dir / "cli" / "config.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps(
                    {
                        "plugins": {"enabledPlugins": {"zcode-guide@zcode-plugins-official": True}},
                        "mcp": {"servers": {"user_custom": {"type": "stdio", "command": "echo"}}},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return p
        # kimi, wb
        p = cfg_dir / "mcp.json"
        p.write_text(
            json.dumps({"mcpServers": {"user_custom": {"command": "echo"}}}, indent=2) + "\n",
            encoding="utf-8",
        )
        return p

    # Deterministic full sweep across all 8 hosts x {clean, pre_existing} plus randomized surface/platform combos.
    fixed_matrix = [(hid, pre) for hid in ALL_HOST_IDS for pre in (False, True)]

    def _gen_host_case(rng: random.Random) -> dict[str, Any]:
        nonlocal case_idx
        idx = case_idx
        case_idx += 1
        if idx < len(fixed_matrix):
            hid, pre = fixed_matrix[idx]
        else:
            hid = rng.choice(ALL_HOST_IDS)
            pre = rng.choice([False, True])
        return {"idx": idx, "host_id": hid, "pre_existing": pre}

    def _write_host_command(path: Path, script: str) -> None:
        if sys.platform == "win32":
            path.with_suffix(".py").write_text(script, encoding="utf-8")
            path.with_suffix(".cmd").write_text(
                f'@echo off\n"{sys.executable}" -B "%~dpn0.py" %*\n', encoding="utf-8",
            )
        else:
            path.write_text(f"#!{sys.executable} -B\n{script}", encoding="utf-8")
            path.chmod(0o755)

    def _prop(sample: dict[str, Any]) -> None:
        hid: str = sample["host_id"]
        pre: bool = sample["pre_existing"]
        case_root = tmp_path / f"h_{sample['idx']}_{hid}_{int(pre)}"
        home_dir = case_root / "home"
        home_dir.mkdir(parents=True, exist_ok=True)
        env_map = {
            "codex": ("CODEX_HOME", home_dir / ".codex"),
            "cc": ("CLAUDE_CONFIG_DIR", home_dir / ".claude"),
            "agy": ("AGY_HOME", home_dir / ".gemini" / "antigravity"),
            "dsh": ("DSH_HOME", home_dir / ".dsh"),
            "kimi": ("KIMI_HOME", home_dir / ".kimi"),
            "wb": ("WORKBUDDY_HOME", home_dir / ".workbuddy"),
            "oc": ("OPENCODE_CONFIG_DIR", home_dir / ".config" / "opencode"),
            "omp": ("OMP_HOME", home_dir / ".omp"),
            "zcode": ("ZCODE_HOME", home_dir / ".zcode"),
        }
        env_var, cfg_dir = env_map[hid]
        path_dir = case_root / "bin"
        path_dir.mkdir()
        if hid == "omp":
            _write_host_command(path_dir / "omp", """\
import json
import os
import sys
from pathlib import Path

assert sys.argv[1:3] == ["plugin", "link"], sys.argv
source = Path(sys.argv[3])
manifest = json.loads((source / "package.json").read_text(encoding="utf-8"))
registry = Path(os.environ["OMP_HOME"]) / "plugins"
lock = registry / "omp-plugins.lock.json"
link = registry / "node_modules" / "@mindie-agent" / "omp-plugin"
link.parent.mkdir(parents=True, exist_ok=True)
link.symlink_to(source, target_is_directory=True)
content = json.loads(lock.read_text(encoding="utf-8")) if lock.is_file() else {"plugins": {}}
content["plugins"][manifest["name"]] = {
    "path": str(source), "version": manifest["version"], "enabled": True,
}
lock.write_text(json.dumps(content), encoding="utf-8")
""")
        if hid == "cc":
            _write_host_command(path_dir / "claude", """\
import json
import os
import sys
from pathlib import Path

cfg = Path(os.environ["CLAUDE_CONFIG_DIR"])
plugins = cfg / "plugins"
known = plugins / "known_marketplaces.json"
installed = plugins / "installed_plugins.json"
settings = cfg / "settings.json"
market = "mindie-agent-marketplace"
plugin = "mindie-agent@" + market

def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")

match sys.argv[1:]:
    case ["plugin", "validate", root]:
        assert load(Path(root) / ".claude-plugin" / "plugin.json")["name"] == "mindie-agent"
    case ["plugin", "marketplace", "add", root]:
        save(known, {market: {"source": {"source": "directory", "path": root}}})
    case ["plugin", "install", "--scope", "user", name] if name == plugin:
        root = load(known)[market]["source"]["path"]
        version = load(Path(root) / ".claude-plugin" / "plugin.json")["version"]
        save(installed, {"version": 2, "plugins": {plugin: [
            {"scope": "user", "version": version, "installPath": root},
        ]}})
        save(settings, {"enabledPlugins": {plugin: True}})
    case ["plugin", "list", "--json"]:
        rows = load(installed).get("plugins", {}).get(plugin, [])
        enabled = load(settings).get("enabledPlugins", {}).get(plugin, False)
        print(json.dumps([dict(row, id=plugin, enabled=enabled) for row in rows]))
    case ["plugin", "uninstall", "--scope", "user", name] if name == plugin:
        save(installed, {"version": 2, "plugins": {}})
        save(settings, {"enabledPlugins": {}})
    case ["plugin", "marketplace", "remove", name] if name == market:
        save(known, {})
    case args:
        raise SystemExit(f"Unexpected Claude arguments: {args!r}")
""")
        with monkeypatch.context() as mp:
            mp.setenv("HOME", str(home_dir))
            mp.setenv("USERPROFILE", str(home_dir))
            mp.setenv("MINDIE_DATA_HOME", str(data_home))
            mp.setenv("PATH", str(path_dir))
            for v, p in env_map.values():
                mp.setenv(v, str(p))
            mp.delenv("DSH_CONFIG_DIR", raising=False)

            seeded_path = _seed_user_config(hid, cfg_dir, home_dir) if pre else None
            drv = install_hosts.get_host_installers()[hid]

            # Before apply: both clean and pre-existing user-only homes must report not_installed.
            pre_health = drv.verify_readonly(drv.detect())
            assert pre_health.status == "not_installed", (
                f"{hid} (pre={pre}) expected not_installed before apply, got {pre_health.status}: {pre_health.details}"
            )

            plan = drv.plan(
                drv.detect(),
                shim_path=shim_res.shim_path,
                signed_python=shim_res.signed_python,
            )
            apply_rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
            assert apply_rcpt.outcome is OutcomeState.SUCCEEDED and apply_rcpt.verified is True, (
                f"{hid} apply failed: {apply_rcpt.message}"
            )
            post_apply = drv.verify_readonly(drv.detect())
            assert post_apply.status == "healthy", (
                f"{hid} (pre={pre}) expected healthy after apply, got {post_apply.status}: {post_apply.details}"
            )

            un_rcpt = drv.uninstall(drv.detect(), dry_run=False)
            assert un_rcpt.outcome is OutcomeState.SUCCEEDED, f"{hid} uninstall failed: {un_rcpt.message}"
            post_un = drv.verify_readonly(drv.detect())
            assert post_un.status == "not_installed", (
                f"{hid} (pre={pre}) expected not_installed after uninstall, got {post_un.status}: {post_un.details}"
            )
            if seeded_path is not None:
                assert seeded_path.is_file(), f"{hid} uninstall deleted pre-existing user config {seeded_path}"
                content = seeded_path.read_text(encoding="utf-8")
                assert "user" in content, f"{hid} uninstall clobbered user entries in {seeded_path}"

    for_all(_gen_host_case, _prop, examples=len(fixed_matrix), name="rt_p2_003_8host_lifecycle", shrink=lambda _: ())


@pytest.mark.tier1
def test_rt_p2_002_003_024_uninstall_resilience_win32_dsh_and_wheelhouse_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify: (1) uninstall continues all hosts & preserves shim on host error; (2) Win32 dsh doctor/uninstall routing; (3) wheelhouse 0-KB warning."""
    # 1. Host uninstall exception resilience + shim preservation
    data_home = tmp_path / "resilience_data"
    cfg_home = tmp_path / "resilience_cfg"
    shim_res = install_shim.write_shim_and_wrapper(data_home=data_home, config_home=cfg_home)
    codex_home = tmp_path / "codex"
    claude_home = tmp_path / "claude"
    dsh_home = tmp_path / "dsh"
    for home in (codex_home, claude_home, dsh_home):
        home.mkdir()
    broken_toml = codex_home / "config.toml"
    broken_toml.write_text("[incomplete\n", encoding="utf-8")
    claude_config = claude_home / ".claude.json"
    claude_config.write_text('{"mcpServers":{"mindie-agent":{},"user":{}}}', encoding="utf-8")
    dsh_entry = dsh_home / "plugins" / "mindie-agent" / "index.mjs"
    dsh_entry.parent.mkdir(parents=True)
    dsh_entry.write_text("export {};\n", encoding="utf-8")

    with monkeypatch.context() as env:
        env.setenv("CODEX_HOME", str(codex_home))
        env.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
        env.setenv("DSH_HOME", str(dsh_home))
        env.setenv("MINDIE_DATA_HOME", str(data_home))
        env.setenv("PATH", str(tmp_path / "empty-bin"))
        rcpt = install_installer.uninstall_mindie_agent(
            install_installer.UninstallOptions(hosts=("all",), data_home=data_home, config_home=cfg_home),
        )
    assert rcpt.outcome is OutcomeState.FAILED
    assert rcpt.error_code == "HOST_UNINSTALL_FAILED"
    assert tuple(item.host_id for item in rcpt.host_receipts) == ALL_HOST_IDS
    assert {item.host_id for item in rcpt.host_receipts if item.outcome is OutcomeState.FAILED} == {"codex"}
    assert broken_toml.read_text(encoding="utf-8") == "[incomplete\n"
    assert json.loads(claude_config.read_text(encoding="utf-8")) == {"mcpServers": {"user": {}}}
    assert not dsh_entry.exists()
    assert shim_res.shim_path.is_file(), "Shared shim must NEVER be removed when any host uninstall fails"

    # 2. load_host_installers(platform_kind=WIN32) forwards %USERPROFILE%\.dsh
    win_home = tmp_path / "win_home"
    win_home.mkdir()
    monkeypatch.setenv("HOME", str(win_home))
    monkeypatch.setenv("USERPROFILE", str(win_home))
    monkeypatch.setenv("APPDATA", str(tmp_path / "win_roaming"))
    monkeypatch.delenv("DSH_HOME", raising=False)
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    win_drivers = install_installer.load_host_installers(platform_kind=PlatformKind.WIN32)
    assert win_drivers["dsh"].detect().config_dir == win_home / ".dsh"

    # 3. Wheelhouse 0-KB-units stderr [WARN] in install.sh + scripts/install.py
    repo_root = Path(__file__).resolve().parents[2]
    empty_wh = tmp_path / "wh_only"
    empty_wh.mkdir()
    (empty_wh / "mindie_agent-0.2.0-py3-none-any.whl").write_bytes(b"")
    installer_argv = (
        (sys.executable, "-B", "-X", "utf8", str(repo_root / "scripts" / "install.py"))
        if sys.platform == "win32"
        else ("sh", str(repo_root / "install.sh"))
    )
    proc = run_owned(ProcessSpec(
        argv=(
            *installer_argv,
            "--wheelhouse-dir",
            str(empty_wh),
            "--data-home",
            str(tmp_path / "sh_data"),
            "--config-home",
            str(tmp_path / "sh_cfg"),
            "--host",
            "auto",
            "--non-interactive",
        ),
        deadline=Deadline.from_timeout(30),
        env_overrides=(("MINDIE_PYTHON", sys.executable), ("MINDIE_INSTALL_STANDALONE", "1")),
        env_unset=("_MINDIE_NO_CORPORA_WARNED",),
    ))
    stderr = proc.stderr.decode("utf-8")
    assert "[WARN]" in stderr and "0 KB units" in stderr, stderr
    assert "--corpora" in stderr and "mindie kb sync --offline-bundle" in stderr
    _ = capsys.readouterr()
