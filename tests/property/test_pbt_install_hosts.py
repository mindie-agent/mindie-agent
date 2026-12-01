# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Class-level property-based invariants for install, uninstall, channel cache, and host verification.

Covers Swarm A defect classes:
- P0-1: Manifest-scoped `compile_all_plugins` ownership & refusal on unowned non-empty dirs.
- P0-2: `uninstall --purge-data` root ownership safety & selective managed-path purging.
- P1-1: Scoped `uninstall --host <h>` isolation preserving shared runtime, shims, and other hosts.
- P2-1 / RT-LIVE-006: Atomic URL-keyed channel cache isolation across check/write/read/apply.
- P2-3: Strict OMP symlink target and extension-entry verification.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import ExitCode, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind
from mindie_agent.install.api import ALL_HOST_IDS, HostDetection, HostId, HostInstallReceipt
from mindie_agent.install.channel import (
    CHANNEL_CACHE_ENTRY_SCHEMA,
    _channel_cache_path,
    channel_url_cache_key,
    normalize_channel_url,
    read_cached_channel_entry,
    write_cached_channel,
)
from mindie_agent.install.hosts import OmpHostInstaller, _verify_omp_link_state
from mindie_agent.install.installer import (
    UninstallOptions,
    uninstall_mindie_agent,
    validate_uninstall_roots,
)
from mindie_agent.install.plugins_gen import (
    PLUGINS_MANIFEST_FILENAME,
    PLUGINS_MANIFEST_SCHEMA,
    compile_all_plugins,
)
from mindie_agent.install.shim import LAUNCHER_HOMES_REL_PATH, POSIX_BIN_REL_PATH, SHIM_REL_PATH
from mindie_agent.install.updater import (
    CHANNEL_CACHE_TTL_S,
    apply_update,
    cas_switch_pointers,
    check_for_update,
)

from ._pbt import for_all


def _no_shrink(_value: Any) -> tuple[Any, ...]:
    return ()


def _snapshot_tree(root: Path) -> dict[str, tuple[str, bytes | str]]:
    """Capture a non-following deterministic snapshot of dirs, symlinks, and exact file bytes."""
    if not root.exists() and not root.is_symlink():
        return {}
    if root.is_symlink():
        return {".": ("symlink", os.readlink(root))}
    snap: dict[str, tuple[str, bytes | str]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for dname in list(dirnames):
            dp = cur / dname
            rel = dp.relative_to(root).as_posix()
            if dp.is_symlink():
                snap[rel] = ("symlink", os.readlink(dp))
                dirnames.remove(dname)
            else:
                snap[rel] = ("dir", "")
        for fname in filenames:
            fp = cur / fname
            rel = fp.relative_to(root).as_posix()
            if fp.is_symlink():
                snap[rel] = ("symlink", os.readlink(fp))
            else:
                snap[rel] = ("file", fp.read_bytes())
    return snap


def _write_tree_files(root: Path, files: tuple[tuple[str, bytes], ...]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, payload in files:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def _make_channel_json(version: str, revision: int, base_dir: Path) -> str:
    doc = {
        "schema": "mindie-release-channel/1",
        "version": version,
        "revision": revision,
        "published_at": "2026-11-30T00:00:00Z",
        "package": {
            "wheelhouse_url": (base_dir / f"mindie-agent-{version}-wheelhouse.tar.gz").as_uri(),
            "wheelhouse_sha256": "a" * 64,
            "wheelhouse_bytes": 1024,
            "sha256sums_url": (base_dir / "SHA256SUMS").as_uri(),
        },
        "corpora": {
            "repo": "Ascend/MindIE-Agent",
            "snapshot_tag": f"v{version}",
            "bundle_url": (base_dir / f"mindie-corpora-{version}.tar.gz").as_uri(),
            "bundle_sha256": "b" * 64,
            "bundle_bytes": 2048,
        },
        "host_compat": {hid: ">=0.1.0" for hid in ALL_HOST_IDS},
    }
    return json.dumps(doc, indent=2) + "\n"


def _seed_mindie_data_home(data_home: Path, slot_names: tuple[str, ...] = ("linux-x86_64-py311-0.1.0-abc12345",)) -> list[Path]:
    managed: list[Path] = []
    files: dict[Path, str] = {
        data_home / SHIM_REL_PATH: "#!/usr/bin/env python3\nprint('shim')\n",
        data_home / LAUNCHER_HOMES_REL_PATH: json.dumps({"data_home": str(data_home)}) + "\n",
        data_home / POSIX_BIN_REL_PATH: "#!/bin/sh\nexit 0\n",
        data_home / "runtime" / "pointers.json": json.dumps({"current": slot_names[0], "previous": None, "channel_revision": 1}) + "\n",
        data_home / "kb" / "feeds" / "active-pointer.json": json.dumps({"active": "r1"}) + "\n",
        data_home / "cache" / "update-state.json": json.dumps({"last_check_epoch": 1.0}) + "\n",
        data_home / "diagnostics" / "events.jsonl": '{"event":"ok"}\n',
        data_home / "campaigns" / "camp1.json": '{"id":"c1"}\n',
        data_home / "exp-ledger.sqlite3": "sqlite-placeholder",
    }
    for slot in slot_names:
        files[data_home / "runtime" / "runtimes" / slot / "ready.json"] = '{"ready":true}\n'
    for fp, text in files.items():
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(text, encoding="utf-8")
        managed.append(fp)
    return managed


def _seed_mindie_config_home(config_home: Path) -> list[Path]:
    files: dict[Path, str] = {
        config_home / "privacy.json": json.dumps({"tier": "local_only"}) + "\n",
        config_home / "config.json": json.dumps({"channel_url": "https://example.invalid/channel.json"}) + "\n",
        config_home / "machines.json": json.dumps({"machines": []}) + "\n",
        config_home / "state" / "remote-dev" / "known.json": json.dumps({"hosts": []}) + "\n",
        config_home / "ssh" / "id_ed25519": "PRIVATE-KEY-PLACEHOLDER\n",
    }
    managed: list[Path] = []
    for fp, text in files.items():
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(text, encoding="utf-8")
        managed.append(fp)
    return managed


def _gen_plugins_ownership_case(rng: random.Random) -> dict[str, Any]:
    unowned_mode = rng.choice(
        ("missing", "corrupt_json", "wrong_schema", "wrong_generator", "path_traversal", "repo_root_marker")
    )
    repo_marker = rng.choice((".git", "pyproject.toml", "mindie_agent"))
    host_pick = rng.choice(ALL_HOST_IDS)
    unowned_files: list[tuple[str, bytes]] = []
    for i in range(rng.randint(2, 4)):
        kind = rng.choice(("top", "nested", "host_sub"))
        tok = rng.randint(100, 999)
        if kind == "top":
            rel = f"user_note_{i}_{tok}.txt"
        elif kind == "nested":
            rel = f"custom_dir_{i}/sub_{tok}/payload.bin"
        else:
            rel = f"{host_pick}/user_custom_{i}_{tok}.md"
        unowned_files.append((rel, f"unowned-data-{i}-{tok}\n".encode()))

    extra_user_files: list[tuple[str, bytes]] = []
    for i in range(rng.randint(2, 4)):
        tok = rng.randint(100, 999)
        kind = rng.choice(("top", "nested", "host_sub"))
        if kind == "top":
            rel = f"user_keep_{i}_{tok}.txt"
        elif kind == "nested":
            rel = f"user_workspace_{i}/nested_{tok}/keep.json"
        else:
            rel = f"{rng.choice(ALL_HOST_IDS)}/user_keep_{i}_{tok}.txt"
        extra_user_files.append((rel, f"preserve-me-{i}-{tok}\n".encode()))

    stale_files: list[tuple[str, bytes]] = []
    for i in range(rng.randint(1, 3)):
        tok = rng.randint(100, 999)
        if rng.random() < 0.5:
            rel = f"obsolete_host_{i}_{tok}/old_bundle.json"
        else:
            rel = f"{rng.choice(ALL_HOST_IDS)}/stale_dir_{i}_{tok}/legacy.txt"
        stale_files.append((rel, f"stale-{i}-{tok}\n".encode()))

    return {
        "unowned_mode": unowned_mode,
        "repo_marker": repo_marker,
        "unowned_files": tuple(unowned_files),
        "extra_user_files": tuple(extra_user_files),
        "stale_files": tuple(stale_files),
        "mutate_generated": rng.random() < 0.6,
    }


def _gen_purge_safety_case(rng: random.Random) -> dict[str, Any]:
    reject_kind = rng.choice(
        (
            "broad_posix",
            "broad_win",
            "protected_env",
            "git_repo_dir",
            "git_repo_file",
            "symlink_root",
            "overlap_same",
            "overlap_cfg_ancestor",
            "overlap_cfg_in_runtime",
            "unowned_data",
            "unowned_config",
        )
    )
    broad_posix = rng.choice(
        (
            "/",
            "/tmp",
            "/usr/local",
            "/var/tmp",
            "/home/" + "alice",
            "/home/" + "alice/.local",
            "/home/" + "alice/.local/share",
            "/Users/" + "bob/.config",
        )
    )
    broad_win = rng.choice(
        (
            "C:\\",
            "C:\\Windows",
            "C:\\Users",
            "C:\\Users\\Alice",
            "C:\\Users\\Alice\\AppData",
            "C:\\Users\\Alice\\AppData\\Local",
            "C:\\Users\\Alice\\AppData\\Local\\Temp",
        )
    )
    env_key = rng.choice(("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR"))
    sentinels = tuple(
        (
            f"user_dir_{i}/sentinel_{rng.randint(100, 999)}.txt"
            if i % 2
            else f"sentinel_{i}_{rng.randint(100, 999)}.md",
            f"important-user-data-{i}-{rng.randint(1000, 9999)}\n".encode(),
        )
        for i in range(rng.randint(2, 4))
    )
    shared_data_user = tuple(
        (
            f"my_datasets_{i}/shard_{rng.randint(10, 99)}.csv"
            if i % 2
            else f"current/user_extra_{i}_{rng.randint(10, 99)}.txt",
            f"keep-data-user-{i}-{rng.randint(1000, 9999)}\n".encode(),
        )
        for i in range(rng.randint(2, 3))
    )
    shared_cfg_user = tuple(
        (
            rng.choice(
                (
                    f"user_prefs_{i}_{rng.randint(10, 99)}.toml",
                    f"notes_{i}/plan_{rng.randint(10, 99)}.md",
                    f"ssh/custom_key_{i}_{rng.randint(10, 99)}",
                    f"state/other_tool_{i}/db_{rng.randint(10, 99)}.json",
                )
            ),
            f"keep-cfg-user-{i}-{rng.randint(1000, 9999)}\n".encode(),
        )
        for i in range(rng.randint(2, 3))
    )
    return {
        "reject_kind": reject_kind,
        "broad_posix": broad_posix,
        "broad_win": broad_win,
        "env_key": env_key,
        "sentinels": sentinels,
        "shared_data_user": shared_data_user,
        "shared_cfg_user": shared_cfg_user,
    }


def _gen_scoped_host_case(rng: random.Random) -> dict[str, Any]:
    k = rng.randint(1, len(ALL_HOST_IDS) - 1) if rng.random() < 0.85 else len(ALL_HOST_IDS)
    selected = tuple(rng.sample(ALL_HOST_IDS, k=k))
    comma_joined = rng.random() < 0.45
    host_args: tuple[str, ...] = (",".join(selected),) if comma_joined else selected
    salt_a = f"{rng.randint(100000, 999999):x}"
    salt_b = f"{rng.randint(100000, 999999):x}"
    return {
        "selected": selected,
        "host_args": host_args,
        "slots": (
            f"linux-x86_64-py311-0.2.0-{salt_a}",
            f"linux-x86_64-py311-0.1.0-{salt_b}",
        ),
    }


def _gen_channel_cache_case(rng: random.Random) -> dict[str, Any]:
    tag_a = f"chan_a_{rng.randint(100, 999)}"
    tag_b = f"chan_b_{rng.randint(100, 999)}"
    while tag_b == tag_a:
        tag_b = f"chan_b_{rng.randint(100, 999)}"
    minor_a = rng.randint(2, 40)
    minor_b = rng.randint(2, 40)
    while minor_b == minor_a:
        minor_b = rng.randint(2, 40)
    patch_a = rng.randint(0, 9)
    patch_b = rng.randint(0, 9)
    ver_a = f"1.{minor_a}.{patch_a}"
    ver_a_new = f"1.{minor_a}.{patch_a + 1}"
    ver_b = f"2.{minor_b}.{patch_b}"
    rev_a = rng.randint(1, 50)
    rev_a_new = rev_a + rng.randint(1, 5)
    rev_b = rng.randint(51, 100)
    now_check = 1_850_000_000.0 + rng.randint(0, 100_000)
    t_a_stale = now_check - (CHANNEL_CACHE_TTL_S + rng.uniform(5.0, 3600.0))
    t_b_fresh = now_check - rng.uniform(5.0, CHANNEL_CACHE_TTL_S - 120.0)
    corrupt_kind = rng.choice(
        (
            "cross_url_copy",
            "swapped_channel_url",
            "swapped_url_key",
            "wrong_schema",
            "corrupt_json",
            "negative_timestamp",
            "bool_timestamp",
            "corrupt_raw_json",
        )
    )
    return {
        "tag_a": tag_a,
        "tag_b": tag_b,
        "ver_a": ver_a,
        "ver_a_new": ver_a_new,
        "ver_b": ver_b,
        "rev_a": rev_a,
        "rev_a_new": rev_a_new,
        "rev_b": rev_b,
        "now_check": now_check,
        "t_a_stale": t_a_stale,
        "t_b_fresh": t_b_fresh,
        "corrupt_kind": corrupt_kind,
    }


def _gen_omp_symlink_case(rng: random.Random) -> dict[str, Any]:
    pkg_layout = rng.choice(("omp_extensions", "omp_multi_extensions", "main_field", "default_index"))
    registry_mode = rng.choice(("nm_and_pkg_json", "nm_and_lock_json"))
    fault_mode = rng.choice(
        (
            "dangling_symlink",
            "wrong_target_dir",
            "wrong_target_file",
            "missing_extension",
            "dangling_extension_symlink",
            "dir_extension_entry",
            "invalid_utf8_extension",
            "chmod_unreadable_extension",
            "escaping_extension",
        )
    )
    return {
        "pkg_layout": pkg_layout,
        "registry_mode": registry_mode,
        "fault_mode": fault_mode,
        "token": f"{rng.randint(1000, 9999)}",
    }


class _StubHostDriver:
    """Deterministic per-host stub driver that mutates only its own MindIE marker file."""

    def __init__(self, host_id: HostId, cfg_dir: Path, calls: list[HostId]) -> None:
        self.host_id: HostId = host_id
        self._cfg_dir = cfg_dir
        self._calls = calls

    def detect(self) -> HostDetection:
        return HostDetection(
            host_id=self.host_id,
            installed=True,
            binary_path=None,
            config_dir=self._cfg_dir,
            detected_version="1.0.0",
        )

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        self._calls.append(self.host_id)
        marker = self._cfg_dir / "mindie_marker.json"
        touched: tuple[Path, ...] = (marker,) if marker.exists() else ()
        if not dry_run and marker.exists():
            marker.unlink()
        return HostInstallReceipt(
            host_id=self.host_id,
            outcome=OutcomeState.SUCCEEDED,
            written_paths=touched,
            verified=True,
            message=f"unregistered {self.host_id}",
        )


@pytest.mark.tier1
def test_pbt_p0_1_compile_all_plugins_manifest_scoped_ownership(tmp_path: Path) -> None:
    """P0-1: compile_all_plugins refuses unowned non-empty dirs and preserves unowned files in owned dirs."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"p0_1_{idx}"

        # Part 1: Non-empty dir without a valid manifest (or repo root) MUST fail before mutating anything.
        unowned_dir = case_dir / "unowned"
        _write_tree_files(unowned_dir, sample["unowned_files"])
        mode = sample["unowned_mode"]
        manifest_file = unowned_dir / PLUGINS_MANIFEST_FILENAME
        if mode == "corrupt_json":
            manifest_file.write_text("{not-valid-json", encoding="utf-8")
        elif mode == "wrong_schema":
            manifest_file.write_text(
                json.dumps({"schema": "other-manifest/1", "generator": "mindie_agent.install.plugins_gen", "files": []}),
                encoding="utf-8",
            )
        elif mode == "wrong_generator":
            manifest_file.write_text(
                json.dumps({"schema": PLUGINS_MANIFEST_SCHEMA, "generator": "evil.generator", "files": []}),
                encoding="utf-8",
            )
        elif mode == "path_traversal":
            manifest_file.write_text(
                json.dumps(
                    {
                        "schema": PLUGINS_MANIFEST_SCHEMA,
                        "generator": "mindie_agent.install.plugins_gen",
                        "files": ["../escape.txt"],
                    }
                ),
                encoding="utf-8",
            )
        elif mode == "repo_root_marker":
            marker = unowned_dir / sample["repo_marker"]
            if sample["repo_marker"] == "pyproject.toml":
                marker.write_text("[project]\nname = 'x'\n", encoding="utf-8")
            else:
                marker.mkdir(parents=True, exist_ok=True)
                (marker / "keep").write_text("1", encoding="utf-8")
            manifest_file.write_text(
                json.dumps(
                    {
                        "schema": PLUGINS_MANIFEST_SCHEMA,
                        "generator": "mindie_agent.install.plugins_gen",
                        "files": [],
                    }
                ),
                encoding="utf-8",
            )

        before_unowned = _snapshot_tree(unowned_dir)
        with pytest.raises(ValueError):
            compile_all_plugins(unowned_dir, check_only=False)
        assert _snapshot_tree(unowned_dir) == before_unowned, (
            f"compile_all_plugins mutated unowned directory (mode={mode!r})"
        )

        # Part 2: Manifest-owned dir preserves all unrecognized user files while pruning stale manifest entries.
        owned_dir = case_dir / "owned"
        first = compile_all_plugins(owned_dir, check_only=False)
        assert first.ok is True
        owned_manifest = owned_dir / PLUGINS_MANIFEST_FILENAME
        manifest_doc = json.loads(owned_manifest.read_text(encoding="utf-8"))
        assert manifest_doc["schema"] == PLUGINS_MANIFEST_SCHEMA
        generated_set = set(manifest_doc["files"])

        extra_user_files: tuple[tuple[str, bytes], ...] = tuple(
            (rel, payload) for rel, payload in sample["extra_user_files"] if rel not in generated_set
        )
        assert extra_user_files
        _write_tree_files(owned_dir, extra_user_files)

        stale_files: tuple[tuple[str, bytes], ...] = tuple(
            (rel, payload) for rel, payload in sample["stale_files"] if rel not in generated_set
        )
        _write_tree_files(owned_dir, stale_files)
        manifest_doc["files"] = sorted(generated_set | {rel for rel, _ in stale_files})
        owned_manifest.write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")

        if sample["mutate_generated"]:
            sample_gen_rel = sorted(generated_set)[0]
            (owned_dir / sample_gen_rel).write_text("# drifted-by-pbt\n", encoding="utf-8")

        second = compile_all_plugins(owned_dir, check_only=False)
        assert second.ok is True

        for rel, payload in extra_user_files:
            fp = owned_dir / rel
            assert fp.is_file(), f"Unowned user file was deleted: {rel}"
            assert fp.read_bytes() == payload, f"Unowned user file was modified: {rel}"

        for stale_rel, _ in stale_files:
            assert not (owned_dir / stale_rel).exists(), f"Stale manifest-owned file was not pruned: {stale_rel}"

        refreshed_manifest = json.loads(owned_manifest.read_text(encoding="utf-8"))
        assert set(refreshed_manifest["files"]) == generated_set

        # check_only=True MUST report zero drift on generated bundles + manifest, listing only unowned extras.
        chk_with_user = compile_all_plugins(owned_dir, check_only=True)
        assert chk_with_user.drifted_files == (), f"Unexpected bundle drift: {chk_with_user.drifted_files}"
        assert set(chk_with_user.extra_files) == {rel for rel, _ in extra_user_files}

        # Once unowned user files are removed, check_only=True MUST be completely clean (ok=True, 0 drift, 0 extra).
        for rel, _ in extra_user_files:
            fp = owned_dir / rel
            fp.unlink()
            parent = fp.parent
            while parent != owned_dir and parent.is_relative_to(owned_dir):
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        chk_clean = compile_all_plugins(owned_dir, check_only=True)
        assert chk_clean.ok is True
        assert chk_clean.drifted_files == ()
        assert chk_clean.extra_files == ()

    for_all(_gen_plugins_ownership_case, _prop, examples=16, name="p0_1_compile_all_plugins_ownership", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_p0_2_uninstall_purge_data_root_ownership_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: --purge-data rejects unsafe/unowned roots untouched and purges ONLY managed MindIE paths."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"p0_2_{idx}"
        kind = sample["reject_kind"]

        # Part 1: Arbitrary/broad/system/protected/unowned/overlapping/git-repo/symlink roots MUST be rejected untouched.
        if kind == "broad_posix":
            safe_other = case_dir / "safe_other"
            for d_in, c_in in ((sample["broad_posix"], safe_other), (safe_other, sample["broad_posix"])):
                with pytest.raises(PreconditionError) as exc_info:
                    validate_uninstall_roots(d_in, c_in, purge_data=True, platform_kind=PlatformKind.LINUX)
                assert exc_info.value.error_code == "UNSAFE_UNINSTALL_ROOT"
        elif kind == "broad_win":
            safe_other = "C:\\Users\\Alice\\AppData\\Local\\mindie-agent-dedicated"
            for d_in, c_in in ((sample["broad_win"], safe_other), (safe_other, sample["broad_win"])):
                with pytest.raises(PreconditionError) as exc_info:
                    validate_uninstall_roots(d_in, c_in, purge_data=True, platform_kind=PlatformKind.WIN32)
                assert exc_info.value.error_code == "UNSAFE_UNINSTALL_ROOT"
        elif kind == "protected_env":
            prot_dir = case_dir / "protected_env_root"
            safe_cfg = case_dir / "safe_cfg"
            _seed_mindie_data_home(prot_dir)
            _write_tree_files(prot_dir, sample["sentinels"])
            _seed_mindie_config_home(safe_cfg)
            before_prot = _snapshot_tree(prot_dir)
            before_cfg = _snapshot_tree(safe_cfg)
            with monkeypatch.context() as mp:
                mp.setenv(sample["env_key"], str(prot_dir))
                with pytest.raises(PreconditionError) as exc_info:
                    uninstall_mindie_agent(
                        UninstallOptions(
                            hosts=("all",),
                            purge_data=True,
                            data_home=prot_dir,
                            config_home=safe_cfg,
                        ),
                        host_installers={},
                    )
                assert exc_info.value.error_code == "UNSAFE_UNINSTALL_ROOT"
            assert _snapshot_tree(prot_dir) == before_prot
            assert _snapshot_tree(safe_cfg) == before_cfg
        else:
            bad_data = case_dir / "rej_data"
            bad_cfg = case_dir / "rej_cfg"
            extra_watch: Path | None = None
            expected_code = "UNSAFE_UNINSTALL_ROOT"

            if kind in ("git_repo_dir", "git_repo_file"):
                _seed_mindie_data_home(bad_data)
                _write_tree_files(bad_data, sample["sentinels"])
                _seed_mindie_config_home(bad_cfg)
                if kind == "git_repo_dir":
                    (bad_data / ".git").mkdir(parents=True, exist_ok=True)
                    (bad_data / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
                else:
                    (bad_data / ".git").write_text("gitdir: ../repo/.git/worktrees/wt\n", encoding="utf-8")
            elif kind == "symlink_root":
                real_target = case_dir / "real_target"
                _seed_mindie_data_home(real_target)
                _write_tree_files(real_target, sample["sentinels"])
                bad_data.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(real_target, bad_data)
                _seed_mindie_config_home(bad_cfg)
                extra_watch = real_target
            elif kind == "overlap_same":
                _seed_mindie_data_home(bad_data)
                _seed_mindie_config_home(bad_data)
                _write_tree_files(bad_data, sample["sentinels"])
                bad_cfg = bad_data
            elif kind == "overlap_cfg_ancestor":
                bad_cfg = case_dir / "ancestor_root"
                bad_data = bad_cfg / "nested_data"
                _seed_mindie_config_home(bad_cfg)
                _seed_mindie_data_home(bad_data)
                _write_tree_files(bad_cfg, sample["sentinels"])
            elif kind == "overlap_cfg_in_runtime":
                bad_data = case_dir / "rt_data"
                bad_cfg = bad_data / "runtime" / "nested_cfg"
                _seed_mindie_data_home(bad_data)
                _seed_mindie_config_home(bad_cfg)
                _write_tree_files(bad_data, sample["sentinels"])
            elif kind == "unowned_data":
                _write_tree_files(bad_data, sample["sentinels"])
                _seed_mindie_config_home(bad_cfg)
                expected_code = "UNOWNED_UNINSTALL_ROOT"
            elif kind == "unowned_config":
                _seed_mindie_data_home(bad_data)
                _write_tree_files(bad_cfg, sample["sentinels"])
                (bad_cfg / "config.json").write_text(json.dumps({"theme": "dark", "tabSize": 2}) + "\n", encoding="utf-8")
                expected_code = "UNOWNED_UNINSTALL_ROOT"

            before_data = _snapshot_tree(bad_data)
            before_cfg = _snapshot_tree(bad_cfg)
            before_watch = _snapshot_tree(extra_watch) if extra_watch is not None else None

            with pytest.raises(PreconditionError) as exc_info:
                uninstall_mindie_agent(
                    UninstallOptions(
                        hosts=("all",),
                        purge_data=True,
                        data_home=bad_data,
                        config_home=bad_cfg,
                    ),
                    host_installers={},
                )
            assert exc_info.value.error_code == expected_code, (
                f"Expected {expected_code} for kind={kind!r}, got {exc_info.value.error_code!r}"
            )
            assert _snapshot_tree(bad_data) == before_data, f"data_home mutated on rejected kind={kind!r}"
            assert _snapshot_tree(bad_cfg) == before_cfg, f"config_home mutated on rejected kind={kind!r}"
            if extra_watch is not None:
                assert _snapshot_tree(extra_watch) == before_watch

        # Part 2: Shared dir containing MindIE managed paths + random unrelated user files removes ONLY MindIE paths.
        shared_data = case_dir / "shared_data"
        shared_cfg = case_dir / "shared_cfg"
        managed_data_paths = _seed_mindie_data_home(shared_data)
        managed_cfg_paths = _seed_mindie_config_home(shared_cfg)
        _write_tree_files(shared_data, sample["shared_data_user"])
        _write_tree_files(shared_cfg, sample["shared_cfg_user"])

        receipt = uninstall_mindie_agent(
            UninstallOptions(
                hosts=("all",),
                purge_data=True,
                data_home=shared_data,
                config_home=shared_cfg,
            ),
            host_installers={},
        )
        assert receipt.outcome is OutcomeState.SUCCEEDED
        assert receipt.exit_code is ExitCode.OK

        for mp in (*managed_data_paths, *managed_cfg_paths):
            assert not mp.exists(), f"Managed MindIE path was not purged: {mp}"
        for rel, payload in sample["shared_data_user"]:
            fp = shared_data / rel
            assert fp.is_file(), f"Unrelated user file in data_home was deleted: {rel}"
            assert fp.read_bytes() == payload, f"Unrelated user file in data_home was modified: {rel}"
        for rel, payload in sample["shared_cfg_user"]:
            fp = shared_cfg / rel
            assert fp.is_file(), f"Unrelated user file in config_home was deleted: {rel}"
            assert fp.read_bytes() == payload, f"Unrelated user file in config_home was modified: {rel}"

    for_all(_gen_purge_safety_case, _prop, examples=28, name="p0_2_uninstall_purge_root_safety", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_p1_1_scoped_host_uninstall_preserves_shared_runtime_and_other_hosts(tmp_path: Path) -> None:
    """P1-1: Scoped uninstall --host <subset> preserves shared shims/pointers/slots/other hosts and rejects --purge-data."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"p1_1_{idx}"
        data_home = case_dir / "mindie_data"
        config_home = case_dir / "mindie_cfg"
        hosts_root = case_dir / "hosts"

        _seed_mindie_data_home(data_home, slot_names=sample["slots"])
        _seed_mindie_config_home(config_home)

        calls: list[HostId] = []
        drivers: dict[HostId, _StubHostDriver] = {}
        for hid in ALL_HOST_IDS:
            hdir = hosts_root / hid
            hdir.mkdir(parents=True, exist_ok=True)
            (hdir / "user_settings.json").write_text(
                json.dumps({"host": hid, "user_owned": True}) + "\n", encoding="utf-8"
            )
            (hdir / "mindie_marker.json").write_text(json.dumps({"host": hid}) + "\n", encoding="utf-8")
            drivers[hid] = _StubHostDriver(hid, hdir, calls)

        selected: tuple[HostId, ...] = sample["selected"]
        selected_set = set(selected)
        host_args: tuple[str, ...] = sample["host_args"]

        before_data = _snapshot_tree(data_home)
        before_cfg = _snapshot_tree(config_home)
        before_all_hosts = {hid: _snapshot_tree(hosts_root / hid) for hid in ALL_HOST_IDS}

        # Scoped --host + --purge-data MUST be rejected before touching ANY host or file.
        with pytest.raises(PreconditionError) as exc_info:
            uninstall_mindie_agent(
                UninstallOptions(
                    hosts=host_args,
                    purge_data=True,
                    data_home=data_home,
                    config_home=config_home,
                ),
                host_installers=drivers,
            )
        assert exc_info.value.error_code == "SCOPED_HOST_PURGE_FORBIDDEN"
        assert calls == [], f"No host driver may run on rejected scoped purge, ran: {calls}"
        assert _snapshot_tree(data_home) == before_data
        assert _snapshot_tree(config_home) == before_cfg
        for hid in ALL_HOST_IDS:
            assert _snapshot_tree(hosts_root / hid) == before_all_hosts[hid]

        # Scoped --host without --purge-data unregisters ONLY selected hosts and leaves all shared state untouched.
        receipt = uninstall_mindie_agent(
            UninstallOptions(
                hosts=host_args,
                purge_data=False,
                data_home=data_home,
                config_home=config_home,
            ),
            host_installers=drivers,
        )
        assert receipt.outcome is OutcomeState.SUCCEEDED
        assert receipt.exit_code is ExitCode.OK
        assert receipt.removed_paths == ()
        assert receipt.removed_slots == ()
        assert receipt.skipped_in_use == ()
        assert tuple(hr.host_id for hr in receipt.host_receipts) == selected
        assert set(calls) == selected_set

        assert _snapshot_tree(data_home) == before_data, "Scoped host uninstall modified shared data_home/shims/slots"
        assert _snapshot_tree(config_home) == before_cfg, "Scoped host uninstall modified config_home"

        for hid in ALL_HOST_IDS:
            if hid in selected_set:
                assert not (hosts_root / hid / "mindie_marker.json").exists()
                assert (hosts_root / hid / "user_settings.json").is_file()
            else:
                assert _snapshot_tree(hosts_root / hid) == before_all_hosts[hid], (
                    f"Unselected host {hid!r} was modified during scoped uninstall of {selected}"
                )

    for_all(_gen_scoped_host_case, _prop, examples=28, name="p1_1_scoped_host_uninstall_isolation", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_p2_1_atomic_url_keyed_channel_cache_isolation(tmp_path: Path) -> None:
    """P2-1 / RT-LIVE-006: Atomic URL-keyed channel cache prevents cross-URL payload/freshness poisoning."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"p2_1_{idx}"
        data_home = case_dir / "data"
        cache_home = case_dir / "cache"
        dir_a = case_dir / sample["tag_a"]
        dir_b = case_dir / sample["tag_b"]
        dir_a.mkdir(parents=True, exist_ok=True)
        dir_b.mkdir(parents=True, exist_ok=True)

        chan_a = dir_a / "release-channel.json"
        chan_b = dir_b / "release-channel.json"
        raw_a = _make_channel_json(sample["ver_a"], sample["rev_a"], dir_a)
        raw_b = _make_channel_json(sample["ver_b"], sample["rev_b"], dir_b)
        chan_a.write_text(raw_a, encoding="utf-8")
        chan_b.write_text(raw_b, encoding="utf-8")

        url_a = chan_a.as_uri()
        url_b = chan_b.as_uri()
        assert normalize_channel_url(url_a) != normalize_channel_url(url_b)
        assert channel_url_cache_key(url_a) != channel_url_cache_key(url_b)

        # 1. Atomic write/read isolation & freshness binding per URL key.
        path_a = write_cached_channel(
            raw_a,
            channel_url=url_a,
            cached_at_epoch=sample["t_a_stale"],
            cache_home=cache_home,
            allow_file_url=True,
        )
        path_b = write_cached_channel(
            raw_b,
            channel_url=url_b,
            cached_at_epoch=sample["t_b_fresh"],
            cache_home=cache_home,
            allow_file_url=True,
        )
        assert path_a != path_b

        ent_a = read_cached_channel_entry(channel_url=url_a, cache_home=cache_home, allow_file_url=True)
        ent_b = read_cached_channel_entry(channel_url=url_b, cache_home=cache_home, allow_file_url=True)
        assert ent_a is not None and ent_b is not None
        assert (ent_a.channel.version, ent_a.channel.revision, ent_a.cached_at_epoch) == (
            sample["ver_a"],
            sample["rev_a"],
            sample["t_a_stale"],
        )
        assert (ent_b.channel.version, ent_b.channel.revision, ent_b.cached_at_epoch) == (
            sample["ver_b"],
            sample["rev_b"],
            sample["t_b_fresh"],
        )

        # Stale A MUST expire under TTL even while B is fresh, and B MUST stay fresh.
        assert (
            read_cached_channel_entry(
                channel_url=url_a,
                cache_home=cache_home,
                allow_file_url=True,
                max_age_s=CHANNEL_CACHE_TTL_S,
                now_epoch=sample["now_check"],
            )
            is None
        )
        fresh_b = read_cached_channel_entry(
            channel_url=url_b,
            cache_home=cache_home,
            allow_file_url=True,
            max_age_s=CHANNEL_CACHE_TTL_S,
            now_epoch=sample["now_check"],
        )
        assert fresh_b is not None
        assert fresh_b.channel.version == sample["ver_b"]
        assert fresh_b.cached_at_epoch == sample["t_b_fresh"]

        # 2. check_for_update refreshes stale A without touching B, then serves fresh B from B's own cache.
        raw_a_new = _make_channel_json(sample["ver_a_new"], sample["rev_a_new"], dir_a)
        chan_a.write_text(raw_a_new, encoding="utf-8")

        res_a = check_for_update(
            channel_url=url_a,
            data_home=data_home,
            cache_home=cache_home,
            allow_file_url=True,
            force=False,
            now_epoch=sample["now_check"],
        )
        assert res_a.ok is True
        assert res_a.from_cache is False
        assert res_a.available_version == sample["ver_a_new"]
        assert res_a.available_revision == sample["rev_a_new"]

        ent_b_after_a = read_cached_channel_entry(channel_url=url_b, cache_home=cache_home, allow_file_url=True)
        assert ent_b_after_a is not None
        assert (ent_b_after_a.channel.version, ent_b_after_a.channel.revision, ent_b_after_a.cached_at_epoch) == (
            sample["ver_b"],
            sample["rev_b"],
            sample["t_b_fresh"],
        )

        res_b = check_for_update(
            channel_url=url_b,
            data_home=data_home,
            cache_home=cache_home,
            allow_file_url=True,
            force=False,
            now_epoch=sample["now_check"] + 1.0,
        )
        assert res_b.ok is True
        assert res_b.from_cache is True
        assert res_b.available_version == sample["ver_b"]
        assert res_b.available_revision == sample["rev_b"]

        # 3. apply_update channel publication updates ONLY its own URL key and never cross-pairs B.
        apply_data = case_dir / "apply_data"
        slot_id = "linux-x86_64-py311-99.0.0-deadbeef"
        (apply_data / "runtime" / "runtimes" / slot_id).mkdir(parents=True, exist_ok=True)
        cas_switch_pointers(data_home=apply_data, new_current=slot_id, channel_revision=999)
        raw_a_apply = _make_channel_json(sample["ver_a"], sample["rev_a"], dir_a)
        chan_a.write_text(raw_a_apply, encoding="utf-8")

        apply_res = apply_update(
            data_home=apply_data,
            cache_home=cache_home,
            channel_url=url_a,
            allow_file_url=True,
            refresh_hosts=False,
        )
        assert apply_res.outcome is OutcomeState.SUCCEEDED
        ent_a_post = read_cached_channel_entry(channel_url=url_a, cache_home=cache_home, allow_file_url=True)
        ent_b_post = read_cached_channel_entry(channel_url=url_b, cache_home=cache_home, allow_file_url=True)
        assert ent_a_post is not None and ent_b_post is not None
        assert (ent_a_post.channel.version, ent_a_post.channel.revision) == (sample["ver_a"], sample["rev_a"])
        assert (ent_b_post.channel.version, ent_b_post.channel.revision, ent_b_post.cached_at_epoch) == (
            sample["ver_b"],
            sample["rev_b"],
            sample["t_b_fresh"],
        )

        # 4. URL-key mismatch or envelope corruption on A MUST be rejected while B stays intact.
        cache_a_path = _channel_cache_path(cache_home, url_a)
        cache_b_path = _channel_cache_path(cache_home, url_b)
        corrupt_kind = sample["corrupt_kind"]
        valid_a_env = json.loads(cache_a_path.read_text(encoding="utf-8"))

        if corrupt_kind == "cross_url_copy":
            cache_a_path.write_text(cache_b_path.read_text(encoding="utf-8"), encoding="utf-8")
        elif corrupt_kind == "swapped_channel_url":
            valid_a_env["channel_url"] = normalize_channel_url(url_b)
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")
        elif corrupt_kind == "swapped_url_key":
            valid_a_env["url_key"] = channel_url_cache_key(url_b)
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")
        elif corrupt_kind == "wrong_schema":
            valid_a_env["schema"] = f"{CHANNEL_CACHE_ENTRY_SCHEMA}-wrong"
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")
        elif corrupt_kind == "corrupt_json":
            cache_a_path.write_text("{corrupt-json", encoding="utf-8")
        elif corrupt_kind == "negative_timestamp":
            valid_a_env["cached_at_epoch"] = -42.5
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")
        elif corrupt_kind == "bool_timestamp":
            valid_a_env["cached_at_epoch"] = True
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")
        elif corrupt_kind == "corrupt_raw_json":
            valid_a_env["raw_json"] = '{"schema":"invalid"}'
            cache_a_path.write_text(json.dumps(valid_a_env) + "\n", encoding="utf-8")

        assert (
            read_cached_channel_entry(channel_url=url_a, cache_home=cache_home, allow_file_url=True)
            is None
        ), f"Corrupt/mismatched cache entry ({corrupt_kind!r}) was not rejected"

        still_b = read_cached_channel_entry(channel_url=url_b, cache_home=cache_home, allow_file_url=True)
        assert still_b is not None
        assert still_b.channel.version == sample["ver_b"]
        assert still_b.cached_at_epoch == sample["t_b_fresh"]

    for_all(_gen_channel_cache_case, _prop, examples=28, name="p2_1_url_keyed_channel_cache_isolation", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_p2_3_strict_omp_symlink_target_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-3: Strict OMP symlink target and extension-entry checks reject every broken link/entry and accept valid ones."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        case_dir = tmp_path / f"p2_3_{idx}"
        data_home = case_dir / "data"
        cfg_dir = case_dir / "omp_home"
        plugin_dir = data_home / "plugins" / "omp"
        plugin_dir.mkdir(parents=True, exist_ok=True)
        cfg_dir.mkdir(parents=True, exist_ok=True)

        import sys
        from mindie_agent.install.hosts import build_host_mcp_command
        from mindie_agent.install.shim import write_shim_and_wrapper

        cfg_home = case_dir / "config"
        shim_res = write_shim_and_wrapper(
            data_home=data_home,
            config_home=cfg_home,
            platform_kind=PlatformKind.LINUX,
            signed_python=Path(sys.executable),
        )
        shim_path = shim_res.shim_path

        fake_omp_bin = case_dir / "bin" / "omp"
        fake_omp_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_omp_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_omp_bin.chmod(0o755)

        tok = sample["token"]
        mcp_cmd = build_host_mcp_command(
            "omp",
            shim_path=shim_path,
            signed_python=shim_res.signed_python,
            platform_kind=PlatformKind.LINUX,
        )
        mcp_doc = {
            "mcpServers": {
                "mindie-agent": {
                    "command": mcp_cmd[0],
                    "args": list(mcp_cmd[1:]),
                    "timeout": 660000,
                    "env": {"PYTHONUTF8": "1"},
                }
            }
        }
        (plugin_dir / ".mcp.json").write_text(json.dumps(mcp_doc, indent=2) + "\n", encoding="utf-8")
        vendor_entry = plugin_dir / "vendor" / "mindie-host-js" / "index.mjs"
        vendor_entry.parent.mkdir(parents=True, exist_ok=True)
        vendor_entry.write_text("export const ok = true;\n", encoding="utf-8")

        layout = sample["pkg_layout"]
        if layout == "omp_extensions":
            ext_rels = (f"./src/ext_{tok}.ts",)
            pkg_doc: dict[str, Any] = {
                "name": "@mindie-agent/omp-plugin",
                "version": "0.1.0",
                "omp": {"extensions": list(ext_rels)},
            }
        elif layout == "omp_multi_extensions":
            ext_rels = ("./index.ts", f"./src/extra_{tok}.ts")
            pkg_doc = {
                "name": "@mindie-agent/omp-plugin",
                "version": "0.1.0",
                "omp": {"extensions": list(ext_rels)},
            }
        elif layout == "main_field":
            ext_rels = (f"./main_{tok}.ts",)
            pkg_doc = {
                "name": "@mindie-agent/omp-plugin",
                "version": "0.1.0",
                "main": ext_rels[0],
            }
        else:
            ext_rels = ("./index.ts",)
            pkg_doc = {"name": "@mindie-agent/omp-plugin", "version": "0.1.0"}

        (plugin_dir / "package.json").write_text(json.dumps(pkg_doc, indent=2) + "\n", encoding="utf-8")
        for rel in ext_rels:
            ext_fp = plugin_dir / rel
            ext_fp.parent.mkdir(parents=True, exist_ok=True)
            ext_fp.write_text(f"export const ext = '{tok}';\n", encoding="utf-8")

        nm_link = cfg_dir / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"
        nm_link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(plugin_dir, nm_link)

        reg_mode = sample["registry_mode"]
        if reg_mode == "nm_and_pkg_json":
            (cfg_dir / "plugins" / "package.json").write_text(
                json.dumps({"dependencies": {"@mindie-agent/omp-plugin": f"file:{plugin_dir}"}}) + "\n",
                encoding="utf-8",
            )
        elif reg_mode == "nm_and_lock_json":
            (cfg_dir / "plugins" / "omp-plugins.lock.json").write_text(
                json.dumps({"plugins": {"@mindie-agent/omp-plugin": {"path": str(plugin_dir), "enabled": True}}}) + "\n",
                encoding="utf-8",
            )

        installer = OmpHostInstaller(platform_kind=PlatformKind.LINUX)
        detection = HostDetection(
            host_id="omp",
            installed=True,
            binary_path=fake_omp_bin,
            config_dir=cfg_dir,
            detected_version="19.3.0",
        )

        chmod_restore: Path | None = None
        try:
            with monkeypatch.context() as mp:
                mp.setenv("MINDIE_DATA_HOME", str(data_home))
                mp.setenv("OMP_HOME", str(cfg_dir))

                # Baseline valid symlink -> expected plugin_dir with readable extension entries MUST pass.
                ok_valid, _, valid_detail = _verify_omp_link_state(cfg_dir, plugin_dir)
                assert ok_valid is True, f"Valid OMP symlink failed _verify_omp_link_state: {valid_detail}"
                valid_health = installer.verify_readonly(detection)
                assert valid_health.status == "healthy", f"Valid OMP install not healthy: {valid_health}"

                # Inject randomized symlink or extension-entry fault; BOTH verifiers MUST reject it.
                fault = sample["fault_mode"]
                target_ext = plugin_dir / ext_rels[-1]

                if fault == "dangling_symlink":
                    nm_link.unlink()
                    os.symlink(case_dir / f"does_not_exist_{tok}", nm_link)
                elif fault == "wrong_target_dir":
                    other_dir = case_dir / f"other_plugin_{tok}"
                    other_dir.mkdir(parents=True, exist_ok=True)
                    (other_dir / "package.json").write_text(
                        json.dumps({"name": "@other/plugin", "main": "./index.ts"}) + "\n",
                        encoding="utf-8",
                    )
                    (other_dir / "index.ts").write_text("export const wrong = true;\n", encoding="utf-8")
                    nm_link.unlink()
                    os.symlink(other_dir, nm_link)
                elif fault == "wrong_target_file":
                    some_file = case_dir / f"not_a_dir_{tok}.txt"
                    some_file.write_text("plain-file\n", encoding="utf-8")
                    nm_link.unlink()
                    os.symlink(some_file, nm_link)
                elif fault == "missing_extension":
                    target_ext.unlink()
                elif fault == "dangling_extension_symlink":
                    target_ext.unlink()
                    os.symlink(case_dir / f"missing_ext_target_{tok}.ts", target_ext)
                elif fault == "dir_extension_entry":
                    target_ext.unlink()
                    target_ext.mkdir(parents=True, exist_ok=True)
                elif fault == "invalid_utf8_extension":
                    target_ext.write_bytes(b"\xff\xfe\x00\x80\x81")
                elif fault == "chmod_unreadable_extension":
                    if hasattr(os, "geteuid") and os.geteuid() != 0:
                        target_ext.chmod(0o000)
                        chmod_restore = target_ext
                    else:
                        target_ext.write_bytes(b"\xff\xfe\x00\x80")
                elif fault == "escaping_extension":
                    outside = data_home / "plugins" / f"escape_{tok}.ts"
                    outside.write_text("export const escaped = true;\n", encoding="utf-8")
                    escaped_pkg = {
                        "name": "@mindie-agent/omp-plugin",
                        "version": "0.1.0",
                        "omp": {"extensions": [f"../escape_{tok}.ts"]},
                    }
                    (plugin_dir / "package.json").write_text(json.dumps(escaped_pkg, indent=2) + "\n", encoding="utf-8")

                ok_bad, _, bad_detail = _verify_omp_link_state(cfg_dir, plugin_dir)
                assert ok_bad is False, f"Fault {fault!r} unexpectedly passed _verify_omp_link_state: {bad_detail}"
                bad_health = installer.verify_readonly(detection)
                assert bad_health.status != "healthy", f"Fault {fault!r} unexpectedly returned healthy: {bad_health}"
                assert bad_health.status == "misconfigured", (
                    f"Expected misconfigured for fault {fault!r}, got {bad_health.status!r}: {bad_health.details}"
                )
        finally:
            if chmod_restore is not None and chmod_restore.exists():
                chmod_restore.chmod(0o600)

    for_all(_gen_omp_symlink_case, _prop, examples=32, name="p2_3_strict_omp_symlink_verification", shrink=_no_shrink)
