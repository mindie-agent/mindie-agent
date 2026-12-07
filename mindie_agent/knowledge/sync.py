# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Single-bundle/mirror atomic corpus sync that never mutates kb_root/local/.

[Invariants]
- Routes all outbound HTTP & git transport via core.net (6-level CA, proxy/NO_PROXY, offline
  gate, HTML interstitial fail-closed classification, GIT_SSL_CAINFO, zero TLS downgrade).
- Uses compact feeds/r/<sha16> release layout + to_win_extended_path() to prevent Win11 MAX_PATH
  overflows (RC2-WIN11-KB-MAXPATH-006 / ENT-GAP-012).
- Strictly zero-trust & single-pass (PERF-011): verifies SHA-256, rejects missing SHA256SUMS
  entries, extracts via core.io.safe_extract_archive, rejects scripts/symlinks, validates
  mindie-corpus/3 + GradedUnit schema + acyclic DAG once and reuses parsed units in build_snapshot.
- Physically never touches kb_root/local/; retains Active + Rollback (<=2) via retire_to_trash.
[Timeouts & Locks] Enforces caller Deadline on HTTP, git clone, and SQLite backoff writes.
[Side-Effect Policy] On any error, active feeds/ and snapshots/ stay untouched.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindie_agent.contracts.digest import lookup_sha256sum, parse_sha256sums
from mindie_agent.core.io import (
    atomic_write_text,
    copy_and_hash_stream,
    retire_to_trash,
    safe_read_bounded,
    sha256_file,
    sweep_trash,
)
from mindie_agent.core.net import (
    EnterpriseNetworkError,
    assert_network_allowed,
    build_outbound_opener,
    classify_network_failure,
    detect_html_interstitial,
    git_transport_environment,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_git, to_win_extended_path
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.api import CORPUS_SCHEMA_VERSION, GradedUnit, SyncReceipt
from mindie_agent.knowledge.index import validate_and_compute_closures
from mindie_agent.knowledge.snapshot import (
    build_snapshot,
    compact_staged_corpus_dir,
    extract_corpora_archive_compact,
    is_feed_release_id,
    load_compact_feed_manifest,
    read_snapshot_feed_pin,
    resolve_active_feeds_root,
    resolve_kb_root,
    scan_nodes_tree,
    write_snapshot,
)
from mindie_agent.knowledge.state_store import KbStateStore, list_recent_rejected_readonly
from mindie_agent.knowledge.tokenizer import VocabBundle, load_vocab

__all__ = ("MAX_BUNDLE_BYTES", "parse_sha256sums", "run_sync", "sha256_file")

MAX_BUNDLE_BYTES: int = 128 * 1024 * 1024
_BACKOFF_SCHEDULE_S: tuple[int, ...] = (60, 300, 900, 3600)
_FORBIDDEN_SCRIPTS: frozenset[str] = frozenset(
    {".py", ".pyc", ".sh", ".bash", ".zsh", ".bat", ".cmd", ".ps1", ".exe", ".dll", ".so"}
)


def _parse_release_checksums(text: str) -> dict[str, str]:
    if detect_html_interstitial(text):
        raise EnterpriseNetworkError(
            classify_network_failure(
                RuntimeError("HTML interstitial page returned instead of SHA256SUMS"),
                stage="release",
                content_type="text/html",
                body_prefix=text,
            )
        )
    entries = parse_sha256sums(text)
    basenames: dict[str, str] = {}
    for name, digest in entries.items():
        basename = Path(name).name
        if basename in basenames and basenames[basename] != digest:
            raise ValueError(f"Duplicate conflicting SHA256SUMS entry for {basename}")
        basenames[basename] = digest
    return entries


def _download_bounded(url: str, dest: Path, *, max_bytes: int, deadline: Deadline) -> str:
    assert_network_allowed("kb corpus download", url=url)
    rem = deadline.remaining_s()
    if rem <= 0.0:
        raise TimeoutError(f"Deadline expired before downloading {url}")
    opener = build_outbound_opener(url=url, https_only=True)
    req = urllib.request.Request(url, headers={"User-Agent": "mindie-agent/0.2.0"})
    ext_dest = Path(to_win_extended_path(dest))
    try:
        with opener.open(req, timeout=rem) as resp, ext_dest.open("wb") as out:
            content_type = resp.headers.get("Content-Type") if resp.headers is not None else None
            # Peek without consuming data so the shared copier hashes the entire response.
            source = io.BufferedReader(resp)
            prefix = source.peek(512)[:512]
            if detect_html_interstitial(prefix, content_type=content_type):
                raise EnterpriseNetworkError(
                    classify_network_failure(
                        RuntimeError("HTML interstitial page returned instead of corpus artifact"),
                        stage="release",
                        url=url,
                        content_type=content_type,
                        body_prefix=prefix,
                    )
                )
            try:
                digest, _ = copy_and_hash_stream(source, out, max_bytes=max_bytes, deadline=deadline)
            except ValueError as exc:
                raise ValueError(f"Bundle exceeds {max_bytes} B limit: {url}") from exc
    except (TimeoutError, EnterpriseNetworkError, ValueError):
        raise
    except urllib.error.HTTPError as exc:
        err_prefix = exc.read(512)
        ct = exc.headers.get("Content-Type") if exc.headers is not None else None
        raise EnterpriseNetworkError(
            classify_network_failure(
                exc, stage="release", url=url, http_status=int(exc.code), content_type=ct, body_prefix=err_prefix
            )
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc.reason).lower():
            raise TimeoutError(f"Download timed out ({url}): {exc}") from exc
        raise EnterpriseNetworkError(classify_network_failure(exc, stage="release", url=url)) from exc
    except OSError as exc:
        raise EnterpriseNetworkError(classify_network_failure(exc, stage="release", url=url)) from exc
    return digest


def _resolve_staged_corpus_root(stage_dir: Path) -> Path:
    """Allow offline tarballs with either flat root or a single wrapper directory (e.g. corpora/)."""
    if Path(to_win_extended_path(stage_dir / "corpus-manifest.json")).is_file():
        return stage_dir
    children = [
        p
        for p in sorted(stage_dir.iterdir())
        if not p.name.startswith(".") and p.name != "__MACOSX"
    ]
    if len(children) == 1 and children[0].is_dir() and not children[0].is_symlink():
        cand = children[0]
        if Path(to_win_extended_path(cand / "corpus-manifest.json")).is_file():
            return cand
    return stage_dir


def _rmtree_win_safe(path: Path) -> None:
    """Remove a staging/temp directory safely on Windows using `\\\\?\\` extended paths."""
    ext_target = to_win_extended_path(path)
    if not os.path.exists(ext_target):
        return

    def _on_rm_error(func: Any, target_path: str, _exc: Any) -> None:
        try:
            os.chmod(target_path, stat.S_IWRITE | stat.S_IREAD)
            func(target_path)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("corpus_cleanup_failed", f"{type(exc).__name__}: {target_path}")

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(ext_target, onexc=_on_rm_error)
        else:
            shutil.rmtree(ext_target, onerror=_on_rm_error)
    except FileNotFoundError:
        if os.path.lexists(ext_target):
            raise
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("corpus_cleanup_failed", f"{type(exc).__name__}: {ext_target}")


def _validate_staged_corpus(stage_dir: Path) -> tuple[str, VocabBundle, dict[str, GradedUnit]]:
    ext_stage = Path(to_win_extended_path(stage_dir))
    compact = load_compact_feed_manifest(stage_dir)
    logical_paths = {physical: logical for logical, physical in compact[0].items()} if compact is not None else {}
    for dirpath, dirnames, filenames in os.walk(str(ext_stage), followlinks=False):
        for dname in dirnames:
            dpath = Path(dirpath) / dname
            if dpath.is_symlink():
                raise ValueError(f"Symlink forbidden in synced corpus: {dpath}")
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                raise ValueError(f"Symlink forbidden in synced corpus: {fpath}")
            if fpath.suffix.lower() in _FORBIDDEN_SCRIPTS:
                relative = fpath.relative_to(ext_stage).as_posix()
                raise ValueError(f"Executable/script file forbidden in synced corpus: {logical_paths.get(relative, relative)}")

    manifest_path = stage_dir / "corpus-manifest.json"
    if not Path(to_win_extended_path(manifest_path)).is_file():
        raise ValueError("Synced corpus missing corpus-manifest.json")
    m_res = safe_read_bounded(manifest_path, root=stage_dir, max_bytes=16_384)
    if m_res.truncated:
        raise ValueError("corpus-manifest.json exceeds 16 KiB")
    manifest = json.loads(m_res.data.decode("utf-8"))
    if not isinstance(manifest, Mapping) or manifest.get("schema") != CORPUS_SCHEMA_VERSION:
        raise ValueError(f"Invalid corpus-manifest.json schema: {manifest!r}")
    compact_dirs = compact[1] if compact is not None else frozenset()
    for key in ("nodes_dir", "vocab_dir", "evidence_dir"):
        rel = str(manifest.get(key, "")).strip()
        if not rel or "/" in rel or "\\" in rel or rel in (".", ".."):
            raise ValueError(f"Invalid or missing {key}: {rel!r}")
        if key == "vocab_dir":
            if not Path(to_win_extended_path(stage_dir / rel)).is_dir():
                raise ValueError(f"Invalid or missing {key}: {rel!r}")
        else:
            has_dir = Path(to_win_extended_path(stage_dir / rel)).is_dir() or (
                compact is not None and rel in compact_dirs
            )
            if not has_dir:
                raise ValueError(f"Invalid or missing {key}: {rel!r}")
    vocab = load_vocab(stage_dir / str(manifest["vocab_dir"]))
    feed_units = scan_nodes_tree(stage_dir, source_layer="feed")
    validate_and_compute_closures(feed_units, strict_replaced_by=True)
    raw_corpus_ver = manifest.get("corpus_version")
    if not isinstance(raw_corpus_ver, str) or not raw_corpus_ver.strip():
        raise ValueError("Invalid or missing corpus_version in feed manifest")
    corpus_ver = raw_corpus_ver.strip()
    return corpus_ver, vocab, feed_units


def _stage_from_git(git_source: str, stage_dir: Path, *, deadline: Deadline) -> str:
    cleaned = git_source.strip()
    if not cleaned or cleaned.startswith("-") or cleaned.lower().startswith("ext::"):
        raise ValueError(f"Unsafe git_source rejected: {git_source!r}")
    if cleaned.startswith(("http://", "https://", "ssh://", "git://")) or ("@" in cleaned and ":" in cleaned):
        assert_network_allowed("kb git sync", url=cleaned)
    git_bin = resolve_git()
    if git_bin is None:
        raise RuntimeError("git executable not found")
    git_env = git_transport_environment()
    clone_tmp = Path(tempfile.mkdtemp(prefix="mkb-g-"))
    try:
        clone_dir = clone_tmp / "repo"
        argv = (
            str(git_bin),
            "-c",
            "core.longpaths=true",
            "-c",
            "core.autocrlf=false",
            "-c",
            "protocol.ext.allow=never",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--",
            cleaned,
            str(clone_dir),
        )
        res = run_owned(
            ProcessSpec(
                argv=argv,
                deadline=deadline,
                env_overrides=tuple(git_env.items()),
                max_capture_bytes=256 * 1024,
            )
        )
        if res.timed_out:
            raise TimeoutError(f"git clone timed out: {cleaned}")
        if res.outcome is not OutcomeState.SUCCEEDED:
            raise RuntimeError(f"git clone failed: {res.stderr.decode('utf-8', errors='replace').strip()}")
        rev = run_owned(ProcessSpec(
            argv=(str(git_bin), "-C", str(clone_dir), "rev-parse", "--verify", "HEAD^{commit}"),
            deadline=deadline,
        ))
        if rev.timed_out:
            raise TimeoutError("git rev-parse timed out resolving the cloned HEAD")
        if rev.outcome is not OutcomeState.SUCCEEDED:
            raise RuntimeError(f"git rev-parse failed: {rev.stderr.decode('utf-8', errors='replace').strip()}")
        release_sha = rev.stdout.decode("ascii", errors="replace").strip()
        if rev.stdout_truncated or not is_feed_release_id(release_sha):
            raise ValueError("git rev-parse did not return a full commit object ID")
        corpus_src = clone_dir if (clone_dir / "corpus-manifest.json").is_file() else (clone_dir / "corpora")
        compact_staged_corpus_dir(corpus_src, stage_dir, git_source=True)
        return release_sha
    finally:
        _rmtree_win_safe(clone_tmp)


def _record_backoff(store: KbStateStore, msg: str, deadline: Deadline) -> None:
    try:
        prev = store.get_sync_backoff(deadline=deadline) or {}
        fails = 1 if prev.get("schema_version") != CORPUS_SCHEMA_VERSION else int(prev.get("failures", 0)) + 1
        delay = _BACKOFF_SCHEDULE_S[min(fails - 1, len(_BACKOFF_SCHEDULE_S) - 1)]
        payload = {
            "schema_version": CORPUS_SCHEMA_VERSION,
            "failures": fails,
            "next_delay_s": delay,
            "last_error": msg[:256],
            "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        store.set_sync_backoff(payload, deadline=deadline)
    except TimeoutError:
        raise
    except Exception as exc:
        record_degraded("KB_SYNC_BACKOFF_WRITE_FAILED", f"{type(exc).__name__}: {exc}")
        return


def run_sync(
    *,
    kb_root: Path | None = None,
    offline_bundle: Path | str | None = None,
    bundle_url: str | None = None,
    sha256sums_url: str | None = None,
    expected_sha256: str | None = None,
    git_source: str | None = None,
    deadline: Deadline | None = None,
) -> SyncReceipt:
    """Verify-first single-pass atomic corpus sync into kb_root/feeds/r/<sha16> that never touches local/."""
    started = time.perf_counter()
    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    resolved_kb = kb_root if kb_root is not None else resolve_kb_root()
    feeds_dir, releases_dir, local_dir = resolved_kb / "feeds", resolved_kb / "feeds" / "r", resolved_kb / "local"
    db_path = resolved_kb / "kb-state.sqlite3"
    store = KbStateStore(db_path)
    source = str(offline_bundle or bundle_url or git_source or "")
    _, prev_sha, _ = resolve_active_feeds_root(resolved_kb, allow_env_override=False)

    def _fail(code: str, msg: str) -> SyncReceipt:
        return SyncReceipt(
            False,
            source,
            "",
            prev_sha,
            "",
            0,
            0,
            False,
            round((time.perf_counter() - started) * 1000.0, 3),
            code,
            msg,
        )

    if not source:
        return _fail("missing_sync_source", "Provide offline_bundle, bundle_url, or git_source")

    previous_feed = read_snapshot_feed_pin(resolved_kb)

    try:
        tmp_path = Path(tempfile.mkdtemp(prefix="mkb-"))
        try:
            stage_dir = tmp_path / "s"
            Path(to_win_extended_path(stage_dir)).mkdir(parents=True, exist_ok=True)
            if offline_bundle is not None:
                archive = Path(offline_bundle).resolve()
                if not archive.is_file():
                    raise FileNotFoundError(f"Offline bundle not found: {archive}")
                if archive.stat().st_size > MAX_BUNDLE_BYTES:
                    raise ValueError(f"Offline bundle exceeds {MAX_BUNDLE_BYTES} B")
                actual_sha = sha256_file(archive)
                want = expected_sha256.lower() if expected_sha256 else None
                sums_file = archive.parent / "SHA256SUMS"
                if want is None and sums_file.is_file():
                    sums_map = _parse_release_checksums(sums_file.read_text(encoding="utf-8"))
                    want = lookup_sha256sum(sums_map, archive.name)
                    if want is None:
                        raise ValueError(f"SHA256SUMS missing entry for {archive.name}")
                if want is not None and actual_sha != want:
                    raise ValueError(f"SHA-256 mismatch: expected {want}, got {actual_sha}")
                extract_corpora_archive_compact(archive, stage_dir, max_uncompressed_bytes=MAX_BUNDLE_BYTES)
                release_sha = actual_sha
            elif bundle_url is not None:
                archive = tmp_path / "corpora-bundle.tar.gz"
                actual_sha = _download_bounded(bundle_url, archive, max_bytes=MAX_BUNDLE_BYTES, deadline=budget)
                want = expected_sha256.lower() if expected_sha256 else None
                if want is None and sha256sums_url:
                    sums_p = tmp_path / "SHA256SUMS"
                    _download_bounded(sha256sums_url, sums_p, max_bytes=65_536, deadline=budget)
                    sums = _parse_release_checksums(sums_p.read_text(encoding="utf-8"))
                    bundle_name = Path(bundle_url.split("?", 1)[0]).name or "corpora-bundle.tar.gz"
                    want = lookup_sha256sum(sums, bundle_name) or lookup_sha256sum(sums, "corpora-bundle.tar.gz")
                    if want is None:
                        raise ValueError(f"SHA256SUMS missing entry for {bundle_name}")
                if want is not None and actual_sha != want:
                    raise ValueError(f"SHA-256 mismatch: expected {want}, got {actual_sha}")
                extract_corpora_archive_compact(archive, stage_dir, max_uncompressed_bytes=MAX_BUNDLE_BYTES)
                release_sha = actual_sha
            else:
                assert git_source is not None
                release_sha = _stage_from_git(git_source, stage_dir, deadline=budget)

            effective_stage = _resolve_staged_corpus_root(stage_dir)
            corpus_ver, vocab, feed_units = _validate_staged_corpus(effective_stage)
            release_tag = release_sha[:16]
            Path(to_win_extended_path(releases_dir)).mkdir(parents=True, exist_ok=True)
            target_rel = releases_dir / release_tag
            if not Path(to_win_extended_path(target_rel)).exists():
                shutil.move(to_win_extended_path(effective_stage), to_win_extended_path(target_rel))
        finally:
            _rmtree_win_safe(tmp_path)

        snap = build_snapshot(
            feeds_root=target_rel,
            local_root=local_dir if local_dir.is_dir() else None,
            conditional_avoid_pool=list_recent_rejected_readonly(db_path, limit=200, deadline=budget),
            corpus_version=corpus_ver,
            preloaded_feed_units=feed_units,
            preloaded_vocab=vocab,
        )
        ptr: dict[str, Any] = {
            "schema": CORPUS_SCHEMA_VERSION,
            "release_sha": release_sha,
            "release_dir": release_tag,
            "corpus_version": corpus_ver,
            "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if prev_sha and prev_sha != release_sha:
            ptr["previous_sha"] = prev_sha
        atomic_write_text(feeds_dir / "active-pointer.json", json.dumps(ptr, ensure_ascii=False, separators=(",", ":")))
        write_snapshot(snap, resolved_kb / "snapshots")

        prev_tag = prev_sha[:16] if prev_sha else ""
        keep = {release_tag} | ({prev_tag} if prev_tag and prev_tag != release_tag else set())
        if previous_feed is not None and previous_feed.parent == releases_dir.resolve():
            keep.add(previous_feed.name)
        for entry in sorted(releases_dir.iterdir()):
            if entry.name not in keep:
                retire_to_trash(entry, feeds_dir / ".trash")
        sweep_trash(feeds_dir / ".trash")
        if db_path.exists():
            store.clear_sync_backoff(deadline=budget)
        local_cnt = sum(1 for u in snap.units if u.source_layer == "local")
        return SyncReceipt(
            True,
            source,
            corpus_ver,
            release_sha,
            snap.snapshot_digest,
            len(snap.units),
            local_cnt,
            (release_sha != prev_sha),
            round((time.perf_counter() - started) * 1000.0, 3),
            message="synced",
        )
    except TimeoutError as exc:
        code, message = "sync_timeout", str(exc)
    except EnterpriseNetworkError as exc:
        code, message = exc.structured.error_code, exc.structured.message
    except (ValueError, KeyError, json.JSONDecodeError, FileNotFoundError) as exc:
        code, message = "sync_validation_failed", str(exc)
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        code, message = "sync_transport_failed", str(exc)

    if offline_bundle is None:
        _record_backoff(store, message, budget)
    return _fail(code, message)
