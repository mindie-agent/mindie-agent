# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Zero-`git` transactional multi-file patch engine (Codex Freeform + Unified Diff).

[Invariants]
- Zero `git` subprocess calls, zero direct `subprocess.*` imports, zero raw `os.kill(pid, 0)`.
- Parses BOTH Codex Freeform (`*** Begin Patch` / `*** Add File:` / `*** Update File:` /
  `*** Delete File:` / `*** Move to:`) AND Standard Unified Diff (`diff --git` / `---` / `+++` / `@@`).
- Pure in-memory `virtual{}` staging bounded by `MAX_PATCH_SNAPSHOT_BYTES = 32 MiB`; any hunk
  or target failure aborts with 0 disk mutations.
- Commit phase held strictly under sorted ascending 64-bucket locks; any `OSError` triggers full
  atomic rollback restoring original contents, modes, and removing created files/directories.

[Timeouts & Locks]
- Remote RPC bounded by monotonic Deadline; local execution uses sorted 64-bucket flock locks
  (`bucket-00.lock`..`bucket-63.lock`, never unlinked).

[Side-Effect Policy]
- Remote mutations execute atomically inside `rpc_worker` `apply_patch`; local ledger & receipt
  updates follow Receipt Honesty (`attach_receipt_warning` on local disk failure).
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import ntpath
import os
import re
import stat
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    ExitCode,
    OutcomeState,
    SubmissionState,
    ToolResult,
    atomic_write_bytes,
    attach_receipt_warning,
    start_span,
)
from mindie_agent.core.locks import FileLock
from mindie_agent.remote.api import (
    MAX_PATCH_SNAPSHOT_BYTES,
    TIER_BYTES_THRESHOLD,
    PathPolicyError,
    ReadLedgerEntry,
    RemoteApplyPatchRequest,
    RemoteError,
)
from mindie_agent.remote.ops_files import (
    ensure_rpc_pool,
    result_from_remote_error,
    result_from_rpc_failure,
)
from mindie_agent.remote.ssh_pool import RpcConnectionPool
from mindie_agent.remote.target import (
    endpoint_key_for_target,
    record_read_entry,
    resolve_target,
    validate_remote_path,
    write_receipt,
)

__all__ = (
    "PatchFileOp",
    "PatchHunk",
    "apply_patch_local",
    "parse_patch",
    "remote_apply_patch",
)

PatchFormat = Literal["codex_freeform", "unified_diff"]
_UNIFIED_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(.*)$")
_NO_NEWLINE_MARKERS = (r"\ No newline at end of file", r"\\ No newline at end of file")


@dataclass(frozen=True, slots=True)
class PatchHunk:
    """Normalized patch hunk shared by Codex Freeform and Unified Diff formats."""

    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]
    old_start: int | None = None
    context_header: str | None = None
    is_eof: bool = False
    context_lines: tuple[tuple[int, int], ...] = ()
    new_endings: tuple[str | None, ...] = ()


@dataclass(frozen=True, slots=True)
class PatchFileOp:
    """Normalized single-file patch operation (add / delete / update / move)."""

    kind: Literal["add", "delete", "update"]
    src_path: str
    dst_path: str
    hunks: tuple[PatchHunk, ...] = ()
    new_content: str | None = None


def _strip_diff_prefix(raw_path: str) -> str:
    cleaned = raw_path.strip().split("\t", 1)[0].strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    if cleaned.startswith("a/") or cleaned.startswith("b/"):
        return cleaned[2:]
    return cleaned


def _parse_freeform(patch_text: str) -> tuple[PatchFileOp, ...]:
    lines = patch_text.replace("\r\n", "\n").split("\n")
    start_idx = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "*** Begin Patch":
            start_idx = i + 1
            break
    if start_idx < 0:
        raise RemoteError(
            "patch_parse_error",
            "Missing '*** Begin Patch' header",
            submission_state=SubmissionState.NOT_SENT,
        )

    ops: list[PatchFileOp] = []
    i = start_idx
    found_end = False
    while i < len(lines):
        line = lines[i]
        if line.strip() == "*** End Patch":
            found_end = True
            break
        if line.startswith("*** Add File:"):
            dst = line[len("*** Add File:") :].strip()
            if not dst:
                raise RemoteError("patch_parse_error", "Empty path in '*** Add File:'")
            i += 1
            added: list[str] = []
            while i < len(lines) and not lines[i].startswith("*** "):
                ln = lines[i]
                if ln.startswith("+"):
                    added.append(ln[1:])
                elif ln == "":
                    if i + 1 < len(lines) and lines[i + 1].startswith("*** "):
                        i += 1
                        break
                    added.append("")
                else:
                    raise RemoteError("patch_parse_error", f"Add File line must start with '+': {ln!r}")
                i += 1
            content = "\n".join(added) + ("\n" if added else "")
            ops.append(PatchFileOp(kind="add", src_path=dst, dst_path=dst, new_content=content))
            continue

        if line.startswith("*** Delete File:"):
            src = line[len("*** Delete File:") :].strip()
            if not src:
                raise RemoteError("patch_parse_error", "Empty path in '*** Delete File:'")
            ops.append(PatchFileOp(kind="delete", src_path=src, dst_path=src))
            i += 1
            continue

        if line.startswith("*** Update File:"):
            src = line[len("*** Update File:") :].strip()
            if not src:
                raise RemoteError("patch_parse_error", "Empty path in '*** Update File:'")
            dst = src
            i += 1
            if i < len(lines) and lines[i].startswith("*** Move to:"):
                dst = lines[i][len("*** Move to:") :].strip()
                if not dst:
                    raise RemoteError("patch_parse_error", "Empty path in '*** Move to:'")
                i += 1
            hunks: list[PatchHunk] = []
            cur_old: list[str] | None = None
            cur_new: list[str] | None = None
            cur_context: list[tuple[int, int]] = []
            cur_hdr: str | None = None
            cur_eof = False

            def _flush(target_hunks: list[PatchHunk] = hunks) -> None:
                nonlocal cur_old, cur_new, cur_context, cur_hdr, cur_eof
                if cur_old is not None and cur_new is not None and (cur_old or cur_new):
                    target_hunks.append(
                        PatchHunk(
                            old_lines=tuple(cur_old),
                            new_lines=tuple(cur_new),
                            context_header=cur_hdr,
                            is_eof=cur_eof,
                            context_lines=tuple(cur_context),
                        )
                    )
                cur_old = None
                cur_new = None
                cur_context = []
                cur_hdr = None
                cur_eof = False

            while i < len(lines):
                ln = lines[i]
                if ln == "*** End of File":
                    cur_eof = True
                    i += 1
                    break
                if ln.startswith("*** "):
                    break
                if ln == "@@" or ln.startswith("@@ "):
                    _flush()
                    cur_old = []
                    cur_new = []
                    cur_hdr = ln[2:].strip() or None
                elif ln.startswith((" ", "-", "+")):
                    if cur_old is None or cur_new is None:
                        cur_old = []
                        cur_new = []
                    tag, body = ln[0], ln[1:]
                    if tag == " ":
                        cur_context.append((len(cur_old), len(cur_new)))
                        cur_old.append(body)
                        cur_new.append(body)
                    elif tag == "-":
                        cur_old.append(body)
                    else:
                        cur_new.append(body)
                elif ln == "":
                    if i + 1 < len(lines) and lines[i + 1].startswith(("*** ", "@@")):
                        i += 1
                        continue
                    if cur_old is not None and cur_new is not None:
                        cur_context.append((len(cur_old), len(cur_new)))
                        cur_old.append("")
                        cur_new.append("")
                else:
                    raise RemoteError("patch_parse_error", f"Unexpected Update File line: {ln!r}")
                i += 1
            _flush()
            if not hunks and src == dst:
                raise RemoteError(
                    "patch_parse_error",
                    f"Update File {src!r} has no hunks and no Move to destination",
                )
            ops.append(PatchFileOp(kind="update", src_path=src, dst_path=dst, hunks=tuple(hunks)))
            continue

        if not line.strip():
            i += 1
            continue
        raise RemoteError("patch_parse_error", f"Unexpected directive in Freeform patch: {line!r}")

    if not found_end:
        raise RemoteError("patch_parse_error", "Missing '*** End Patch' terminator")
    if not ops:
        raise RemoteError("patch_parse_error", "Freeform patch contains no operations")
    return tuple(ops)


def _parse_unified(patch_text: str) -> tuple[PatchFileOp, ...]:
    lines = patch_text.split("\n")
    ops: list[PatchFileOp] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        rename_from: str | None = None
        rename_to: str | None = None
        if line.startswith("diff --git "):
            i += 1
            while i < len(lines) and not lines[i].startswith(("--- ", "diff --git ")):
                if lines[i].startswith("rename from "):
                    rename_from = lines[i][len("rename from ") :].strip()
                elif lines[i].startswith("rename to "):
                    rename_to = lines[i][len("rename to ") :].strip()
                i += 1
            if rename_from and rename_to and (i >= len(lines) or not lines[i].startswith("--- ")):
                ops.append(PatchFileOp(kind="update", src_path=rename_from, dst_path=rename_to))
                continue
            if i >= len(lines) or not lines[i].startswith("--- "):
                continue

        if lines[i].startswith("--- "):
            old_hdr = lines[i][4:].strip()
            if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
                raise RemoteError("patch_parse_error", "Unified diff '---' missing matching '+++'")
            new_hdr = lines[i + 1][4:].strip()
            i += 2

            is_add = old_hdr.split("\t", 1)[0].strip() == "/dev/null"
            is_delete = new_hdr.split("\t", 1)[0].strip() == "/dev/null"
            src_path = rename_from or ("" if is_add else _strip_diff_prefix(old_hdr))
            dst_path = rename_to or ("" if is_delete else _strip_diff_prefix(new_hdr))
            if is_add:
                src_path = dst_path
            if is_delete:
                dst_path = src_path

            hunks: list[PatchHunk] = []
            while i < len(lines) and not lines[i].startswith(("diff --git ", "--- ")):
                m = _UNIFIED_HUNK_RE.match(lines[i])
                if not m:
                    if not lines[i].strip():
                        i += 1
                        continue
                    break
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                h_old: list[str] = []
                h_new: list[str] = []
                h_endings: list[str | None] = []
                h_context: list[tuple[int, int]] = []
                has_crlf = False
                seen_old = 0
                seen_new = 0
                while i < len(lines) and (seen_old < old_count or seen_new < new_count):
                    ln = lines[i]
                    if i + 1 < len(lines) and lines[i + 1].removesuffix("\r") in _NO_NEWLINE_MARKERS:
                        body = ln[1:].removesuffix("\r") if lines[i + 1].endswith("\r") else ln[1:]
                        ending = ""
                        i += 1
                    else:
                        body = ln[1:].removesuffix("\r")
                        ending = "\r\n" if ln.endswith("\r") else "\n"
                        has_crlf |= ending == "\r\n"
                    if ln.startswith(" "):
                        h_context.append((seen_old, seen_new))
                        h_old.append(body)
                        h_new.append(body)
                        h_endings.append(ending)
                        seen_old += 1
                        seen_new += 1
                    elif ln.startswith("-"):
                        h_old.append(body)
                        seen_old += 1
                    elif ln.startswith("+"):
                        h_new.append(body)
                        h_endings.append(ending)
                        seen_new += 1
                    elif ln == "" and seen_old < old_count and seen_new < new_count:
                        h_context.append((seen_old, seen_new))
                        h_old.append("")
                        h_new.append("")
                        h_endings.append(ending)
                        seen_old += 1
                        seen_new += 1
                    else:
                        break
                    i += 1
                if not has_crlf:
                    h_endings = [None if ending == "\n" else ending for ending in h_endings]
                hunks.append(PatchHunk(
                    old_lines=tuple(h_old), new_lines=tuple(h_new), old_start=old_start,
                    context_lines=tuple(h_context), new_endings=tuple(h_endings),
                ))

            if is_add:
                content = "".join(
                    line + (ending if ending is not None else "\n") for hk in hunks
                    for line, ending in zip(hk.new_lines, hk.new_endings, strict=True)
                )
                ops.append(PatchFileOp(kind="add", src_path=dst_path, dst_path=dst_path, new_content=content))
            elif is_delete:
                ops.append(PatchFileOp(kind="delete", src_path=src_path, dst_path=src_path, hunks=tuple(hunks)))
            else:
                if not hunks and src_path == dst_path:
                    raise RemoteError("patch_parse_error", f"Unified diff for {src_path!r} has no hunks")
                for hk in hunks:
                    if not hk.old_lines and hk.old_start != 0:
                        raise RemoteError(
                            "patch_empty_context",
                            f"Refusing context-free blind hunk on {src_path!r}",
                        )
                ops.append(PatchFileOp(kind="update", src_path=src_path, dst_path=dst_path, hunks=tuple(hunks)))
            continue
        i += 1

    if not ops:
        raise RemoteError("patch_parse_error", "No valid patch operations recognized")
    return tuple(ops)


def parse_patch(patch_text: str) -> tuple[PatchFormat, tuple[PatchFileOp, ...]]:
    """Auto-detect and parse Codex Freeform or Unified Diff into unified IR."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        raise RemoteError("patch_empty", "Patch text must be non-empty")
    if "*** Begin Patch" in patch_text:
        return ("codex_freeform", _parse_freeform(patch_text))
    return ("unified_diff", _parse_unified(patch_text))


def _find_hunk_index(file_lines: list[str], hk: PatchHunk, hint_start: int | None) -> int:
    old_lines = list(hk.old_lines)
    n = len(old_lines)
    total = len(file_lines)
    if n == 0:
        return total if hk.is_eof else max(0, (hint_start - 1) if hint_start else 0)
    if n > total:
        return -1

    min_idx = 0
    if hk.context_header:
        for idx, fline in enumerate(file_lines):
            if fline.strip() == hk.context_header.strip():
                min_idx = idx
                break

    def _search(eq: Callable[[list[str], list[str]], bool]) -> int:
        if hk.is_eof and eq(file_lines[total - n : total], old_lines):
            return total - n
        if hint_start is not None:
            guess = max(min_idx, min(total - n, hint_start - 1))
            if eq(file_lines[guess : guess + n], old_lines):
                return guess
            for delta in range(1, total + 1):
                lo = guess - delta
                hi = guess + delta
                if lo >= min_idx and eq(file_lines[lo : lo + n], old_lines):
                    return lo
                if hi <= total - n and eq(file_lines[hi : hi + n], old_lines):
                    return hi
            return -1
        for idx in range(min_idx, total - n + 1):
            if eq(file_lines[idx : idx + n], old_lines):
                return idx
        return -1

    pos = _search(lambda a, b: a == b)
    if pos >= 0:
        return pos
    return _search(lambda a, b: [x.rstrip() for x in a] == [y.rstrip() for y in b])


def _apply_hunks(
    path: str, raw: bytes, hunks: Sequence[PatchHunk], *, require_context: bool = False,
) -> bytes:
    encoding = "utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8"
    split_lines = raw.decode(encoding, errors="surrogateescape").split("\n")
    tail = split_lines.pop()
    endings = ["\r\n" if line.endswith("\r") else "\n" for line in split_lines]
    default_ending = "\r\n" if "\r\n" in endings else "\n"
    file_lines = [line.removesuffix("\r") for line in split_lines]
    if tail:
        file_lines.append(tail)
        endings.append("")
    whole_short_file = len(hunks) == 1 and len(file_lines) <= 1
    if require_context:
        for idx, hk in enumerate(hunks):
            if not hk.context_lines and not (whole_short_file and len(hk.old_lines) == len(file_lines)):
                raise RemoteError(
                    "patch_empty_context",
                    f"Unified diff hunk #{idx} on {path!r} requires an unchanged context line",
                    details={"path": path, "hunk_index": idx},
                )
    line_delta = 0
    for idx, hk in enumerate(hunks):
        hint = (hk.old_start + line_delta) if hk.old_start is not None else None
        pos = _find_hunk_index(file_lines, hk, hint)
        if pos < 0:
            raise RemoteError(
                "patch_hunk_mismatch",
                f"Hunk #{idx} failed to match in {path!r}",
                details={"path": path, "hunk_index": idx},
            )
        old_len, new_len = len(hk.old_lines), len(hk.new_lines)
        replacement = list(hk.new_lines)
        replacement_endings: list[str] = []
        old_start = new_start = 0
        for old_end, new_end in (*hk.context_lines, (old_len, new_len)):
            for offset in range(new_end - new_start):
                ending = hk.new_endings[new_start + offset] if hk.new_endings else None
                if ending is None:
                    source = max(0, pos + min(old_start + offset, old_end - 1))
                    ending = endings[source] if source < len(endings) else ""
                    ending = ending or default_ending
                replacement_endings.append(ending)
            if old_end < old_len:
                replacement[new_end] = file_lines[pos + old_end]
                replacement_endings.append(endings[pos + old_end])
            old_start, new_start = old_end + 1, new_end + 1
        file_lines[pos : pos + old_len] = replacement
        endings[pos : pos + old_len] = replacement_endings
        line_delta += new_len - old_len

    for idx in range(len(endings) - 1):
        endings[idx] = endings[idx] or default_ending
    out = "".join(line + ending for line, ending in zip(file_lines, endings, strict=True))
    return out.encode(encoding, errors="surrogateescape")


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if path is a POSIX/Win32 symlink or a Windows NTFS directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _is_within_local_root(candidate: str, root_real: str) -> bool:
    cand_cmp = os.path.normcase(os.path.normpath(candidate))
    root_cmp = os.path.normcase(os.path.normpath(root_real))
    return Path(cand_cmp).is_relative_to(Path(root_cmp))


def _verify_local_root_containment(norm: str, root: str) -> None:
    """Enforce deepest-existing-ancestor realpath containment strictly inside `root`."""
    root_norm = os.path.normpath(root)
    root_real = os.path.realpath(root_norm)
    parent = os.path.dirname(norm)
    probe = parent
    while probe and not os.path.lexists(probe):
        next_probe = os.path.dirname(probe)
        if next_probe == probe:
            break
        probe = next_probe
    parent_real = os.path.realpath(probe) if os.path.lexists(probe) else probe
    rel_tail = os.path.relpath(parent, probe) if probe != parent else ""
    effective_parent = (
        parent_real
        if not rel_tail or rel_tail == "."
        else os.path.normpath(os.path.join(parent_real, rel_tail))
    )
    if (os.path.lexists(root_norm) and not _is_within_local_root(parent_real, root_real)) or (
        not _is_within_local_root(effective_parent, root_real)
    ):
        raise PathPolicyError(
            "path_outside_root",
            f"Target parent {parent!r} escapes root {root!r} via symlink or junction",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": norm, "root": root},
        )
    # Fail closed on broken/unresolvable symlink or NTFS junction ancestors below root.
    cur = probe
    root_cmp = os.path.normcase(root_norm)
    while cur and os.path.normcase(os.path.normpath(cur)) != root_cmp:
        if os.path.lexists(cur) and _is_symlink_or_junction(Path(cur)):
            cur_real = os.path.realpath(cur)
            unresolved_broken = (not os.path.exists(cur)) and (
                os.path.normcase(os.path.normpath(cur_real)) == os.path.normcase(os.path.normpath(cur))
            )
            if unresolved_broken or not _is_within_local_root(cur_real, root_real):
                raise PathPolicyError(
                    "path_outside_root",
                    f"Ancestor {cur!r} escapes or cannot be verified within root {root!r}",
                    submission_state=SubmissionState.NOT_SENT,
                    details={"path": norm, "root": root},
                )
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt


def _validate_local_patch_path(
    raw_path: str,
    *,
    root: str | None = None,
    cwd: str | None = None,
    is_windows: bool | None = None,
) -> str:
    """Validate and resolve a local patch path across POSIX and Windows (`C:\\...`) safely."""
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    live_os_match = win == (os.name == "nt")
    if not win:
        norm = validate_remote_path(raw_path, root=root, cwd=cwd)
        if root is not None and live_os_match:
            _verify_local_root_containment(norm, root)
        return norm
    if not raw_path or "\x00" in raw_path or any(ord(ch) < 0x20 for ch in raw_path):
        raise PathPolicyError(
            "invalid_local_path",
            f"Invalid local patch path: {raw_path!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    cleaned = raw_path.replace("/", "\\")
    if ntpath.isabs(cleaned):
        norm = ntpath.normpath(cleaned)
    else:
        base = (cwd or root or os.getcwd()).replace("/", "\\")
        norm = ntpath.normpath(ntpath.join(base, cleaned))
    if root is not None:
        root_norm = ntpath.normpath(root.replace("/", "\\"))
        try:
            common = ntpath.commonpath([root_norm.lower(), norm.lower()])
        except ValueError as exc:
            raise PathPolicyError(
                "path_outside_root",
                f"Path {norm!r} escapes root {root_norm!r}",
                submission_state=SubmissionState.NOT_SENT,
            ) from exc
        if common != root_norm.lower():
            raise PathPolicyError(
                "path_outside_root",
                f"Path {norm!r} escapes root {root_norm!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        if live_os_match:
            _verify_local_root_containment(norm, root_norm)
    return norm


def _local_bucket_index(abs_path: str) -> int:
    norm = os.path.normpath(abs_path)
    parent = os.path.dirname(norm)
    base = os.path.basename(norm)
    parent_real = os.path.realpath(parent) if (parent and os.path.lexists(parent)) else parent
    key = os.path.join(parent_real, base) if parent_real else base
    return hashlib.sha256(key.encode("utf-8")).digest()[0] & 0x3F


def _atomic_write_local(path: str, data: bytes, *, mode: int) -> os.stat_result:
    target = Path(path)
    atomic_write_bytes(target, data, mode=mode & 0o7777)
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.chmod(target, mode & 0o7777)
    return os.stat(path)


def apply_patch_local(
    patch_text: str,
    *,
    root: str | None = None,
    cwd: str | None = None,
    lock_dir: Path | None = None,
    _write_hook: Callable[[str, bytes, int], os.stat_result] | None = None,
) -> dict[str, Any]:
    """Execute zero-`git` `virtual{}` transactional patch locally under sorted 64-bucket locks."""
    patch_fmt, parsed_ops = parse_patch(patch_text)
    base_cwd = cwd or root or os.getcwd()

    resolved_ops: list[PatchFileOp] = []
    all_paths: list[str] = []
    for op in parsed_ops:
        s_abs = _validate_local_patch_path(op.src_path, root=root, cwd=base_cwd)
        d_abs = _validate_local_patch_path(op.dst_path, root=root, cwd=base_cwd)
        resolved_ops.append(
            PatchFileOp(
                kind=op.kind,
                src_path=s_abs,
                dst_path=d_abs,
                hunks=op.hunks,
                new_content=op.new_content,
            )
        )
        all_paths.append(s_abs)
        if d_abs != s_abs:
            all_paths.append(d_abs)

    sorted_buckets = sorted({_local_bucket_index(p) for p in all_paths})
    ldir = lock_dir if lock_dir is not None else (Path.home() / ".cache" / "remote-dev" / "locks")
    with contextlib.ExitStack() as lock_stack:
        lock_deadline = Deadline.from_timeout(30.0)
        for idx in sorted_buckets:
            lock_stack.enter_context(
                FileLock(ldir / f"bucket-{idx:02d}.lock", shared=False, deadline=lock_deadline)
            )

        before: dict[str, tuple[bool, bytes, int]] = {}
        virtual: dict[str, dict[str, Any]] = {}
        budget_used = 0

        def _snap(path: str) -> tuple[bool, bytes, int]:
            nonlocal budget_used
            if path in before:
                return before[path]
            if root is not None:
                _verify_local_root_containment(path, root)
            try:
                lst = os.lstat(path)
            except FileNotFoundError:
                before[path] = (False, b"", 0o644)
                return before[path]
            if stat.S_ISLNK(lst.st_mode) or _is_symlink_or_junction(Path(path)):
                raise PathPolicyError("refuse_overwrite_symlink", f"Refusing to patch symlink: {path!r}")
            if budget_used + lst.st_size > MAX_PATCH_SNAPSHOT_BYTES:
                raise RemoteError("patch_budget_exceeded", "Patch exceeds 32 MiB snapshot budget")
            raw = Path(path).read_bytes()
            budget_used += len(raw)
            before[path] = (True, raw, stat.S_IMODE(lst.st_mode))
            return before[path]

        for op in resolved_ops:
            if op.kind == "add":
                existed, _, _ = _snap(op.dst_path)
                cur = virtual.get(op.dst_path)
                if (cur is not None and not cur["deleted"]) or (cur is None and existed):
                    raise RemoteError("patch_add_target_exists", f"Target already exists: {op.dst_path!r}")
                raw_new = (op.new_content or "").encode("utf-8")
                if budget_used + len(raw_new) > MAX_PATCH_SNAPSHOT_BYTES:
                    raise RemoteError("patch_budget_exceeded", "Patch exceeds 32 MiB snapshot budget")
                budget_used += len(raw_new)
                virtual[op.dst_path] = {"deleted": False, "bytes": raw_new, "mode": 0o644, "action": "add"}
            elif op.kind == "delete":
                existed, orig_b, orig_m = _snap(op.src_path)
                cur = virtual.get(op.src_path)
                if not ((cur is not None and not cur["deleted"]) or (cur is None and existed)):
                    raise RemoteError("patch_delete_missing", f"Delete target missing: {op.src_path!r}")
                if op.hunks:
                    src_b = cur["bytes"] if cur is not None else orig_b
                    _apply_hunks(op.src_path, src_b, op.hunks)
                virtual[op.src_path] = {"deleted": True, "bytes": b"", "mode": orig_m, "action": "delete"}
            else:
                existed, orig_b, orig_m = _snap(op.src_path)
                cur = virtual.get(op.src_path)
                if cur is not None:
                    if cur["deleted"]:
                        raise RemoteError("patch_update_missing", f"Target deleted: {op.src_path!r}")
                    src_b, src_m = cur["bytes"], cur["mode"]
                else:
                    if not existed:
                        raise RemoteError("patch_update_missing", f"Target missing: {op.src_path!r}")
                    src_b, src_m = orig_b, orig_m
                upd_b = _apply_hunks(
                    op.src_path, src_b, op.hunks, require_context=patch_fmt == "unified_diff",
                ) if op.hunks else src_b
                if op.dst_path != op.src_path:
                    dst_ex, _, _ = _snap(op.dst_path)
                    dst_cur = virtual.get(op.dst_path)
                    if (dst_cur is not None and not dst_cur["deleted"]) or (dst_cur is None and dst_ex):
                        raise RemoteError("patch_move_target_exists", f"Move destination exists: {op.dst_path!r}")
                    virtual[op.src_path] = {"deleted": True, "bytes": b"", "mode": src_m, "action": "delete"}
                    virtual[op.dst_path] = {
                        "deleted": False,
                        "bytes": upd_b,
                        "mode": src_m,
                        "action": "move",
                        "moved_from": op.src_path,
                    }
                else:
                    virtual[op.dst_path] = {"deleted": False, "bytes": upd_b, "mode": src_m, "action": "update"}

        writer = _write_hook if _write_hook is not None else (lambda p, d, m: _atomic_write_local(p, d, mode=m))
        created_dirs: list[str] = []
        committed: list[str] = []
        files_changed: list[dict[str, Any]] = []

        def _ensure_dirs(path: str) -> None:
            parent = os.path.dirname(path)
            missing: list[str] = []
            cur_p = parent
            while cur_p and not os.path.exists(cur_p):
                missing.append(cur_p)
                nxt = os.path.dirname(cur_p)
                if nxt == cur_p:
                    break
                cur_p = nxt
            for d in reversed(missing):
                os.mkdir(d)
                created_dirs.append(d)

        try:
            for path, vf in [(p, v) for p, v in virtual.items() if not v["deleted"]]:
                if root is not None:
                    _verify_local_root_containment(path, root)
                if os.path.lexists(path) and _is_symlink_or_junction(Path(path)):
                    raise PathPolicyError("refuse_overwrite_symlink", f"Refusing to patch symlink: {path!r}")
                _ensure_dirs(path)
                st = writer(path, vf["bytes"], vf["mode"])
                committed.append(path)
                rec: dict[str, Any] = {
                    "path": path,
                    "action": vf["action"],
                    "size": st.st_size,
                    "ino": st.st_ino,
                    "mtime_ns": st.st_mtime_ns,
                    "mode": stat.S_IMODE(st.st_mode),
                    "sha256": hashlib.sha256(vf["bytes"]).hexdigest() if len(vf["bytes"]) <= TIER_BYTES_THRESHOLD else None,
                }
                if vf.get("moved_from"):
                    rec["src_path"] = vf["moved_from"]
                files_changed.append(rec)

            for path, _ in [(p, v) for p, v in virtual.items() if v["deleted"]]:
                if root is not None:
                    _verify_local_root_containment(path, root)
                if os.path.lexists(path):
                    if _is_symlink_or_junction(Path(path)):
                        raise PathPolicyError("refuse_overwrite_symlink", f"Refusing to delete symlink: {path!r}")
                    os.unlink(path)
                    committed.append(path)
                files_changed.append({"path": path, "action": "delete"})
        except TimeoutError:
            raise
        except OSError as exc:
            rb_errors: list[str] = []
            for p in reversed(committed):
                ex, orig_b, orig_m = before.get(p, (False, b"", 0o644))
                try:
                    if not ex:
                        if os.path.lexists(p):
                            os.unlink(p)
                    else:
                        os.makedirs(os.path.dirname(p) or "/", exist_ok=True)
                        _atomic_write_local(p, orig_b, mode=orig_m)
                except TimeoutError:
                    raise
                except OSError as rbe:
                    rb_errors.append(f"{p}: {rbe}")
            for d in reversed(created_dirs):
                with contextlib.suppress(OSError):
                    os.rmdir(d)
            raise RemoteError(
                "patch_commit_failed_rolled_back",
                f"Patch commit failed ({exc}); rolled back",
                submission_state=SubmissionState.NOT_SENT if not rb_errors else SubmissionState.UNCERTAIN,
                details={"rolled_back": not rb_errors, "rollback_errors": rb_errors, "buckets": sorted_buckets},
            ) from exc

        return {"format": patch_fmt, "files_changed": files_changed, "buckets": sorted_buckets}


def remote_apply_patch(
    req: RemoteApplyPatchRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Apply Codex Freeform or Unified Diff atomically via `rpc_worker` `apply_patch`."""
    budget = deadline if deadline is not None else Deadline.from_timeout(90.0)
    with start_span("remote.apply_patch") as span:
        op_id = span.op_id
        try:
            # 0-RTT local syntax pre-validation
            parse_patch(req.patch)
            spec = resolve_target(req.target)
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "apply_patch",
                {"patch": req.patch, "root": spec.root, "cwd": spec.cwd or spec.root or "/"},
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_apply_patch_failed")

        res = dict(resp.result)
        ep_key = endpoint_key_for_target(spec)
        res["target_key"] = ep_key
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )

        # Update local read ledger & patch receipt under Receipt Honesty
        warnings: list[str] = []
        now_ts = time.time()
        for ch in res.get("files_changed", ()):
            if isinstance(ch, dict) and ch.get("action") in ("add", "update", "move"):
                try:
                    record_read_entry(
                        ReadLedgerEntry(
                            endpoint_key=ep_key,
                            path=str(ch["path"]),
                            size=int(ch.get("size", 0)),
                            ino=int(ch.get("ino", 0)),
                            mtime_ns=int(ch.get("mtime_ns", 0)),
                            sha256=ch.get("sha256"),
                            recorded_at=now_ts,
                        ),
                        state_dir=state_dir,
                    )
                except TimeoutError:
                    raise
                except OSError as exc:
                    warnings.append(f"read_ledger:{exc}")
        try:
            write_receipt(
                f"patch-{op_id}",
                {"op_id": op_id, "target_key": ep_key, "files_changed": res.get("files_changed", ())},
                state_dir=state_dir,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            warnings.append(f"receipt:{exc}")

        if warnings:
            return attach_receipt_warning(tool_res, "; ".join(warnings))
        return tool_res
