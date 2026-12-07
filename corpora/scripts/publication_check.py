#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-trust streaming CI validator for mindie-corpus/3 (<250L)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
UNIT_ID_RE = re.compile(r"^unit-[a-z0-9][a-z0-9-]{2,119}$")
WIN_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
TIER_CATS = {"L1": frozenset({"axiom", "measurement"}), "L2": frozenset({"sop"}), "L3": frozenset({"workflow"}), "L4": frozenset({"mutator"})}
L1_STRENGTHS = frozenset({"hardware_spec", "software_contract", "reproduced_empirical"})
ALL_STRENGTHS = L1_STRENGTHS | frozenset({"single_observation", "hypothesis"})
DIGEST_EXCLUDE = frozenset({"domain_path", "node_path", "revision"})


class _UniqueLoader(yaml.SafeLoader):
    pass


def _construct_unique(loader: _UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    seen: set[Any] = set()
    for k_node, _ in node.value:
        key = loader.construct_object(k_node, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate YAML key: {key!r}", k_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique)


def _split_fm(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        raise ValueError("Missing YAML frontmatter")
    end = text.find("\n---\n", 4)
    if end == -1:
        raise ValueError("Unterminated YAML frontmatter")
    return text[4:end], text[end + 5 :]


def _semantic_digest(meta: dict[str, Any], body: str) -> str:
    norm = {k: v for k, v in meta.items() if k not in DIGEST_EXCLUDE}
    norm_body = body.replace("\r\n", "\n").replace("\r", "\n").strip() + "\n"
    payload = json.dumps([norm, norm_body], sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_path(rel: str, node_path: str) -> None:
    if len(rel.encode("utf-8")) > 180:
        raise ValueError(f"Path exceeds 180 B: {rel}")
    parts = node_path.split("/")
    for i, seg in enumerate(parts):
        if seg == "_common":
            if i != len(parts) - 1:
                raise ValueError(f"_common must be leaf segment: {node_path}")
            continue
        if not SEGMENT_RE.match(seg):
            raise ValueError(f"Invalid segment {seg!r} in {node_path}")
        if seg.split(".", 1)[0].lower() in WIN_RESERVED:
            raise ValueError(f"Windows reserved name {seg!r}")
    fname = rel.rsplit("/", 1)[-1]
    if fname.split(".", 1)[0].lower() in WIN_RESERVED:
        raise ValueError(f"Windows reserved filename {fname!r}")


def _parse_unit(raw: bytes, rel: str, node_path: str) -> dict[str, Any]:
    if len(raw) > 262_144:
        raise ValueError("File exceeds 256 KiB")
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError("UTF-8 BOM or CR forbidden")
    text = raw.decode("utf-8")
    fm_str, body = _split_fm(text)
    if not body.strip():
        raise ValueError("Empty body")
    meta = yaml.load(fm_str, Loader=_UniqueLoader)
    if not isinstance(meta, dict) or meta.get("schema") != "mindie-graded-unit/1":
        raise ValueError("Invalid unit schema")
    uid = str(meta.get("id", ""))
    if not UNIT_ID_RE.match(uid):
        raise ValueError(f"Invalid unit id: {uid!r}")
    rev = meta.get("revision")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
        raise ValueError(f"Invalid revision: {rev!r}")
    tier = str(meta.get("tier", ""))
    cat = str(meta.get("category", ""))
    strength = str(meta.get("evidence_strength", ""))
    status = str(meta.get("status", "active"))
    if tier not in TIER_CATS or cat not in TIER_CATS[tier] or strength not in ALL_STRENGTHS:
        raise ValueError(f"Invalid tier/category/strength: {tier}/{cat}/{strength}")
    if (node_path == "_common" or node_path.endswith("/_common")) and tier != "L1":
        raise ValueError("_common only allows L1")
    if tier == "L1" and strength not in L1_STRENGTHS:
        raise ValueError(f"L1 forbids {strength}")
    if status not in ("active", "deprecated"):
        raise ValueError(f"Invalid status: {status}")
    prov = meta.get("provenance")
    if not isinstance(prov, dict) or not prov.get("source_type") or not prov.get("source_locator"):
        raise ValueError("Invalid provenance")
    ev_refs = prov.get("evidence_refs") or []
    if tier == "L4" and strength == "reproduced_empirical" and not prov.get("ablation_receipt") and not ev_refs:
        raise ValueError("L4 reproduced_empirical requires ablation_receipt or evidence_refs")
    return {
        "id": uid,
        "revision": rev,
        "node_path": node_path,
        "inherits_from": list(meta.get("inherits_from") or []),
        "replaced_by": list(meta.get("replaced_by") or []),
        "evidence_refs": list(ev_refs),
        "digest": _semantic_digest(meta, body),
    }


def _check_cycles(units: dict[str, dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    color: dict[str, int] = {}

    def dfs(u: str) -> None:
        color[u] = 1
        for p in units[u]["inherits_from"]:
            if p not in units:
                errs.append(f"Missing parent {p} referenced by {u}")
                continue
            if color.get(p, 0) == 1:
                errs.append(f"Cycle detected involving {u} -> {p}")
            elif color.get(p, 0) == 0:
                dfs(p)
        color[u] = 2

    for uid in sorted(units):
        if color.get(uid, 0) == 0:
            dfs(uid)
        for rep in units[uid]["replaced_by"]:
            if rep not in units:
                errs.append(f"Missing replaced_by {rep} in {uid}")
    return errs


def check_corpus(root: Path, base_revision: str | None = None) -> int:
    manifest_path = root / "corpus-manifest.json"
    if not manifest_path.is_file() or manifest_path.stat().st_size > 16_384:
        sys.stderr.write("Invalid or missing corpus-manifest.json\n")
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "mindie-corpus/3":
        sys.stderr.write(f"Unsupported manifest schema: {manifest.get('schema')!r}\n")
        return 2
    for key in ("nodes_dir", "vocab_dir", "evidence_dir"):
        val = str(manifest.get(key, ""))
        if not val or "/" in val or not (root / val).is_dir():
            sys.stderr.write(f"Invalid {key}: {val!r}\n")
            return 2

    nodes_dir = root / manifest["nodes_dir"]
    units: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(nodes_dir, followlinks=False):
        dirnames.sort()
        for fname in sorted(filenames):
            if not fname.endswith(".md"):
                continue
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                errors.append(f"Symlink forbidden: {rel}")
                continue
            node_path = fpath.relative_to(nodes_dir).parent.as_posix()
            try:
                _validate_path(rel, node_path)
                rec = _parse_unit(fpath.read_bytes(), rel, node_path)
            except TimeoutError:
                raise
            except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
                errors.append(f"{rel}: {exc}")
                continue
            if rec["id"] in units:
                errors.append(f"Duplicate unit_id {rec['id']} at {rel}")
            else:
                units[rec["id"]] = rec

    errors.extend(_check_cycles(units))
    for uid, rec in sorted(units.items()):
        top = rec["node_path"].split("/", 1)[0]
        for ref in rec["evidence_refs"]:
            base = str(ref).split("#", 1)[0].strip()
            if base.startswith("evidence/"):
                if not (root / base).is_file():
                    errors.append(f"Dangling evidence_ref in {uid}: {ref}")
            elif base.startswith("docs/evidence/"):
                sub = base[len("docs/evidence/") :]
                if not ((root / "evidence" / top / sub).is_file() or (root / "evidence" / sub).is_file()):
                    errors.append(f"Dangling evidence_ref in {uid}: {ref}")

    if base_revision:
        from mindie_agent.core.outcome import Deadline, OutcomeState
        from mindie_agent.core.platform import resolve_git
        from mindie_agent.core.process import ProcessSpec, run_owned

        git_bin = resolve_git()
        deadline = Deadline.from_timeout(120)

        def git(*args: str) -> bytes:
            if git_bin is None:
                raise ValueError("git executable not found")
            result = run_owned(ProcessSpec(
                argv=(str(git_bin), "-C", str(root), *args),
                deadline=deadline,
                max_capture_bytes=512 * 1024,
            ))
            if result.timed_out:
                raise TimeoutError(f"git {args[0]} timed out")
            if result.outcome is not OutcomeState.SUCCEEDED:
                detail = result.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"git {args[0]} failed (exit {result.exit_code}): {detail}")
            if result.stdout_truncated:
                raise ValueError(f"git {args[0]} output was truncated")
            return result.stdout

        try:
            base = git("rev-parse", "--verify", "--end-of-options", f"{base_revision}^{{commit}}").decode().strip()
            base_map: dict[str, tuple[str, int]] = {}
            node_prefix = f"{nodes_dir.name}/"
            for rel in git("ls-tree", "-r", "-z", "--name-only", base, "--", nodes_dir.name).decode().split("\0"):
                if rel.endswith(".md"):
                    node_path = rel.removeprefix(node_prefix).rpartition("/")[0]
                    _validate_path(rel, node_path)
                    old = _parse_unit(git("show", f"{base}:./{rel}"), rel, node_path)
                    base_map[old["id"]] = (old["digest"], old["revision"])
            for uid, rec in units.items():
                if uid in base_map and base_map[uid][0] != rec["digest"] and rec["revision"] < base_map[uid][1] + 1:
                    errors.append(f"Revision bump required for {uid}")
        except TimeoutError:
            raise
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            errors.append(f"Cannot check base revision {base_revision!r}: {exc}")

    vocab_dir = root / manifest["vocab_dir"]
    vm = json.loads((vocab_dir / "vocab-manifest.json").read_text(encoding="utf-8"))
    if vm.get("schema") != "mindie-vocab/1":
        errors.append("Invalid vocab-manifest.json schema")
    for fname in vm.get("files", []):
        yaml.safe_load((vocab_dir / fname).read_text(encoding="utf-8"))
    if errors:
        sys.stderr.writelines(f"ERROR: {e}\n" for e in errors[:50])
        return 2
    sys.stdout.write(f"publication_check: OK ({len(units)} units)\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-trust streaming CI validator for mindie-corpus/3.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--base-revision", default=None)
    args = ap.parse_args()
    return check_corpus(args.root.resolve(), args.base_revision)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
