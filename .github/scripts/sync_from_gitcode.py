#!/usr/bin/env python3
"""Synchronize this GitHub mirror from GitCode Ascend/MindIE-Agent."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

UPSTREAM_REPO = "https://gitcode.com/Ascend/MindIE-Agent"
UPSTREAM_BRANCH = "master"
STATE_RELPATH = ".github/mirror-state.json"

PRESERVED_FILES = frozenset(
    {
        ".github/scripts/sync_from_gitcode.py",
        STATE_RELPATH,
    }
)
PRESERVED_DIRS = (".github/workflows",)

BANNER_START = "<!-- github-mirror-notice:start -->"
BANNER_END = "<!-- github-mirror-notice:end -->"
BANNER_RE = re.compile(
    rf"{re.escape(BANNER_START)}.*?{re.escape(BANNER_END)}\n*",
    flags=re.DOTALL,
)

ZH_BANNER = f"""{BANNER_START}
> [!IMPORTANT]
> **项目整体迁移公告 / Project Migration Notice**
>
> **MindIE-Agent 主仓库已正式迁移至 GitCode**：👉 **[https://gitcode.com/Ascend/MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)**
>
> - **主开发与社区入口**：请前往 **[Ascend/MindIE-Agent (GitCode)](https://gitcode.com/Ascend/MindIE-Agent)** 提交 Issue、Pull Request、获取最新版本发布与最新安装脚本。
> - **本仓库定位**：本 GitHub 仓库（`mindie-agent/mindie-agent`）已切换为 GitCode 主仓 `master` 分支的**定时自动只读镜像**。
> - **旧版多仓归档**：原 v0.1.x 多仓架构的核心组件、插件与知识语料已全部整合至 GitCode 单仓，对应历史组件仓已转为私有归档；原主仓 v0.1 历史保留在 [`archive/v0.1`](https://github.com/mindie-agent/mindie-agent/tree/archive/v0.1) 分支。
{BANNER_END}

"""

EN_BANNER = f"""{BANNER_START}
> [!IMPORTANT]
> **Project Migration Notice**
>
> **The primary MindIE-Agent repository has migrated to GitCode**: 👉 **[https://gitcode.com/Ascend/MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)**
>
> - **Primary Home**: Please file Issues, submit Pull Requests, and download official releases at **[Ascend/MindIE-Agent (GitCode)](https://gitcode.com/Ascend/MindIE-Agent)**.
> - **Mirror Status**: This GitHub repository (`mindie-agent/mindie-agent`) is an **automated read-only mirror** of the GitCode `master` branch.
> - **Legacy Multi-Repo Consolidation**: Core runtime components, host plugins, and knowledge corpora from v0.1.x have been consolidated into the unified GitCode monorepo and their legacy GitHub repositories have been archived as private; legacy v0.1 main-repo history is preserved on the [`archive/v0.1`](https://github.com/mindie-agent/mindie-agent/tree/archive/v0.1) branch.
{BANNER_END}

"""


def is_preserved(rel_posix: str) -> bool:
    if rel_posix in PRESERVED_FILES:
        return True
    for prefix in PRESERVED_DIRS:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def is_parent_of_preserved(rel_posix: str) -> bool:
    targets = list(PRESERVED_FILES) + list(PRESERVED_DIRS)
    return any(t.startswith(rel_posix + "/") for t in targets)


def normalize_tar_path(name: str) -> str | None:
    cleaned = name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned == ".":
        return None
    norm = posixpath.normpath(cleaned)
    if norm in (".", "") or norm.startswith("/") or norm == ".." or norm.startswith("../"):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return norm


def clean_working_tree(repo_root: Path) -> None:
    for root, dirs, files in os.walk(repo_root, topdown=True):
        root_path = Path(root)
        rel_root = root_path.relative_to(repo_root)
        rel_prefix = "" if rel_root == Path(".") else rel_root.as_posix()

        kept_dirs: list[str] = []
        for d in dirs:
            rel_d = f"{rel_prefix}/{d}" if rel_prefix else d
            if rel_d == ".git" or is_preserved(rel_d):
                continue
            d_path = root_path / d
            if d_path.is_symlink():
                d_path.unlink()
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for f in files:
            rel_f = f"{rel_prefix}/{f}" if rel_prefix else f
            if is_preserved(rel_f):
                continue
            (root_path / f).unlink()

    for root, dirs, files in os.walk(repo_root, topdown=False):
        root_path = Path(root)
        if root_path == repo_root:
            continue
        rel_d = root_path.relative_to(repo_root).as_posix()
        if rel_d == ".git" or rel_d.startswith(".git/"):
            continue
        if is_preserved(rel_d) or is_parent_of_preserved(rel_d):
            continue
        if not any(root_path.iterdir()):
            root_path.rmdir()


def extract_upstream_tree(repo_root: Path, upstream_sha: str) -> None:
    proc = subprocess.Popen(
        ["git", "archive", "--format=tar", upstream_sha],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if member.type in (tarfile.XGLTYPE, tarfile.XHDTYPE):
                    continue
                rel_posix = normalize_tar_path(member.name)
                if rel_posix is None or is_preserved(rel_posix):
                    continue

                dest = repo_root / Path(*rel_posix.split("/"))
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(member)
                    if src is None:
                        continue
                    with dest.open("wb") as out_f:
                        shutil.copyfileobj(src, out_f)
                    if member.mode & 0o111:
                        dest.chmod(0o755)
                    else:
                        dest.chmod(0o644)
                elif member.issym():
                    link_target = member.linkname
                    if os.path.isabs(link_target):
                        raise ValueError(f"Unsafe absolute symlink target: {link_target!r}")
                    resolved = (dest.parent / link_target).resolve()
                    if not resolved.is_relative_to(repo_root.resolve()):
                        raise ValueError(f"Symlink escapes repo root: {rel_posix} -> {link_target}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() or dest.is_symlink():
                        dest.unlink()
                    os.symlink(link_target, dest)
    finally:
        proc.stdout.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"git archive failed (rc={rc}): {stderr_out.strip()}")


def inject_banner(readme_path: Path, banner: str) -> None:
    if not readme_path.exists():
        return
    raw = readme_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    stripped = BANNER_RE.sub("", raw, count=1).lstrip("\n")
    updated = banner + stripped
    readme_path.write_text(updated, encoding="utf-8", newline="\n")


def read_last_commit(repo_root: Path) -> str:
    state_path = repo_root / STATE_RELPATH
    if not state_path.exists():
        return ""
    data = json.loads(state_path.read_text(encoding="utf-8"))
    return str(data.get("upstream_commit", "")).strip()


def write_state(repo_root: Path, upstream_sha: str) -> None:
    state_path = repo_root / STATE_RELPATH
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_branch": UPSTREAM_BRANCH,
        "upstream_commit": upstream_sha,
    }
    state_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-sha", required=True, help="Full commit SHA fetched from GitCode")
    parser.add_argument("--force", action="store_true", help="Force re-sync even if SHA matches state")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    upstream_sha = args.upstream_sha.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", upstream_sha):
        print(f"ERROR: invalid upstream SHA: {upstream_sha!r}", file=sys.stderr)
        return 2

    last_sha = read_last_commit(repo_root)
    if not args.force and last_sha == upstream_sha:
        print(f"Already synced to {UPSTREAM_REPO}@{upstream_sha}")
        return 0

    clean_working_tree(repo_root)
    extract_upstream_tree(repo_root, upstream_sha)
    inject_banner(repo_root / "README.md", ZH_BANNER)
    inject_banner(repo_root / "README.en.md", EN_BANNER)
    write_state(repo_root, upstream_sha)
    print(f"Synced mirror working tree to {UPSTREAM_REPO}@{upstream_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
