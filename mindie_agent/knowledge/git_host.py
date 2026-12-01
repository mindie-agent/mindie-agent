# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lightweight multi-forge GitHostAdapter protocol and stdlib implementations.

[Invariants]
- Zero hard binding to GitHub gh CLI; supports GitHub, GitCode, GitLab, Gitea, and BareGit.
- All HTTP calls route exclusively through mindie_agent.core.net.build_outbound_opener() respecting 6-level CA, proxy/NO_PROXY, redirect header stripping, and offline guard.
- Credentials are read strictly from named environment variables (never stored in config/disk).
- All git subprocess invocations route exclusively through mindie_agent.core.process.run_owned().
- TimeoutError is always propagated untouched (never masked as OSError or empty response).
[Timeouts & Locks] Every network and git call enforces caller Deadline with explicit remaining_s().
[Side-Effect Policy] query_pr_and_branch is strictly read-only; create_or_update_pr mutates remote PR state.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from mindie_agent.core.net import (
    EnterpriseNetworkError,
    build_outbound_opener,
    git_transport_environment,
    sanitize_url,
)
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.api import ForgeKind

__all__ = (
    "MAX_FORGE_RESPONSE_BYTES",
    "BareGitPushAdapter",
    "ForgeError",
    "ForgeTimeoutError",
    "GitCodeAdapter",
    "GitHostAdapter",
    "GitHubAdapter",
    "GitLabGiteaAdapter",
    "RemoteBranchStatus",
    "build_git_host_adapter",
)

MAX_FORGE_RESPONSE_BYTES: int = 4 * 1024 * 1024
PrAction = Literal["submitted", "updated", "unchanged"]
PrState = Literal["open", "merged", "closed", "none"]


class ForgeError(RuntimeError):
    """Raised on deterministic non-timeout remote forge API or git errors."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ForgeTimeoutError(TimeoutError):
    """Raised when a remote forge API or git operation exceeds Deadline (triggers unknown state)."""


@dataclass(frozen=True, slots=True)
class RemoteBranchStatus:
    """Read-only reconciliation snapshot of a remote contribution branch and associated PR."""

    branch_exists: bool
    remote_head_sha: str | None
    pr_url: str | None
    pr_number: int | None
    pr_state: PrState


class GitHostAdapter(Protocol):
    """Forge-agnostic adapter protocol for PR creation/update and read-only reconciliation."""

    forge: ForgeKind

    def create_or_update_pr(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        deadline: Deadline,
    ) -> tuple[PrAction, str | None, int | None]: ...

    def query_pr_and_branch(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        deadline: Deadline,
    ) -> RemoteBranchStatus: ...


def _http_json(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    payload: Mapping[str, Any] | None = None,
    deadline: Deadline,
) -> tuple[int, Any]:
    safe_url = sanitize_url(url)
    remaining = deadline.remaining_s()
    if remaining <= 0.0:
        raise ForgeTimeoutError(f"Deadline expired before {method} {safe_url}")

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json", "User-Agent": "mindie-agent/0.2.0", **headers}
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        opener = build_outbound_opener(
            url=url,
            https_only=True,
            allow_loopback_http=True,
        )
        with opener.open(req, timeout=remaining) as resp:
            raw_bytes = resp.read(MAX_FORGE_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_FORGE_RESPONSE_BYTES:
                raise ForgeError(
                    f"Forge response exceeds 4 MiB limit ({method} {safe_url})"
                )
            raw = raw_bytes.decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else None
            return int(resp.status), parsed
    except TimeoutError as exc:
        raise ForgeTimeoutError(f"Forge API timed out ({method} {safe_url}): {exc}") from exc
    except EnterpriseNetworkError as exc:
        raise ForgeError(f"Forge network policy error ({method} {safe_url}): {exc.structured.message}") from exc
    except urllib.error.HTTPError as exc:
        err_body = exc.read(4096).decode("utf-8", errors="replace")[:512]
        if exc.code in (408, 504):
            raise ForgeTimeoutError(f"Forge HTTP {exc.code} on {method} {safe_url}: {err_body}") from exc
        raise ForgeError(
            f"Forge HTTP {exc.code} on {method} {safe_url}: {err_body}", status_code=exc.code
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc.reason).lower():
            raise ForgeTimeoutError(f"Forge connection timed out ({method} {safe_url}): {exc}") from exc
        raise ForgeError(f"Forge network error ({method} {safe_url}): {exc}") from exc


def _split_owner_repo(target_repo: str) -> tuple[str, str]:
    cleaned = target_repo.strip()
    if cleaned.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(cleaned)
        path = parsed.path.strip("/")
    elif ":" in cleaned and "@" in cleaned.split(":", 1)[0]:
        path = cleaned.split(":", 1)[1].strip("/")
    else:
        path = cleaned.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        raise ForgeError(f"Cannot derive owner/repo from target_repo={target_repo!r}")
    return parts[-2], parts[-1]


def _git_ls_remote_head(
    target_repo: str,
    head_branch: str,
    *,
    deadline: Deadline,
) -> tuple[bool, str | None]:
    cleaned_repo = target_repo.strip()
    cleaned_branch = head_branch.strip()
    if (
        not cleaned_repo
        or cleaned_repo.startswith("-")
        or cleaned_repo.lower().startswith("ext::")
        or not cleaned_branch
        or cleaned_branch.startswith("-")
    ):
        raise ForgeError(f"Unsafe target_repo or head_branch rejected: {target_repo!r} / {head_branch!r}")
    git_bin = resolve_git()
    if git_bin is None:
        raise ForgeError("git executable not found")
    ref = f"refs/heads/{cleaned_branch}"
    git_env = git_transport_environment()
    env_unset = tuple(k for k in os.environ if k not in git_env)
    outcome = run_owned(
        ProcessSpec(
            argv=(
                str(git_bin),
                "-c",
                "credential.helper=",
                "-c",
                "core.askPass=",
                "-c",
                "protocol.ext.allow=never",
                "ls-remote",
                "--heads",
                "--",
                cleaned_repo,
                ref,
            ),
            deadline=deadline,
            env_overrides=tuple(git_env.items()),
            env_unset=env_unset,
            max_capture_bytes=256 * 1024,
        )
    )
    safe_repo = sanitize_url(target_repo)
    if outcome.timed_out:
        raise ForgeTimeoutError(f"git ls-remote timed out for {safe_repo}")
    if outcome.outcome is not OutcomeState.SUCCEEDED:
        err = outcome.stderr.decode("utf-8", errors="replace").strip()
        raise ForgeError(f"git ls-remote failed (exit {outcome.exit_code}): {err}")
    for line in outcome.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == ref:
            return True, parts[0]
    return False, None


class GitHubAdapter:
    """GitHub REST API v3 adapter reading token from configurable env var (default GITHUB_TOKEN)."""

    forge: ForgeKind = "github"

    def __init__(
        self,
        *,
        api_base: str = "https://api.github.com",
        token_env: str = "GITHUB_TOKEN",
    ) -> None:
        self._api_base = api_base.rstrip("/")
        self._token_env = token_env

    def _headers(self) -> dict[str, str]:
        auth_val = os.environ.get(self._token_env, "").strip()
        if not auth_val:
            raise ForgeError(f"Missing GitHub credentials in env var {self._token_env}")
        return {
            "Authorization": f"Bearer {auth_val}",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def query_pr_and_branch(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        deadline: Deadline,
    ) -> RemoteBranchStatus:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()

        branch_exists = False
        remote_head_sha: str | None = None
        ref_url = f"{self._api_base}/repos/{owner}/{repo}/git/ref/heads/{urllib.parse.quote(head_branch, safe='')}"
        try:
            _, ref_data = _http_json("GET", ref_url, headers=headers, deadline=deadline)
            if isinstance(ref_data, Mapping):
                obj = ref_data.get("object")
                if isinstance(obj, Mapping) and isinstance(obj.get("sha"), str):
                    branch_exists = True
                    remote_head_sha = obj["sha"]
        except ForgeError as exc:
            if exc.status_code != 404:
                raise

        head_q = urllib.parse.quote(f"{owner}:{head_branch}", safe="")
        base_q = urllib.parse.quote(base_branch, safe="")
        pr_url_req = f"{self._api_base}/repos/{owner}/{repo}/pulls?state=all&head={head_q}&base={base_q}"
        _, prs = _http_json("GET", pr_url_req, headers=headers, deadline=deadline)
        pr_url: str | None = None
        pr_number: int | None = None
        pr_state: PrState = "none"
        if isinstance(prs, list) and prs:
            pr = prs[0]
            if isinstance(pr, Mapping):
                pr_url = str(pr.get("html_url") or "") or None
                pr_number = int(pr["number"]) if isinstance(pr.get("number"), int) else None
                if pr.get("merged_at"):
                    pr_state = "merged"
                elif pr.get("state") == "open":
                    pr_state = "open"
                elif pr.get("state") == "closed":
                    pr_state = "closed"
        return RemoteBranchStatus(branch_exists, remote_head_sha, pr_url, pr_number, pr_state)

    def create_or_update_pr(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        deadline: Deadline,
    ) -> tuple[PrAction, str | None, int | None]:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()
        existing = self.query_pr_and_branch(
            target_repo=target_repo, head_branch=head_branch, base_branch=base_branch, deadline=deadline
        )
        if existing.pr_state == "open" and existing.pr_number is not None:
            patch_url = f"{self._api_base}/repos/{owner}/{repo}/pulls/{existing.pr_number}"
            _, data = _http_json(
                "PATCH",
                patch_url,
                headers=headers,
                payload={"title": title, "body": body},
                deadline=deadline,
            )
            url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else existing.pr_url
            return "updated", url, existing.pr_number

        post_url = f"{self._api_base}/repos/{owner}/{repo}/pulls"
        _, data = _http_json(
            "POST",
            post_url,
            headers=headers,
            payload={"title": title, "body": body, "head": head_branch, "base": base_branch},
            deadline=deadline,
        )
        url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else None
        num = int(data["number"]) if isinstance(data, Mapping) and isinstance(data.get("number"), int) else None
        return "submitted", url, num


class GitCodeAdapter:
    """GitCode OpenAPI v5 adapter reading token from configurable env var (default GITCODE_TOKEN)."""

    forge: ForgeKind = "gitcode"

    def __init__(
        self,
        *,
        api_base: str = "https://api.gitcode.com/api/v5",
        token_env: str = "GITCODE_TOKEN",
    ) -> None:
        self._api_base = api_base.rstrip("/")
        self._token_env = token_env

    def _headers(self) -> dict[str, str]:
        auth_val = os.environ.get(self._token_env, "").strip()
        if not auth_val:
            raise ForgeError(f"Missing GitCode credentials in env var {self._token_env}")
        return {"Authorization": f"Bearer {auth_val}"}

    def query_pr_and_branch(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        deadline: Deadline,
    ) -> RemoteBranchStatus:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()

        branch_exists = False
        remote_head_sha: str | None = None
        br_url = f"{self._api_base}/repos/{owner}/{repo}/branches/{urllib.parse.quote(head_branch, safe='')}"
        try:
            _, br_data = _http_json("GET", br_url, headers=headers, deadline=deadline)
            if isinstance(br_data, Mapping):
                commit = br_data.get("commit")
                sha = commit.get("sha") if isinstance(commit, Mapping) else br_data.get("sha")
                if isinstance(sha, str) and sha:
                    branch_exists = True
                    remote_head_sha = sha
        except ForgeError as exc:
            if exc.status_code != 404:
                raise

        head_q = urllib.parse.quote(head_branch, safe="")
        base_q = urllib.parse.quote(base_branch, safe="")
        pr_list_url = f"{self._api_base}/repos/{owner}/{repo}/pulls?state=all&head={head_q}&base={base_q}"
        _, prs = _http_json("GET", pr_list_url, headers=headers, deadline=deadline)
        pr_url: str | None = None
        pr_number: int | None = None
        pr_state: PrState = "none"
        if isinstance(prs, list) and prs:
            pr = prs[0]
            if isinstance(pr, Mapping):
                pr_url = str(pr.get("html_url") or pr.get("url") or "") or None
                pr_number = int(pr["number"]) if isinstance(pr.get("number"), int) else None
                raw_st = str(pr.get("state") or "").lower()
                if raw_st == "merged" or pr.get("merged_at"):
                    pr_state = "merged"
                elif raw_st in ("open", "opened"):
                    pr_state = "open"
                elif raw_st == "closed":
                    pr_state = "closed"
        return RemoteBranchStatus(branch_exists, remote_head_sha, pr_url, pr_number, pr_state)

    def create_or_update_pr(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        deadline: Deadline,
    ) -> tuple[PrAction, str | None, int | None]:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()
        existing = self.query_pr_and_branch(
            target_repo=target_repo, head_branch=head_branch, base_branch=base_branch, deadline=deadline
        )
        if existing.pr_state == "open" and existing.pr_number is not None:
            patch_url = f"{self._api_base}/repos/{owner}/{repo}/pulls/{existing.pr_number}"
            _, data = _http_json(
                "PATCH",
                patch_url,
                headers=headers,
                payload={"title": title, "body": body},
                deadline=deadline,
            )
            url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else existing.pr_url
            return "updated", url, existing.pr_number

        post_url = f"{self._api_base}/repos/{owner}/{repo}/pulls"
        _, data = _http_json(
            "POST",
            post_url,
            headers=headers,
            payload={"title": title, "body": body, "head": head_branch, "base": base_branch},
            deadline=deadline,
        )
        url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else None
        num = int(data["number"]) if isinstance(data, Mapping) and isinstance(data.get("number"), int) else None
        return "submitted", url, num


class GitLabGiteaAdapter:
    """Enterprise GitLab (API v4) / Gitea (API v1) PR/MR adapter."""

    def __init__(
        self,
        *,
        forge: Literal["gitlab", "gitea"] = "gitlab",
        api_base: str = "https://gitlab.com/api/v4",
        token_env: str | None = None,
    ) -> None:
        self.forge: ForgeKind = forge
        self._api_base = api_base.rstrip("/")
        self._token_env = token_env or ("GITLAB_TOKEN" if forge == "gitlab" else "GITEA_TOKEN")

    def _headers(self) -> dict[str, str]:
        auth_val = os.environ.get(self._token_env, "").strip()
        if not auth_val:
            raise ForgeError(f"Missing {self.forge} credentials in env var {self._token_env}")
        if self.forge == "gitlab":
            return {"PRIVATE-TOKEN": auth_val}
        return {"Authorization": f"token {auth_val}"}

    def query_pr_and_branch(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        deadline: Deadline,
    ) -> RemoteBranchStatus:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()
        if self.forge == "gitlab":
            proj = urllib.parse.quote(f"{owner}/{repo}", safe="")
            branch_exists = False
            remote_sha: str | None = None
            try:
                _, br = _http_json(
                    "GET",
                    f"{self._api_base}/projects/{proj}/repository/branches/{urllib.parse.quote(head_branch, safe='')}",
                    headers=headers,
                    deadline=deadline,
                )
                if isinstance(br, Mapping) and isinstance(br.get("commit"), Mapping):
                    sha = br["commit"].get("id")
                    if isinstance(sha, str) and sha:
                        branch_exists = True
                        remote_sha = sha
            except ForgeError as exc:
                if exc.status_code != 404:
                    raise
            _, mrs = _http_json(
                "GET",
                f"{self._api_base}/projects/{proj}/merge_requests?state=all"
                f"&source_branch={urllib.parse.quote(head_branch, safe='')}"
                f"&target_branch={urllib.parse.quote(base_branch, safe='')}",
                headers=headers,
                deadline=deadline,
            )
            if isinstance(mrs, list) and mrs and isinstance(mrs[0], Mapping):
                mr = mrs[0]
                st = str(mr.get("state") or "").lower()
                pr_state: PrState = "merged" if st == "merged" else ("open" if st == "opened" else "closed")
                num = int(mr["iid"]) if isinstance(mr.get("iid"), int) else None
                return RemoteBranchStatus(branch_exists, remote_sha, str(mr.get("web_url") or "") or None, num, pr_state)
            return RemoteBranchStatus(branch_exists, remote_sha, None, None, "none")

        # Gitea v1
        branch_exists = False
        remote_sha = None
        try:
            _, br = _http_json(
                "GET",
                f"{self._api_base}/repos/{owner}/{repo}/branches/{urllib.parse.quote(head_branch, safe='')}",
                headers=headers,
                deadline=deadline,
            )
            if isinstance(br, Mapping) and isinstance(br.get("commit"), Mapping):
                sha = br["commit"].get("id")
                if isinstance(sha, str) and sha:
                    branch_exists = True
                    remote_sha = sha
        except ForgeError as exc:
            if exc.status_code != 404:
                raise
        _, prs = _http_json(
            "GET",
            f"{self._api_base}/repos/{owner}/{repo}/pulls?state=all",
            headers=headers,
            deadline=deadline,
        )
        if isinstance(prs, list):
            for pr in prs:
                if not isinstance(pr, Mapping):
                    continue
                head_obj = pr.get("head")
                base_obj = pr.get("base")
                if (
                    isinstance(head_obj, Mapping)
                    and head_obj.get("ref") == head_branch
                    and isinstance(base_obj, Mapping)
                    and base_obj.get("ref") == base_branch
                ):
                    pr_state = "merged" if pr.get("merged") else ("open" if pr.get("state") == "open" else "closed")
                    num = int(pr["number"]) if isinstance(pr.get("number"), int) else None
                    return RemoteBranchStatus(branch_exists, remote_sha, str(pr.get("html_url") or "") or None, num, pr_state)
        return RemoteBranchStatus(branch_exists, remote_sha, None, None, "none")

    def create_or_update_pr(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        deadline: Deadline,
    ) -> tuple[PrAction, str | None, int | None]:
        owner, repo = _split_owner_repo(target_repo)
        headers = self._headers()
        existing = self.query_pr_and_branch(
            target_repo=target_repo, head_branch=head_branch, base_branch=base_branch, deadline=deadline
        )
        if self.forge == "gitlab":
            proj = urllib.parse.quote(f"{owner}/{repo}", safe="")
            if existing.pr_state == "open" and existing.pr_number is not None:
                _, data = _http_json(
                    "PUT",
                    f"{self._api_base}/projects/{proj}/merge_requests/{existing.pr_number}",
                    headers=headers,
                    payload={"title": title, "description": body},
                    deadline=deadline,
                )
                url = str(data.get("web_url")) if isinstance(data, Mapping) and data.get("web_url") else existing.pr_url
                return "updated", url, existing.pr_number
            _, data = _http_json(
                "POST",
                f"{self._api_base}/projects/{proj}/merge_requests",
                headers=headers,
                payload={"title": title, "description": body, "source_branch": head_branch, "target_branch": base_branch},
                deadline=deadline,
            )
            url = str(data.get("web_url")) if isinstance(data, Mapping) and data.get("web_url") else None
            num = int(data["iid"]) if isinstance(data, Mapping) and isinstance(data.get("iid"), int) else None
            return "submitted", url, num

        # Gitea v1
        if existing.pr_state == "open" and existing.pr_number is not None:
            _, data = _http_json(
                "PATCH",
                f"{self._api_base}/repos/{owner}/{repo}/pulls/{existing.pr_number}",
                headers=headers,
                payload={"title": title, "body": body},
                deadline=deadline,
            )
            url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else existing.pr_url
            return "updated", url, existing.pr_number
        _, data = _http_json(
            "POST",
            f"{self._api_base}/repos/{owner}/{repo}/pulls",
            headers=headers,
            payload={"title": title, "body": body, "head": head_branch, "base": base_branch},
            deadline=deadline,
        )
        url = str(data.get("html_url")) if isinstance(data, Mapping) and data.get("html_url") else None
        num = int(data["number"]) if isinstance(data, Mapping) and isinstance(data.get("number"), int) else None
        return "submitted", url, num


class BareGitPushAdapter:
    """Forge-free Git hosting adapter reconciling branches directly via git ls-remote."""

    forge: ForgeKind = "git"

    def query_pr_and_branch(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        deadline: Deadline,
    ) -> RemoteBranchStatus:
        _ = base_branch
        exists, sha = _git_ls_remote_head(target_repo, head_branch, deadline=deadline)
        return RemoteBranchStatus(
            branch_exists=exists,
            remote_head_sha=sha,
            pr_url=None,
            pr_number=None,
            pr_state="none",
        )

    def create_or_update_pr(
        self,
        *,
        target_repo: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        deadline: Deadline,
    ) -> tuple[PrAction, str | None, int | None]:
        _ = (base_branch, title, body)
        exists, sha = _git_ls_remote_head(target_repo, head_branch, deadline=deadline)
        if not exists or not sha:
            raise ForgeError(f"Pushed branch {head_branch!r} not visible on remote {target_repo!r}")
        ref_receipt = f"{target_repo}#refs/heads/{head_branch}@{sha[:12]}"
        return "submitted", ref_receipt, None


def build_git_host_adapter(
    forge: ForgeKind,
    *,
    api_base: str | None = None,
    token_env: str | None = None,
) -> GitHostAdapter:
    """Factory creating the requested GitHostAdapter implementation."""
    if forge == "github":
        return GitHubAdapter(
            api_base=api_base or "https://api.github.com",
            token_env=token_env or "GITHUB_TOKEN",
        )
    if forge == "gitcode":
        return GitCodeAdapter(
            api_base=api_base or "https://api.gitcode.com/api/v5",
            token_env=token_env or "GITCODE_TOKEN",
        )
    if forge in ("gitlab", "gitea"):
        default_base = (
            "https://gitlab.com/api/v4" if forge == "gitlab" else "https://gitea.com/api/v1"
        )
        return GitLabGiteaAdapter(
            forge=forge,
            api_base=api_base or default_base,
            token_env=token_env,
        )
    if forge == "git":
        return BareGitPushAdapter()
    raise ValueError(f"Unsupported forge kind: {forge!r}")
