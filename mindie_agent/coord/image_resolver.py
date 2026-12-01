# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Offline cross-framework Ascend container image resolver with chip/CANN mismatch prevention.

[Invariants]
- 100% offline: ZERO GitHub API/HTML scraping, ZERO HTTP/socket/network calls.
- Hard-bans bare `:latest`, untagged/undigested image refs, and literal `auto` (exit code 2).
- Prevents chip-family mismatches (A2/A3/A5/310P) and CANN major.minor / chip-floor mismatches
  across vllm-ascend, mindie, mindie-sd, xllm, and generic images.
- `local-latest` selects exclusively from already-fetched local `docker images` output.
[Timeouts & Locks] Pure <1ms string/regex resolution; zero locks or I/O.
[Side-Effect Policy] Pure module; never performs network, disk, or subprocess operations.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.contracts.cann_abi import extract_cann_version_from_text, parse_cann_version
from mindie_agent.coord.api import ChipFamily, FrameworkName
from mindie_agent.core.api import ExitCode, MindieCoreError

__all__ = (
    "ImageResolution",
    "ImageResolutionError",
    "LocalImageEntry",
    "detect_image_cann_version",
    "detect_image_chip_family",
    "parse_cann_major_minor",
    "parse_docker_images_output",
    "resolve_image",
)

_IMAGE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:_\d+)?", re.IGNORECASE)
_CANN_MARKER_RE = re.compile(r"(?:^|[-_.:/])cann[-_]?", re.IGNORECASE)
# Keep older image tags detectable so the compatibility floor can reject them.
_LEGACY_CANN_TAG_RE = re.compile(
    r"(?<![\d.])(?!(?:8|9|26)\.)(\d+\.\d+(?:\.(?:\d+|rc\d+|t\d+|alpha\d+|beta\d+))?)"
    r"(?=$|[-_.:/])",
    re.IGNORECASE,
)

# Minimum CANN major.minor floor required by newer Ascend chip generations.
_CHIP_MIN_CANN: dict[ChipFamily, tuple[int, int]] = {
    "A3": (8, 0),
    "A5": (8, 2),
}

_DIGEST_RE = re.compile(r"@sha256:[0-9a-fA-F]{64}$")

_FRAMEWORK_TOKENS: dict[FrameworkName, tuple[str, ...]] = {
    "vllm-ascend": ("vllm-ascend", "vllm_ascend", "vllm"),
    "mindie": ("mindie",),
    "mindie-sd": ("mindie-sd", "mindie_sd", "mindiesd"),
    "xllm": ("xllm",),
    "generic": (),
}


class ImageResolutionError(MindieCoreError):
    """Structured offline image resolution or chip/CANN mismatch error (exit code 2)."""

    def __init__(
        self,
        error_code: str,
        message: str,
        remediation: str = "",
        *,
        exit_code: ExitCode = ExitCode.USAGE_ERROR,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )


@dataclass(frozen=True, slots=True)
class LocalImageEntry:
    """Single parsed line from `docker images --format '{{.Repository}}:{{.Tag}}|{{.Digest}}|{{.ID}}|{{.CreatedAt}}'`."""

    repository: str
    tag: str
    digest: str
    image_id: str
    created_at: str

    @property
    def reference(self) -> str:
        if self.tag and self.tag != "<none>":
            return f"{self.repository}:{self.tag}"
        if self.digest and self.digest.startswith("sha256:"):
            return f"{self.repository}@{self.digest}"
        return self.repository


@dataclass(frozen=True, slots=True)
class ImageResolution:
    """Validated offline image selection carrying chip and CANN compatibility proof."""

    image: str
    image_chip: ChipFamily
    host_chip: ChipFamily
    image_cann: str | None
    host_cann: str | None
    framework: FrameworkName
    source: Literal["explicit", "local_latest"]
    digest: str | None = None


def _split_repo_and_tag(image_ref: str) -> tuple[str, str | None, str | None]:
    """Split an image reference into (repository, tag, digest) while respecting registry ports."""
    ref = image_ref.strip()
    digest: str | None = None
    digest_match = _DIGEST_RE.search(ref)
    if digest_match is not None:
        digest = ref[digest_match.start() + 1 :]
        ref = ref[: digest_match.start()]

    last_slash = ref.rfind("/")
    last_colon = ref.rfind(":")
    if last_colon > last_slash:
        repo = ref[:last_colon]
        tag = ref[last_colon + 1 :]
        return (repo, tag, digest)
    return (ref, None, digest)


def detect_image_chip_family(image_ref: str) -> ChipFamily:
    """Extract declared Ascend chip family (A2/A3/A5/310P/unknown) from image tag/name."""
    repo, tag, _ = _split_repo_and_tag(image_ref)
    # Inspect explicit tag first so registry/org segments cannot shadow the tag marker.
    search_targets = [t for t in (tag, repo, image_ref) if t]
    for target in search_targets:
        for token in _IMAGE_TOKEN_RE.findall(target):
            if (family := detect_chip_family(token)) != "unknown":
                return family
    return "unknown"


def detect_image_cann_version(image_ref: str) -> str | None:
    """Extract declared CANN version token (e.g. '8.0.rc3' or '8.1.0') from an image ref."""
    repo, tag, _ = _split_repo_and_tag(image_ref)
    for target in (tag, repo, image_ref):
        if not target:
            continue
        for marker in _CANN_MARKER_RE.finditer(target):
            suffix = target[marker.end():]
            if (version := extract_cann_version_from_text(suffix)) and suffix.startswith(version):
                return version
            if match := _LEGACY_CANN_TAG_RE.match(suffix):
                return match[1]
    return None


def parse_cann_major_minor(version_text: str | None) -> tuple[int, int] | None:
    """Parse a CANN version string into its `(major, minor)` integer tuple."""
    version = extract_cann_version_from_text(version_text or "")
    if version is None:
        match = _LEGACY_CANN_TAG_RE.search(version_text or "")
        if match is None:
            return None
        major, minor, *_ = match[1].split(".")
        return int(major), int(minor)
    # Compatibility compares only major/minor, including decorated and internal builds.
    release = parse_cann_version(".".join(version.split(".", 2)[:2]))
    return (release.major, release.minor)


def _validate_chip_and_cann(
    image_ref: str,
    *,
    host_chip: ChipFamily,
    host_cann: str | None,
) -> tuple[ChipFamily, str | None]:
    """Validate chip family and CANN version compatibility; raise ImageResolutionError on mismatch."""
    img_chip = detect_image_chip_family(image_ref)
    if img_chip != "unknown" and host_chip != "unknown" and img_chip != host_chip:
        raise ImageResolutionError(
            "image_chip_mismatch",
            (
                f"Image {image_ref!r} targets chip family {img_chip}, which mismatches "
                f"host chip family {host_chip}."
            ),
            f"Pass an image matching {host_chip} (or a chip-agnostic tag) or use `local-latest`.",
        )

    img_cann = detect_image_cann_version(image_ref)
    img_mm = parse_cann_major_minor(img_cann)
    host_mm = parse_cann_major_minor(host_cann)

    if img_mm is not None and host_mm is not None and img_mm != host_mm:
        raise ImageResolutionError(
            "image_cann_mismatch",
            (
                f"Image {image_ref!r} declares CANN {img_cann} (major.minor={img_mm[0]}.{img_mm[1]}), "
                f"which mismatches host CANN {host_cann} (major.minor={host_mm[0]}.{host_mm[1]})."
            ),
            f"Select an image built for CANN {host_mm[0]}.{host_mm[1]}.x.",
        )

    min_floor = _CHIP_MIN_CANN.get(host_chip)
    if img_mm is not None and min_floor is not None and img_mm < min_floor:
        raise ImageResolutionError(
            "image_cann_mismatch",
            (
                f"Image {image_ref!r} declares CANN {img_cann}, which is below minimum "
                f"CANN {min_floor[0]}.{min_floor[1]} required for Ascend {host_chip}."
            ),
            f"Use an Ascend {host_chip} image with CANN >= {min_floor[0]}.{min_floor[1]}.",
        )

    return (img_chip, img_cann)


def parse_docker_images_output(text: str) -> tuple[LocalImageEntry, ...]:
    """Parse `docker images --format '{{.Repository}}:{{.Tag}}|{{.Digest}}|{{.ID}}|{{.CreatedAt}}'`."""
    entries: list[LocalImageEntry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 3)
        if len(parts) < 4:
            continue
        repo_tag, digest, image_id, created_at = (p.strip() for p in parts)
        repo, tag, _ = _split_repo_and_tag(repo_tag)
        if not repo or repo == "<none>":
            continue
        entries.append(
            LocalImageEntry(
                repository=repo,
                tag=tag or "<none>",
                digest="" if digest == "<none>" else digest,
                image_id=image_id,
                created_at=created_at,
            )
        )
    return tuple(entries)


def _parse_created_at_sort_key(created_at: str) -> tuple[int, float, str]:
    """Deterministically parse Docker CreatedAt timestamps for descending sorting."""
    raw = created_at.strip()
    if not raw:
        return (0, 0.0, "")
    # ISO-8601 (e.g. 2026-03-10T12:30:00Z or 2026-03-10T12:30:00+08:00)
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return (1, dt.timestamp(), raw)
    except ValueError:
        pass
    # Docker standard format: "2026-03-10 14:22:01 +0800 CST" or "2026-03-10 14:22:01 +0800"
    tokens = raw.split()
    if len(tokens) >= 3:
        try:
            dt = datetime.strptime(" ".join(tokens[:3]), "%Y-%m-%d %H:%M:%S %z")
            return (1, dt.timestamp(), raw)
        except ValueError:
            pass
    if len(tokens) >= 2:
        try:
            dt = datetime.strptime(" ".join(tokens[:2]), "%Y-%m-%d %H:%M:%S")
            return (1, dt.timestamp(), raw)
        except ValueError:
            pass
    return (0, 0.0, raw)


def _matches_framework(entry: LocalImageEntry, framework: FrameworkName) -> bool:
    if framework == "generic":
        return True
    haystack = f"{entry.repository}:{entry.tag}".lower()
    if framework == "mindie":
        # Avoid selecting mindie-sd images when user specifically asked for mindie LLM.
        if any(tok in haystack for tok in _FRAMEWORK_TOKENS["mindie-sd"]):
            return False
        return "mindie" in haystack
    return any(tok in haystack for tok in _FRAMEWORK_TOKENS[framework])


def _resolve_local_latest(
    *,
    host_chip: ChipFamily,
    host_cann: str | None,
    framework: FrameworkName,
    local_images: Sequence[LocalImageEntry],
) -> ImageResolution:
    """Resolve `local-latest` exclusively against host-local `docker images`."""
    compatible: list[tuple[tuple[int, int, tuple[int, float, str], str], LocalImageEntry, ChipFamily, str | None]] = []

    for entry in local_images:
        if entry.repository == "<none>":
            continue
        if entry.tag in ("", "<none>", "latest"):
            continue
        if not _matches_framework(entry, framework):
            continue
        ref = entry.reference
        try:
            img_chip, img_cann = _validate_chip_and_cann(
                ref, host_chip=host_chip, host_cann=host_cann
            )
        except ImageResolutionError:
            continue

        exact_chip_score = 1 if (host_chip != "unknown" and img_chip == host_chip) else 0
        exact_cann_score = (
            1
            if (
                host_cann is not None
                and img_cann is not None
                and parse_cann_major_minor(img_cann) == parse_cann_major_minor(host_cann)
            )
            else 0
        )
        created_key = _parse_created_at_sort_key(entry.created_at)
        sort_key = (exact_chip_score, exact_cann_score, created_key, ref)
        compatible.append((sort_key, entry, img_chip, img_cann))

    if not compatible:
        available = [e.reference for e in local_images[:10]]
        avail_msg = ", ".join(available) if available else "<none>"
        raise ImageResolutionError(
            "local_image_not_found",
            (
                f"No compatible local Docker image found for framework={framework!r}, "
                f"host_chip={host_chip!r}, host_cann={host_cann!r}. Available local images: {avail_msg}."
            ),
            "Pull or tag an explicit chip/CANN-compatible image locally and pass `--image <repo:tag>`.",
        )

    compatible.sort(key=lambda item: item[0], reverse=True)
    _, best_entry, best_chip, best_cann = compatible[0]
    return ImageResolution(
        image=best_entry.reference,
        image_chip=best_chip,
        host_chip=host_chip,
        image_cann=best_cann,
        host_cann=host_cann,
        framework=framework,
        source="local_latest",
        digest=best_entry.digest or None,
    )


def resolve_image(
    image_spec: str,
    *,
    host_chip: ChipFamily = "unknown",
    host_cann: str | None = None,
    framework: FrameworkName = "generic",
    local_images: Sequence[LocalImageEntry] | str = (),
) -> ImageResolution:
    """Resolve and validate a container image offline with chip & CANN mismatch prevention."""
    raw = image_spec.strip()
    if not raw:
        raise ImageResolutionError(
            "image_invalid",
            "Image reference must not be empty.",
            "Pass an explicit `<repo>:<tag>`, `<repo>@sha256:...`, or `local-latest`.",
        )

    lowered = raw.lower()
    if lowered == "auto":
        raise ImageResolutionError(
            "image_auto_banned",
            "Literal `--image auto` is forbidden (no online registry/GitHub scraping).",
            "Pass an explicit `<repo>:<tag>`, `<repo>@sha256:...`, or `local-latest`.",
        )

    if lowered == "local-latest":
        parsed_entries = (
            parse_docker_images_output(local_images)
            if isinstance(local_images, str)
            else tuple(local_images)
        )
        return _resolve_local_latest(
            host_chip=host_chip,
            host_cann=host_cann,
            framework=framework,
            local_images=parsed_entries,
        )

    repo, tag, digest = _split_repo_and_tag(raw)
    if not repo:
        raise ImageResolutionError(
            "image_invalid",
            f"Malformed container image reference {raw!r}.",
            "Pass a valid `<repo>:<tag>` or `<repo>@sha256:<64-hex>`.",
        )

    if tag is not None and tag.lower() == "latest" and digest is None:
        raise ImageResolutionError(
            "image_latest_banned",
            f"Bare `:latest` image reference {raw!r} is forbidden for reproducibility.",
            "Pin an explicit version tag (e.g. `:v0.9.1-a3`) or `@sha256:...` digest, or use `local-latest`.",
        )

    if (tag is None or not tag) and digest is None:
        raise ImageResolutionError(
            "image_untagged_banned",
            f"Untagged image reference {raw!r} (implicit `:latest`) is forbidden.",
            "Pin an explicit version tag or `@sha256:...` digest, or use `local-latest`.",
        )

    img_chip, img_cann = _validate_chip_and_cann(
        raw, host_chip=host_chip, host_cann=host_cann
    )
    return ImageResolution(
        image=raw,
        image_chip=img_chip,
        host_chip=host_chip,
        image_cann=img_cann,
        host_cann=host_cann,
        framework=framework,
        source="explicit",
        digest=digest,
    )
