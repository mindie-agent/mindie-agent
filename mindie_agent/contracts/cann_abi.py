# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared CANN release ordering and inclusive ABI compatibility windows."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, total_ordering
from types import MappingProxyType
from typing import Literal, ParamSpec, TypeVar, cast

_CanonicalValue = TypeVar("_CanonicalValue")

CannReleaseEra = Literal["semver_8x", "semver_9x", "calver_26x"]
CANN_VERSION_TIMELINE = MappingProxyType({
    "8.0": 800, "8.1": 810, "8.2": 820, "8.3": 830, "8.5": 850,
    "9.0": 900, "9.1": 910, "9.2": 920, "9.3": 930,
    "26.2.rc1": 2620, "26.2.0": 2621,
})
_VERSION = re.compile(r"(8|9|26)\.(\d+)(?:\.(\d+))?(?:(?:[.-]?rc(\d+))|(?:\.P(\d+)))?", re.IGNORECASE)
_VERSION_CACHE_SIZE = 256
_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")


def _version_cache(func: Callable[_Parameters, _Result]) -> Callable[_Parameters, _Result]:
    # The cache wrapper forwards the original function's parameters and result.
    decorate = cast(
        Callable[[Callable[_Parameters, _Result]], Callable[_Parameters, _Result]],
        lru_cache(maxsize=_VERSION_CACHE_SIZE),
    )
    return decorate(func)


@total_ordering
@dataclass(frozen=True, slots=True)
class CannVersionSpec:
    timeline_rank: int
    raw_version: str
    major: int
    minor: int
    patch: int = 0
    rc: int | None = None
    era: CannReleaseEra = "semver_9x"
    build_patch: int | None = None

    def __lt__(self, other: "CannVersionSpec") -> bool:
        return self._order_key < other._order_key

    @property
    def _release_key(self) -> tuple[int, int, bool, int]:
        return self.timeline_rank, self.patch, self.rc is None, self.rc or 0

    @property
    def _order_key(self) -> tuple[int, int, bool, int, int]:
        return (*self._release_key, self.build_patch or 0)

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "build_patch": encode(self.build_patch),
            "era": encode(self.era),
            "major": encode(self.major),
            "minor": encode(self.minor),
            "patch": encode(self.patch),
            "raw_version": encode(self.raw_version),
            "rc": encode(self.rc),
            "timeline_rank": encode(self.timeline_rank),
        }


@_version_cache
def parse_cann_version(version: str) -> CannVersionSpec:
    """Parse classic CANN releases and the 26.x calendar-version series."""
    match = _VERSION.fullmatch(version.strip())
    if match is None:
        raise ValueError(f"invalid_cann_version:{version}")
    major_text, minor_text = match.group(1), match.group(2)
    patch_text, rc_text, build_patch_text = match.group(3), match.group(4), match.group(5)
    major = int(major_text) if isinstance(major_text, str) else 0
    minor = int(minor_text) if isinstance(minor_text, str) else 0
    patch = int(patch_text) if isinstance(patch_text, str) else 0
    rc = int(rc_text) if isinstance(rc_text, str) else None
    build_patch = int(build_patch_text) if isinstance(build_patch_text, str) else None
    era: CannReleaseEra = "semver_8x" if major == 8 else "semver_9x" if major == 9 else "calver_26x"
    base = f"{major}.{minor}"
    tag = f"{base}.{patch}" if patch or rc is None else base
    if rc is not None:
        tag += f".{'rc' if major == 26 else 'RC'}{rc}"
    if build_patch is not None:
        tag += f".P{build_patch}"
    rank = CANN_VERSION_TIMELINE.get(base, major * 100 + minor * 10)
    if major == 26 and rc is None:
        rank += 1
    return CannVersionSpec(rank, tag, major, minor, patch, rc, era, build_patch)


@_version_cache
def cann_version_in_window(
    version: CannVersionSpec | str,
    min_cann_version: CannVersionSpec | str | None = None,
    max_cann_version: CannVersionSpec | str | None = None,
) -> bool:
    """Check inclusive ABI release bounds, with either endpoint optional."""
    current = parse_cann_version(version) if isinstance(version, str) else version
    minimum = parse_cann_version(min_cann_version) if isinstance(min_cann_version, str) else min_cann_version
    maximum = parse_cann_version(max_cann_version) if isinstance(max_cann_version, str) else max_cann_version
    min_ok = minimum is None or minimum._order_key <= current._order_key
    if maximum is None:
        max_ok = True
    elif maximum.build_patch is None:
        # An unpatched upper bound like ``9.3.0`` covers all ``9.3.0.P*`` build patches.
        max_ok = current._release_key <= maximum._release_key
    else:
        max_ok = current._order_key <= maximum._order_key
    return min_ok and max_ok


_RELEASE_TOKEN = re.compile(
    r"(?<![\d.])(?:8|9|26)\.\d+(?:\.\d+)*"
    r"(?:\.P\d+|(?:[._-]?(?:rc|alpha|beta|t)\d*)*)(?![\d.])",
    re.IGNORECASE,
)
_BUILD_RELEASE = re.compile(r"\[([^\]\n]+)\]")


def extract_cann_version_from_text(text: str) -> str | None:
    """Return the first release token, preferring the release in [build:release]."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        for bracket in _BUILD_RELEASE.finditer(line):
            release: str = bracket.group(1)
            for token in reversed(release.split(":")):
                if _RELEASE_TOKEN.fullmatch(token.strip()):
                    return token.strip()
        _, sep, rhs = line.partition("=")
        match = _RELEASE_TOKEN.search(rhs if sep else line)
        if match:
            return match.group(0)
    return None


def parse_cann_install_info(text: str) -> dict[str, str]:
    """Parse toolkit metadata, retaining the raw value for each key."""
    info: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().removeprefix("\ufeff")
        key, sep, value = line.partition("=")
        if sep and (key := key.strip()) and not key.startswith("#"):
            info[key] = value.strip()
    return info
