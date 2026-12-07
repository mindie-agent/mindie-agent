# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from hmac import compare_digest
from pathlib import PurePosixPath
from typing import cast


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def canonical_digest(domain: str, canonical_value: object) -> str:
    return hashlib.sha256(canonical_bytes([domain, canonical_value])).hexdigest()


def verify_digest(expected: str, actual: str) -> bool:
    return (
        len(expected) == 64
        and all(c in "0123456789abcdef" for c in expected)
        and compare_digest(expected, actual)
    )


_SHA256SUM_LINE = re.compile(r"([0-9a-fA-F]{64})[ \t]+\*?(.+)")


def canonical_sha256(value: object) -> str:
    """Hash canonical finite ASCII JSON without a domain prefix."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse a nonempty GNU checksum manifest, rejecting duplicate names."""
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SHA256SUM_LINE.fullmatch(line)
        if match is None or not (name := cast(str, match[2]).strip()):
            raise ValueError(f"Malformed SHA256SUMS line {line_no}")
        if name in entries:
            raise ValueError(f"Duplicate filename in SHA256SUMS line {line_no}: {name!r}")
        entries[name] = cast(str, match[1]).lower()
    if not entries:
        raise ValueError("SHA256SUMS contains no checksum entries")
    return entries


def lookup_sha256sum(entries: Mapping[str, str], name: str) -> str | None:
    """Prefer exact names, then ./-normalized names and unambiguous basenames."""
    if name in entries:
        return entries[name]
    normalized = name.removeprefix("./")
    for key in (normalized, f"./{normalized}"):
        if key in entries:
            return entries[key]
    basename = PurePosixPath(normalized).name
    matches = {digest for key, digest in entries.items() if PurePosixPath(key).name == basename}
    return next(iter(matches)) if len(matches) == 1 else None


def wheel_record_sha256(data: bytes) -> str:
    """Return the base64url, unpadded digest portion of a wheel RECORD hash."""
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
