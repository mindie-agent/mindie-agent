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

"""[Role] R3 release consumer gate exercising real `mindie_agent.install.channel` contracts.

[Invariants]
- Calls real `mindie_agent.install.channel` consumer functions (never re-implements validation).
- Verifies `<30`-line `release-channel.json`, exact 8-host forward SemVer, HTTPS-only URLs,
  `<= 128 MiB` hard download ceiling, `SHA256SUMS` digest matching, and streaming verification.
- Runs active negative self-checks via real consumer code confirming rejection of:
  (1) tampered artifact bytes / mismatched `SHA256SUMS`,
  (2) `http://` downgrade URLs, and
  (3) `> 128 MiB` declared payloads.
- Cleans up all temporary staging files in `finally`; never mutates `--release-dir`.
[Timeouts & Locks] Pure local filesystem streaming (<1s); bounded `Deadline`.
[Side-Effect Policy] Strictly read-only on `--release-dir`; temp staging confined to `TemporaryDirectory`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import tempfile
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = REPO_ROOT / "src" if (REPO_ROOT / "src").is_dir() else REPO_ROOT
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mindie_agent.core.io import sha256_file  # noqa: E402
from mindie_agent.core.outcome import Deadline, PreconditionError  # noqa: E402
from mindie_agent.install.channel import (  # noqa: E402
    MAX_DOWNLOAD_BYTES,
    ChannelDownloadError,
    ChannelValidationError,
    download_verified_artifact,
    lookup_sha256sum,
    parse_release_channel,
    parse_sha256sums,
    validate_channel_url,
)
from mindie_agent.install.plugins_gen import load_ssot  # noqa: E402

MAX_CHANNEL_LINES: int = 30
_ZERO_SHA256: str = "0" * 64


class R3GateError(RuntimeError):
    """Raised when any R3 consumer contract or negative guard check fails."""


@dataclass(frozen=True, slots=True)
class R3CheckReport:
    """Structured result of `check_r3_release()`."""

    ok: bool
    version: str
    revision: int
    channel_lines: int
    wheelhouse_name: str
    wheelhouse_bytes: int
    wheelhouse_sha256: str
    checks: dict[str, bool]


def _artifact_name_from_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    name = Path(urllib.parse.unquote(parsed.path)).name
    if not name:
        raise R3GateError(f"Cannot extract artifact filename from URL: {url!r}")
    return name


def _inspect_wheelhouse_archive(
    wh_file: Path,
    *,
    require_pure_pyyaml: bool = True,
) -> dict[str, bool]:
    """Inspect real `wheelhouse.tar.gz` members and enforce offline core deps + requirements.txt."""
    names: list[str] = []
    req_text: str | None = None
    try:
        with tarfile.open(wh_file, "r:gz") as tf:
            for member in tf.getmembers():
                mpath = PurePosixPath(member.name)
                if member.name.startswith("/") or ".." in mpath.parts:
                    raise R3GateError(f"Unsafe path traversal member in wheelhouse archive: {member.name!r}")
                if member.issym() or member.islnk():
                    raise R3GateError(f"Forbidden link member in wheelhouse archive: {member.name!r}")
                if not member.isfile():
                    continue
                names.append(mpath.name)
                if mpath.name == "requirements.txt":
                    fh = tf.extractfile(member)
                    if fh is not None:
                        req_text = fh.read().decode("utf-8", errors="replace")
    except TimeoutError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise R3GateError(f"Failed to read wheelhouse archive {wh_file}: {exc}") from exc

    lowered = [n.lower() for n in names]
    has_mindie = any(re.match(r"^mindie_agent-.*\.whl$", n) for n in lowered)
    has_packaging = any(re.match(r"^packaging-.*\.whl$", n) for n in lowered)
    has_pyyaml = any(re.match(r"^pyyaml-.*\.whl$", n) for n in lowered)
    has_pure_pyyaml = any(re.match(r"^pyyaml-.*-py3-none-any\.whl$", n) for n in lowered)

    missing_deps: list[str] = []
    if not has_mindie:
        missing_deps.append("mindie_agent")
    if not has_packaging:
        missing_deps.append("packaging")
    if not has_pyyaml:
        missing_deps.append("pyyaml")
    if missing_deps:
        raise R3GateError(
            f"Wheelhouse archive {wh_file.name} missing required wheel(s): {', '.join(missing_deps)} "
            f"(members={sorted(names)})"
        )
    if require_pure_pyyaml and not has_pure_pyyaml:
        raise R3GateError(
            f"Wheelhouse archive {wh_file.name} missing universal pure-Python PyYAML fallback "
            f"(pyyaml-*-py3-none-any.whl); members={sorted(names)}"
        )

    if req_text is None:
        raise R3GateError(f"Wheelhouse archive {wh_file.name} missing requirements.txt for `uv --override`")
    if "git+" in req_text.lower():
        raise R3GateError(f"Wheelhouse requirements.txt must not reference git+ URLs: {req_text!r}")
    for pin_pat, label in (
        (r"(?im)^mindie-agent==", "mindie-agent"),
        (r"(?im)^pyyaml==", "PyYAML"),
        (r"(?im)^packaging==", "packaging"),
    ):
        if re.search(pin_pat, req_text) is None:
            raise R3GateError(f"Wheelhouse requirements.txt missing exact version pin for {label}")

    return {
        "wheelhouse_core_deps_bundled": True,
        "wheelhouse_pyyaml_pure_fallback": has_pure_pyyaml if require_pure_pyyaml else True,
        "wheelhouse_requirements_txt": True,
    }


def check_r3_release(
    *,
    release_dir: Path | str | None = None,
    channel_path: Path | str | None = None,
    sha256sums_path: Path | str | None = None,
    wheelhouse_path: Path | str | None = None,
    ssot_path: Path | str | None = None,
    allow_file_url: bool = False,
    single_platform_dev: bool = False,
) -> R3CheckReport:
    """Validate release artifacts through real `mindie_agent.install.channel` consumer code."""
    base = Path(release_dir).resolve() if release_dir is not None else None
    ch_file = Path(channel_path).resolve() if channel_path is not None else (base / "release-channel.json" if base else None)
    sums_file = Path(sha256sums_path).resolve() if sha256sums_path is not None else (base / "SHA256SUMS" if base else None)

    if ch_file is None or not ch_file.is_file():
        raise R3GateError(f"release-channel.json not found: {ch_file}")
    if sums_file is None or not sums_file.is_file():
        raise R3GateError(f"SHA256SUMS not found: {sums_file}")

    raw_channel = ch_file.read_text(encoding="utf-8")
    channel_lines = len(raw_channel.splitlines())
    if channel_lines >= MAX_CHANNEL_LINES:
        raise R3GateError(f"release-channel.json has {channel_lines} lines (limit <{MAX_CHANNEL_LINES})")

    # 1. Real consumer parsing (schema, PEP 440 version, HTTPS-only, <=128 MiB, 8-host SemVer).
    try:
        channel = parse_release_channel(raw_channel, allow_file_url=allow_file_url)
    except ChannelValidationError as exc:
        raise R3GateError(f"Channel manifest validation failed: {exc}") from exc

    # 1b. Enforce zero SSOT drift for 8-host forward SemVer ranges.
    resolved_ssot = (
        Path(ssot_path).resolve() if ssot_path is not None else (REPO_ROOT / "plugins" / "ssot.yaml")
    )
    try:
        ssot = load_ssot(resolved_ssot)
    except TimeoutError:
        raise
    except (PreconditionError, OSError) as exc:
        raise R3GateError(f"Failed to load SSOT {resolved_ssot}: {exc}") from exc

    ssot_compat = ssot.host_compat_map()
    channel_compat = channel.host_compat_map()
    if channel_compat != ssot_compat:
        diffs = [
            f"{hid}: channel={channel_compat.get(hid)!r} vs ssot={ssot_compat.get(hid)!r}"
            for hid in sorted(set(channel_compat) | set(ssot_compat))
            if channel_compat.get(hid) != ssot_compat.get(hid)
        ]
        raise R3GateError(f"host_compat drift against SSOT {resolved_ssot}: {'; '.join(diffs)}")

    # 1c. Defense-in-depth non-placeholder check for both package and corpora manifests.
    if channel.package.wheelhouse_sha256 == _ZERO_SHA256 or channel.package.wheelhouse_bytes <= 1:
        raise R3GateError("Package manifest contains placeholder SHA-256 or <=1 byte size")
    if channel.corpora.bundle_sha256 == _ZERO_SHA256 or channel.corpora.bundle_bytes <= 1:
        raise R3GateError("Corpora manifest contains placeholder SHA-256 or <=1 byte size")

    # 2. Real SHA256SUMS parsing and cross-check against channel manifest.
    try:
        sums = parse_sha256sums(sums_file.read_text(encoding="utf-8"))
    except ChannelValidationError as exc:
        raise R3GateError(f"SHA256SUMS validation failed: {exc}") from exc

    wh_name = _artifact_name_from_url(channel.package.wheelhouse_url)
    wh_file = (
        Path(wheelhouse_path).resolve()
        if wheelhouse_path is not None
        else (ch_file.parent / wh_name)
    )
    if not wh_file.is_file():
        raise R3GateError(f"Wheelhouse archive missing: {wh_file}")

    sums_digest = lookup_sha256sum(sums, wh_name)
    if sums_digest is None:
        raise R3GateError(f"Artifact {wh_name!r} missing from SHA256SUMS")
    if sums_digest != channel.package.wheelhouse_sha256:
        raise R3GateError(
            f"SHA256SUMS digest mismatch for {wh_name!r}: "
            f"channel={channel.package.wheelhouse_sha256} vs sums={sums_digest}"
        )

    corp_name = _artifact_name_from_url(channel.corpora.bundle_url)
    corp_file = ch_file.parent / corp_name
    has_corpora_archive = corp_file.is_file()
    if has_corpora_archive:
        corp_sums_digest = lookup_sha256sum(sums, corp_name)
        if corp_sums_digest is None:
            raise R3GateError(f"Corpora artifact {corp_name!r} missing from SHA256SUMS")
        if corp_sums_digest != channel.corpora.bundle_sha256:
            raise R3GateError(
                f"SHA256SUMS digest mismatch for {corp_name!r}: "
                f"channel={channel.corpora.bundle_sha256} vs sums={corp_sums_digest}"
            )

    deadline = Deadline.from_timeout(30.0, cleanup_grace_s=5.0)
    wh_member_checks = _inspect_wheelhouse_archive(
        wh_file,
        require_pure_pyyaml=not single_platform_dev,
    )
    checks: dict[str, bool] = {
        "channel_line_budget": True,
        "channel_schema_and_semver": True,
        "host_compat_matches_ssot": True,
        "sha256sums_match": True,
        **wh_member_checks,
        "streaming_download_verified": False,
        "tamper_rejected": False,
        "http_downgrade_rejected": False,
        "oversize_128mib_rejected": False,
        "corpora_placeholder_rejected": False,
    }
    if has_corpora_archive:
        checks["corpora_archive_verified"] = False

    install_py_file = ch_file.parent / "install.py"
    if install_py_file.is_file():
        want_inst = lookup_sha256sum(sums, "install.py")
        if want_inst is None:
            raise R3GateError("Co-located install.py is missing from SHA256SUMS")
        actual_inst = sha256_file(install_py_file)
        if actual_inst != want_inst:
            raise R3GateError(
                f"SHA256SUMS digest mismatch for install.py: sums={want_inst} vs actual={actual_inst}"
            )
        checks["install_py_verified"] = True

    sdist_name = f"mindie_agent-{channel.version}.tar.gz"
    sdist_file = ch_file.parent / sdist_name
    if sdist_file.is_file():
        want_sdist = lookup_sha256sum(sums, sdist_name)
        if want_sdist is None:
            raise R3GateError(f"Co-located sdist {sdist_name!r} is missing from SHA256SUMS")
        actual_sdist = sha256_file(sdist_file)
        if actual_sdist != want_sdist:
            raise R3GateError(
                f"SHA256SUMS digest mismatch for {sdist_name!r}: sums={want_sdist} vs actual={actual_sdist}"
            )
        checks["sdist_verified"] = True

    with tempfile.TemporaryDirectory(prefix="mindie-r3-check-") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 3. Real streaming download + SHA256SUMS + <=128 MiB verification.
        try:
            verified = download_verified_artifact(
                wh_file.as_uri(),
                tmp_dir / "verified.tar.gz",
                expected_sha256=channel.package.wheelhouse_sha256,
                expected_bytes=channel.package.wheelhouse_bytes,
                max_bytes=MAX_DOWNLOAD_BYTES,
                sha256sums=sums,
                artifact_name=wh_name,
                allow_file_url=True,
                deadline=deadline,
            )
        except (ChannelValidationError, ChannelDownloadError) as exc:
            raise R3GateError(f"Streaming verification failed for {wh_file.name}: {exc}") from exc
        if not verified.verified_against_sums or verified.sha256 != channel.package.wheelhouse_sha256:
            raise R3GateError("VerifiedDownload receipt did not confirm SHA256SUMS match")
        checks["streaming_download_verified"] = True

        # 3b. Streaming verification of co-located corpora archive when present.
        if has_corpora_archive:
            try:
                corp_verified = download_verified_artifact(
                    corp_file.as_uri(),
                    tmp_dir / "verified_corpora.tar.gz",
                    expected_sha256=channel.corpora.bundle_sha256,
                    expected_bytes=channel.corpora.bundle_bytes,
                    max_bytes=MAX_DOWNLOAD_BYTES,
                    sha256sums=sums,
                    artifact_name=corp_name,
                    allow_file_url=True,
                    deadline=deadline,
                )
            except (ChannelValidationError, ChannelDownloadError) as exc:
                raise R3GateError(f"Streaming verification failed for {corp_file.name}: {exc}") from exc
            if (
                not corp_verified.verified_against_sums
                or corp_verified.sha256 != channel.corpora.bundle_sha256
            ):
                raise R3GateError("VerifiedDownload receipt did not confirm corpora SHA256SUMS match")
            checks["corpora_archive_verified"] = True

        # 4. Active negative guard A: 1-byte tampered archive MUST be rejected by real consumer.
        raw_bytes = bytearray(wh_file.read_bytes())
        if not raw_bytes:
            raise R3GateError(f"Wheelhouse archive is empty: {wh_file}")
        raw_bytes[0] ^= 0xFF
        tampered_file = tmp_dir / "tampered.tar.gz"
        tampered_file.write_bytes(bytes(raw_bytes))
        try:
            download_verified_artifact(
                tampered_file.as_uri(),
                tmp_dir / "tampered_out.tar.gz",
                expected_sha256=channel.package.wheelhouse_sha256,
                expected_bytes=channel.package.wheelhouse_bytes,
                max_bytes=MAX_DOWNLOAD_BYTES,
                sha256sums=sums,
                artifact_name=wh_name,
                allow_file_url=True,
                deadline=deadline,
            )
        except ChannelDownloadError as exc:
            if exc.error_code != "CHECKSUM_MISMATCH":
                raise R3GateError(f"Expected CHECKSUM_MISMATCH on tamper, got {exc.error_code!r}") from exc
            checks["tamper_rejected"] = True
        else:
            raise R3GateError("Real consumer failed to reject 1-byte tampered wheelhouse archive!")

    # 5. Active negative guard B: HTTP downgrade URL MUST be rejected by real consumer.
    raw_obj: dict[str, Any] = json.loads(raw_channel)
    http_obj = json.loads(json.dumps(raw_obj))
    http_obj["package"]["wheelhouse_url"] = "http://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/a.tar.gz"
    try:
        parse_release_channel(json.dumps(http_obj), allow_file_url=False)
    except ChannelValidationError:
        pass
    else:
        raise R3GateError("Real consumer failed to reject http:// wheelhouse_url!")
    try:
        validate_channel_url("http://example.com/release-channel.json", allow_file_url=False)
    except ChannelValidationError:
        checks["http_downgrade_rejected"] = True
    else:
        raise R3GateError("validate_channel_url failed to reject http:// URL!")

    # 6. Active negative guard C: >128 MiB declared byte length MUST be rejected by real consumer.
    big_obj = json.loads(json.dumps(raw_obj))
    big_obj["package"]["wheelhouse_bytes"] = MAX_DOWNLOAD_BYTES + 1
    try:
        parse_release_channel(json.dumps(big_obj), allow_file_url=allow_file_url)
    except ChannelValidationError:
        checks["oversize_128mib_rejected"] = True
    else:
        raise R3GateError("Real consumer failed to reject >128 MiB wheelhouse_bytes!")

    # 7. Active negative guard D: corpora placeholder SHA-256 or <=1 byte MUST be rejected by real consumer.
    zero_corp_obj = json.loads(json.dumps(raw_obj))
    zero_corp_obj["corpora"]["bundle_sha256"] = _ZERO_SHA256
    try:
        parse_release_channel(json.dumps(zero_corp_obj), allow_file_url=allow_file_url)
    except ChannelValidationError:
        pass
    else:
        raise R3GateError("Real consumer failed to reject all-zero corpora.bundle_sha256!")

    one_byte_corp_obj = json.loads(json.dumps(raw_obj))
    one_byte_corp_obj["corpora"]["bundle_bytes"] = 1
    try:
        parse_release_channel(json.dumps(one_byte_corp_obj), allow_file_url=allow_file_url)
    except ChannelValidationError:
        checks["corpora_placeholder_rejected"] = True
    else:
        raise R3GateError("Real consumer failed to reject corpora.bundle_bytes=1 placeholder!")

    return R3CheckReport(
        ok=all(checks.values()),
        version=channel.version,
        revision=channel.revision,
        channel_lines=channel_lines,
        wheelhouse_name=wh_name,
        wheelhouse_bytes=verified.size_bytes,
        wheelhouse_sha256=verified.sha256,
        checks=checks,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R3 release consumer gate using mindie_agent.install.channel.")
    parser.add_argument("--release-dir", type=Path, default=None, help="Directory containing release-channel.json, SHA256SUMS, and archive.")
    parser.add_argument("--channel", type=Path, default=None, help="Explicit path to release-channel.json.")
    parser.add_argument("--sha256sums", type=Path, default=None, help="Explicit path to SHA256SUMS.")
    parser.add_argument("--wheelhouse", type=Path, default=None, help="Explicit path to wheelhouse archive.")
    parser.add_argument("--ssot", type=Path, default=None, help="Explicit path to plugins/ssot.yaml.")
    parser.add_argument("--allow-file-url", action="store_true", help="Allow file:// URLs inside channel manifest.")
    parser.add_argument("--single-platform-dev", action="store_true", help="Relax universal py3-none-any PyYAML requirement for local dev builds.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = check_r3_release(
            release_dir=args.release_dir,
            channel_path=args.channel,
            sha256sums_path=args.sha256sums,
            wheelhouse_path=args.wheelhouse,
            ssot_path=args.ssot,
            allow_file_url=args.allow_file_url,
            single_platform_dev=args.single_platform_dev,
        )
    except R3GateError as exc:
        sys.stderr.write(f"check_r3_consumer FAILED: {exc}\n")
        return 1

    payload = {
        "ok": report.ok,
        "version": report.version,
        "revision": report.revision,
        "channel_lines": report.channel_lines,
        "wheelhouse_name": report.wheelhouse_name,
        "wheelhouse_bytes": report.wheelhouse_bytes,
        "wheelhouse_sha256": report.wheelhouse_sha256,
        "checks": report.checks,
    }
    if args.as_json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"check_r3_consumer: OK (v{report.version} rev={report.revision}, "
            f"{report.wheelhouse_bytes} B, checks={len(report.checks)}/{len(report.checks)})\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
