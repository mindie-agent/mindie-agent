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

"""[Role] Build and audit standard MindIE-Agent release artifacts (wheelhouse, SHA256SUMS, release-channel.json).

[Invariants]
- Enforces Layout S1 wheel size ceilings: <= 12 MiB compressed (`MAX_WHEEL_BYTES`) and
  <= 45 MiB unpacked (`MAX_WHEEL_UNPACKED_BYTES`).
- Enforces exact 2 core runtime dependencies (`PyYAML`, `packaging`); ignores optional extras.
- Rejects wheels containing `tests/`, `docs/`, `scripts/`, `corpora/`, bytecode, or leaked local home paths.
- Generates `<30`-line `release-channel.json` (`mindie-release-channel/1`) validated via real
  `mindie_agent.install.channel.parse_release_channel()` and deterministic `SHA256SUMS`.
- Never writes into repository `dist/` or `build/`; cleans all temporary directories in `finally`.
- Always catches `TimeoutError` before `OSError`.
[Timeouts & Locks] Subprocess build bounded by 120s timeout; pure filesystem writes into `--output-dir`.
[Side-Effect Policy] Writes only inside `--output-dir` (and cleans up temp staging dirs).
"""

from __future__ import annotations

import argparse
import email.parser
import gzip
import importlib.metadata as importlib_metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = REPO_ROOT / "src" if (REPO_ROOT / "src").is_dir() else REPO_ROOT
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mindie_agent.contracts.digest import wheel_record_sha256  # noqa: E402
from mindie_agent.core.io import sha256_file  # noqa: E402
from mindie_agent.core.outcome import PreconditionError  # noqa: E402
from mindie_agent.install.api import ALL_HOST_IDS  # noqa: E402
from mindie_agent.install.channel import (  # noqa: E402
    MAX_DOWNLOAD_BYTES,
    ChannelValidationError,
    parse_release_channel,
    validate_channel_url,
)
from mindie_agent.install.plugins_gen import load_ssot  # noqa: E402
from packaging.requirements import InvalidRequirement, Requirement  # noqa: E402
from packaging.version import InvalidVersion, Version  # noqa: E402

MAX_WHEEL_BYTES: int = 12 * 1024 * 1024  # 12 MiB compressed hard ceiling (Layout S1 single wheel)
MAX_WHEEL_UNPACKED_BYTES: int = 45 * 1024 * 1024  # 45 MiB unpacked hard ceiling (Layout S1 single wheel)
MAX_CHANNEL_LINES: int = 30
REQUIRED_CORE_DEPS: frozenset[str] = frozenset({"pyyaml", "packaging"})
FORBIDDEN_WHEEL_DIRS: frozenset[str] = frozenset({"tests", "docs", "scripts", "corpora", "__pycache__"})
FORBIDDEN_WHEEL_FILENAMES: frozenset[str] = frozenset({"test.mjs", "agents.md"})
FORBIDDEN_WHEEL_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".ds_store", ".test.mjs")
_CORPORA_MTIME: int = 1767225600
_FORBIDDEN_CORPORA_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".pyc", ".pyo", ".sh", ".bash", ".zsh", ".bat", ".cmd", ".ps1", ".exe", ".dll", ".so"}
)
_ZERO_SHA256: str = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PEP503_RE = re.compile(r"[-_.]+")
_HOME_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/|C:\\\\?Users\\\\?[A-Za-z0-9_.-]+\\\\?)")
_PEM_LINE_RE = re.compile(r"^-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----\s*$", re.MULTILINE)


class ReleaseBuildError(RuntimeError):
    """Raised when wheel auditing or release packaging violates a release gate."""


@dataclass(frozen=True, slots=True)
class WheelAudit:
    """Validated metadata and size summary for a built MindIE-Agent wheel."""

    wheel_path: Path
    name: str
    version: str
    compressed_bytes: int
    unpacked_bytes: int
    core_dependencies: tuple[str, ...]
    file_count: int


@dataclass(frozen=True, slots=True)
class ReleaseBuildResult:
    """Paths and checksums produced by `build_release()`."""

    output_dir: Path
    wheelhouse_dir: Path
    wheelhouse_archive: Path
    wheelhouse_sha256: str
    wheelhouse_bytes: int
    corpora_archive: Path | None
    corpora_sha256: str
    corpora_bytes: int
    sha256sums_path: Path
    channel_path: Path
    channel_line_count: int
    audit: WheelAudit
    sdist_archive: Path | None = None
    sdist_sha256: str | None = None
    install_script_path: Path | None = None
    install_script_sha256: str | None = None
    requirements_path: Path | None = None


def load_ssot_host_compat(repo_root: Path | str = REPO_ROOT) -> dict[str, str]:
    """Load authoritative 8-host forward SemVer ranges dynamically from `<repo_root>/plugins/ssot.yaml`."""
    ssot_path = Path(repo_root).resolve() / "plugins" / "ssot.yaml"
    try:
        ssot = load_ssot(ssot_path)
    except TimeoutError:
        raise
    except (PreconditionError, OSError) as exc:
        raise ReleaseBuildError(f"Failed to load host_compat from SSOT {ssot_path}: {exc}") from exc
    return dict(ssot.host_compat_map())


def _validate_real_sha256(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ReleaseBuildError(f"{field} must be a 64-char lowercase hex SHA-256 string")
    text = value.strip()
    if not _SHA256_RE.match(text):
        raise ReleaseBuildError(f"{field} must be 64 lowercase hex chars, got {value!r}")
    if text == _ZERO_SHA256:
        raise ReleaseBuildError(f"{field} must not be an all-zero SHA-256 placeholder")
    return text


def _validate_real_bytes(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 1:
        raise ReleaseBuildError(f"{field} must be an integer > 1 byte, got {value!r}")
    if value > MAX_DOWNLOAD_BYTES:
        raise ReleaseBuildError(f"{field}={value} exceeds 128 MiB cap ({MAX_DOWNLOAD_BYTES})")
    return value


def _canon_dep_name(name: str) -> str:
    return _PEP503_RE.sub("-", name).lower()


def _subproc_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def validate_wheel(wheel_path: Path | str) -> WheelAudit:
    """Audit wheel size (<=12 MiB compressed / <=45 MiB unpacked), exact 2 core deps, and clean contents."""
    path = Path(wheel_path)
    if not path.is_file():
        raise ReleaseBuildError(f"Wheel file does not exist: {path}")

    compressed_bytes = path.stat().st_size
    if compressed_bytes <= 0 or compressed_bytes >= MAX_WHEEL_BYTES:
        raise ReleaseBuildError(
            f"Wheel compressed size {compressed_bytes} B violates <12 MiB ({MAX_WHEEL_BYTES} B) gate"
        )

    try:
        zf_ctx = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise ReleaseBuildError(f"Invalid wheel zip archive {path}: {exc}") from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        unpacked_bytes = sum(info.file_size for info in infos)
        if unpacked_bytes >= MAX_WHEEL_UNPACKED_BYTES:
            raise ReleaseBuildError(
                f"Wheel unpacked size {unpacked_bytes} B violates <45 MiB ({MAX_WHEEL_UNPACKED_BYTES} B) gate"
            )

        meta_members: list[str] = []
        for info in infos:
            member = info.filename
            if member.startswith("/") or ".." in PurePosixPath(member).parts:
                raise ReleaseBuildError(f"Unsafe wheel member path: {member!r}")
            parts_lower = [part.lower() for part in PurePosixPath(member).parts]
            for forbidden in FORBIDDEN_WHEEL_DIRS:
                if forbidden in parts_lower:
                    raise ReleaseBuildError(
                        f"Forbidden directory {forbidden!r} packaged in wheel: {member}"
                    )
            if PurePosixPath(member).name.lower() in FORBIDDEN_WHEEL_FILENAMES:
                raise ReleaseBuildError(f"Forbidden file packaged in wheel: {member}")
            if member.lower().endswith(FORBIDDEN_WHEEL_SUFFIXES):
                raise ReleaseBuildError(f"Forbidden artifact packaged in wheel: {member}")
            if len(parts_lower) == 2 and parts_lower[0].endswith(".dist-info") and parts_lower[1] == "metadata":
                meta_members.append(member)
            if member.endswith(".py") and not info.is_dir():
                text = zf.read(member).decode("utf-8", errors="replace")
                if _HOME_PATH_RE.search(text):
                    raise ReleaseBuildError(f"Leaked local home directory path in wheel member: {member}")
                if _PEM_LINE_RE.search(text):
                    raise ReleaseBuildError(f"Leaked PEM private key in wheel member: {member}")

        if len(meta_members) != 1:
            raise ReleaseBuildError(f"Expected exactly 1 .dist-info/METADATA in wheel, found {meta_members!r}")
        raw_meta = zf.read(meta_members[0]).decode("utf-8")

    parsed = email.parser.Parser().parsestr(raw_meta)
    pkg_name = (parsed.get("Name") or "").strip()
    raw_version = (parsed.get("Version") or "").strip()
    if _canon_dep_name(pkg_name) != "mindie-agent":
        raise ReleaseBuildError(f"Unexpected wheel package Name={pkg_name!r}; expected 'mindie-agent'")
    try:
        Version(raw_version)
    except InvalidVersion as exc:
        raise ReleaseBuildError(f"Invalid PEP 440 wheel Version={raw_version!r}: {exc}") from exc

    core_deps: set[str] = set()
    for raw_req in parsed.get_all("Requires-Dist") or []:
        try:
            req = Requirement(raw_req)
        except InvalidRequirement as exc:
            raise ReleaseBuildError(f"Invalid Requires-Dist header {raw_req!r}: {exc}") from exc
        if req.marker is not None and "extra" in str(req.marker):
            continue
        core_deps.add(_canon_dep_name(req.name))

    if core_deps != REQUIRED_CORE_DEPS:
        extra = sorted(core_deps - REQUIRED_CORE_DEPS)
        missing = sorted(REQUIRED_CORE_DEPS - core_deps)
        raise ReleaseBuildError(
            f"Core wheel dependencies must be strictly {sorted(REQUIRED_CORE_DEPS)}; "
            f"got {sorted(core_deps)} (extra={extra}, missing={missing})"
        )

    return WheelAudit(
        wheel_path=path,
        name=pkg_name,
        version=raw_version,
        compressed_bytes=compressed_bytes,
        unpacked_bytes=unpacked_bytes,
        core_dependencies=tuple(sorted(core_deps)),
        file_count=len(infos),
    )


def _build_wheel_pure_stdlib(src_root: Path, dest: Path) -> Path:
    """Offline pure-stdlib PEP 427 wheel builder reading `pyproject.toml` directly."""
    pyproject_path = src_root / "pyproject.toml"
    if not pyproject_path.is_file():
        raise ReleaseBuildError(f"pyproject.toml not found under {src_root}")
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project") or {}
    pkg_name = str(project["name"])
    version = str(project["version"])
    norm_dist = re.sub(r"[-_.]+", "_", pkg_name).lower()
    dist_info = f"{norm_dist}-{version}.dist-info"
    whl_path = dest / f"{norm_dist}-{version}-py3-none-any.whl"

    wheel_cfg = (
        ((data.get("tool") or {}).get("hatch") or {})
        .get("build", {})
        .get("targets", {})
        .get("wheel", {})
    )
    packages = wheel_cfg.get("packages", ['mindie_agent'])
    force_include = wheel_cfg.get("force-include") or {}

    license_value = project.get("license")
    license_expr = license_value if isinstance(license_value, str) else ""
    license_files = [
        str(name)
        for name in (project.get("license-files") or ("LICENSE", "THIRD_PARTY_NOTICES.md"))
        if (src_root / str(name)).is_file()
    ]

    meta_lines = [
        "Metadata-Version: 2.4",
        f"Name: {pkg_name}",
        f"Version: {version}",
    ]
    if project.get("description"):
        meta_lines.append(f"Summary: {project['description']}")
    if license_expr:
        meta_lines.append(f"License-Expression: {license_expr}")
    for lic_name in license_files:
        meta_lines.append(f"License-File: {PurePosixPath(lic_name).name}")
    for url_label, url_value in (project.get("urls") or {}).items():
        meta_lines.append(f"Project-URL: {url_label}, {url_value}")
    if project.get("requires-python"):
        meta_lines.append(f"Requires-Python: {project['requires-python']}")
    for dep in project.get("dependencies") or []:
        meta_lines.append(f"Requires-Dist: {dep}")
    for extra_name, extra_deps in (project.get("optional-dependencies") or {}).items():
        meta_lines.append(f"Provides-Extra: {extra_name}")
        for dep in extra_deps:
            meta_lines.append(f"Requires-Dist: {dep}; extra == '{extra_name}'")

    scripts = project.get("scripts") or {}
    ep_lines = ["[console_scripts]"] + [f"{k} = {v}" for k, v in scripts.items()]

    dest.mkdir(parents=True, exist_ok=True)
    record_lines: list[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add_bytes(arcname: str, payload: bytes) -> None:
            zf.writestr(arcname, payload)
            digest = wheel_record_sha256(payload)
            record_lines.append(f"{arcname},sha256={digest},{len(payload)}")

        for pkg_rel in packages:
            pkg_dir = (src_root / pkg_rel).resolve()
            base_parent = pkg_dir.parent
            for file_path in sorted(pkg_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                rel = file_path.relative_to(base_parent)
                if (
                    "__pycache__" in rel.parts
                    or file_path.name == ".DS_Store"
                    or file_path.suffix in (".pyc", ".pyo")
                    or file_path.name.lower() in FORBIDDEN_WHEEL_FILENAMES
                    or file_path.name.lower().endswith(FORBIDDEN_WHEEL_SUFFIXES)
                ):
                    continue
                _add_bytes(rel.as_posix(), file_path.read_bytes())

        for src_rel, dst_rel in sorted(force_include.items()):
            src_path = (src_root / src_rel).resolve()
            if not src_path.is_file():
                raise ReleaseBuildError(f"force-include source missing: {src_rel}")
            _add_bytes(PurePosixPath(dst_rel).as_posix(), src_path.read_bytes())

        for lic_name in license_files:
            lic_path = (src_root / lic_name).resolve()
            _add_bytes(f"{dist_info}/licenses/{lic_path.name}", lic_path.read_bytes())

        _add_bytes(f"{dist_info}/METADATA", ("\n".join(meta_lines) + "\n").encode("utf-8"))
        _add_bytes(
            f"{dist_info}/WHEEL",
            b"Wheel-Version: 1.0\nGenerator: mindie-build-release\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        if scripts:
            _add_bytes(f"{dist_info}/entry_points.txt", ("\n".join(ep_lines) + "\n").encode("utf-8"))
        record_rel = f"{dist_info}/RECORD"
        record_lines.append(f"{record_rel},,")
        zf.writestr(record_rel, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return whl_path


def build_wheel_from_source(repo_root: Path | str, out_dir: Path | str) -> Path:
    """Build a wheel from `repo_root` into `out_dir` without touching repo `dist/` or `build/`."""
    src_root = Path(repo_root).resolve()
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    # Strategy 1: in-process hatchling (fastest, 100% offline when installed).
    try:
        from hatchling.build import (  # type: ignore[import-not-found]
            build_wheel as hatch_build_wheel,
        )
    except ImportError:
        hatch_build_wheel = None

    if hatch_build_wheel is not None:
        old_cwd = Path.cwd()
        try:
            os.chdir(src_root)
            whl_name = hatch_build_wheel(str(dest))
            return dest / whl_name
        finally:
            os.chdir(old_cwd)

    # Strategy 2: `uv build --wheel --offline` into isolated out_dir (never reaches network in offline envs).
    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        for extra_flags in (("--offline", "--no-build-isolation"), ("--offline",)):
            cmd = [uv_bin, "build", "--wheel", *extra_flags, "--out-dir", str(dest), str(src_root)]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                    **_subproc_kwargs(),
                )
            except TimeoutError:
                raise
            except (subprocess.TimeoutExpired, OSError):
                continue
            if proc.returncode == 0:
                built = sorted(dest.glob("mindie_agent-*.whl"))
                if built:
                    return built[-1]

    # Strategy 3: offline pure-stdlib PEP 427 wheel builder (zero external build deps).
    return _build_wheel_pure_stdlib(src_root, dest)


def _pack_wheelhouse_archive(
    wheels: Sequence[Path],
    archive_path: Path,
    *,
    extra_files: Sequence[Path] = (),
) -> tuple[str, int]:
    """Create a deterministic gzip wheelhouse archive containing `wheels` and `extra_files` at top level."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    all_entries = sorted([*wheels, *extra_files], key=lambda p: p.name)
    with (
        archive_path.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_fh, mtime=0) as gz_fh,
        tarfile.open(fileobj=gz_fh, mode="w") as tf,
    ):
        for entry in all_entries:
            info = tf.gettarinfo(str(entry), arcname=entry.name)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.mode = 0o644
            with entry.open("rb") as fh:
                tf.addfile(info, fh)
    return sha256_file(archive_path), archive_path.stat().st_size


_NATIVE_BIN_SUFFIXES: tuple[str, ...] = (".so", ".pyd", ".dylib", ".dll", ".lib", ".a")
_DIST_SKIP_FILENAMES: frozenset[str] = frozenset({"installer", "record", "requested", "direct_url.json", ".ds_store"})
_DETERMINISTIC_ZIP_TIME: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)


def _extract_wheel_identity(whl_path: Path) -> tuple[str, str, str]:
    """Return `(canonical_name, version, wheel_tag)` from a `.whl` file."""
    stem_parts = whl_path.stem.split("-")
    fallback_name = _canon_dep_name(stem_parts[0]) if stem_parts else ""
    fallback_ver = stem_parts[1] if len(stem_parts) >= 2 else ""
    fallback_tag = "-".join(stem_parts[-3:]) if len(stem_parts) >= 5 else ""

    try:
        with zipfile.ZipFile(whl_path, "r") as zf:
            meta_name = next(
                (n for n in zf.namelist() if n.endswith(".dist-info/METADATA")),
                None,
            )
            wheel_name = next(
                (n for n in zf.namelist() if n.endswith(".dist-info/WHEEL")),
                None,
            )
            pkg_name = fallback_name
            pkg_ver = fallback_ver
            if meta_name is not None:
                parsed = email.parser.Parser().parsestr(zf.read(meta_name).decode("utf-8", errors="replace"))
                raw_n = (parsed.get("Name") or "").strip()
                raw_v = (parsed.get("Version") or "").strip()
                if raw_n:
                    pkg_name = _canon_dep_name(raw_n)
                if raw_v:
                    pkg_ver = raw_v
            tag = fallback_tag
            if wheel_name is not None:
                for line in zf.read(wheel_name).decode("utf-8", errors="replace").splitlines():
                    if line.startswith("Tag:"):
                        tag = line.split(":", 1)[1].strip()
                        break
            return pkg_name, pkg_ver, tag
    except TimeoutError:
        raise
    except (zipfile.BadZipFile, OSError):
        return fallback_name, fallback_ver, fallback_tag


def _repack_installed_dep_wheel(
    dist_name: str,
    out_dir: Path,
    *,
    force_pure_python: bool = False,
) -> Path | None:
    """Deterministically pack an installed runtime dependency into a valid PEP 427 `.whl`.

    When `force_pure_python=True` (used for universal `PyYAML` `PYYAML_NO_LIBYAML=1` fallback),
    strips all native binaries (`.so`/`.pyd`/`.dylib`/`.dll`) and sets `Root-Is-Purelib: true`
    and `Tag: py3-none-any`.
    """
    try:
        dist = importlib_metadata.distribution(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    files = list(dist.files or [])
    if not files:
        return None

    tag = "py3-none-any"
    root_is_purelib = True
    if not force_pure_python:
        for rel in files:
            if str(rel).endswith("/WHEEL"):
                try:
                    for line in rel.read_text(encoding="utf-8").splitlines():
                        if line.startswith("Tag:"):
                            tag = line.split(":", 1)[1].strip()
                        elif line.startswith("Root-Is-Purelib:"):
                            root_is_purelib = line.split(":", 1)[1].strip().lower() == "true"
                except TimeoutError:
                    raise
                except OSError:
                    pass
                break

    raw_name = dist.metadata["Name"] or dist_name
    norm_name = re.sub(r"[-_.]+", "_", raw_name).lower()
    version = str(dist.version)
    dist_info_dir = f"{norm_name}-{version}.dist-info"
    whl_path = out_dir / f"{norm_name}-{version}-{tag}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect clean entries deterministically.
    entries: dict[str, bytes] = {}
    for rel in sorted(files, key=lambda item: item.as_posix()):
        rel_posix = rel.as_posix()
        parts = PurePosixPath(rel_posix).parts
        if not parts or parts[0].startswith(".."):
            continue
        if any(p == "__pycache__" or p.endswith((".dylibs", ".libs")) for p in parts):
            continue
        lower_name = parts[-1].lower()
        if lower_name.endswith((".pyc", ".pyo")):
            continue
        if parts[0].endswith(".dist-info"):
            if lower_name in _DIST_SKIP_FILENAMES or lower_name == "wheel":
                continue
            target_arc = f"{dist_info_dir}/{'/'.join(parts[1:])}"
        else:
            if force_pure_python and lower_name.endswith(_NATIVE_BIN_SUFFIXES):
                continue
            target_arc = rel_posix
        try:
            src = Path(rel.locate())
            if not src.is_file():
                continue
            entries[target_arc] = src.read_bytes()
        except TimeoutError:
            raise
        except OSError:
            continue

    if not entries:
        return None

    wheel_header = (
        "Wheel-Version: 1.0\n"
        "Generator: mindie-build-release\n"
        f"Root-Is-Purelib: {'true' if root_is_purelib else 'false'}\n"
        f"Tag: {tag}\n"
    ).encode()
    entries[f"{dist_info_dir}/WHEEL"] = wheel_header

    record_lines: list[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname in sorted(entries):
            payload = entries[arcname]
            zi = zipfile.ZipInfo(filename=arcname, date_time=_DETERMINISTIC_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, payload)
            digest = wheel_record_sha256(payload)
            record_lines.append(f"{arcname},sha256={digest},{len(payload)}")
        record_rel = f"{dist_info_dir}/RECORD"
        record_lines.append(f"{record_rel},,")
        zi_rec = zipfile.ZipInfo(filename=record_rel, date_time=_DETERMINISTIC_ZIP_TIME)
        zi_rec.compress_type = zipfile.ZIP_DEFLATED
        zi_rec.external_attr = 0o644 << 16
        zf.writestr(zi_rec, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return whl_path


def _build_pure_pyyaml_wheel_from_sdist(sdist_path: Path, out_dir: Path) -> Path:
    """Build a universal pure-Python PyYAML wheel from sdist using `PYYAML_NO_LIBYAML=1`."""
    if not sdist_path.is_file():
        raise ReleaseBuildError(f"PyYAML sdist not found: {sdist_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mindie-pyyaml-pure-") as tmp_str:
        tmp_dir = Path(tmp_str)
        env = dict(os.environ)
        env["PYYAML_NO_LIBYAML"] = "1"
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "--wheel-dir",
            str(tmp_dir),
            str(sdist_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
                **_subproc_kwargs(),
            )
        except TimeoutError:
            raise
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ReleaseBuildError(f"Failed to build pure-Python PyYAML wheel from {sdist_path}: {exc}") from exc
        if proc.returncode != 0:
            raise ReleaseBuildError(
                f"PYYAML_NO_LIBYAML=1 wheel build failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        built = sorted(tmp_dir.glob("*.whl"))
        if not built:
            raise ReleaseBuildError(f"PYYAML_NO_LIBYAML=1 produced no wheel from {sdist_path}")
        src_whl = built[0]
        _, ver, _ = _extract_wheel_identity(src_whl)
        pure_dest = out_dir / f"pyyaml-{ver}-py3-none-any.whl"
        # Ensure purelib py3-none-any metadata even when setuptools emits a platform tag.
        record_lines: list[str] = []
        with zipfile.ZipFile(src_whl, "r") as zin, zipfile.ZipFile(
            pure_dest, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            dist_info = next((n.split("/", 1)[0] for n in zin.namelist() if ".dist-info/" in n), f"pyyaml-{ver}.dist-info")
            for info in sorted(zin.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                name = info.filename
                if name.lower().endswith(_NATIVE_BIN_SUFFIXES) or name.endswith("/RECORD"):
                    continue
                payload = zin.read(name)
                if name == f"{dist_info}/WHEEL":
                    payload = (
                        b"Wheel-Version: 1.0\n"
                        b"Generator: mindie-build-release\n"
                        b"Root-Is-Purelib: true\n"
                        b"Tag: py3-none-any\n"
                    )
                zi = zipfile.ZipInfo(filename=name, date_time=_DETERMINISTIC_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                zout.writestr(zi, payload)
                digest = wheel_record_sha256(payload)
                record_lines.append(f"{name},sha256={digest},{len(payload)}")
            rec_name = f"{dist_info}/RECORD"
            record_lines.append(f"{rec_name},,")
            zi_rec = zipfile.ZipInfo(filename=rec_name, date_time=_DETERMINISTIC_ZIP_TIME)
            zi_rec.compress_type = zipfile.ZIP_DEFLATED
            zi_rec.external_attr = 0o644 << 16
            zout.writestr(zi_rec, ("\n".join(record_lines) + "\n").encode("utf-8"))
        return pure_dest


def _validate_and_index_wheelhouse(
    wheels: Sequence[Path],
    *,
    single_platform_dev: bool = False,
) -> dict[str, str]:
    """Fail closed if required core runtime dep wheels (`mindie-agent`, `pyyaml`, `packaging`) are absent."""
    versions: dict[str, str] = {}
    has_pure_pyyaml = False
    for whl in wheels:
        pkg_name, pkg_ver, tag = _extract_wheel_identity(whl)
        if pkg_name and pkg_ver:
            versions.setdefault(pkg_name, pkg_ver)
        if pkg_name == "pyyaml" and (tag == "py3-none-any" or whl.name.lower().endswith("-py3-none-any.whl")):
            has_pure_pyyaml = True

    required = {"mindie-agent", *REQUIRED_CORE_DEPS}
    missing = sorted(required - set(versions))
    if missing:
        raise ReleaseBuildError(
            f"Offline wheelhouse missing required core dependency wheel(s): {', '.join(missing)}"
        )
    if not single_platform_dev and not has_pure_pyyaml:
        raise ReleaseBuildError(
            "Offline wheelhouse missing universal pure-Python PyYAML fallback wheel "
            "(pyyaml-*-py3-none-any.whl); pass --pyyaml-sdist or omit --no-auto-bundle-deps "
            "(or pass --single-platform-dev for single-host dev builds)."
        )
    return versions


def _write_wheelhouse_requirements(wh_dir: Path, versions: Mapping[str, str]) -> Path:
    """Emit deterministic pinned `requirements.txt` for `uv pip install --override`."""
    lines = [
        f"mindie-agent=={versions['mindie-agent']}",
        f"PyYAML=={versions['pyyaml']}",
        f"packaging=={versions['packaging']}",
    ]
    req_path = wh_dir / "requirements.txt"
    req_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return req_path


def build_sdist_from_source(repo_root: Path | str, out_dir: Path | str) -> Path:
    """Build a deterministic PEP 625 source distribution `mindie_agent-<ver>.tar.gz` offline."""
    src_root = Path(repo_root).resolve()
    pyproject_path = src_root / "pyproject.toml"
    if not pyproject_path.is_file():
        raise ReleaseBuildError(f"pyproject.toml not found under {src_root}")
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project") or {}
    pkg_name = str(project["name"])
    version = str(project["version"])
    norm_dist = re.sub(r"[-_.]+", "_", pkg_name).lower()
    top_dir = f"{norm_dist}-{version}"

    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    sdist_path = dest / f"{top_dir}.tar.gz"

    license_value = project.get("license")
    license_expr = license_value if isinstance(license_value, str) else ""
    pkg_info_lines = [
        "Metadata-Version: 2.4",
        f"Name: {pkg_name}",
        f"Version: {version}",
    ]
    if project.get("description"):
        pkg_info_lines.append(f"Summary: {project['description']}")
    if license_expr:
        pkg_info_lines.append(f"License-Expression: {license_expr}")
    if project.get("requires-python"):
        pkg_info_lines.append(f"Requires-Python: {project['requires-python']}")
    for dep in project.get("dependencies") or []:
        pkg_info_lines.append(f"Requires-Dist: {dep}")
    pkg_info_bytes = ("\n".join(pkg_info_lines) + "\n").encode("utf-8")

    # Collect strictly source + runtime bundle assets (never tests/, corpora/, __pycache__, or test.mjs).
    collected: list[Path] = []
    for single in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "THIRD_PARTY_NOTICES.md",
    ):
        cand = src_root / single
        if cand.is_file() and not cand.is_symlink():
            collected.append(cand)
    for rel_tree in (
        'mindie_agent',
        'mindie_agent/profiler',
        'mindie_agent/sim',
        "plugins/ssot.yaml",
        "plugins/templates",
        "packages/mindie-host-js",
        "skills",
    ):
        node = src_root / rel_tree
        if node.is_file() and not node.is_symlink():
            collected.append(node)
        elif node.is_dir() and not node.is_symlink():
            for file_path in sorted(node.rglob("*")):
                if not file_path.is_file() or file_path.is_symlink():
                    continue
                rel = file_path.relative_to(src_root)
                if "__pycache__" in rel.parts or file_path.name == ".DS_Store":
                    continue
                if file_path.suffix.lower() in (".pyc", ".pyo"):
                    continue
                if file_path.name.lower() in FORBIDDEN_WHEEL_FILENAMES or file_path.name.lower().endswith(".test.mjs"):
                    continue
                collected.append(file_path)

    unique_files = sorted(set(collected), key=lambda p: p.relative_to(src_root).as_posix())
    with (
        sdist_path.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_fh, mtime=0) as gz_fh,
        tarfile.open(fileobj=gz_fh, mode="w") as tf,
    ):
        pkg_info_ti = tarfile.TarInfo(name=f"{top_dir}/PKG-INFO")
        pkg_info_ti.size = len(pkg_info_bytes)
        pkg_info_ti.uid = 0
        pkg_info_ti.gid = 0
        pkg_info_ti.mtime = 0
        pkg_info_ti.mode = 0o644
        tf.addfile(pkg_info_ti, io.BytesIO(pkg_info_bytes))

        for file_path in unique_files:
            arcname = f"{top_dir}/{file_path.relative_to(src_root).as_posix()}"
            info = tf.gettarinfo(str(file_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.mode = 0o644
            with file_path.open("rb") as fh:
                tf.addfile(info, fh)
    return sdist_path


def _pack_corpora_archive(corpora_dir: Path, archive_path: Path) -> tuple[str, int]:
    """Pack a deterministic `mindie-corpus/3` archive with its root license and manifest."""
    src = Path(corpora_dir).resolve()
    if not src.is_dir():
        raise ReleaseBuildError(f"Corpora directory not found: {src}")
    manifest_path = src / "corpus-manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ReleaseBuildError(f"Missing corpus-manifest.json under {src}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseBuildError(f"Invalid corpus-manifest.json under {src}: {exc}") from exc
    if not isinstance(manifest, Mapping) or manifest.get("schema") != "mindie-corpus/3":
        raise ReleaseBuildError(f"Expected corpus-manifest.json schema='mindie-corpus/3' under {src}")
    for sub in ("nodes", "vocab", "evidence"):
        sub_dir = src / sub
        if not sub_dir.is_dir() or sub_dir.is_symlink():
            raise ReleaseBuildError(f"Missing required corpora subdirectory {sub!r} under {src}")

    license_path = src / "LICENSE"
    if not license_path.is_file() or license_path.is_symlink():
        raise ReleaseBuildError(f"Missing corpus license: {license_path}")
    collected: list[Path] = [license_path, manifest_path]
    for sub in ("nodes", "vocab", "evidence"):
        sub_dir = src / sub
        for dirpath, dirnames, filenames in os.walk(sub_dir, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d != "__pycache__" and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if fname == ".DS_Store":
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                if fpath.suffix.lower() in _FORBIDDEN_CORPORA_SUFFIXES:
                    continue
                collected.append(fpath)

    files = sorted(collected, key=lambda item: item.relative_to(src).as_posix())
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        archive_path.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_fh, mtime=0) as gz_fh,
        tarfile.open(fileobj=gz_fh, mode="w") as tf,
    ):
        for file_path in files:
            arcname = file_path.relative_to(src).as_posix()
            info = tf.gettarinfo(str(file_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = _CORPORA_MTIME
            info.mode = 0o644
            with file_path.open("rb") as fh:
                tf.addfile(info, fh)

    sha = _validate_real_sha256(sha256_file(archive_path), "corpora_archive")
    size = _validate_real_bytes(archive_path.stat().st_size, "corpora_archive")
    return sha, size


def render_release_channel_json(
    *,
    version: str,
    revision: int,
    published_at: str,
    wheelhouse_url: str,
    wheelhouse_sha256: str,
    wheelhouse_bytes: int,
    sha256sums_url: str,
    corpora_sha256: str,
    corpora_bytes: int,
    corpora_repo: str = "Ascend/MindIE-Agent",
    corpora_tag: str | None = None,
    corpora_url: str | None = None,
    host_compat: Mapping[str, str] | None = None,
) -> str:
    """Render `<30`-line `release-channel.json` conforming to `mindie-release-channel/1`."""
    wh_sha = _validate_real_sha256(wheelhouse_sha256, "wheelhouse_sha256")
    wh_bytes = _validate_real_bytes(wheelhouse_bytes, "wheelhouse_bytes")
    corp_sha = _validate_real_sha256(corpora_sha256, "corpora_sha256")
    corp_bytes = _validate_real_bytes(corpora_bytes, "corpora_bytes")

    compat = load_ssot_host_compat() if host_compat is None else dict(host_compat)
    if set(compat.keys()) != set(ALL_HOST_IDS):
        raise ReleaseBuildError(f"host_compat must match exact 8 hosts: {ALL_HOST_IDS}")

    pairs = [
        ("codex", "cc"),
        ("agy", "dsh"),
        ("kimi", "wb"),
        ("oc", "omp"),
    ]
    compat_lines = []
    for idx, (left, right) in enumerate(pairs):
        comma = "," if idx < len(pairs) - 1 else ""
        compat_lines.append(
            f'    {json.dumps(left)}: {json.dumps(compat[left])}, '
            f'{json.dumps(right)}: {json.dumps(compat[right])}{comma}'
        )
    eff_tag = corpora_tag if corpora_tag is not None else f"v{version}"
    bundle_url = corpora_url or (
        f"https://gitcode.com/{corpora_repo}/releases/download/{eff_tag}/mindie-corpora-{version}.tar.gz"
    )
    lines = [
        "{",
        '  "schema": "mindie-release-channel/1",',
        f'  "version": {json.dumps(version)},',
        f'  "revision": {revision},',
        f'  "published_at": {json.dumps(published_at)},',
        '  "package": {',
        f'    "wheelhouse_url": {json.dumps(wheelhouse_url)},',
        f'    "wheelhouse_sha256": {json.dumps(wh_sha)},',
        f'    "wheelhouse_bytes": {wh_bytes},',
        f'    "sha256sums_url": {json.dumps(sha256sums_url)}',
        "  },",
        '  "corpora": {',
        f'    "repo": {json.dumps(corpora_repo)},',
        f'    "snapshot_tag": {json.dumps(eff_tag)},',
        f'    "bundle_url": {json.dumps(bundle_url)},',
        f'    "bundle_sha256": {json.dumps(corp_sha)},',
        f'    "bundle_bytes": {corp_bytes}',
        "  },",
        '  "host_compat": {',
        *compat_lines,
        "  }",
        "}",
    ]
    text = "\n".join(lines) + "\n"
    if len(lines) >= MAX_CHANNEL_LINES:
        raise ReleaseBuildError(f"release-channel.json has {len(lines)} lines; limit is <{MAX_CHANNEL_LINES}")
    return text


def build_release(
    *,
    output_dir: Path | str,
    wheel_path: Path | str | None = None,
    repo_root: Path | str = REPO_ROOT,
    extra_wheelhouse_dir: Path | str | None = None,
    base_url: str | None = None,
    revision: int = 1,
    published_at: str | None = None,
    corpora_dir: Path | str | None = None,
    corpora_bundle: Path | str | None = None,
    corpora_repo: str = "Ascend/MindIE-Agent",
    corpora_tag: str | None = None,
    corpora_url: str | None = None,
    corpora_sha256: str | None = None,
    corpora_bytes: int | None = None,
    host_compat: Mapping[str, str] | None = None,
    allow_file_url: bool = False,
    auto_bundle_deps: bool = True,
    single_platform_dev: bool = False,
    pyyaml_sdist: Path | str | None = None,
    emit_sdist: bool = True,
) -> ReleaseBuildResult:
    """Build and validate a complete release directory (`wheelhouse/`, archives, `sdist`, `install.py`, `SHA256SUMS`, `release-channel.json`)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wh_dir = out / "wheelhouse"
    wh_dir.mkdir(parents=True, exist_ok=True)
    resolved_repo = Path(repo_root).resolve()

    with tempfile.TemporaryDirectory(prefix="mindie-build-rel-") as tmp_str:
        tmp_root = Path(tmp_str)
        source_whl = (
            Path(wheel_path).resolve()
            if wheel_path is not None
            else build_wheel_from_source(resolved_repo, tmp_root)
        )
        audit = validate_wheel(source_whl)

        copied_wheels: list[Path] = []
        seen_names: set[str] = set()
        dest_main_whl = wh_dir / source_whl.name
        if source_whl != dest_main_whl:
            shutil.copy2(source_whl, dest_main_whl)
        copied_wheels.append(dest_main_whl)
        seen_names.add(dest_main_whl.name.lower())

        if extra_wheelhouse_dir is not None:
            extra_dir = Path(extra_wheelhouse_dir).resolve()
            if not extra_dir.is_dir():
                raise ReleaseBuildError(f"Extra wheelhouse directory not found: {extra_dir}")
            for extra_whl in sorted(extra_dir.glob("*.whl")):
                if extra_whl.name.lower() in seen_names:
                    continue
                target = wh_dir / extra_whl.name
                shutil.copy2(extra_whl, target)
                copied_wheels.append(target)
                seen_names.add(target.name.lower())

        if pyyaml_sdist is not None:
            pure_whl = _build_pure_pyyaml_wheel_from_sdist(Path(pyyaml_sdist).resolve(), wh_dir)
            if pure_whl.name.lower() not in seen_names:
                copied_wheels.append(pure_whl)
                seen_names.add(pure_whl.name.lower())

        if auto_bundle_deps:
            present_pkgs: set[str] = set()
            has_pure_pyyaml = False
            for whl in copied_wheels:
                pname, _, ptag = _extract_wheel_identity(whl)
                present_pkgs.add(pname)
                if pname == "pyyaml" and (ptag == "py3-none-any" or whl.name.lower().endswith("-py3-none-any.whl")):
                    has_pure_pyyaml = True

            if "packaging" not in present_pkgs:
                packed_pkg = _repack_installed_dep_wheel("packaging", wh_dir, force_pure_python=True)
                if packed_pkg is not None and packed_pkg.name.lower() not in seen_names:
                    copied_wheels.append(packed_pkg)
                    seen_names.add(packed_pkg.name.lower())

            if "pyyaml" not in present_pkgs:
                # Bundle host C-extension wheel (fast CSafeLoader) when available on this platform.
                packed_native = _repack_installed_dep_wheel("PyYAML", wh_dir, force_pure_python=False)
                if packed_native is not None and packed_native.name.lower() not in seen_names:
                    copied_wheels.append(packed_native)
                    seen_names.add(packed_native.name.lower())
                    if packed_native.name.lower().endswith("-py3-none-any.whl"):
                        has_pure_pyyaml = True

            if not single_platform_dev and not has_pure_pyyaml:
                # Bundle universal pure-Python PyYAML fallback wheel (PYYAML_NO_LIBYAML=1 equivalent).
                packed_pure = _repack_installed_dep_wheel("PyYAML", wh_dir, force_pure_python=True)
                if packed_pure is not None and packed_pure.name.lower() not in seen_names:
                    copied_wheels.append(packed_pure)
                    seen_names.add(packed_pure.name.lower())

    bundled_versions = _validate_and_index_wheelhouse(
        copied_wheels,
        single_platform_dev=single_platform_dev,
    )
    req_path = _write_wheelhouse_requirements(wh_dir, bundled_versions)

    archive_name = f"mindie-agent-{audit.version}-wheelhouse.tar.gz"
    archive_path = out / archive_name
    archive_sha, archive_bytes = _pack_wheelhouse_archive(
        copied_wheels,
        archive_path,
        extra_files=(req_path,),
    )
    archive_sha = _validate_real_sha256(archive_sha, "wheelhouse_archive")
    archive_bytes = _validate_real_bytes(archive_bytes, "wheelhouse_archive")

    # Emit sdist (mindie_agent-<ver>.tar.gz) when repo_root contains pyproject.toml.
    sdist_archive: Path | None = None
    sdist_sha: str | None = None
    if emit_sdist and (resolved_repo / "pyproject.toml").is_file():
        sdist_archive = build_sdist_from_source(resolved_repo, out)
        sdist_sha = _validate_real_sha256(sha256_file(sdist_archive), "sdist_archive")

    # Copy standalone scripts/install.py into release dir & include in SHA256SUMS.
    install_script_path: Path | None = None
    install_script_sha: str | None = None
    src_install_py = resolved_repo / "scripts" / "install.py"
    if src_install_py.is_file():
        dest_install_py = out / "install.py"
        if src_install_py.resolve() != dest_install_py.resolve():
            shutil.copy2(src_install_py, dest_install_py)
        install_script_path = dest_install_py
        install_script_sha = _validate_real_sha256(sha256_file(dest_install_py), "install.py")

    if corpora_bundle is not None and corpora_dir is not None:
        raise ReleaseBuildError("Specify at most one of corpora_bundle or corpora_dir")

    corpora_archive_name = f"mindie-corpora-{audit.version}.tar.gz"
    resolved_corpora_archive: Path | None = None
    if corpora_bundle is not None:
        src_bundle = Path(corpora_bundle).resolve()
        if not src_bundle.is_file():
            raise ReleaseBuildError(f"Corpora bundle file not found: {src_bundle}")
        actual_size = _validate_real_bytes(src_bundle.stat().st_size, "corpora_bundle")
        actual_sha = _validate_real_sha256(sha256_file(src_bundle), "corpora_bundle")
        if corpora_sha256 is not None:
            want_sha = _validate_real_sha256(corpora_sha256, "corpora_sha256")
            if want_sha != actual_sha:
                raise ReleaseBuildError(
                    f"corpora_sha256 mismatch with {src_bundle.name}: expected {want_sha}, actual {actual_sha}"
                )
        if corpora_bytes is not None:
            want_bytes = _validate_real_bytes(corpora_bytes, "corpora_bytes")
            if want_bytes != actual_size:
                raise ReleaseBuildError(
                    f"corpora_bytes mismatch with {src_bundle.name}: expected {want_bytes}, actual {actual_size}"
                )
        dest_bundle = out / corpora_archive_name
        if src_bundle != dest_bundle:
            shutil.copy2(src_bundle, dest_bundle)
        resolved_corpora_archive = dest_bundle
        resolved_corpora_sha = actual_sha
        resolved_corpora_bytes = actual_size
    elif corpora_dir is not None:
        dest_bundle = out / corpora_archive_name
        actual_sha, actual_size = _pack_corpora_archive(Path(corpora_dir), dest_bundle)
        if corpora_sha256 is not None:
            want_sha = _validate_real_sha256(corpora_sha256, "corpora_sha256")
            if want_sha != actual_sha:
                raise ReleaseBuildError(
                    f"corpora_sha256 mismatch with packed {dest_bundle.name}: expected {want_sha}, actual {actual_sha}"
                )
        if corpora_bytes is not None:
            want_bytes = _validate_real_bytes(corpora_bytes, "corpora_bytes")
            if want_bytes != actual_size:
                raise ReleaseBuildError(
                    f"corpora_bytes mismatch with packed {dest_bundle.name}: expected {want_bytes}, actual {actual_size}"
                )
        resolved_corpora_archive = dest_bundle
        resolved_corpora_sha = actual_sha
        resolved_corpora_bytes = actual_size
    elif corpora_sha256 is not None or corpora_bytes is not None:
        if corpora_sha256 is None or corpora_bytes is None:
            raise ReleaseBuildError(
                "Explicit corpora metadata requires both --corpora-sha256 and --corpora-bytes"
            )
        resolved_corpora_sha = _validate_real_sha256(corpora_sha256, "corpora_sha256")
        resolved_corpora_bytes = _validate_real_bytes(corpora_bytes, "corpora_bytes")
    else:
        auto_corpora_dir = Path(repo_root).resolve() / "corpora"
        if not (auto_corpora_dir / "corpus-manifest.json").is_file():
            raise ReleaseBuildError(
                f"In-repo corpora/ missing corpus-manifest.json under {auto_corpora_dir}; "
                "pass --corpora-dir, --corpora-bundle, or explicit --corpora-sha256/--corpora-bytes"
            )
        dest_bundle = out / corpora_archive_name
        resolved_corpora_sha, resolved_corpora_bytes = _pack_corpora_archive(
            auto_corpora_dir, dest_bundle
        )
        resolved_corpora_archive = dest_bundle

    sums_lines = [f"{archive_sha}  {archive_name}"]
    if resolved_corpora_archive is not None:
        sums_lines.append(f"{resolved_corpora_sha}  {resolved_corpora_archive.name}")
    if sdist_archive is not None and sdist_sha is not None:
        sums_lines.append(f"{sdist_sha}  {sdist_archive.name}")
    if install_script_path is not None and install_script_sha is not None:
        sums_lines.append(f"{install_script_sha}  {install_script_path.name}")
    for whl in sorted(copied_wheels, key=lambda p: p.name):
        sums_lines.append(f"{sha256_file(whl)}  wheelhouse/{whl.name}")
    sums_lines.append(f"{sha256_file(req_path)}  wheelhouse/{req_path.name}")
    sums_path = out / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    eff_corpora_tag = corpora_tag if corpora_tag is not None else f"v{audit.version}"
    url_prefix = (
        base_url.rstrip("/")
        if base_url
        else f"https://gitcode.com/Ascend/MindIE-Agent/releases/download/v{audit.version}"
    )
    wheelhouse_url = validate_channel_url(f"{url_prefix}/{archive_name}", allow_file_url=allow_file_url)
    sha256sums_url = validate_channel_url(f"{url_prefix}/SHA256SUMS", allow_file_url=allow_file_url)
    raw_corpora_url = (
        corpora_url
        if corpora_url is not None
        else (
            f"{url_prefix}/{corpora_archive_name}"
            if base_url
            else f"https://gitcode.com/{corpora_repo}/releases/download/{eff_corpora_tag}/{corpora_archive_name}"
        )
    )
    resolved_corpora_url = validate_channel_url(raw_corpora_url, allow_file_url=allow_file_url)

    ts = published_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    compat = load_ssot_host_compat(repo_root) if host_compat is None else dict(host_compat)
    if set(compat.keys()) != set(ALL_HOST_IDS):
        raise ReleaseBuildError(f"host_compat must match exact 8 hosts: {ALL_HOST_IDS}")

    channel_text = render_release_channel_json(
        version=audit.version,
        revision=revision,
        published_at=ts,
        wheelhouse_url=wheelhouse_url,
        wheelhouse_sha256=archive_sha,
        wheelhouse_bytes=archive_bytes,
        sha256sums_url=sha256sums_url,
        corpora_repo=corpora_repo,
        corpora_tag=eff_corpora_tag,
        corpora_url=resolved_corpora_url,
        corpora_sha256=resolved_corpora_sha,
        corpora_bytes=resolved_corpora_bytes,
        host_compat=compat,
    )
    try:
        parse_release_channel(channel_text, allow_file_url=allow_file_url)
    except ChannelValidationError as exc:
        raise ReleaseBuildError(f"Generated release-channel.json failed consumer validation: {exc}") from exc

    channel_path = out / "release-channel.json"
    channel_path.write_text(channel_text, encoding="utf-8", newline="\n")

    return ReleaseBuildResult(
        output_dir=out,
        wheelhouse_dir=wh_dir,
        wheelhouse_archive=archive_path,
        wheelhouse_sha256=archive_sha,
        wheelhouse_bytes=archive_bytes,
        corpora_archive=resolved_corpora_archive,
        corpora_sha256=resolved_corpora_sha,
        corpora_bytes=resolved_corpora_bytes,
        sha256sums_path=sums_path,
        channel_path=channel_path,
        channel_line_count=len(channel_text.splitlines()),
        audit=audit,
        sdist_archive=sdist_archive,
        sdist_sha256=sdist_sha,
        install_script_path=install_script_path,
        install_script_sha256=install_script_sha,
        requirements_path=req_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and audit MindIE-Agent release artifacts.")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, required=True, help="Target release output directory.")
    parser.add_argument("--wheel", type=Path, default=None, help="Existing mindie-agent .whl to wrap offline.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for source wheel builds.")
    parser.add_argument("--extra-wheelhouse", type=Path, default=None, help="Optional dir of dependency wheels to bundle.")
    parser.add_argument("--pyyaml-sdist", type=Path, default=None, help="Optional PyYAML sdist to build pure-Python wheel via PYYAML_NO_LIBYAML=1.")
    parser.add_argument("--no-auto-bundle-deps", action="store_true", help="Disable auto-bundling of installed PyYAML/packaging wheels (fail closed unless supplied via --extra-wheelhouse).")
    parser.add_argument("--single-platform-dev", action="store_true", help="Allow omitting universal py3-none-any PyYAML fallback wheel for local dev builds.")
    parser.add_argument("--base-url", default=None, help="HTTPS release base URL (default: GitCode release tag URL).")
    parser.add_argument("--revision", type=int, default=1, help="Monotonic channel revision (>=1).")
    parser.add_argument("--published-at", default=None, help="UTC ISO-8601 timestamp.")
    parser.add_argument("--corpora-dir", type=Path, default=None, help="Source mindie-corpus/3 directory to pack deterministically.")
    parser.add_argument("--corpora-bundle", type=Path, default=None, help="Existing mindie-corpora-<ver>.tar.gz bundle to include.")
    parser.add_argument("--corpora-repo", default="Ascend/MindIE-Agent", help="Canonical single-repo slug for corpora release URL.")
    parser.add_argument("--corpora-tag", default=None, help="Release tag for corpora snapshot (default: v<version>).")
    parser.add_argument("--corpora-url", default=None, help="Explicit HTTPS URL for corpora bundle.")
    parser.add_argument("--corpora-sha256", default=None, help="Explicit 64-char SHA-256 digest for corpora bundle.")
    parser.add_argument("--corpora-bytes", type=int, default=None, help="Explicit byte length (>1) for corpora bundle.")
    parser.add_argument("--allow-file-url", action="store_true", help="Allow file:// base URL for offline tests.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON summary.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        res = build_release(
            output_dir=args.output_dir,
            wheel_path=args.wheel,
            repo_root=args.repo_root,
            extra_wheelhouse_dir=args.extra_wheelhouse,
            base_url=args.base_url,
            revision=args.revision,
            published_at=args.published_at,
            corpora_dir=args.corpora_dir,
            corpora_bundle=args.corpora_bundle,
            corpora_repo=args.corpora_repo,
            corpora_tag=args.corpora_tag,
            corpora_url=args.corpora_url,
            corpora_sha256=args.corpora_sha256,
            corpora_bytes=args.corpora_bytes,
            allow_file_url=args.allow_file_url,
            auto_bundle_deps=not args.no_auto_bundle_deps,
            single_platform_dev=args.single_platform_dev,
            pyyaml_sdist=args.pyyaml_sdist,
        )
    except (ReleaseBuildError, ChannelValidationError) as exc:
        sys.stderr.write(f"build_release FAILED: {exc}\n")
        return 1

    payload = {
        "ok": True,
        "version": res.audit.version,
        "wheel_compressed_bytes": res.audit.compressed_bytes,
        "wheel_unpacked_bytes": res.audit.unpacked_bytes,
        "core_dependencies": list(res.audit.core_dependencies),
        "wheelhouse_archive": str(res.wheelhouse_archive),
        "wheelhouse_sha256": res.wheelhouse_sha256,
        "wheelhouse_bytes": res.wheelhouse_bytes,
        "sdist_archive": str(res.sdist_archive) if res.sdist_archive is not None else None,
        "sdist_sha256": res.sdist_sha256,
        "install_script": str(res.install_script_path) if res.install_script_path is not None else None,
        "install_script_sha256": res.install_script_sha256,
        "corpora_archive": str(res.corpora_archive) if res.corpora_archive is not None else None,
        "corpora_sha256": res.corpora_sha256,
        "corpora_bytes": res.corpora_bytes,
        "sha256sums": str(res.sha256sums_path),
        "release_channel": str(res.channel_path),
        "channel_line_count": res.channel_line_count,
    }
    if args.as_json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"build_release: OK (v{res.audit.version}, wheel={res.audit.compressed_bytes}B/"
            f"unpacked={res.audit.unpacked_bytes}B, corpora={res.corpora_bytes}B, "
            f"deps={list(res.audit.core_dependencies)}, channel={res.channel_line_count}L)\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
