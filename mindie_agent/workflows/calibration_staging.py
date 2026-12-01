# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded calibration bundle staging for isolated Advisor and Ceiling workers."""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import stat
import tarfile
import zlib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Protocol

from mindie_agent.core.io import safe_read_bounded, staged_atomic_publish
from mindie_agent.core.outcome import PreconditionError

CALIBRATION_BUNDLE_SCHEMA = "mindie-calibration-bundle/1"
_CALIBRATION_STAGE_SCHEMA = "mindie-calibration-bundle-stage/1"
_MAX_BUNDLE_BYTES = 50 * 1024 * 1024
# Account for tar headers and padding as well as member data.
_MAX_ARCHIVE_BYTES = _MAX_BUNDLE_BYTES + 8 * 1024 * 1024


class _Failure(Protocol):
    def __call__(
        self, message: str, *, error_code: str = "CALIBRATION_BUNDLE_INVALID", remediation: str | None = None,
    ) -> Exception: ...


class _BoundedTarReader:
    def __init__(self, source: BinaryIO, failure: _Failure) -> None:
        self._source = source
        self._failure = failure
        self._remaining = _MAX_ARCHIVE_BYTES

    def read(self, size: int) -> bytes:
        data = self._source.read(min(size, self._remaining + 1))
        self._remaining -= len(data)
        if self._remaining < 0:
            raise self._failure(
                "Decompressed calibration bundle archive exceeds the byte limit.",
                error_code="CALIBRATION_BUNDLE_TOO_LARGE",
            )
        return data


def read_calibration_manifest(
    calibration_bundle: Path | str, *, failure: _Failure,
) -> tuple[dict[str, Any], Path]:
    raw_path = Path(calibration_bundle).expanduser()
    manifest = raw_path / "calibration_bundle.v1.json" if raw_path.is_dir() else raw_path
    try:
        if not manifest.is_file():
            raise failure(
                f"Calibration bundle not found: {manifest}",
                error_code="CALIBRATION_BUNDLE_NOT_FOUND",
                remediation="Pass an existing calibration_bundle.v1.json path or bundle directory.",
            )
        if not manifest.resolve().is_relative_to(manifest.parent.resolve()):
            raise failure(f"Calibration bundle manifest escapes bundle directory: {manifest}")
        result = safe_read_bounded(manifest, root=manifest.parent, max_bytes=_MAX_BUNDLE_BYTES)
    except TimeoutError:
        raise
    except PreconditionError as exc:
        raise failure(str(exc)) from exc
    except OSError as exc:
        raise failure(
            f"Cannot read calibration bundle {manifest}: {exc}",
            error_code="CALIBRATION_BUNDLE_UNREADABLE",
            remediation="Verify file permissions and path for --calibration-bundle.",
        ) from exc
    if result.truncated:
        raise failure(
            f"Calibration bundle exceeds {_MAX_BUNDLE_BYTES} bytes: {manifest} ({result.total_bytes} bytes)",
            error_code="CALIBRATION_BUNDLE_TOO_LARGE",
        )
    try:
        doc = json.loads(result.data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise failure(f"Invalid JSON in calibration bundle {manifest}: {exc}") from exc
    if not isinstance(doc, dict):
        raise failure(f"Calibration bundle {manifest} must contain a JSON object.")
    schema = str(doc.get("schema") or doc.get("schema_version") or "").strip()
    if schema and schema != CALIBRATION_BUNDLE_SCHEMA:
        raise failure(f"Unsupported calibration bundle schema {schema!r}; expected {CALIBRATION_BUNDLE_SCHEMA!r}.")
    return doc, manifest


def _normalize_safe_bundle_relpath(raw_path: Any, *, field_name: str, failure: _Failure) -> str:
    """Validate and normalize a relative POSIX path inside a calibration bundle directory."""
    if not isinstance(raw_path, str):
        raise failure(
            f"Calibration bundle member {field_name!r} must be a relative path string, got {type(raw_path).__name__}.",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    text = raw_path.strip()
    if (
        not text
        or "\x00" in text
        or "\\" in text
        or text.startswith("/")
        or ":" in text
        or Path(text).is_absolute()
    ):
        raise failure(
            f"Calibration bundle member {field_name!r} must be a relative path inside the bundle: {raw_path!r}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise failure(
            f"Calibration bundle member {field_name!r} escapes bundle root: {raw_path!r}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    return PurePosixPath(*parts).as_posix()


def _resolve_bundle_member_path(
    bundle_dir: Path,
    bundle_root_resolved: Path,
    raw_path: Any,
    *,
    field_name: str,
    failure: _Failure,
) -> tuple[str, Path, Path]:
    """Resolve a declared calibration bundle relative member and reject any root escape."""
    norm_rel = _normalize_safe_bundle_relpath(raw_path, field_name=field_name, failure=failure)
    candidate = bundle_dir / norm_rel
    try:
        resolved = candidate.resolve()
    except TimeoutError:
        raise
    except OSError as exc:
        raise failure(
            f"Cannot resolve calibration bundle member {field_name!r} ({raw_path!r}): {exc}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        ) from exc
    if resolved == bundle_root_resolved or not resolved.is_relative_to(bundle_root_resolved):
        raise failure(
            f"Calibration bundle member {field_name!r} escapes bundle directory: {raw_path!r}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    return norm_rel, candidate, resolved


def _collect_bundle_dir_files(
    dir_path: Path,
    base_rel: str,
    bundle_root_resolved: Path,
    staged_files: dict[str, Path],
    *,
    field_name: str,
    failure: _Failure,
) -> None:
    """Recursively validate and collect all regular files under an overlay subdirectory."""
    for entry in sorted(dir_path.iterdir(), key=lambda p: p.name):
        child_rel = _normalize_safe_bundle_relpath(
            f"{base_rel}/{entry.name}", field_name=field_name, failure=failure,
        )
        try:
            if entry.is_symlink() and entry.is_dir():
                raise failure(
                    f"Calibration bundle {field_name!r} contains disallowed directory symlink: {child_rel!r}",
                    error_code="CALIBRATION_BUNDLE_INVALID",
                )
            resolved = entry.resolve()
        except TimeoutError:
            raise
        except OSError as exc:
            raise failure(
                f"Cannot inspect calibration bundle member {child_rel!r}: {exc}",
                error_code="CALIBRATION_BUNDLE_INVALID",
            ) from exc
        if resolved == bundle_root_resolved or not resolved.is_relative_to(bundle_root_resolved):
            raise failure(
                f"Calibration bundle member {child_rel!r} escapes bundle directory.",
                error_code="CALIBRATION_BUNDLE_INVALID",
            )
        if entry.is_dir():
            _collect_bundle_dir_files(
                entry,
                child_rel,
                bundle_root_resolved,
                staged_files,
                field_name=field_name, failure=failure,
            )
        elif resolved.is_file():
            staged_files[child_rel] = resolved
        else:
            raise failure(
                f"Calibration bundle member {child_rel!r} is missing or not a regular file.",
                error_code="CALIBRATION_BUNDLE_INVALID",
            )


def collect_calibration_bundle_members(
    calibration_bundle: Path | str, *, failure: _Failure,
) -> tuple[dict[str, Any], str, dict[str, Path]]:
    """Validate manifest and collect ALL referenced/default overlay bundle files safely."""
    doc, manifest_file = read_calibration_manifest(calibration_bundle, failure=failure)
    bundle_dir = manifest_file.parent
    bundle_root_resolved = bundle_dir.resolve()
    manifest_resolved = manifest_file.resolve()

    manifest_rel = _normalize_safe_bundle_relpath(manifest_file.name, field_name="manifest", failure=failure)
    staged_files: dict[str, Path] = {manifest_rel: manifest_resolved}

    sim_align = doc.get("sim_alignment") if isinstance(doc.get("sim_alignment"), Mapping) else {}
    overlay_refs = sim_align.get("overlay_refs") if isinstance(sim_align.get("overlay_refs"), Mapping) else {}

    def _stage_file_member(raw_rel: Any, *, field_name: str, required: bool) -> None:
        norm_rel, candidate, resolved = _resolve_bundle_member_path(
            bundle_dir, bundle_root_resolved, raw_rel, field_name=field_name, failure=failure
        )
        if not candidate.is_file():
            if required:
                raise failure(
                    f"Missing referenced calibration bundle overlay {field_name!r}: {raw_rel!r}",
                    error_code="CALIBRATION_BUNDLE_INVALID",
                )
            return
        staged_files[norm_rel] = resolved

    def _stage_dir_member(raw_rel: Any, *, field_name: str, require_manifest: bool) -> None:
        norm_rel, candidate, _resolved = _resolve_bundle_member_path(
            bundle_dir, bundle_root_resolved, raw_rel, field_name=field_name, failure=failure
        )
        if not candidate.is_dir():
            raise failure(
                f"Missing referenced calibration bundle overlay directory {field_name!r}: {raw_rel!r}",
                error_code="CALIBRATION_BUNDLE_INVALID",
            )
        if require_manifest:
            _, manifest_cand, _ = _resolve_bundle_member_path(
                bundle_dir,
                bundle_root_resolved,
                f"{norm_rel}/manifest.json",
                field_name=f"{field_name}/manifest.json", failure=failure,
            )
            if not manifest_cand.is_file():
                raise failure(
                    f"Calibration bundle primitives overlay {raw_rel!r} is missing manifest.json.",
                    error_code="CALIBRATION_BUNDLE_INVALID",
                )
        _collect_bundle_dir_files(
            candidate, norm_rel, bundle_root_resolved, staged_files, field_name=field_name, failure=failure
        )

    # 1. Resource service profile overlay
    raw_rsp = overlay_refs.get("resource_services_profile")
    if raw_rsp is not None:
        _stage_file_member(raw_rsp, field_name="overlay_refs.resource_services_profile", required=True)
    elif not isinstance(doc.get("resource_service_profile"), Mapping):
        default_rsp = bundle_dir / "sim_overlay" / "resource_services.json"
        if default_rsp.exists() or default_rsp.is_symlink():
            _stage_file_member(
                "sim_overlay/resource_services.json",
                field_name="sim_overlay/resource_services.json",
                required=True,
            )

    # 2. Fabric (HCCL) profile overlay
    raw_fab = overlay_refs.get("fabric_profile")
    if raw_fab is not None:
        _stage_file_member(raw_fab, field_name="overlay_refs.fabric_profile", required=True)
    elif not isinstance(doc.get("fabric_profile"), Mapping):
        default_fab = bundle_dir / "curves" / "hccl_profile.json"
        if default_fab.exists() or default_fab.is_symlink():
            _stage_file_member(
                "curves/hccl_profile.json",
                field_name="curves/hccl_profile.json",
                required=True,
            )

    # 3. Primitives overlay directory (with manifest.json and all sub-files)
    raw_prim = overlay_refs.get("primitives_overlay_dir")
    if raw_prim is not None:
        _stage_dir_member(raw_prim, field_name="overlay_refs.primitives_overlay_dir", require_manifest=True)
    else:
        default_prim = bundle_dir / "sim_overlay" / "primitives_overlay"
        if default_prim.exists() or default_prim.is_symlink():
            _resolve_bundle_member_path(
                bundle_dir,
                bundle_root_resolved,
                "sim_overlay/primitives_overlay",
                field_name="sim_overlay/primitives_overlay", failure=failure,
            )
            default_prim_manifest = default_prim / "manifest.json"
            if default_prim.is_dir() and (default_prim_manifest.exists() or default_prim_manifest.is_symlink()):
                _stage_dir_member(
                    "sim_overlay/primitives_overlay",
                    field_name="sim_overlay/primitives_overlay",
                    require_manifest=True,
                )

    # 4. Any additional declared overlay_refs entries
    known_overlay_keys = {"resource_services_profile", "fabric_profile", "primitives_overlay_dir"}
    for extra_key, extra_val in sorted(overlay_refs.items()):
        if extra_key in known_overlay_keys or extra_val is None:
            continue
        norm_rel, cand, resolved = _resolve_bundle_member_path(
            bundle_dir, bundle_root_resolved, extra_val, field_name=f"overlay_refs.{extra_key}", failure=failure
        )
        if cand.is_dir():
            _collect_bundle_dir_files(
                cand, norm_rel, bundle_root_resolved, staged_files, field_name=f"overlay_refs.{extra_key}", failure=failure
            )
        elif cand.is_file():
            staged_files[norm_rel] = resolved
        else:
            raise failure(
                f"Missing referenced calibration bundle overlay 'overlay_refs.{extra_key}': {extra_val!r}",
                error_code="CALIBRATION_BUNDLE_INVALID",
            )

    # 5. Optional empirical L0 family artifact shards referenced by workflow_facade
    emp_summary = doc.get("empirical_summary") if isinstance(doc.get("empirical_summary"), Mapping) else {}
    l0_fams = emp_summary.get("l0_families") if isinstance(emp_summary.get("l0_families"), Mapping) else {}
    for fam_name, fam_meta in sorted(l0_fams.items()):
        if isinstance(fam_meta, Mapping) and fam_meta.get("artifact") is not None:
            _stage_file_member(
                fam_meta["artifact"],
                field_name=f"empirical_summary.l0_families.{fam_name}.artifact",
                required=True,
            )

    if "artifacts" in doc:
        artifacts = doc["artifacts"]
        if not isinstance(artifacts, list):
            raise failure("Invalid calibration bundle artifacts.", error_code="CALIBRATION_BUNDLE_INVALID")
        for index, artifact in enumerate(artifacts):
            if not isinstance(artifact, Mapping) or not isinstance(artifact.get("path"), str):
                raise failure(f"Invalid calibration bundle artifact {index}.", error_code="CALIBRATION_BUNDLE_INVALID")
            if artifact.get("location_type") != "remote_ref":
                _stage_file_member(artifact["path"], field_name=f"artifacts[{index}].path", required=True)

    return doc, manifest_rel, staged_files


def build_calibration_bundle_stage(calibration_bundle: Path | str, *, failure: _Failure) -> dict[str, Any]:
    """Validate and package a calibration bundle manifest plus all referenced overlay files into tar.gz b64."""
    _, manifest_rel, staged_files = collect_calibration_bundle_members(calibration_bundle, failure=failure)
    buf = io.BytesIO()
    total_bytes = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_posix in sorted(staged_files):
            src_path = staged_files[rel_posix]
            try:
                with src_path.open("rb") as source:
                    stat_result = os.fstat(source.fileno())
                    if not stat.S_ISREG(stat_result.st_mode):
                        raise failure(f"Calibration bundle member {rel_posix!r} is not a regular file.")
                    total_bytes += stat_result.st_size
                    if total_bytes > _MAX_BUNDLE_BYTES:
                        raise failure(
                            f"Staged calibration bundle exceeds {_MAX_BUNDLE_BYTES} bytes ({total_bytes} bytes).",
                            error_code="CALIBRATION_BUNDLE_TOO_LARGE",
                        )
                    info = tarfile.TarInfo(name=rel_posix)
                    info.size = stat_result.st_size
                    info.mode = 0o600
                    tf.addfile(info, source)
                    if tf.offset > _MAX_ARCHIVE_BYTES - tarfile.RECORDSIZE:
                        raise failure(
                            "Staged calibration bundle tar exceeds the byte limit.",
                            error_code="CALIBRATION_BUNDLE_TOO_LARGE",
                        )
            except TimeoutError:
                raise
            except OSError as exc:
                raise failure(
                    f"Cannot read calibration bundle member {rel_posix!r}: {exc}",
                    error_code="CALIBRATION_BUNDLE_UNREADABLE",
                ) from exc
    if buf.tell() > _MAX_ARCHIVE_BYTES:
        raise failure("Staged calibration bundle archive exceeds the byte limit.", error_code="CALIBRATION_BUNDLE_TOO_LARGE")
    archive_b64 = base64.b64encode(buf.getbuffer()).decode("ascii")
    return {
        "schema": _CALIBRATION_STAGE_SCHEMA,
        "manifest_relpath": manifest_rel,
        "member_paths": sorted(staged_files),
        "archive_tar_gz_b64": archive_b64,
    }


def extract_calibration_bundle_stage(
    stage_doc: Mapping[str, Any], dest_dir: Path, *, failure: _Failure,
) -> Path:
    """Safely extract a staged calibration bundle archive into dest_dir and return the manifest Path."""
    schema = str(stage_doc.get("schema") or "")
    if schema != _CALIBRATION_STAGE_SCHEMA:
        raise failure(
            f"Unsupported calibration bundle stage schema {schema!r}.",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    manifest_rel = _normalize_safe_bundle_relpath(
        stage_doc.get("manifest_relpath"),
        field_name="calibration_bundle_stage.manifest_relpath", failure=failure,
    )
    raw_b64 = stage_doc.get("archive_tar_gz_b64")
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise failure(
            "Staged calibration bundle archive is empty.",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    if len(raw_b64) > 4 * ((_MAX_ARCHIVE_BYTES + 2) // 3):
        raise failure("Staged calibration bundle archive exceeds the byte limit.", error_code="CALIBRATION_BUNDLE_TOO_LARGE")
    try:
        archive_bytes = base64.b64decode(raw_b64, validate=True)
    except ValueError as exc:
        raise failure(
            f"Corrupt base64 in staged calibration bundle archive: {exc}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        ) from exc
    if len(archive_bytes) > _MAX_ARCHIVE_BYTES:
        raise failure("Staged calibration bundle archive exceeds the byte limit.", error_code="CALIBRATION_BUNDLE_TOO_LARGE")

    dest_root = dest_dir.resolve()
    total_extracted = 0
    extracted_paths: set[str] = set()
    try:
        with (
            gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode="rb") as source,
            tarfile.open(fileobj=_BoundedTarReader(source, failure), mode="r|") as tf,
        ):
            for member in tf:
                norm_rel = _normalize_safe_bundle_relpath(member.name, field_name="archive_member", failure=failure)
                if member.isdir():
                    continue
                if not member.isfile() or member.size < 0:
                    raise failure(f"Disallowed archive member in staged calibration bundle: {member.name!r}")
                if norm_rel in extracted_paths:
                    raise failure(f"Duplicate file in staged calibration bundle: {norm_rel!r}")
                if member.size > _MAX_BUNDLE_BYTES - total_extracted:
                    raise failure(
                        f"Extracted calibration bundle exceeds {_MAX_BUNDLE_BYTES} bytes.",
                        error_code="CALIBRATION_BUNDLE_TOO_LARGE",
                    )
                out_path = dest_dir / norm_rel
                if out_path.is_symlink() or not out_path.resolve().is_relative_to(dest_root):
                    raise failure(f"Archive member escapes staging root: {member.name!r}")
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise failure(f"Unreadable archive member in staged calibration bundle: {member.name!r}")
                with extracted:
                    _, size = staged_atomic_publish(out_path, extracted, expected_size=member.size, mode=0o600)
                total_extracted += size
                extracted_paths.add(norm_rel)
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, ValueError, zlib.error) as exc:
        raise failure(
            f"Invalid tar.gz staged calibration bundle archive: {exc}",
            error_code="CALIBRATION_BUNDLE_INVALID",
        ) from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise failure(
            f"Failed to materialize staged calibration bundle: {exc}",
            error_code="CALIBRATION_BUNDLE_UNREADABLE",
        ) from exc

    manifest_path = dest_dir / manifest_rel
    if manifest_rel not in extracted_paths:
        raise failure(
            f"Staged calibration bundle is missing manifest {manifest_rel!r}.",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    return manifest_path
