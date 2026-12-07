# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate portable profiler bundles and seal their on-disk artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info
from mindie_agent.contracts.errors import CodecError
from mindie_agent.core.io import atomic_write_text

HARVEST_INDEX_SCHEMA = "mindie-harvest-index/1"
QUARANTINED_DRIVER_VERSIONS = frozenset({"26.1.1", "V100R001C10SPC009B220"})
PIPE_UTILIZATION_COLUMNS = frozenset({
    "aic_mac_ratio", "aic_vec_ratio", "aic_total_cycles", "aiv_vec_ratio",
    "aiv_total_cycles", "aic_mte2_ratio", "aicore_time(us)",
})
SKIP_BUNDLE_DIRS = frozenset({"_scratch", "prechecks", "logs", "scripts", "__pycache__", "tmp", "raw", ".git"})
_METADATA = ("capture_meta.json", "suite_receipt.json", "metadata.json", "cases_summary.json")
_PRECHECKS = ("npu_smi_precheck.txt", "npu_smi_before.txt", "npu_smi_release_receipt.json")
_DURATION_COLUMNS = (
    "duration(us)", "duration (us)", "duration_us", "duration(ns)", "duration (ns)",
    "duration_ns", "duration", "mean_us", "median_us", "avg_us",
)
_KERNEL_COLUMNS = ("name", "kernel name", "op name", "kernel_name", "op_name", "type", "op type")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRACE_FREQ = re.compile(
    rb'"(?:AI Core Freq(?:\s+Die\s+\d+)?|AICORE_FREQ)"(?:'
    rb'[^{}]{0,512}"args"\s*:\s*\{[^{}]{0,256}"MHz"\s*:\s*"?(?P<counter>\d+(?:\.\d+)?)'
    rb'|\s*:\s*"(?P<value>\d+(?:\.\d+)?)\s*MHz")',
    re.I,
)
_SCAN_CHUNK_BYTES = 1024 * 1024
_TRACE_CONTEXT_BYTES = 4096
_MAX_SAMPLE_KERNELS = 12


@dataclass(frozen=True, slots=True)
class CsvVerificationResult:
    relative_path: str
    sha256: str
    size_bytes: int
    row_count: int
    nonzero_duration_rows: int
    total_duration_us: float
    sample_kernels: tuple[str, ...]
    has_pipe_utilization: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BundleVerificationResult:
    bundle_id: str
    relative_path: str
    status: Literal["verified", "rejected"]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    driver_version: str | None
    cann_version: str | None
    host: str | None
    model: str | None
    mode: str | None
    precheck_path: str | None
    pipe_utilization_present: bool
    aicore_freq_present: bool
    observed_aicore_freq_mhz: float | None
    sha256_verified: bool
    csv_files: tuple[CsvVerificationResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HarvestIndexReport:
    schema_version: str
    generated_at_utc: str
    root: str
    total_bundles: int
    verified_count: int
    rejected_count: int
    bundles: tuple[BundleVerificationResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(root: Path, *, skip_dirs: frozenset[str] = frozenset()) -> Iterator[Path]:
    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, dirs, files in os.walk(root, onerror=raise_walk_error):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and name not in skip_dirs)
        for name in sorted(files):
            path = Path(directory) / name
            if not name.startswith(".") and not path.is_symlink() and path.is_file():
                yield path


def write_bundle_sha256sums(bundle_dir: Path) -> Path:
    if not bundle_dir.is_dir():
        raise ValueError(f"bundle directory does not exist: {bundle_dir}")
    target = bundle_dir / "SHA256SUMS"
    files = sorted((path.relative_to(bundle_dir).as_posix(), path)
                   for path in _files(bundle_dir) if path.name != "SHA256SUMS")
    if any("\n" in name or "\r" in name or "\\" in name for name, _ in files):
        raise ValueError("bundle artifact names must be representable in SHA256SUMS")
    atomic_write_text(target, "".join(f"{sha256_file(path)}  {name}\n" for name, path in files))
    return target


def _number(value: Any) -> float | None:
    text = str(value).strip()
    if not _DECIMAL.fullmatch(text):
        return None
    result = float(text)
    return result if math.isfinite(result) else None


def _column(fields: Mapping[str, str], names: tuple[str, ...]) -> str | None:
    return next((fields[name] for name in names if name in fields), None)


def verify_kernel_csv(csv_path: Path, *, root: Path) -> CsvVerificationResult:
    name = csv_path.relative_to(root).as_posix()
    errors: list[str] = []
    rows, positive, total, size, digest = 0, 0, 0.0, 0, ""
    kernels: list[str] = []
    has_pmu = False
    try:
        size, digest = csv_path.stat().st_size, sha256_file(csv_path)
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = {column.strip().casefold(): column for column in (reader.fieldnames or ())}
            duration = _column(fields, _DURATION_COLUMNS)
            kernel = _column(fields, _KERNEL_COLUMNS)
            pmu = tuple(fields[key] for key in PIPE_UTILIZATION_COLUMNS & fields.keys())
            if size == 0:
                errors.append(f"{name}: empty CSV")
            elif duration is None or kernel is None:
                errors.append(f"{name}: missing duration or kernel name column")
            else:
                scale = 0.001 if "ns" in duration.casefold() else 1.0
                for row in reader:
                    rows += 1
                    value = _number(row.get(duration))
                    label = (row.get(kernel) or "").strip()
                    if label and label not in kernels and len(kernels) < _MAX_SAMPLE_KERNELS:
                        kernels.append(label)
                    if value is not None and value > 0 and label:
                        positive += 1
                        total += value * scale
                    if any(_number(row.get(column)) is not None for column in pmu):
                        has_pmu = True
                if rows == 0:
                    errors.append(f"{name}: no data rows")
                if positive == 0 or not math.isfinite(total) or total <= 0:
                    errors.append(f"{name}: no finite positive kernel durations")
                if not kernels:
                    errors.append(f"{name}: no kernel names")
    except TimeoutError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        errors.append(f"{name}: {exc}")
    return CsvVerificationResult(
        name, digest, size, rows, positive, total if math.isfinite(total) else 0.0,
        tuple(kernels), has_pmu, tuple(errors),
    )


def _portable_file(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"invalid bundle artifact path {value!r}")
    relative = Path(value)
    if relative.is_absolute() or relative.as_posix() != value or any(
        part == ".." or part.startswith(".") for part in relative.parts
    ):
        raise ValueError(f"invalid bundle artifact path {value!r}")
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"missing or non-regular bundle artifact {value!r}")
    return path


def _check_digest(path: Path, expected: Any, digests: dict[Path, str]) -> None:
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ValueError(f"invalid SHA-256 for {path.name}")
    if path not in digests:
        digests[path] = sha256_file(path)
    if digests[path] != expected.casefold():
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def _check_manifest(root: Path, digests: dict[Path, str]) -> set[Path]:
    listed: set[Path] = set()
    with _portable_file(root, "SHA256SUMS").open(encoding="utf-8") as stream:
        for line in stream:
            digest, separator, name = line.rstrip("\n").partition("  ")
            if not separator:
                raise ValueError("invalid SHA256SUMS line")
            path = _portable_file(root, name)
            if path in listed or path.name == "SHA256SUMS":
                raise ValueError(f"invalid repeated or self-referential checksum for {name}")
            _check_digest(path, digest, digests)
            listed.add(path)
    if not listed:
        raise ValueError("empty SHA256SUMS")
    return listed


def _metadata_entries(value: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for key, child in value.items():
            if key != "kernel_csvs":
                yield from _metadata_entries(child)
    elif isinstance(value, list):
        for child in value:
            yield from _metadata_entries(child)


def _metadata_checksums(
    metadata: Mapping[str, Any], root: Path, kernels: set[Path], digests: dict[Path, str],
) -> set[Path]:
    covered: set[Path] = set()

    def verify(value: Any, reference: Any) -> None:
        if reference is None:
            canonical = root / "kernel_details.csv"
            if canonical in kernels:
                path = canonical
            elif len(kernels) == 1:
                path = next(iter(kernels))
            else:
                raise ValueError("ambiguous kernel checksum target")
        else:
            path = _portable_file(root, reference)
        _check_digest(path, value, digests)
        covered.add(path)

    for entry in _metadata_entries(metadata):
        if "kernel_details_sha256" in entry:
            reference = _text(entry, "kernel_details_path", "kernel_details_csv")
            if reference is None and (root / "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv") in kernels:
                reference = "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
            verify(entry["kernel_details_sha256"], reference)
        if "sha256" in entry:
            verify(entry["sha256"], _text(entry, "relative_path", "path", "file", "filename"))
        if "kernel_csvs" in entry:
            records = entry["kernel_csvs"]
            if not isinstance(records, list):
                raise ValueError("kernel_csvs must be an array")
            for record in records:
                if not isinstance(record, Mapping):
                    raise ValueError("kernel_csvs entries must be objects")
                reference = _text(record, "relative_path", "path", "file", "filename")
                if reference is None:
                    raise ValueError("kernel_csvs entry has no relative path")
                _portable_file(root, reference)
                if "sha256" in record:
                    verify(record["sha256"], reference)
    return covered


def _text(entry: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _quarantined(value: str) -> bool:
    return any(re.search(rf"(?<![\d.]){re.escape(version)}(?![\d.])", value)
               for version in QUARANTINED_DRIVER_VERSIONS)


def trace_aicore_frequency_mhz(path: Path) -> float | None:
    """Read the first positive AI Core clock sample from a streamed trace."""
    with path.open("rb") as stream:
        overlap = b""
        while chunk := stream.read(_SCAN_CHUNK_BYTES):
            window = overlap + chunk
            for match in _TRACE_FREQ.finditer(window):
                raw = match["counter"] if match["counter"] is not None else match["value"]
                freq = float(raw)
                if math.isfinite(freq) and freq > 0:
                    return freq
            overlap = window[-_TRACE_CONTEXT_BYTES:]
    return None


def _precheck_evidence(
    path: Path, root: Path, digests: dict[Path, str],
) -> tuple[bool, str | None]:
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".json":
        data = json.loads(raw)
        if not isinstance(data, Mapping) or data.get("schema_version") != "mindie-npu-smi-release-receipt/1":
            raise ValueError("invalid npu-smi receipt schema")
        raw_name = data.get("raw_npu_smi_path")
        if raw_name is not None:
            _check_digest(_portable_file(root, raw_name), data.get("raw_npu_smi_sha256"), digests)
        targets, dies = data.get("target_phy_ids"), data.get("dies")
        idle = (
            data.get("phase") in ("precheck", "release") and data.get("all_idle") is True
            and data.get("healthy") is True and data.get("residual_pids") == []
            and isinstance(targets, list) and bool(targets) and isinstance(dies, list)
            and isinstance(data.get("raw_npu_smi_sha256"), str)
            and bool(_SHA256.fullmatch(data["raw_npu_smi_sha256"]))
            and all(isinstance(die, dict) and die.get("idle") is True
                    and die.get("blocking_pids") == [] for die in dies)
            and [die.get("phy_id") for die in dies] == targets
        )
        return idle, _text(data, "driver_version")
    version = None
    for line in raw.splitlines():
        if "npu-smi" in line.casefold():
            if _quarantined(line):
                quarantine = next(item for item in sorted(QUARANTINED_DRIVER_VERSIONS) if item in line)
                raise ValueError(f"quarantined npu-smi banner version {quarantine}")
            match = re.search(r"\bVersion:\s*([^\s|]+)", line, re.I)
            if match:
                version = match[1]
    valid = bool(parse_npu_smi_info(raw).devices
                 or re.search(r"\bNo running processes found in NPU\s+\d+\b", raw, re.I))
    return valid, version


def verify_bundle_dir(
    bundle_dir: Path, *, root: Path | None = None, require_precheck: bool = True,
    require_pipe_utilization: bool = False, require_aicore_freq: bool = False,
) -> BundleVerificationResult:
    base = bundle_dir.resolve()
    report_root = base if root is None else root.resolve()
    relative = base.relative_to(report_root).as_posix()
    errors: list[str] = []
    warnings: list[str] = []
    files: tuple[Path, ...] = ()
    metadata: list[Mapping[str, Any]] = []
    for name in _METADATA:
        if not os.path.lexists(base / name):
            continue
        try:
            data = json.loads(_portable_file(base, name).read_text(encoding="utf-8-sig"))
            if isinstance(data, Mapping):
                metadata.append(data)
            elif name == "cases_summary.json" and isinstance(data, list) and all(
                isinstance(item, Mapping) for item in data
            ):
                metadata.append({"cases": data})
            else:
                raise ValueError("expected metadata object")
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    try:
        files = tuple(sorted(_files(base, skip_dirs=SKIP_BUNDLE_DIRS)))
    except TimeoutError:
        raise
    except OSError as exc:
        errors.append(f"bundle files: {exc}")

    def field(*keys: str) -> str | None:
        return next((value for item in metadata if (value := _text(item, *keys)) is not None), None)

    driver = field("driver_version", "hdk_driver_version")
    for data in metadata:
        raw_status = _text(data, "status")
        if raw_status is not None and raw_status.casefold() in {"failed", "error", "partial"}:
            errors.append(f"incomplete capture status: {raw_status}")
        raw_error = _text(data, "error", "release_error")
        if raw_error is not None:
            errors.append(f"capture reported error: {raw_error}")
        for failed_key in ("failed_cells", "failed_cases"):
            failed_items = data.get(failed_key)
            if isinstance(failed_items, list) and failed_items:
                errors.append(f"capture has {len(failed_items)} entry(ies) in {failed_key}")
        skipped_items = data.get("skipped_cases")
        if isinstance(skipped_items, list):
            runtime_skips = [
                row for row in skipped_items
                if isinstance(row, Mapping) and "case_id" in row
            ]
            if runtime_skips:
                errors.append(f"capture skipped/failed {len(runtime_skips)} scheduled case(s)")
        timed_cases = data.get("timed_cases")
        if isinstance(timed_cases, int) and not isinstance(timed_cases, bool) and timed_cases <= 0:
            errors.append(f"capture recorded timed_cases={timed_cases}")
        for entry in _metadata_entries(data):
            for key in ("driver_version", "cann_version", "hdk_driver_version"):
                value = _text(entry, key)
                if value is not None and _quarantined(value):
                    errors.append(f"quarantined {key}: {value}")

    kernels = {path for path in files if path.suffix.casefold() == ".csv"
               and path.name.casefold().startswith(("kernel_details", "op_summary"))}
    csv_files = tuple(verify_kernel_csv(path, root=report_root) for path in sorted(kernels))
    if not csv_files:
        errors.append("missing kernel_details or op_summary CSV")
    for result in csv_files:
        errors.extend(result.errors)
    digests = {report_root / item.relative_path: item.sha256 for item in csv_files if item.sha256}
    checksum_error_count = len(errors)
    covered: set[Path] = set()
    has_manifest = os.path.lexists(base / "SHA256SUMS")
    if has_manifest:
        try:
            covered.update(_check_manifest(base, digests))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            errors.append(f"SHA256SUMS: {exc}")
    for data in metadata:
        try:
            covered.update(_metadata_checksums(data, base, kernels, digests))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            errors.append(f"metadata checksum: {exc}")
    # A standard flat export is often duplicated inside ASCEND_PROFILER_OUTPUT.
    if not has_manifest:
        for mirror in kernels - covered:
            top = base / mirror.name
            if (mirror.parent == base / "ASCEND_PROFILER_OUTPUT" and top in covered
                    and mirror in digests and digests[mirror] == digests[top]):
                covered.add(mirror)
    if kernels - covered:
        missing = ", ".join(path.relative_to(base).as_posix() for path in sorted(kernels - covered))
        if metadata or has_manifest:
            errors.append(f"missing SHA-256 coverage for {missing}")
        else:
            warnings.append(f"no recorded SHA-256 for {missing}")
    sha_verified = bool(kernels) and kernels <= covered and len(errors) == checksum_error_count

    precheck_path = None
    meta_freq = next((frequency for data in metadata for entry in _metadata_entries(data)
                 if (frequency := _number(entry.get("observed_aicore_freq_mhz"))) is not None and frequency > 0), None)
    references = [name for name in _PRECHECKS if os.path.lexists(base / name)]
    for data in metadata:
        references.extend(value for key in ("precheck_log", "npu_smi_log", "npu_smi_precheck",
                          "precheck_path", "precheck_file", "npu_smi_precheck_file", "release_receipt_path")
                          if (value := _text(data, key)) is not None)
    for name in dict.fromkeys(references):
        try:
            if not os.path.lexists(base / name) and name not in _PRECHECKS:
                anchors = (base.parent, report_root) if base != report_root else (base,)
                for anchor in dict.fromkeys(anchors):
                    if anchor.is_relative_to(report_root) and os.path.lexists(anchor / name):
                        path = _portable_file(anchor, name)
                        break
                else:
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise ValueError("precheck path escapes the bundle")
                    warnings.append(f"referenced precheck {name!r} is unavailable")
                    continue
            else:
                path = _portable_file(base, name)
            valid, observed_version = _precheck_evidence(path, path.parent, digests)
            if observed_version is not None:
                if _quarantined(observed_version):
                    errors.append(f"{name}: quarantined driver {observed_version}")
                if driver is None:
                    driver = observed_version
            if not valid and path.suffix == ".json":
                errors.append(f"{name}: npu-smi receipt does not attest idle healthy dies")
            if valid and precheck_path is None:
                precheck_path = path.relative_to(report_root).as_posix()
        except TimeoutError:
            raise
        except (OSError, ValueError, CodecError) as exc:
            errors.append(f"{name}: {exc}")
    if require_precheck and precheck_path is None:
        errors.append("missing valid npu-smi precheck evidence")

    pmu_present = any(item.has_pipe_utilization for item in csv_files)
    trace_freq: float | None = None
    for trace in (path for path in files if path.name == "trace_view.json"):
        try:
            observed_freq = trace_aicore_frequency_mhz(trace)
            if observed_freq is not None:
                trace_freq = observed_freq
                break
        except TimeoutError:
            raise
        except OSError as exc:
            errors.append(f"{trace.relative_to(base)}: {exc}")
    # Runtime AI Core frequency comes strictly from trace_view/msprof or runtime capture_meta (never idle npu-smi).
    freq = trace_freq if trace_freq is not None else meta_freq
    freq_present = freq is not None
    if require_pipe_utilization and not pmu_present:
        errors.append("missing PipeUtilization evidence")
    if require_aicore_freq and not freq_present:
        errors.append("missing AI Core frequency evidence")
    return BundleVerificationResult(
        field("capture_id", "bundle_id") or base.name, relative,
        "rejected" if errors else "verified", tuple(errors), tuple(warnings), driver,
        field("cann_version"), field("host", "target_host", "node"), field("model", "model_id"),
        field("mode", "execution_mode", "capture_mode"), precheck_path, pmu_present,
        freq_present, freq, sha_verified, csv_files,
    )


def _bundle_marker(path: Path) -> bool:
    return path.name in (*_METADATA, *_PRECHECKS, "SHA256SUMS") or (
        path.suffix.casefold() == ".csv" and path.name.casefold().startswith(("kernel_details", "op_summary"))
    )


def verify_bundles_root(
    root: str | Path, *, require_precheck: bool = True, require_pipe_utilization: bool = False,
    require_aicore_freq: bool = False, max_dirs: int = 4096,
) -> HarvestIndexReport:
    base = Path(root).resolve()
    if not base.is_dir() or max_dirs < 1:
        raise ValueError("verification requires an existing directory and positive max_dirs")
    candidates: list[Path] = []
    seen = 0

    def discover(path: Path, depth: int) -> None:
        nonlocal seen
        seen += 1
        if seen > max_dirs:
            raise ValueError(f"bundle discovery exceeded max_dirs={max_dirs}")
        children = sorted(path.iterdir())
        if any(_bundle_marker(child) and child.name not in _PRECHECKS and not child.is_dir()
               for child in children):
            candidates.append(path)
            return
        subdirectories = []
        for child in children:
            if (child.name.startswith(".") or child.name in SKIP_BUNDLE_DIRS
                    or child.is_symlink() or not child.is_dir()):
                continue
            if child.name == "ASCEND_PROFILER_OUTPUT" or re.fullmatch(r"rank\d+", child.name):
                if any(_bundle_marker(file) for file in _files(child, skip_dirs=SKIP_BUNDLE_DIRS)):
                    candidates.append(path)
                    return
            else:
                subdirectories.append(child)
        if depth < 2:
            for child in subdirectories:
                discover(child, depth + 1)


    discover(base, 0)
    if not candidates:
        candidates.append(base)
    bundles = tuple(verify_bundle_dir(
        path, root=base, require_precheck=require_precheck,
        require_pipe_utilization=require_pipe_utilization, require_aicore_freq=require_aicore_freq,
    ) for path in candidates)
    verified = sum(item.status == "verified" for item in bundles)
    return HarvestIndexReport(
        HARVEST_INDEX_SCHEMA, datetime.now(UTC).isoformat(), str(base), len(bundles),
        verified, len(bundles) - verified, bundles,
    )


def write_harvest_index(report: HarvestIndexReport, output_path: str | Path) -> Path:
    target = Path(output_path)
    atomic_write_text(target, json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return target


__all__ = [
    "HARVEST_INDEX_SCHEMA", "PIPE_UTILIZATION_COLUMNS", "QUARANTINED_DRIVER_VERSIONS",
    "SKIP_BUNDLE_DIRS", "BundleVerificationResult", "CsvVerificationResult", "HarvestIndexReport",
    "sha256_file", "trace_aicore_frequency_mhz", "verify_bundle_dir", "verify_bundles_root", "verify_kernel_csv",
    "write_bundle_sha256sums", "write_harvest_index",
]
