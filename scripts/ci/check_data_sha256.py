# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the exact runtime JSON inventory in source and distribution artifacts."""


import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOTS = ("mindie_agent/sim/", "mindie_agent/profiler/")
BASELINE_ASSET_COUNT = 79
_MISMATCH_PATH_RE = re.compile(r"(?:asset seal mismatch at|Delta base digest mismatch at)\s+(\S+)")


def normalized(path: str) -> str:
    logical = PurePosixPath(path)
    if (
        logical.is_absolute()
        or ".." in logical.parts
        or logical.as_posix() != path
        or "\\" in path
        or ":" in path
        or unicodedata.normalize("NFC", path) != path
    ):
        raise ValueError(f"Noncanonical path {path!r}")
    return path


def unique_paths(paths):
    seen = set()
    for path in paths:
        key = normalized(path).casefold()
        if key in seen:
            raise ValueError(f"Path collision at {path}")
        seen.add(key)


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def load_lock(baseline: Path, deltas: Path):
    base = json.loads(baseline.read_bytes())
    reviewed = json.loads(deltas.read_bytes())
    if base["schema"] != "mindie-l4-assets/1" or reviewed["schema"] != "mindie-l4-asset-deltas/1":
        raise ValueError("Unexpected L4 asset lock schema")
    rows = base["assets"]
    paths = [row["destination_path"] for row in rows]
    unique_paths(paths)
    if len(paths) != BASELINE_ASSET_COUNT or paths != sorted(paths, key=str.encode):
        raise ValueError(f"The baseline must contain {BASELINE_ASSET_COUNT} rows in UTF-8 path order")
    expected = {row["destination_path"]: (row["byte_length"], row["sha256"]) for row in rows}
    unique_paths(row["destination_path"] for row in reviewed["deltas"])
    for delta in reviewed["deltas"]:
        path = delta["destination_path"]
        if not all(delta[field] for field in ("reason", "approval", "expected_production_test")):
            raise ValueError(f"Missing delta approval evidence for {path}")
        if expected[path][1] != delta["old_sha256"]:
            raise ValueError(f"Delta base digest mismatch at {path}")
        expected[path] = delta["byte_length"], delta["new_sha256"]
    return expected, len(reviewed["deltas"])


def runtime_asset(path):
    return path.startswith(ASSET_ROOTS) and path.endswith(".json")


def verify(expected, names, read, label):
    names = list(names)
    unique_paths(names)
    paths = {path for path in names if runtime_asset(path)}
    if paths != expected.keys():
        raise ValueError(
            f"{label} asset paths missing={sorted(expected.keys() - paths)} extra={sorted(paths - expected.keys())}"
        )
    for path, identity in expected.items():
        data = read(path)
        if (len(data), hashlib.sha256(data).hexdigest()) != identity:
            raise ValueError(f"{label} asset seal mismatch at {path}")


def verify_sdist(expected, path):
    with tarfile.open(path) as archive:
        files = [member for member in archive.getmembers() if not member.isdir()]
        unique_paths(member.name for member in archive.getmembers())
        roots = {member.name.split("/")[0] for member in files}
        if len(roots) != 1 or any(
            not member.isfile() or "/" not in member.name for member in files
        ):
            raise ValueError("Source distribution requires regular files under one common root")
        members = {member.name.split("/", 1)[1]: member for member in files}
    verify(expected, members, lambda name: archive_bytes(path, members[name]), "sdist")


def archive_bytes(path, member):
    with tarfile.open(path) as archive:
        extracted = archive.extractfile(member)
        if extracted is None:
            raise ValueError(f"Unreadable sdist entry {member.name}")
        return extracted.read()


def _normalize_reseal_target(repo: Path, raw_target: str) -> str:
    candidate = Path(raw_target)
    if candidate.is_absolute():
        rel = candidate.resolve().relative_to(repo.resolve()).as_posix()
    else:
        rel = PurePosixPath(raw_target.replace("\\", "/")).as_posix()
        while rel.startswith("./"):
            rel = rel[2:]
    normalized(rel)
    if not runtime_asset(rel):
        raise ValueError(f"Reseal target must be a runtime JSON under {ASSET_ROOTS}: {rel}")
    return rel


def _head_commit(repo: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "0" * 40


def _reseal_abi_matrix_payload_sha256(repo: Path, asset_path: Path) -> tuple[str, str] | None:
    raw = json.loads(asset_path.read_bytes())
    if not (
        isinstance(raw, dict)
        and "payload_sha256" in raw
        and isinstance(raw.get("entries"), list)
    ):
        return None
    schema = raw.get("schema_version")
    import_root = repo if (repo / "mindie_agent/sim/schema/abi.py").is_file() else ROOT
    root_str = str(import_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from mindie_agent.sim.backends.abi_registry import _parse_entry
    from mindie_agent.sim.schema.abi import (
        ABI_CATALOG_SCHEMA,
        ABI_MATRIX_SCHEMA,
        AbiCatalogSnapshot,
    )
    from mindie_agent.sim.schema.json_wire import plain_json_object

    if schema not in {ABI_CATALOG_SCHEMA, ABI_MATRIX_SCHEMA}:
        return None
    entries = tuple(_parse_entry(item, versioned=(schema == ABI_MATRIX_SCHEMA)) for item in raw["entries"])
    snapshot = AbiCatalogSnapshot.create(
        device_arch=raw["device_arch"],
        sku_id=str(raw["sku_id"]),
        stack_or_cann_version=str(raw["stack_or_cann_version"]),
        entries=entries,
        schema_version=schema,
        payload_sha256="",
    )
    sealed = plain_json_object(snapshot.to_dict())
    # Preserve the published bytes when only object member order differs.
    if json.dumps(raw, sort_keys=True) != json.dumps(sealed, sort_keys=True):
        rendered = (json.dumps(sealed, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _write_bytes_atomic(asset_path, rendered)
    return snapshot.device_arch, snapshot.payload_sha256


def _sync_abi_schema_manifest(
    repo: Path, asset_file: Path, device_arch: str, payload_sha256: str
) -> str | None:
    manifest_path = asset_file.parent / "abi_schema_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_bytes())
    sealed = manifest.get("sealed_sha256") if isinstance(manifest, dict) else None
    if not isinstance(sealed, dict) or device_arch not in sealed:
        return None
    if sealed[device_arch] != payload_sha256:
        sealed[device_arch] = payload_sha256
        rendered = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _write_bytes_atomic(manifest_path, rendered)
    return manifest_path.relative_to(repo).as_posix()


def _upsert_or_prune_delta(
    *,
    repo: Path,
    rel: str,
    base_by_path: dict[str, dict],
    reviewed: dict,
    existing_by_path: dict[str, dict],
    head_sha: str,
    reason: str,
    approval: str | None,
    expected_test: str | None,
) -> None:
    if rel not in base_by_path:
        raise ValueError(f"Reseal target is missing from L4 baseline inventory: {rel}")
    asset_file = repo / rel
    if not asset_file.is_file():
        raise ValueError(f"Reseal target does not exist on disk: {rel}")
    data = asset_file.read_bytes()
    new_sha = hashlib.sha256(data).hexdigest()
    new_len = len(data)
    base_row = base_by_path[rel]

    if new_sha == base_row["sha256"] and new_len == base_row["byte_length"]:
        if rel in existing_by_path:
            reviewed["deltas"] = [row for row in reviewed["deltas"] if row["destination_path"] != rel]
            existing_by_path.pop(rel, None)
        return

    if rel in existing_by_path:
        entry = existing_by_path[rel]
        entry["old_sha256"] = base_row["sha256"]
        entry["new_sha256"] = new_sha
        entry["byte_length"] = new_len
        entry["source_commit"] = head_sha
        entry["source_sha256"] = new_sha
        entry["reason"] = reason
        if approval:
            entry["approval"] = approval
        if expected_test:
            entry["expected_production_test"] = expected_test
        return

    new_entry = {
        "destination_path": rel,
        "old_sha256": base_row["sha256"],
        "new_sha256": new_sha,
        "byte_length": new_len,
        "source_commit": head_sha,
        "source_sha256": new_sha,
        "reason": reason,
        "approval": approval or "Reviewed --reseal asset delta",
        "expected_production_test": expected_test or "tests/sim/hub/test_feature_and_abi_resolver.py",
    }
    reviewed["deltas"].append(new_entry)
    existing_by_path[rel] = new_entry


def apply_reseal(
    *,
    repo: Path,
    baseline: Path,
    deltas_path: Path,
    targets: list[str],
    reason: str,
    approval: str | None = None,
    expected_test: str | None = None,
) -> None:
    base = json.loads(baseline.read_bytes())
    reviewed = json.loads(deltas_path.read_bytes())
    if base.get("schema") != "mindie-l4-assets/1" or reviewed.get("schema") != "mindie-l4-asset-deltas/1":
        raise ValueError("Unexpected L4 asset lock schema")
    base_by_path = {row["destination_path"]: row for row in base["assets"]}
    existing_by_path = {row["destination_path"]: row for row in reviewed["deltas"]}
    head_sha = _head_commit(repo)
    norm_targets = [_normalize_reseal_target(repo, raw_target) for raw_target in targets]
    explicit_set = set(norm_targets)

    for rel in norm_targets:
        if rel not in base_by_path:
            raise ValueError(f"Reseal target is missing from L4 baseline inventory: {rel}")
        asset_file = repo / rel
        if not asset_file.is_file():
            raise ValueError(f"Reseal target does not exist on disk: {rel}")
        abi_resealed = _reseal_abi_matrix_payload_sha256(repo, asset_file)
        _upsert_or_prune_delta(
            repo=repo,
            rel=rel,
            base_by_path=base_by_path,
            reviewed=reviewed,
            existing_by_path=existing_by_path,
            head_sha=head_sha,
            reason=reason,
            approval=approval,
            expected_test=expected_test,
        )
        if abi_resealed is not None:
            device_arch, payload_sha256 = abi_resealed
            manifest_rel = _sync_abi_schema_manifest(repo, asset_file, device_arch, payload_sha256)
            if manifest_rel and manifest_rel in base_by_path and manifest_rel not in explicit_set:
                _upsert_or_prune_delta(
                    repo=repo,
                    rel=manifest_rel,
                    base_by_path=base_by_path,
                    reviewed=reviewed,
                    existing_by_path=existing_by_path,
                    head_sha=head_sha,
                    reason=f"{reason} (sync abi_schema_manifest {device_arch})",
                    approval=approval,
                    expected_test=expected_test,
                )

    reviewed["deltas"].sort(key=lambda row: row["destination_path"].encode("utf-8"))
    payload = (json.dumps(reviewed, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_bytes_atomic(deltas_path, payload)


def _format_fail_hint(exc: Exception) -> str:
    msg = str(exc)
    match = _MISMATCH_PATH_RE.search(msg)
    if match is None:
        return ""
    drifted = match.group(1)
    return (
        f'\nHINT: python3 scripts/ci/check_data_sha256.py --reseal {drifted} '
        f'--reason "<explain intentional change>"'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "scripts/ci/l4_asset_baseline.json")
    parser.add_argument("--deltas", type=Path, default=ROOT / "scripts/ci/l4_asset_deltas.json")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--sdist", type=Path)
    parser.add_argument(
        "--reseal",
        action="append",
        default=[],
        metavar="PATH",
        help="Reseal an intentionally updated asset (and ABI matrix payload_sha256 if applicable) in deltas.",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default=None,
        help="Required non-empty justification recorded in l4_asset_deltas.json when --reseal is used.",
    )
    parser.add_argument("--approval", type=str, default=None, help="Optional approval reference for new delta.")
    parser.add_argument(
        "--expected-production-test",
        type=str,
        default=None,
        help="Optional production test reference for new delta.",
    )
    options = parser.parse_args()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mindie_agent.sim.backends.abi_registry import load_abi_snapshots
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.schema.common import ModelingError

    if options.reseal and (not options.reason or not options.reason.strip()):
        parser.exit(
            2,
            "ASSET_SHA256_RESEAL_ERROR: --reseal requires a non-empty --reason \"<explain intentional change>\"\n",
        )
    try:
        if options.reseal:
            apply_reseal(
                repo=options.repo.resolve(),
                baseline=options.baseline,
                deltas_path=options.deltas,
                targets=options.reseal,
                reason=options.reason.strip(),
                approval=options.approval.strip() if options.approval and options.approval.strip() else None,
                expected_test=(
                    options.expected_production_test.strip()
                    if options.expected_production_test and options.expected_production_test.strip()
                    else None
                ),
            )
        expected, deltas = load_lock(options.baseline, options.deltas)
        names = (
            p.relative_to(options.repo).as_posix()
            for root in ASSET_ROOTS
            for p in (options.repo / root).rglob("*.json")
        )
        verify(expected, names, lambda name: (options.repo / name).read_bytes(), "checkout")
        load_abi_snapshots(Slot.of(options.repo / ASSET_ROOTS[0] / "_data" / "abi"))
        if options.wheel:
            with zipfile.ZipFile(options.wheel) as wheel:
                verify(
                    expected,
                    (m.filename for m in wheel.infolist() if not m.is_dir()),
                    wheel.read,
                    "wheel",
                )
        if options.sdist:
            verify_sdist(expected, options.sdist)
    except TimeoutError:
        raise
    except (ModelingError, OSError, KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        hint = _format_fail_hint(exc)
        parser.exit(1, f"ASSET_SHA256_VERDICT=FAIL {exc}{hint}\n")
    print(
        f"ASSET_SHA256_VERDICT=PASS {len(expected)}/{len(expected)} paths, {deltas} approved delta(s)"
    )


if __name__ == "__main__":
    main()
