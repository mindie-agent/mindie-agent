# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reject restricted SDK and unapproved native bytes in source and archives."""

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from check_data_sha256 import normalized, unique_paths

ROOT = Path(__file__).resolve().parents[2]
MAX_MEMBER_BYTES = 128 << 20
MAX_ARCHIVE_BYTES = 512 << 20
MAX_DEPTH = 5
MAX_MEMBERS = 50_000
SKIP = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", ".DS_Store"}
MACH = (
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)
NATIVE_SIGNATURES = (b"\x7fELF", b"MZ", b"!<arch>\n", *MACH)
ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
TAR_SIGNATURES = (b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")
OPAQUE_SIGNATURES = (b"7z\xbc\xaf\x27\x1c", b"Rar!\x1a\x07", b"\x28\xb5\x2f\xfd")
ARCHIVE_SUFFIXES = (
    ".whl",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.xz",
    ".txz",
    ".tar.bz2",
    ".tbz2",
)
OPAQUE_SUFFIXES = (".gz", ".xz", ".bz2", ".7z", ".rar", ".zst")


@dataclass
class Budget:
    remaining: int = MAX_ARCHIVE_BYTES

    def consume(self, size):
        if size < 0 or size > MAX_MEMBER_BYTES or size > self.remaining:
            raise ValueError("Archive member exceeds the bounded scan budget")
        self.remaining -= size


def file_paths(repo):
    if (repo / ".git").exists():
        raw = subprocess.check_output(
            ["git", "-C", repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        )
        return sorted(set(os.fsdecode(raw).split("\0")) - {""})
    return sorted(
        p.relative_to(repo).as_posix()
        for p in repo.rglob("*")
        if not set(p.relative_to(repo).parts) & SKIP and (p.is_file() or p.is_symlink())
    )


def check_names(names):
    if len(names) > MAX_MEMBERS:
        raise ValueError("Archive member count exceeds the bounded scan budget")
    unique_paths(names)
    for name in names:
        if set(PurePosixPath(name).parts) & {".git", ".."}:
            raise ValueError(f"Restricted archive path {name}")


def read_member(stream, size, budget):
    budget.consume(size)
    data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("Archive member length disagrees with its metadata")
    return data


class Firewall:
    def __init__(self, manifest):
        if manifest["schema"] != "mindie-cann-firewall/1":
            raise ValueError("Invalid CANN firewall manifest schema")
        rows = manifest["allowed_authored_native"]
        unique_paths(row["destination"] for row in rows)
        self.authored = {row["destination"]: row["sha256"] for row in rows}
        self.production = {
            path: self.authored[path] for path in manifest["artifact_native_allowlist"]
        }
        self.denied_hashes = set(manifest["denied_exact_sha256"])
        self.denied_basename = set(manifest["denied_basename"])
        self.denied_suffix = tuple(manifest["denied_suffix"])
        self.roots = tuple(self._restricted_roots(manifest["denied_source_roots"]))
        self.relative_roots = tuple(
            PurePosixPath(root.lstrip("/")) for root in manifest["denied_archive_roots"]
        )
        self.members = 0

    @staticmethod
    def _restricted_roots(entries):
        for entry in entries:
            if entry.startswith("$"):
                for value in os.environ.get(entry[1:], "").split(os.pathsep):
                    if value:
                        yield Path(value).resolve()
            else:
                yield Path(entry).expanduser().resolve()

    def check_realpath(self, path):
        real = path.resolve()
        if any(real.is_relative_to(root) for root in self.roots):
            raise ValueError(f"Restricted SDK source path {path}")
        if path.is_symlink():
            raise ValueError(f"Symbolic link in scan input {path}")

    def content(self, name, data, budget, depth, allowed):
        self.members += 1
        name = normalized(name)
        path = PurePosixPath(name.casefold())
        digest = hashlib.sha256(data).hexdigest()
        if (
            path.name in self.denied_basename
            or digest in self.denied_hashes
            or any(path.is_relative_to(root) for root in self.relative_roots)
        ):
            raise ValueError(f"Restricted CANN content at {name}")
        if allowed.get(name) == digest:
            return
        if (
            data.startswith(NATIVE_SIGNATURES)
            or path.name.endswith(self.denied_suffix)
            or re.search(r"\.so(?:\.\d+)+$", path.name)
        ):
            raise ValueError(f"Unapproved native content at {name}")
        if data.startswith(OPAQUE_SIGNATURES) or (
            path.name.endswith(OPAQUE_SUFFIXES) and not path.name.endswith(ARCHIVE_SUFFIXES)
        ):
            raise ValueError(f"Unsupported opaque archive at {name}")
        if self.archive_kind(path.name, data):
            self.scan_archive(name, data, budget, depth + 1, {})

    @staticmethod
    def archive_kind(name, data):
        if data.startswith(ZIP_SIGNATURES) or name.endswith((".zip", ".whl")):
            return "zip"
        if (
            data.startswith(TAR_SIGNATURES)
            or data[257:262] == b"ustar"
            or name.endswith(ARCHIVE_SUFFIXES)
        ):
            return "tar"
        return None

    def scan_archive(self, name, data, budget, depth, allowed, *, strip=False):
        if depth > MAX_DEPTH:
            raise ValueError(f"Archive nesting limit at {name}")
        if self.archive_kind(name, data) == "zip":
            self._zip(data, budget, depth, allowed)
        else:
            self._tar(data, budget, depth, allowed, strip=strip)

    def _zip(self, data, budget, depth, allowed):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            check_names([member.filename.rstrip("/") for member in members])
            for member in members:
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or member.flag_bits & 1:
                    raise ValueError(f"Unsupported ZIP member {member.filename}")
            for member in members:
                if not member.is_dir():
                    with archive.open(member) as stream:
                        raw = read_member(stream, member.file_size, budget)
                    self.content(member.filename, raw, budget, depth, allowed)

    def _tar(self, data, budget, depth, allowed, *, strip):
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            members = []
            size = 0
            for member in archive:
                size += member.size
                if (
                    len(members) >= MAX_MEMBERS
                    or size > budget.remaining
                    or member.size > MAX_MEMBER_BYTES
                ):
                    raise ValueError("TAR member exceeds the bounded scan budget")
                if not (member.isdir() or member.isfile()) or member.sparse:
                    raise ValueError(f"Unsupported TAR member {member.name}")
                name = member.name.removeprefix("./")
                if name == "." and member.isdir():
                    continue
                members.append((name, member))
            check_names([name for name, _ in members])
            files = [(name, member) for name, member in members if member.isfile()]
            if strip and (
                len({name.split("/")[0] for name, _ in files}) != 1
                or any("/" not in name for name, _ in files)
            ):
                raise ValueError("Expected one sdist root")
            for name, member in files:
                if strip:
                    name = name.split("/", 1)[1]
                with archive.extractfile(member) as stream:
                    raw = read_member(stream, member.size, budget)
                self.content(name, raw, budget, depth, allowed)

    def checkout(self, repo):
        paths = [
            name
            for name in file_paths(repo)
            if (repo / name).exists() or (repo / name).is_symlink()
        ]
        check_names(paths)
        for name in paths:
            path = repo / name
            self.check_realpath(path)
            budget = Budget()
            with path.open("rb") as stream:
                raw = read_member(stream, path.stat().st_size, budget)
            self.content(name, raw, budget, 0, self.authored)
        for path, digest in self.production.items():
            if hashlib.sha256((repo / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Authored native digest mismatch at {path}")

    def artifact(self, path, allowed, *, strip=False):
        self.check_realpath(path)
        budget = Budget()
        with path.open("rb") as stream:
            data = read_member(stream, path.stat().st_size, budget)
        if self.archive_kind(path.name, data):
            self.scan_archive(path.name, data, budget, 1, allowed, strip=strip)
        else:
            self.content(path.name, data, budget, 0, allowed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "scripts/ci/cann_license_firewall.json"
    )
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--sdist", type=Path)
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--transfer", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        gate = Firewall(json.loads(args.manifest.read_bytes()))
        gate.checkout(args.repo)
        if args.wheel:
            gate.artifact(args.wheel, gate.production)
        if args.sdist:
            gate.artifact(args.sdist, gate.production, strip=True)
        if args.wheelhouse:
            for path in args.wheelhouse.iterdir():
                gate.artifact(path, gate.production if path == args.wheel else {})
        for path in args.transfer:
            gate.artifact(path, gate.production)
    except (OSError, KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"CANN_FIREWALL_VERDICT=FAIL {exc}\n")
    print(
        f"CANN_FIREWALL_VERDICT=PASS 0 restricted headers/binaries across {gate.members} scanned files"
    )


if __name__ == "__main__":
    main()
