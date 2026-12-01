# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check changed paths against the sealed per-wave L4 ledger."""

import argparse
import csv
import subprocess
from pathlib import Path

from check_data_sha256 import normalized, unique_paths


def git(*args):
    return subprocess.check_output(["git", *args]).decode().split("\0")[:-1]


def load_ledger(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    unique_paths(row["path"] for row in rows)
    return {row["path"]: row for row in rows}


def inspect(rows, phase, changes):
    failures = []
    for entry, path in zip(changes[::2], changes[1::2], strict=True):
        row = rows.get(normalized(path))
        if row is None or not (
            row["owner"] == phase or phase == "W1" and row["owner"].startswith("W1-")
        ):
            failures.append(f"{entry} {path} ({row['owner'] if row else 'unassigned'})")
        elif (
            (entry == "D") != (row["action"] == "DELETE") or entry != "A" and row["action"] == "ADD"
        ):
            failures.append(f"{entry} {path} (expected {row['action']})")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--working-tree", action="store_true")
    args = parser.parse_args()
    rows = load_ledger(args.ownership)
    changes = git(
        "diff",
        "--name-status",
        "--no-renames",
        "-z",
        args.base,
        *([] if args.working_tree else [args.head]),
        "--",
    )
    if args.working_tree:
        for path in git("ls-files", "--others", "--exclude-standard", "-z"):
            changes.extend(("A", path))
    if not changes:
        parser.exit(1, "L4_OWNERSHIP_VERDICT=FAIL empty change set\n")
    failures = inspect(rows, args.phase, changes)
    if failures:
        parser.exit(1, "L4_OWNERSHIP_VERDICT=FAIL\n" + "\n".join(failures) + "\n")
    print(f"L4_OWNERSHIP_VERDICT=PASS {len(changes) // 2} paths")


if __name__ == "__main__":
    main()
