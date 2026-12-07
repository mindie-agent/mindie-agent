# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A worker's high-water mark excludes its launcher's previous memory use."""
import json
import os
import subprocess
import sys
from pathlib import Path


def test_peak_rss_tracks_the_current_executable_and_survives_memory_release():
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (repo_root, env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fixtures") / "process_memory_probe.py"),
         "parent"], capture_output=True, text=True, timeout=20, check=True, env=env, **flags)
    report = json.loads(result.stdout)
    child = report["child"]
    assert child["initial"] < report["parent_peak"] - 64 * 1024 ** 2
    assert child["allocated"] >= child["initial"] + 8 * 1024 ** 2
    # Linux batches RSS accounting asynchronously; verify that freeing the
    # allocation retains its peak, without requiring byte-identical snapshots.
    assert child["released"] >= child["initial"] + 8 * 1024 ** 2
