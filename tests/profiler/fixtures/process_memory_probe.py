# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise OS peak accounting across a real parent/exec boundary."""
import json
import os
import subprocess
import sys
from pathlib import Path

from mindie_agent.profiler.memory.process_memory import peak_rss_bytes


def committed_memory(mebibytes):
    value = bytearray(mebibytes * 1024 ** 2)
    value[::4096] = b"x" * (len(value) // 4096)
    return value


if __name__ == "__main__":
    if sys.argv[1] == "parent":
        retained = committed_memory(96)
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        child = subprocess.run(
            [sys.executable, str(Path(__file__)), "child"], capture_output=True,
            text=True, timeout=10, check=True, **flags)
        print(json.dumps(dict(parent_peak=peak_rss_bytes(), child=json.loads(child.stdout))))
    else:
        initial = peak_rss_bytes()
        retained = committed_memory(16)
        allocated = peak_rss_bytes()
        del retained
        print(json.dumps(dict(initial=initial, allocated=allocated,
                              released=peak_rss_bytes())))
