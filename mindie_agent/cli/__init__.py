# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lightweight lazy CLI package entrypoint for `mindie-agent`.

[Role] Export `main` for `[project.scripts]` (`mindie-agent = "mindie_agent.cli:main"`) without
importing any heavy modules at package import time.
[Invariants]
- Resolves the CLI dispatcher when the package callable is invoked.
- Zero torch/torch_npu/SQLite/json/argparse/network imports on `--version`/`--help`.
[Timeouts & Locks] None.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    from mindie_agent.cli.main import main as dispatch

    return dispatch(argv)


__all__ = ("main",)
