# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Package execution entry point for ``python -m mindie_profiler`` and ``mindie-profiler``."""

from __future__ import annotations

from .cli.main import (
    EXPLICIT_STREAM_COMMANDS,
    SUBCOMMANDS,
    main,
    run_embedded,
)

__all__ = [
    "EXPLICIT_STREAM_COMMANDS",
    "SUBCOMMANDS",
    "main",
    "run_embedded",
]

if __name__ == "__main__":
    raise SystemExit(main())
