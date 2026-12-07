# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layer-1 acyclic core substrate for MindIE-Agent.

Import public contracts explicitly from ``mindie_agent.core.api`` or from a
specific ``mindie_agent.core.<module>`` submodule to keep CLI cold startup
minimal and prevent eager loading of heavier submodules.
"""

from __future__ import annotations

from types import ModuleType

__all__: tuple[str, ...] = ()


def __getattr__(name: str) -> ModuleType:
    if name == "ascend_env":
        import mindie_agent.core.ascend_env as ascend_env

        return ascend_env
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
