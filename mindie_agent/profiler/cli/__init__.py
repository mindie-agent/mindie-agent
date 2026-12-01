# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Profiler CLI entry point with a lazy simulator export."""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

from . import main

if TYPE_CHECKING:
    from ..sim_export.sim_bridge import export_sim_case

__all__ = ["export_sim_case", "main"]


class _CallableMainModule(ModuleType):
    def __call__(self, *args, **kwargs) -> int:
        return self.main(*args, **kwargs)


# Preserve ``from .cli import main; main(...)`` and dotted submodule access.
main.__class__ = _CallableMainModule


def __getattr__(name: str):
    """PEP 562 lazy export so importing the CLI never imports ``mindie_sim``."""
    if name != "export_sim_case":
        raise AttributeError(name)
    from ..sim_export.sim_bridge import export_sim_case

    globals()[name] = export_sim_case
    return export_sim_case
