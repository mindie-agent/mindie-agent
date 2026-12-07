# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Simulated-trace guard preventing non-silicon CAModel outputs from contaminating calibration."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def declares_simulated_trace(document: Mapping[str, Any]) -> bool:
    """Return True when metadata marks a capture as simulated/non-silicon."""
    return (
        document.get("simulated") is True
        or document.get("clock_domain") == "camodel_simulated"
        or document.get("source_class") == "simulated"
        or document.get("qualification") == "research_only"
    )


__all__ = ["declares_simulated_trace"]
