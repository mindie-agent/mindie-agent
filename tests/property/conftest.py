# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local pytest configuration for property-based invariant suites."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register property-suite custom markers without mutating pyproject.toml."""
    config.addinivalue_line(
        "markers",
        "pbt_pending_merge(track): Property test targeting an in-flight branch pending merge",
    )
