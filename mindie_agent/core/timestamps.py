# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared timestamp parsing with explicit degradation for unverified timestamps."""

from datetime import datetime, tzinfo

from mindie_agent.core.observability import record_degraded


def parse_iso_epoch_or_warn(
    text: str, *, component: str, naive_timezone: tzinfo | None = None,
) -> float | None:
    """Convert ISO-8601 to epoch seconds, reporting invalid or unrepresentable input."""
    try:
        stamp = datetime.fromisoformat(text)
        if stamp.tzinfo is None and naive_timezone is not None:
            stamp = stamp.replace(tzinfo=naive_timezone)
        return stamp.timestamp()
    except TimeoutError:
        raise
    except (OSError, OverflowError, ValueError) as exc:
        record_degraded("timestamp_invalid", type(exc).__name__, component=component)
        return None
