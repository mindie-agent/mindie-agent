# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only structural graph projection from a sealed graph."""
from __future__ import annotations

from typing import TYPE_CHECKING

from mindie_agent.sim.schema.json_wire import plain_json_value, project_json

if TYPE_CHECKING:
    from mindie_agent.sim.schema.json_wire import JsonObject, PlainJsonValue


def project_structure(payload: JsonObject) -> dict[str, PlainJsonValue]:
    """Render the canonical graph with JSON-native containers."""
    projected = plain_json_value(project_json(payload))
    if not isinstance(projected, dict):
        raise TypeError("structure projection must be a JSON object")
    return dict(projected)
