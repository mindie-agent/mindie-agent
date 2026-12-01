# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native KDA decode binding for the retained memory-base program.

[Role] Register the retained RecurrentKda program on the shared caller ABI.
[Invariants] Selection determines source work and ownership.
  Accepted-token input requires exact addresses or explicit valid-range assumptions.
[Timeouts & Locks] Pure metadata operations; no I/O or locks.
[Side-Effect Policy] Immutable operators and recipe mappings only.
"""
from typing import Literal

from mindie_agent.sim.prediction.operators.kda import family_kda_recurrent
from mindie_agent.sim.prediction.mechanism import PlannedRecipe
from mindie_agent.sim.prediction.operators.kda import kda_recurrent_membase
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
IMPLEMENTATION = kda_recurrent_membase.IMPLEMENTATION
SOURCE = kda_recurrent_membase.SOURCE
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        SOURCE["repository"],
        SOURCE["revision"],
        SOURCE["kernel"]["path"],
        SOURCE["kernel"]["sha256"],
    ),
    SourceRef(
        SOURCE["repository"],
        SOURCE["revision"],
        SOURCE["host"]["path"],
        SOURCE["host"]["sha256"],
    ),
    SourceRef(
        SOURCE["repository"],
        SOURCE["revision"],
        SOURCE["caller"]["path"],
        SOURCE["caller"]["sha256"],
    ),
)
CAPABILITIES = family_kda_recurrent.CAPABILITIES
validate = family_kda_recurrent.validate


def recipes():
    return {kda_recurrent_membase.RECIPE: PlannedRecipe(kda_recurrent_membase.build)}


def bind_decode_scans(*args, **kwargs):
    op = family_kda_recurrent.bind_decode_scans(*args, **kwargs)
    return kda_recurrent_membase.bind_source(op)
