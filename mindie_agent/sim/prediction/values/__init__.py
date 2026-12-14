# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed SSA tensor value lineage, def-use tracking and value rewriting.

[Role] Own typed value representations, producer/consumer uses, and SSA value
  rewrites natively on ``LogicalOpNode``.
[Invariants] Exact producer-consumer edge conservation across rewrites.
[Timeouts & Locks] Pure in-memory analysis; no locks.
[Side-Effect Policy] Pure functional transforms.
"""
from __future__ import annotations

from mindie_agent.sim.prediction.values.rewrite import (
    set_input_ports_logical as set_input_ports_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    LoweringValue as LoweringValue,
)
from mindie_agent.sim.prediction.values.typed import (
    index_selection_value_logical as index_selection_value_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    produced_values_logical as produced_values_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    project_consumer_input_views_logical as project_consumer_input_views_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    project_matmul_input_view_logical as project_matmul_input_view_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    rebind_op_precision_logical as rebind_op_precision_logical,
)
from mindie_agent.sim.prediction.values.typed import (
    typed_value as typed_value,
)
from mindie_agent.sim.prediction.values.uses import (
    consumer_index_logical as consumer_index_logical,
)
from mindie_agent.sim.prediction.values.uses import (
    consumer_value_uses_logical as consumer_value_uses_logical,
)
from mindie_agent.sim.prediction.values.uses import (
    producer_input_values_logical as producer_input_values_logical,
)

__all__ = (
    "LoweringValue",
    "consumer_index_logical",
    "consumer_value_uses_logical",
    "index_selection_value_logical",
    "produced_values_logical",
    "producer_input_values_logical",
    "project_consumer_input_views_logical",
    "project_matmul_input_view_logical",
    "rebind_op_precision_logical",
    "set_input_ports_logical",
    "typed_value",
)
