# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility facade for structural model and iteration lowering.

[Role] Assemble body, iteration, and homogeneous layer lowering methods.
[Invariants] The original module remains the lookup point for existing exports and overrides.
[Timeouts & Locks] Imports and construction require no devices or locks.
[Side-Effect Policy] Declares the frontend and initializes per-instance state.
"""
from __future__ import annotations

from mindie_agent.sim.prediction.feedforward import FFN_BUILDERS, RoutingPolicy
from mindie_agent.sim.prediction.frontend.body import _FrontendBody
from mindie_agent.sim.prediction.frontend.body_spec import (
    RESIDUAL_BUILDERS,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    _FrontendIteration,
)
from mindie_agent.sim.prediction.frontend.repeat import (
    _FrontendRepeat,
)
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.operators.attention.attention import (
    ATTENTION_BUILDERS,
    AttentionPolicy,
)


class Frontend(_FrontendBody, _FrontendIteration, _FrontendRepeat):
    def __init__(self, *, attention=None, ffn=None, residuals=None, graph=None,
                 attention_policy=None, routing=None, features=None,
                 resource_fusion=True):
        self.features = features
        self.resource_fusion = bool(resource_fusion)
        self.attention = {**ATTENTION_BUILDERS, **(attention or {})}
        self.ffn = {**FFN_BUILDERS, **(ffn or {})}
        self.residuals = {**RESIDUAL_BUILDERS, **(residuals or {})}
        self.graph = graph or GraphPolicy()
        self.attention_policy = attention_policy or AttentionPolicy()
        self.routing = routing or RoutingPolicy()
        self._prev_work_ops: tuple | None = None
        self._prev_arch_state: tuple | None = None
        self._prev_call_env: tuple | None = None
        self._prev_homo_env: tuple | None = None
