# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Route a typed invocation through the product's process and offload owners."""

from __future__ import annotations

import sys

from .api import IntegrationBudget, IntegrationOutcome, IntegrationRequest, IntegrationTarget


def run_typed(
    request: IntegrationRequest, target: IntegrationTarget, budget: IntegrationBudget
) -> IntegrationOutcome:
    from mindie_agent.core.outcome import TimeoutBudgetError
    from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
    from mindie_agent.offload.executor import execute_offloaded, execute_with_auto_lease
    from mindie_agent.offload.router import route_workload

    if budget.deadline.is_expired():
        raise TimeoutBudgetError("Integration deadline expired before dispatch")
    module_argv = ("-m", f"mindie_agent.{request.engine}", *request.argv)
    policy = OffloadPolicy(
        tier=WorkloadTier[target.tier],
        command_domain=request.engine,
        command_name=request.argv[0] if request.argv else "help",
        target=target.host,
        force_local=target.host == "local",
        work_units=request.work_units,
        outer_timeout_s=budget.deadline.remaining_s(),
        max_return_bytes=budget.max_output_bytes,
        requires_npu_lease=target.tier == "T3",
        requires_zero_raw_pull=target.tier == "T2" and request.engine == "profiler",
    )
    if target.tier == "T3":
        receipt = execute_with_auto_lease(policy, ("python3", *module_argv), env_overrides=target.env)
    else:
        decision = route_workload(policy)
        interpreter = sys.executable if decision.location == "local" else "python3"
        receipt = execute_offloaded(
            policy, decision, (interpreter, *module_argv), env_overrides=target.env
        )
    return IntegrationOutcome(
        receipt.outcome,
        receipt.exit_code,
        receipt.parsed_json,
        receipt.stderr_tail,
        receipt.error_code,
        receipt.error_message,
    )
