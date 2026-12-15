# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Placement and launch ingress shared by the product surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from .api import IntegrationTarget


def parse_launch_script(source: str | Path) -> Any:
    """Decode launch flags and environment assignments for product callers."""
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.stack_contracts import STACK_HOOKS, RuntimeStackAdapter

    hooks = STACK_HOOKS.get()
    adapter = hooks.get_adapter(hooks.default_stack_id)
    if not isinstance(adapter, RuntimeStackAdapter) or not (codec := adapter.launch_codec).present:
        raise ModelingError(f"launch_codec_unavailable:{hooks.default_stack_id}")
    return codec.value.parse_launch_config(source)


def default_hccl_expansion_mode(soc_arch: str) -> str:
    """Read the architecture default from the serving stack's collective policy."""
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.stack_contracts import STACK_HOOKS

    hooks = STACK_HOOKS.get()
    policy = hooks.runtime_policy(hooks.default_stack_id)
    if not policy.collective_policy.present:
        raise ModelingError(f"collective_policy_unavailable:{hooks.default_stack_id}")
    resolved = policy.collective_policy.value(soc_arch)
    if not resolved.present or "process_env_mode" not in resolved.value:
        raise ModelingError(f"hccl_expansion_mode_unavailable:{hooks.default_stack_id}:{soc_arch}")
    return str(resolved.value["process_env_mode"])


def placement_target(
    host: str, *, force_local: bool, tier: Literal["T0", "T1", "T2", "T3"]
) -> IntegrationTarget:
    from mindie_agent.core.cli_kit import InputPayloadError
    from mindie_agent.core.task_target import resolve_task_target

    if not host.strip() or (force_local and host not in {"auto", "local"}):
        raise InputPayloadError(
            "Pass one nonempty placement target or --force-local", error_code="INVALID_ARGUMENTS"
        )
    if tier != "T0":
        host = resolve_task_target(host, force_local=force_local) or host
    return IntegrationTarget(host="local" if force_local else host.strip(), tier=tier)


def guard_resource_write(path: str | Path) -> Path:
    """Resolve checkout and installed paths before allowing writes to engine resources."""
    from mindie_agent.core.cli_kit import InputPayloadError

    destination = Path(path).expanduser().resolve()
    package = Path(__file__).resolve().parents[1]
    for relative in (
        "sim/_data", "sim/data", "sim/model_configs", "sim/backends/profiles",
        "profiler/_data", "profiler/data", "profiler/knowledge",
    ):
        resource_parts = (package.name, *Path(relative).parts)
        if any(
            parent.parts[-len(resource_parts) :] == resource_parts
            for parent in (destination, *destination.parents)
        ):
            raise InputPayloadError(
                f"Packaged resources are read-only: {destination}",
                error_code="READ_ONLY_RESOURCE",
                remediation="Choose a user-space output directory.",
            )
    return destination
