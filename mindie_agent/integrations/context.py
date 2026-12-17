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
    from mindie_agent.sim.resolve.stack_rules import DEFAULT_STACK_ID
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack_contracts import LaunchConfigIngress
    from mindie_agent.sim.spec.launch import from_launch
    from mindie_agent.sim.spec.overrides import is_set, resolve_or

    spec, _ = from_launch(source)
    par = spec.parallel
    parallel = ParallelSpec(
        tp=resolve_or(par.tp, 1),
        dp=resolve_or(par.dp, 1),
        pp=resolve_or(par.pp, 1),
        ep=resolve_or(par.ep, 1),
        pcp=resolve_or(par.pcp, 1),
        dcp=resolve_or(par.dcp, 1),
    )
    limits: list[tuple[str, int]] = []
    if is_set(spec.workload.max_model_len):
        limits.append(("max_model_len", spec.workload.max_model_len))
    if is_set(spec.workload.max_num_seqs):
        limits.append(("max_num_seqs", spec.workload.max_num_seqs))
    if is_set(spec.workload.max_num_batched_tokens):
        limits.append(("max_num_batched_tokens", spec.workload.max_num_batched_tokens))
    env_pairs: list[tuple[str, str]] = []
    if is_set(spec.env.hccl_op_expansion_mode):
        env_pairs.append(("HCCL_OP_EXPANSION_MODE", spec.env.hccl_op_expansion_mode))
    if is_set(spec.env.task_queue_level):
        env_pairs.append(("TASK_QUEUE_ENABLE", str(spec.env.task_queue_level)))
    label = str(source) if isinstance(source, Path) else "inline_launch_script"
    stack_id = spec.env.stack if is_set(spec.env.stack) else DEFAULT_STACK_ID
    return LaunchConfigIngress(
        stack_id=stack_id,
        source_label=label,
        model_ref=spec.model,
        checkpoint_hint=spec.model,
        parallel=parallel,
        runtime_limits=tuple(limits),
        raw_stack_flags=(("env_vars", tuple(env_pairs)),),
    )


def default_hccl_expansion_mode(soc_arch: str) -> str:
    """Read the architecture default from the serving stack's collective policy."""
    from mindie_agent.sim.resolve.stack_rules import (
        DEFAULT_STACK_ID,
        DEFAULT_STACK_PIN,
        resolve_stack_profile,
    )
    from mindie_agent.sim.schema.common import ModelingError

    profile = resolve_stack_profile(DEFAULT_STACK_ID, DEFAULT_STACK_PIN)
    key = soc_arch.strip().upper()
    modes: dict[str, str] = {str(k): str(v) for k, v in profile.default_hccl_mode_by_arch}
    if key not in modes:
        raise ModelingError(f"hccl_expansion_mode_unavailable:{DEFAULT_STACK_ID}:{soc_arch}")
    return modes[key]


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
