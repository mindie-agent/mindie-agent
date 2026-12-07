# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Translate solver and case launch facts through the runtime stack codecs."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from functools import partial
from typing import TypeAlias, TypeGuard

from mindie_agent.contracts.ir.capability import (
    CapabilityGap,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.types import DeploymentRole
from mindie_agent.sim.compose.bindings import _CaseValue
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.stack_protocol import SealedDeploymentDecoder, ServingStackAdapter
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack import STACK_HOOKS, LaunchConfigIngress, RuntimeStackAdapter
from mindie_agent.sim.solve import qualify_launch_binding

from .workflow_catalog import normalize_hardware_probe, require_hardware

DEFAULT_SERVING_STACK = STACK_HOOKS.get().default_stack_id
LAUNCH_CONFIG_SCHEMA = "mindie-sim.launch-config/1"
_AXES = ("tp", "dp", "ep", "pp", "dcp", "pcp")
_ROLE_LABELS = {"pd_prefill": "prefill", "pd_decode": "decode", "colocated": "colocated"}
_SCRIPT_LABELS = {
    "launch_prefill.sh": "prefill", "launch_decode.sh": "decode",
    "launch_proxy.sh": "proxy", "launch_colocated.sh": "colocated",
}
_LaunchValue: TypeAlias = _CaseValue | PhysicalKernelPlan | Iterable[ResolvedDeploymentBinding | _CaseValue]
_LaunchFacts: TypeAlias = Mapping[str, _LaunchValue]
_ServingAdapter: TypeAlias = ServingStackAdapter[LaunchConfigIngress]


class StackAdapterUnshipped(ModelingError):
    def __init__(self, stack: str) -> None:
        self.gap = CapabilityGap(
            gap_id=f"serving-stack:{stack}", code="STACK_ADAPTER_UNSHIPPED", gap_scope="framework_shipping",
            stack_id=stack, stack_revision="", feature_or_knob="serving_stack_adapter",
            reason=f"No shipped adapter supports the requested operation for {stack!r}",
            remediation="Select a stack with a registered adapter for this operation.",
        )
        super().__init__(f"{self.gap.code}:{stack}")


def _registered_stack(stack: str) -> RuntimeStackAdapter | _ServingAdapter:
    try:
        return STACK_HOOKS.get().get_adapter(stack)
    except ModelingError as exc:
        if str(exc).partition(":")[0] not in {"stack_not_registered", "requested_stack_invalid"}:
            raise
        raise StackAdapterUnshipped(stack) from exc


def require_simulation_stack(stack: str, *, serving: bool = False) -> str:
    adapter = _registered_stack(stack)
    if not isinstance(adapter, RuntimeStackAdapter) or (serving and not isinstance(adapter, ServingStackAdapter)):
        raise StackAdapterUnshipped(stack)
    return adapter.capabilities().stack_id


def _serving_stack(stack: str) -> _ServingAdapter:
    adapter = _registered_stack(stack)
    if not isinstance(adapter, ServingStackAdapter):
        raise StackAdapterUnshipped(stack)
    return adapter


def _launch_fields(value: _LaunchValue) -> Mapping[str, _CaseValue]:
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"workflow_launch_expected_mapping:{type(value).__name__}")


def _parallel_degree(value: _CaseValue) -> int:
    if isinstance(value, (int, float, str, bytes, bytearray)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _extract_launch_facts(plan_or_solution: _LaunchFacts) -> dict[str, _LaunchValue]:
    facts = dict(plan_or_solution)
    rec = _launch_fields(facts.get("recommended_deployment") or {})
    best = rec.get("best_configuration") or rec.get("best_colocated") or rec.get("best_pd")
    if best:
        facts.update(_launch_fields(best))

    model = facts.get("model")
    if "machine" in facts and isinstance(model, Mapping):
        runtime = _launch_fields(facts.get("runtime") or {})
        par = _launch_fields(runtime.get("parallel") or {})
        machine_sku = _launch_fields(facts["machine"]).get("sku")
        facts = {
            "model_name": model.get("name") or "model",
            "sku": machine_sku or facts.get("sku"),
            "hardware_sku": facts.get("hardware_sku"),
            "hardware": facts.get("hardware"),
            "tp": _parallel_degree(par.get("tp") or 1),
            "dp": _parallel_degree(par.get("dp") or 1),
            "ep": _parallel_degree(par.get("ep") or 1),
            "pp": _parallel_degree(par.get("pp") or 1),
            "dcp": _parallel_degree(par.get("cp", par.get("dcp", 1))),
            "pcp": _parallel_degree(par.get("pcp") or 1),
            "deployment_mode": facts.get("deployment_mode") or "colocated",
        }

    nested_par = _launch_fields(facts.get("parallel") or {})
    for axis in _AXES:
        value = nested_par.get("cp", nested_par.get(axis)) if axis == "dcp" else nested_par.get(axis)
        if value is not None:
            facts.setdefault(axis, _parallel_degree(value))

    declared_sku = facts.get("sku") or facts.get("hardware_sku") or facts.get("hardware")
    if not isinstance(declared_sku, str) or not declared_sku.strip():
        raise ModelingError("workflow_launch_sku_required")
    sku_val = declared_sku.strip()
    facts["sku"] = sku_val
    hw = normalize_hardware_probe(sku_val)
    if hw["supported"]:
        facts["sku"] = hw["sku"]
        facts["hardware"] = hw["sku"]
        facts["hardware_sku"] = hw["sku"]
    else:
        if not facts.get("hardware"):
            facts["hardware"] = sku_val
        if not facts.get("hardware_sku"):
            facts["hardware_sku"] = sku_val
    model_field = facts.get("model")
    if not facts.get("model_name"):
        facts["model_name"] = (
            str(model_field.get("name") or "model")
            if isinstance(model_field, Mapping)
            else str(model_field or "model")
        )
    return facts


def _role_facts(facts: _LaunchFacts, role: DeploymentRole) -> dict[str, _LaunchValue]:
    label = _ROLE_LABELS[role]
    parallel = _launch_fields(facts.get(f"{label}_parallel") or {})
    result = {**facts, **parallel}
    if "cp" in parallel:
        result["dcp"] = parallel["cp"]
    if facts.get(f"{label}_sku"):
        result["sku"] = facts[f"{label}_sku"]
    return result


def _role_binding(binding: Mapping[str, _CaseValue], role: DeploymentRole) -> dict[str, _CaseValue]:
    label = _ROLE_LABELS[role]
    role_keys = _ROLE_LABELS.keys() | set(_ROLE_LABELS.values())
    return {
        **{key: value for key, value in binding.items() if key not in role_keys},
        **_launch_fields(binding.get(label) or binding.get(role) or {}),
    }


def _launch_runtime_binding(
    facts: _LaunchFacts, runtime_binding: Mapping[str, _CaseValue] | None, role: DeploymentRole,
) -> dict[str, _CaseValue]:
    return {
        **_role_binding(_launch_fields(facts.get("runtime_binding") or {}), role),
        **_launch_fields(facts.get(f"{_ROLE_LABELS[role]}_runtime_binding") or {}),
        **_role_binding(runtime_binding or {}, role),
    }


def resolve_launch_binding(
    stack: str, facts: _LaunchFacts, role: DeploymentRole, *, first_rank: int = 0,
    runtime_binding: Mapping[str, _CaseValue] | None = None, policy: EngineFeatureEssenceIR | None = None,
    available_abi_symbols: frozenset[str] = frozenset(), intent: str = "emit_launch",
) -> ResolvedDeploymentBinding:
    adapter = _serving_stack(stack)
    role_facts = _role_facts(facts, role)
    runtime = _launch_runtime_binding(facts, runtime_binding, role)
    sku = role_facts["sku"]
    if not isinstance(sku, str):
        raise TypeError(f"workflow_launch_sku_invalid:{sku!r}")
    hw = require_hardware(sku, "render_stack_launch_config")
    arch = hw["arch"]
    if not isinstance(arch, str):
        raise ModelingError("workflow_launch_arch_required")
    return qualify_launch_binding(
        adapter, role_facts, role, arch=arch, first_rank=first_rank, runtime=runtime,
        policy=policy, available_abi_symbols=available_abi_symbols, intent=intent,
    )


def audit_stack_launch(
    script: str, candidate: Mapping[str, _CaseValue], *, stack: str,
) -> Mapping[str, JsonValue]:
    audit = STACK_HOOKS.get().inspect_vendor_launch(script, Slot.of(stack))
    if audit.present:
        return audit.value
    adapter = _registered_stack(stack)
    if not isinstance(adapter, RuntimeStackAdapter) or not (codec := adapter.launch_codec).present:
        raise StackAdapterUnshipped(stack)
    ingress = codec.value.parse_launch_config(script)
    # Preserve the Python candidate mapping accepted by the registered codec.
    audit_candidate: partial[Mapping[str, JsonValue]] = partial(codec.value.audit_launch_config)
    return audit_candidate(ingress, candidate, candidate)


def _is_mutable_launch_record(value: _CaseValue) -> TypeGuard[MutableMapping[str, _CaseValue]]:
    return isinstance(value, MutableMapping)


def _launch_record_field(
    record: Mapping[str, _CaseValue], key: str,
) -> MutableMapping[str, _CaseValue]:
    value = record[key]
    if not _is_mutable_launch_record(value):
        raise TypeError(f"workflow_launch_expected_mutable_record:{key}")
    return value


def apply_launch_runtime_constraints(case: Mapping[str, _CaseValue], ingress: LaunchConfigIngress) -> None:
    """Carry the launch's allocator cap and prefix cache policy across report Cases."""
    runtime = _launch_record_field(case, "runtime")
    runtime_details = _launch_fields(runtime["metadata"])
    origins = dict(ingress.field_origins)
    spine = _launch_fields(runtime_details["single_spine"])
    inputs = _launch_fields(spine["contract_inputs"])
    if "runtime_limits.gpu_memory_utilization" in origins:
        runtime["gpu_memory_utilization"] = dict(ingress.runtime_limits)["gpu_memory_utilization"]
        _launch_record_field(inputs, "field_origins")["gpu_memory_utilization"] = origins[
            "runtime_limits.gpu_memory_utilization"
        ]
    if "enable_prefix_caching" in origins:
        enabled = dict(ingress.raw_stack_flags)["enable_prefix_caching"]
        runtime["prefix_cache_mode"] = "shared" if enabled else "private"
        _launch_record_field(inputs, "requested_options")["enable_prefix_caching"] = enabled
        _launch_record_field(inputs, "field_origins")["enable_prefix_caching"] = origins["enable_prefix_caching"]


def report_launch_deployment_hint(ingress: LaunchConfigIngress) -> str | None:
    hint = ingress.deployment_mode_hint
    if hint.present:
        return hint.value
    if "single_process_launch" in dict(ingress.field_origins):
        return "colocated"
    return None


def _launch_roles(mode: str) -> tuple[DeploymentRole, ...]:
    if mode == "pd_disaggregated":
        return ("pd_prefill", "pd_decode")
    match mode:
        case "colocated" | "pd_prefill" | "pd_decode":
            return (mode,)
    raise KeyError(mode)


def _binding_rows(value: _LaunchValue) -> Iterable[_CaseValue | ResolvedDeploymentBinding]:
    if isinstance(value, Iterable):
        return value
    raise TypeError(f"workflow_launch_expected_binding_rows:{type(value).__name__}")


def render_stack_launch_config(
    plan_or_solution: _LaunchFacts, *, stack: str = DEFAULT_SERVING_STACK,
    runtime_binding: Mapping[str, _CaseValue] | None = None,
    deployment_bindings: tuple[ResolvedDeploymentBinding, ...] = (),
) -> dict[str, _CaseValue]:
    """Emit and independently verify the serving adapter's launch artifacts."""
    adapter = _serving_stack(stack)
    facts = _extract_launch_facts(plan_or_solution)
    mode = str(facts.get("deployment_mode") or "colocated")
    if not deployment_bindings:
        sealed = plan_or_solution.get("resolved_deployment_bindings")
        if sealed:
            if not isinstance(adapter, SealedDeploymentDecoder):
                raise StackAdapterUnshipped(stack)
            decode: partial[ResolvedDeploymentBinding] = partial(adapter.decode_deployment_binding)
            deployment_bindings = tuple(decode(row) for row in _binding_rows(sealed))
        elif bindings := plan_or_solution.get("deployment_bindings"):
            deployment_bindings = _bound_deployments(bindings)
    runtime_by_role: dict[str, dict[str, _CaseValue]] = {}
    if not deployment_bindings:
        resolved = []
        first_rank = 0
        for role in _launch_roles(mode):
            binding = resolve_launch_binding(stack, facts, role, first_rank=first_rank, runtime_binding=runtime_binding)
            if runtime := _launch_runtime_binding(facts, runtime_binding, role):
                runtime_by_role[role] = runtime
            resolved.append(binding)
            first_rank += len(binding.ordered_ranks)
        deployment_bindings = tuple(resolved)
    plan = plan_or_solution.get("serving_plan") or plan_or_solution
    options = {"runtime_by_role": runtime_by_role} if runtime_by_role else {}
    # Legacy solver results can carry resolved binding instances alongside the wire fields.
    emit: partial[dict[str, str]] = partial(adapter.emit_launch_bundle)
    verify: partial[Mapping[str, JsonValue]] = partial(adapter.verify_launch_bundle)
    scripts = emit(plan, deployment_bindings, **options)
    verification = verify(scripts, plan, deployment_bindings, **options)
    return {
        "schema": LAUNCH_CONFIG_SCHEMA, "stack": require_simulation_stack(stack, serving=True),
        "deployment_mode": mode, "script": next(iter(scripts.values())),
        "scripts": {_SCRIPT_LABELS.get(key, key): script for key, script in scripts.items()},
        "artifacts": scripts, "codec_verified": True, "runtime_binding_applied": bool(runtime_binding),
        "warnings": [], **verification,
    }


def _bound_deployments(value: _LaunchValue) -> tuple[ResolvedDeploymentBinding, ...]:
    bindings: list[ResolvedDeploymentBinding] = []
    for row in _binding_rows(value):
        if not isinstance(row, ResolvedDeploymentBinding):
            raise TypeError("workflow_launch_expected_resolved_deployment_bindings")
        bindings.append(row)
    return tuple(bindings)
