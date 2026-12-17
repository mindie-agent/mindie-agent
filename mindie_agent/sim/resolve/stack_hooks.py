# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Built-in Ascend stack hooks.

[Role] Register runtime stack policies for source and installed entry points.
[Invariants] The bootstrap imports neither the graph producer nor the compiler.
[Timeouts & Locks] No remote calls or waits.
[Side-Effect Policy] Produce immutable values and leave caller-owned inputs untouched.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from mindie_agent.sim.ir.stack_protocol import ServingStackAdapter
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.stack_admission import WorkloadDomain, WorkUnitKind
from mindie_agent.sim.schema.stack_contracts import (
    CaptureBucketRule,
    LaunchConfigIngress,
    RuntimeStackAdapter,
    StackHooks,
    StackRuntimePolicy,
)

from . import modes
from .stack_rules import DEFAULT_STACK_ID, STACK_PROFILE_RULES, normalize_stack_id

_WIRE_CAPTURE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "NONE": "EAGER", "EAGER": "EAGER", "PIECEWISE": "PIECEWISE", "FULL": "FULL",
    "FULL_DECODE_ONLY": "DECODE_ONLY_GRAPH_CAPTURE",
    "DECODE_ONLY_GRAPH_CAPTURE": "DECODE_ONLY_GRAPH_CAPTURE",
    "FULL_AND_PIECEWISE": "FULL_AND_PIECEWISE",
})


_EMPTY_SOURCE_INDEX: Final[Mapping[str, SourceRef]] = MappingProxyType({})


_DYNAMIC_MOE_STACK_IDS: Final[frozenset[str]] = frozenset(
    p.stack_id for p in STACK_PROFILE_RULES.values()
    if p.allows_optional_fusions and modes.ModelDomain.LLM in p.supported_domains
)


def _normalize_wire_payload(payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    from mindie_agent.sim.schema.json_wire import normalize_json_object

    out = normalize_json_object(payload)
    if "graph_capture_mode" not in out:
        return out
    raw_mode = out["graph_capture_mode"]
    if isinstance(raw_mode, str):
        key = raw_mode.strip().upper()
        mapped_mode = _WIRE_CAPTURE_ALIASES.get(key)
        out["graph_capture_mode"] = mapped_mode if mapped_mode is not None else key
    return out


def _noop_recommend_config(
    model_or_key: ModelSpec | str, sku: str, arch: str, *,
    role: Slot[str] = EMPTY_SLOT, model: Slot[ModelSpec] = EMPTY_SLOT,
) -> JsonObject:
    del model_or_key, sku, arch, role, model
    return {}


_SHIPPING_STACK_POLICY: Final[StackRuntimePolicy] = StackRuntimePolicy(
    recommend_config=Slot.of(_noop_recommend_config),
    reject_dual_batch_overlap=True,
    quantized_kv_producer_overrides=True,
    profile_kv_pool_startup=True,
)


def _encode_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject: return dict(_normalize_wire_payload(payload))
def _hardware_backend(_hardware: Hardware) -> str: return "ascend"
def _runtime_policy(stack_id: str) -> StackRuntimePolicy: return _SHIPPING_STACK_POLICY if normalize_stack_id(stack_id) in _DYNAMIC_MOE_STACK_IDS else StackRuntimePolicy()
def _source_index() -> Mapping[str, SourceRef]: return _EMPTY_SOURCE_INDEX
def _supports_dynamic_moe_comm(stack_id: str) -> bool: return normalize_stack_id(stack_id) in _DYNAMIC_MOE_STACK_IDS


def _unsupported_legacy_adapter(stack_id: str) -> RuntimeStackAdapter | ServingStackAdapter[LaunchConfigIngress]:
    raise ModelingError(f"clean_slate_resolve_replaces_legacy_stack_adapter:{stack_id}")


def _unsupported_resolve_adapter(
    requested_stack: Slot[str | Path | Mapping[str, JsonValue]] = EMPTY_SLOT,
    workload_domain: WorkloadDomain = "llm", work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
    hardware_family: Slot[str] = EMPTY_SLOT,
) -> RuntimeStackAdapter:
    del requested_stack, workload_domain, work_unit, hardware_family
    raise ModelingError("clean_slate_resolve_replaces_legacy_stack_adapter")


def _default_capture_rule(runtime: JsonObject, metadata: JsonObject, *, raw_eager: bool) -> CaptureBucketRule:
    del runtime, metadata
    return CaptureBucketRule(mode="none" if raw_eager else "full")


def _no_vendor_launch(_path: str, _revision: Slot[str]) -> Slot[Mapping[str, JsonValue]]: return EMPTY_SLOT


def register_stack_hooks() -> StackHooks:
    """Built-in L2 ``mindie_agent.sim.bootstrap`` entry point (zero legacy ``stacks/``)."""
    return StackHooks(
        default_stack_id=DEFAULT_STACK_ID, get_adapter=_unsupported_legacy_adapter, resolve_adapter=_unsupported_resolve_adapter,
        runtime_policy=_runtime_policy, hardware_backend=_hardware_backend, capture_rule=_default_capture_rule,
        normalize_wire=_normalize_wire_payload, normalize_abi_wire=_normalize_wire_payload, encode_abi_wire=_encode_abi_wire,
        source_index=_source_index, inspect_vendor_launch=_no_vendor_launch, supports_dynamic_moe_comm=_supports_dynamic_moe_comm,
    )
