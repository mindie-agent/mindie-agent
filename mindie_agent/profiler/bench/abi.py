# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device admission, operator-ABI inspection and portable receipts.

[Role]
  Bind the allocated NPU ordinal named by ``LOCAL_RANK`` before any other device
  query, verify the physical die id against a caller-supplied allowlist, enforce
  the S0 VRAM envelope, inspect installed operator schemas and device
  properties, run tiny numerical canaries, and emit only portable receipts.

[Invariants]
  * ``LOCAL_RANK`` is read first.  ``torch.npu.device_count()`` is never called
    before the bind: a shared host's device cgroup, not a count probe, protects
    the first bind.
  * ``ASCEND_RT_VISIBLE_DEVICES`` re-indexes the visible ordinals to
    ``0 .. len(mask) - 1``; a sparse physical-id launch requires explicit opt-in.
  * A caller-supplied physical allowlist fails closed.
  * Missing device facts stay ``None`` with an explicit ``missing`` entry;
    schema inspection uses explicit ``_schema`` / ``__text_signature__`` fields
    without ``inspect.signature``.
  * Receipts carry no ``$HOME``, host address, ``/dev/davinci*`` node or digest.

[Timeouts & Locks]
  Import is pure stdlib.  Device probes are single-shot; no locks or threads.

[Side-Effect Policy]
  Writes only the caller-requested ``--out`` JSON.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from mindie_agent.profiler.capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    build_standalone_override_env,
    effective_allowed_phy_ids,
    lease_receipt_metadata,
    resolve_lease_overlay,
    scoped_lease_env,
)
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerUsageError

from .abi_portable import (
    capture_uri,
    portable_receipt,
    portable_violations,
    scrub_portable,
    software_versions,
)
from .profiles import profile_section

_LOGGER = logging.getLogger(__name__)

ABI_SCHEMA = "mindie-bench-abi/1"
PHYSICAL_DIE_SCHEMA = "mindie-bench-physical-die/1"
LOCAL_RANK_ENV = "LOCAL_RANK"
WORLD_SIZE_ENV = "WORLD_SIZE"
ALLOWED_PHY_IDS_ENV = "MINDIE_BENCH_ALLOWED_PHY_IDS"
VISIBLE_DEVICES_ENV = "ASCEND_RT_VISIBLE_DEVICES"

_UNITS = profile_section("units")
_CFG = profile_section("abi")

KIB = int(_UNITS["kib"])
MIB = int(_UNITS["mib"])
GIB = int(_UNITS["gib"])
HZ_PER_MHZ = int(_UNITS["hz_per_mhz"])
MAX_DEVICE_ORDINAL = int(_CFG["max_device_ordinal"])
MAX_ALLOWED_PHY_IDS = int(_CFG["max_allowed_phy_ids"])
MAX_DIAGNOSTIC_CHARS = int(_CFG["max_diagnostic_chars"])
_MAX_OVERLOAD_SCHEMAS = int(_CFG["max_overload_schemas"])
S0_VRAM_CAP_BYTES = int(_CFG["s0_vram_cap_bytes"])
S0_VRAM_CAP_RATIO = float(_CFG["s0_vram_cap_ratio"])
S0_VRAM_RESERVE_BYTES = int(_CFG["s0_vram_reserve_bytes"])
S0_VRAM_DEFAULT_CAP_BYTES = int(_CFG.get("s0_vram_default_cap_bytes", S0_VRAM_CAP_BYTES))
MAX_CLOCK_HZ = float(_CFG["max_clock_hz"])
_DECODE_DEPTH = int(_CFG["decode_depth"])
_IPV6_VERSION = int(_CFG["ipv6_version"])
_NAME_MAX_CHARS = int(_CFG["device_name_max_chars"])
_VER_MAX_CHARS = int(_CFG["version_max_chars"])
_DEFAULT_CANARY_TOL = float(_CFG["canary_default_tolerance"])
_EXIT_REJECTED = int(_CFG["exit_binding_rejected"])
_EXIT_UNAVAILABLE = int(_CFG["exit_torch_unavailable"])

CANN_OPS_NAMESPACE = "cann_ops_transformer"
NPU_OPS_NAMESPACE = "npu"

_OPTIONAL_PACKAGES = ("vllm_ascend", "fla_npu", "flash_attn_npu")
_KDA_MODULES = (
    "cann_ops_transformer.ops.linear_attention.chunk_kda_fwd",
    "fla_npu.ops.ascendc",
    "vllm_ascend.ops.triton.kda",
    "vllm_ascend.ops.triton.kda.kda",
    "fla.ops.kda",
)

ABI_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "key": "npu_quant_matmul",
        "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"),
        # The builder passes this exact keyword. Grouped matmul uses a different spelling.
        "args": ("pertoken_scale",),
    },
    {"key": "npu_grouped_matmul", "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"), "args": ("per_token_scale", "group_list_type")},
    {"key": "npu_moe_init_routing_v2", "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"), "args": ()},
    {"key": "npu_fusion_attention", "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"), "args": ()},
    {"key": "npu_fused_infer_attention_score", "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"), "args": ()},
    {"key": "npu_incre_flash_attention", "namespaces": (NPU_OPS_NAMESPACE, "torch_npu"), "args": ()},
    {"key": "npu_chunk_gated_delta_rule", "namespaces": (NPU_OPS_NAMESPACE, "fla_npu"), "args": ()},
    {
        "key": "chunk_kda_fwd",
        "namespaces": ("fla_npu", "torch_npu", NPU_OPS_NAMESPACE, "_C_ascend", *_KDA_MODULES),
        "symbols": ("chunk_kda_fwd", "npu_chunk_kda_fwd", "chunk_kda", "chunk_kda_with_fused_gate"),
        "args": (),
    },
    {
        "key": "lightning_indexer",
        "namespaces": (CANN_OPS_NAMESPACE, NPU_OPS_NAMESPACE, "torch_npu", "_C_ascend"),
        "symbols": ("lightning_indexer", "npu_lightning_indexer", "npu_lightning_indexer_vllm"),
        "args": (),
    },
)

_PROPERTY_ALIASES = {
    "aic_count": ("cube_core_num", "aic_core_num", "aicore_num", "multi_processor_count"),
    "vector_count": ("vector_core_num", "aiv_core_num", "vector_num"),
    "clock_mhz": ("clock_rate_mhz", "clock_rate", "aic_clock_mhz"),
    "hbm_bytes": ("total_memory", "hbm_size", "memory_size"),
    "l2_bytes": ("l2_cache_size", "l2_bytes", "l2_cache_bytes"),
}

def _bounded_text(value: Any, limit: int = MAX_DIAGNOSTIC_CHARS) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def resolve_local_rank(environ: Mapping[str, str] | None = None) -> int:
    """Read ``LOCAL_RANK`` before any device query; never probe a device count."""
    env = os.environ if environ is None else environ
    raw = env.get(LOCAL_RANK_ENV)
    if raw is None or not str(raw).strip():
        raise ProfilerUsageError(
            "bench_device_rank_missing: LOCAL_RANK must be exported by the launcher "
            "before binding; the bench never probes torch.npu.device_count() first"
        )
    try:
        ordinal = int(str(raw).strip())
    except ValueError as exc:
        raise ProfilerUsageError(
            f"bench_device_rank_invalid: LOCAL_RANK={_bounded_text(raw)!r}"
        ) from exc
    if ordinal < 0 or ordinal > MAX_DEVICE_ORDINAL:
        raise ProfilerUsageError(
            f"bench_device_rank_invalid: LOCAL_RANK={ordinal} outside "
            f"[0, {MAX_DEVICE_ORDINAL}]"
        )
    return ordinal


def _parse_ordered_device_mask(raw: Any) -> tuple[int, ...]:
    """Parse ``ASCEND_RT_VISIBLE_DEVICES``-style comma/range ordinals preserving order."""
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    ordered: list[int] = []
    seen: set[int] = set()
    for token in re.split(r"[,;]", text):
        token = token.strip()
        if not token:
            continue
        bounds = re.split(r"\.\.|-|:", token)
        if len(bounds) == 1:
            bounds = [bounds[0], bounds[0]]
        if len(bounds) != 2:
            raise ProfilerUsageError(f"bench_device_mask_invalid: {_bounded_text(token)!r}")
        try:
            low, high = int(bounds[0]), int(bounds[1])
        except ValueError as exc:
            raise ProfilerUsageError(
                f"bench_device_mask_invalid: {_bounded_text(token)!r}"
            ) from exc
        if low > high or low < 0 or high > MAX_DEVICE_ORDINAL:
            raise ProfilerUsageError(f"bench_device_mask_invalid: {_bounded_text(token)!r}")
        for phy in range(low, high + 1):
            if phy not in seen:
                seen.add(phy)
                ordered.append(phy)
        if len(ordered) > MAX_ALLOWED_PHY_IDS:
            raise ProfilerUsageError("bench_device_mask_invalid: too many ordinals")
    return tuple(ordered)


def parse_device_mask(raw: Any) -> tuple[int, ...]:
    """Parse ``ASCEND_RT_VISIBLE_DEVICES``-style comma/range ordinals."""
    return tuple(sorted(_parse_ordered_device_mask(raw)))


def parse_allowed_phy_ids(raw: Any) -> tuple[int, ...]:
    """Parse the caller-supplied physical die allowlist (fail-closed guard)."""
    return parse_device_mask(raw)


def resolve_allowed_phy_ids(
    cli_value: Any = None, environ: Mapping[str, str] | None = None
) -> tuple[int, ...]:
    """Prefer the explicit ``--allowed-phy-ids`` flag over the environment."""
    if cli_value is not None:
        return parse_allowed_phy_ids(cli_value)
    env = os.environ if environ is None else environ
    return parse_allowed_phy_ids(env.get(ALLOWED_PHY_IDS_ENV))


def _runtime_resolver() -> tuple[str, Callable[[int], object]]:
    """Use the bound runtime. An available mapping that fails is authoritative."""
    from ._device_identity import cann_resolver

    try:
        native = cann_resolver()
    except TimeoutError:
        raise
    except (OSError, AttributeError) as exc:
        _LOGGER.warning("CANN device ID API unavailable, checking the Ascend platform: %s", exc)
    else:
        return "aclrtGetPhyDevIdByUserDevId", native
    module = importlib.import_module("vllm_ascend.platform")
    resolver = module.NPUPlatform.visible_device_id_to_physical_device_id
    return "vllm_ascend.NPUPlatform.visible_device_id_to_physical_device_id", resolver


def _property_value(properties: Any, aliases: Sequence[str]) -> Any:
    mapping = properties if isinstance(properties, Mapping) else None
    for name in aliases:
        value = (
            mapping.get(name) if mapping is not None else getattr(properties, name, None)
        )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value > 0:
            return value
    return None


def _npu_surface(torch_npu: Any, torch: Any = None, method: str = "") -> Any:
    surface = getattr(torch, "npu", None) if torch is not None else None
    if surface is not None and callable(getattr(surface, method, None)):
        return surface
    return torch_npu


def device_properties(
    torch_npu: Any, ordinal: int, *, torch: Any = None
) -> dict[str, Any]:
    """Read the installed device facts; absent values stay ``None``."""
    facts: dict[str, Any] = {key: None for key in _PROPERTY_ALIASES}
    facts["name"] = None
    surface = _npu_surface(torch_npu, torch, "get_device_properties")
    try:
        getter = getattr(surface, "get_device_properties", None)
        properties = getter(ordinal) if callable(getter) else None
    except TimeoutError:
        raise
    except Exception as exc:
        properties = None
        facts["error"] = _bounded_text(exc)
        facts["missing"] = [f"device_properties:{facts['error']}"]
    facts["name"] = _bounded_text(getattr(properties, "name", "") or "", _NAME_MAX_CHARS) or None
    for key, aliases in _PROPERTY_ALIASES.items():
        value = _property_value(properties, aliases)
        if key == "clock_mhz" and isinstance(value, float) and value > MAX_CLOCK_HZ:
            value = value / HZ_PER_MHZ
        facts[key] = value
    missing = [key for key in _PROPERTY_ALIASES if facts.get(key) is None]
    facts["missing"] = sorted(set(facts.get("missing", [])) | set(missing))
    facts["source"] = (
        "torch.npu.get_device_properties"
        if surface is not torch_npu
        else "torch_npu.get_device_properties"
    )
    return facts


def resolve_physical_die(ordinal: int, *, resolver: Any = None) -> dict[str, Any]:
    """Resolve the physical die id of an already bound ordinal."""
    source = "unavailable"
    physical: int | None = None
    error: str | None = None
    try:
        if resolver is None:
            source, resolver = _runtime_resolver()
        else:
            source = "caller"
        resolved = resolver(ordinal)
        if isinstance(resolved, bool) or not isinstance(resolved, int) or not 0 <= resolved <= MAX_DEVICE_ORDINAL:
            raise ValueError("resolver did not return a valid physical device ID")
        physical = resolved
    except TimeoutError:
        raise
    except (AttributeError, ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        error = _bounded_text(exc) or type(exc).__name__
    return {
        "schema": PHYSICAL_DIE_SCHEMA,
        "ordinal": int(ordinal),
        "physical_id": physical,
        "source": source,
        "error": error,
    }


def bind_device(
    *,
    torch: Any = None,
    torch_npu: Any = None,
    environ: Mapping[str, str] | None = None,
    allowed_phy_ids: Iterable[int] = (),
    resolver: Any = None,
    sparse_visible_devices: bool = False,
    sparse_unmasked: bool = False,
    visible_device_map: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Bind ``LOCAL_RANK`` then verify the physical die id (fail-closed)."""
    env = os.environ if environ is None else environ
    ordinal = resolve_local_rank(env)
    ordered_mask = _parse_ordered_device_mask(env.get(VISIBLE_DEVICES_ENV))
    mask = tuple(sorted(ordered_mask))
    sparse_allowed = bool(
        sparse_visible_devices or sparse_unmasked or visible_device_map is not None
    )
    if mask:
        sparse_member = sparse_allowed and ordinal in mask
        if ordinal >= len(mask) and not sparse_member:
            raise ProfilerUsageError(
                f"bench_visible_device_mismatch: LOCAL_RANK={ordinal} must be in "
                f"[0, {len(mask) - 1}] for {VISIBLE_DEVICES_ENV}={list(mask)} "
                "because CANN exposes one visible ordinal per mask entry"
            )
    allowed = tuple(sorted(int(item) for item in (allowed_phy_ids or ())))
    if allowed and ordered_mask:
        if visible_device_map is not None and 0 <= ordinal < len(visible_device_map):
            prebind_phy: int | None = int(visible_device_map[ordinal])
        elif sparse_allowed and ordinal in ordered_mask and (sparse_visible_devices or ordinal >= len(ordered_mask)):
            prebind_phy = ordinal
        elif 0 <= ordinal < len(ordered_mask):
            prebind_phy = ordered_mask[ordinal]
        else:
            prebind_phy = None
        if prebind_phy is not None and prebind_phy not in allowed:
            raise ProfilerUsageError(
                f"bench_physical_die_not_allowed: ordinal {ordinal} maps via "
                f"{VISIBLE_DEVICES_ENV}={list(ordered_mask)} to physical die "
                f"{prebind_phy}, allowed {list(allowed)}"
            )
    if torch is None or torch_npu is None:
        raise ProfilerUsageError("bench_device_binding_requires_torch_npu")
    setter = getattr(getattr(torch, "npu", None), "set_device", None)
    if not callable(setter):
        raise ProfilerUsageError("bench_device_binding_requires_torch_npu")
    setter(ordinal)
    die = resolve_physical_die(ordinal, resolver=resolver)
    physical = die.get("physical_id")
    if allowed:
        if physical is None:
            raise ProfilerUsageError(
                "bench_physical_die_unverifiable: an allowlist was supplied but the "
                "post-bind physical die id could not be resolved"
            )
        if physical not in allowed:
            raise ProfilerUsageError(
                f"bench_physical_die_not_allowed: ordinal {ordinal} maps to physical "
                f"die {physical}, allowed {list(allowed)}"
            )
    return {
        "schema": PHYSICAL_DIE_SCHEMA,
        "ordinal": ordinal,
        "visible_devices": list(mask) if mask else None,
        "visible_ordinal_count": len(mask) if mask else None,
        "sparse_visible_devices": bool(sparse_visible_devices),
        "physical_id": physical,
        "physical_source": die.get("source"),
        "physical_error": die.get("error"),
        "allowed_phy_ids": list(allowed) if allowed else None,
        "allowed": (bool(physical in allowed) if allowed and physical is not None else None),
        "verified": bool(physical is not None),
    }


def vram_budget(
    free_bytes: Any,
    *,
    total_bytes: Any = None,
    allow_default: bool = False,
) -> dict[str, Any]:
    """Dynamic HBM envelope: ``min(0.85 * free_bytes, free_bytes - 4 GiB)``."""
    free = _non_negative_or_none(free_bytes)
    total = _positive_or_none(total_bytes)
    if free is None:
        if allow_default and total is None:
            return {
                "schema": "mindie-bench-vram-budget/1",
                "cap_bytes": S0_VRAM_DEFAULT_CAP_BYTES,
                "free_bytes": None,
                "total_bytes": None,
                "reserve_bytes": S0_VRAM_RESERVE_BYTES,
                "cap_ratio": S0_VRAM_CAP_RATIO,
                "cap_limit_bytes": S0_VRAM_DEFAULT_CAP_BYTES,
                "formula": "default_no_device_cap",
                "measured": False,
            }
        raise ProfilerUsageError(
            "bench_vram_budget_unknown: free device memory must be measured before "
            "the S0 envelope is used"
        )
    if free <= S0_VRAM_RESERVE_BYTES:
        raise ProfilerUsageError(
            f"bench_vram_budget_exhausted: free_bytes={free} does not exceed the "
            f"{S0_VRAM_RESERVE_BYTES}-byte reserve"
        )
    ratio_cap = int(free * S0_VRAM_CAP_RATIO)
    reserve_cap = free - S0_VRAM_RESERVE_BYTES
    cap = min(ratio_cap, reserve_cap)
    return {
        "schema": "mindie-bench-vram-budget/1",
        "cap_bytes": cap,
        "free_bytes": free,
        "total_bytes": total,
        "reserve_bytes": S0_VRAM_RESERVE_BYTES,
        "cap_ratio": S0_VRAM_CAP_RATIO,
        "cap_limit_bytes": cap,
        "formula": "min(0.85 * free_bytes, free_bytes - 4 GiB)",
        "measured": True,
    }


def _positive_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)) or value <= 0:
        return None
    return int(value)


def _non_negative_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)) or value < 0:
        return None
    return int(value)


def measure_memory(
    torch_npu: Any, ordinal: int | None = None, *, torch: Any = None
) -> dict[str, Any]:
    """Read free/total memory for the active device from ``torch.npu.mem_get_info``."""
    surface = _npu_surface(torch_npu, torch, "mem_get_info")
    getter = getattr(surface, "mem_get_info", None)
    if not callable(getter):
        return {
            "measured": False,
            "free_bytes": None,
            "total_bytes": None,
            "missing": ["mem_get_info"],
        }
    try:
        payload = getter()
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Could not read device memory: %s", exc)
        reason = _bounded_text(exc)
        return {
            "measured": False,
            "free_bytes": None,
            "total_bytes": None,
            "missing": [reason],
            "error": reason,
        }
    if isinstance(payload, (list, tuple)) and len(payload) >= 2:
        free, total = payload[0], payload[1]
    elif isinstance(payload, Mapping):
        free, total = payload.get("free"), payload.get("total")
    else:
        free = total = None
    free_val = _non_negative_or_none(free)
    total_val = _positive_or_none(total)
    return {
        "measured": free_val is not None,
        "free_bytes": free_val,
        "total_bytes": total_val,
        "missing": [],
    }


def inspect_operator_schemas(namespaces: Mapping[str, Any]) -> dict[str, Any]:
    """Enumerate installed operator packets, overloads and schemas without inspect.signature."""
    entries: list[dict[str, Any]] = []
    abi_errors: list[dict[str, Any]] = []
    for target in ABI_TARGETS:
        record: dict[str, Any] = {
            "key": target["key"],
            "available": False,
            "namespace": None,
            "symbol": None,
            "overloads": [],
            "schemas": [],
            "overload_schemas": [],
            "python_signature": None,
            "arguments": [],
            "required_arguments": list(target["args"]),
            "argument_support": {name: False for name in target["args"]},
            "missing_arguments": list(target["args"]),
        }
        for namespace in target["namespaces"]:
            container = namespaces.get(namespace)
            try:
                symbol, packet = next(
                    ((symbol, candidate) for symbol in target.get("symbols", (target["key"],))
                     if (candidate := getattr(container, symbol, None)) is not None),
                    (None, None),
                )
            except TimeoutError:
                raise
            except Exception as exc:
                abi_errors.append({"target": target["key"], "stage": "schema", "reason": _bounded_text(exc)})
                continue
            if packet is None:
                continue
            record.update({"available": True, "namespace": namespace, "symbol": symbol})
            try:
                overloads = getattr(packet, "overloads", None)
                names = [str(name) for name in overloads()] if callable(overloads) else []
            except TimeoutError:
                raise
            except Exception as exc:
                abi_errors.append({"target": target["key"], "stage": "schema", "reason": _bounded_text(exc)})
                break
            record["overloads"] = names
            arguments: list[str] = []
            required = set(target["args"])
            compatible_overload = False
            for name in names or ["default"]:
                try:
                    schema = getattr(packet, name)._schema if names else getattr(packet, "_schema", None)
                    if schema is None:
                        if names:
                            raise ValueError(f"Missing dispatcher schema for overload {name}")
                        continue
                    # Use the dispatcher declaration. Tensor(a!) and other
                    # annotations contain parentheses inside the argument list.
                    overload_arguments = tuple(arg.name for arg in schema.arguments)
                    schema_text = _bounded_text(schema)
                except TimeoutError:
                    raise
                except Exception as exc:
                    _LOGGER.warning("Could not inspect the operator overload schema: %s", exc)
                    abi_errors.append({"target": f"{target['key']}.{name}", "stage": "schema",
                                       "reason": _bounded_text(exc)})
                    continue
                arguments.extend(overload_arguments)
                if required.issubset(overload_arguments):
                    compatible_overload = True
                if len(record["schemas"]) < _MAX_OVERLOAD_SCHEMAS:
                    record["schemas"].append(schema_text)
                    record["overload_schemas"].append(
                        {
                            "overload": name,
                            "schema": schema_text,
                            "arguments": sorted(set(overload_arguments)),
                        }
                    )
            try:
                text_sig = getattr(packet, "__text_signature__", None)
                code_obj = getattr(packet, "__code__", None)
            except TimeoutError:
                raise
            except Exception as exc:
                abi_errors.append({"target": target["key"], "stage": "schema", "reason": _bounded_text(exc)})
                break
            if not names and text_sig:
                record["python_signature"] = _bounded_text(text_sig)
                arguments.extend(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(text_sig)))
            elif not names and code_obj is not None:
                varnames = tuple(getattr(code_obj, "co_varnames", ()))
                arg_total = int(getattr(code_obj, "co_argcount", 0)) + int(
                    getattr(code_obj, "co_kwonlyargcount", 0)
                )
                arguments.extend(varnames[:arg_total])
            supported = set(arguments)
            record["arguments"] = sorted(supported)
            record["argument_support"] = {name: name in supported for name in target["args"]}
            record["missing_arguments"] = [name for name in target["args"] if name not in supported]
            # The union describes discovery, but the builder makes one call.
            if names and required and not compatible_overload and not record["missing_arguments"]:
                abi_errors.append({
                    "target": target["key"],
                    "stage": "binding",
                    "reason": "No single overload accepts " + ", ".join(target["args"]) + " together.",
                })
            break
        entries.append(record)
    return {
        "targets": entries,
        "available": sorted(item["key"] for item in entries if item["available"]),
        "unavailable": sorted(item["key"] for item in entries if not item["available"]),
        "abi_errors": abi_errors,
    }


def _numeric_equal(actual: Any, expected: Any, tolerance: float) -> bool:
    try:
        difference = abs(float(actual) - float(expected))
    except (TypeError, ValueError) as exc:
        _dfx_trace.record_degraded("bench_abi_numeric_comparison_invalid", str(exc))
        return False
    scale = max(1.0, abs(float(expected)))
    return difference <= tolerance * scale


@runtime_checkable
class _SupportsItem(Protocol):
    def item(self) -> Any: ...


def run_numeric_canary(
    name: str,
    callable_: Any,
    reference: Any,
    *,
    tolerance: float = _DEFAULT_CANARY_TOL,
) -> dict[str, Any]:
    """Run one tiny numerical canary; never promotes a failure into a crash."""
    if not callable(callable_):
        return {"name": name, "status": "unavailable", "reason": "callable_absent"}
    try:
        produced = callable_()
        expected = reference() if callable(reference) else reference
        produced_value = produced.item() if isinstance(produced, _SupportsItem) else produced
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Numeric canary could not run the operator binding: %s", exc)
        return {"name": name, "status": "unsupported_binding", "reason": _bounded_text(exc)}
    matched = _numeric_equal(produced_value, expected, tolerance)
    return {
        "name": name,
        "status": "ok" if matched else "mismatch",
        "actual": produced_value,
        "expected": expected,
        "tolerance": tolerance,
    }


def _device_receipt(
    torch_npu: Any, ordinal: int, *, torch: Any = None
) -> dict[str, Any]:
    properties = device_properties(torch_npu, ordinal, torch=torch)
    memory = measure_memory(torch_npu, ordinal, torch=torch)
    receipt: dict[str, Any] = {"ordinal": ordinal, "properties": properties, "memory": memory}
    try:
        receipt["budget"] = vram_budget(
            memory.get("free_bytes"), total_bytes=memory.get("total_bytes")
        )
    except ProfilerUsageError as exc:
        receipt["budget"] = None
        receipt["budget_refusal"] = _bounded_text(exc)
    return receipt


def _load_torch() -> tuple[Any, Any]:
    from .operators_common import bootstrap_vllm_ascend_custom_op_env

    bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    torch = importlib.import_module("torch")
    torch_npu = importlib.import_module("torch_npu")
    importlib.import_module("torch.distributed")
    return torch, torch_npu


def _abi_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindie-profiler bench abi",
        description=(
            "Bind LOCAL_RANK, verify the physical die, inspect operator ABIs "
            "and device properties, run numerical canaries."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--allowed-phy-ids",
        default=None,
        help="physical die allowlist, e.g. '12..15' or '0,1,4,5'",
    )
    parser.add_argument(
        "--sparse-visible-devices",
        action="store_true",
        help="LOCAL_RANK carries a physical id from a sparse ASCEND_RT_VISIBLE_DEVICES map",
    )
    parser.add_argument(
        "--export-builders",
        action="store_true",
        help="pure-CPU export of the canonical CANN + non-CANN BuilderSpec catalog",
    )
    parser.add_argument(
        "--out",
        "--output",
        dest="output",
        default=None,
        help="write JSON here (atomic); otherwise print to stdout",
    )
    add_lease_arguments(parser)
    return parser


def collect_abi_summary(
    soc_arch: Any = None, *, sku: str | None = None,
    namespaces: Mapping[str, Any] | None = None, operators: Mapping[str, Any] | None = None,
    canaries: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Summarize static builder support and optional observed binding evidence."""
    from .env_fingerprint import infer_soc_arch
    from .operators import BUILDER_SPECS

    arch = str(soc_arch or (infer_soc_arch(sku) if sku else "unknown")).upper()
    if namespaces is not None:
        operators = inspect_operator_schemas(namespaces)
    supported = sum(arch == "UNKNOWN" or not spec.supported_archs or arch in spec.supported_archs
                    for spec in BUILDER_SPECS.values())
    static = operators is None
    targets = operators or {}
    failed = sum(canary.get("status") not in {"ok", "unavailable"} for canary in canaries)
    errors = len(targets.get("abi_errors", ())) + sum(
        bool(row.get("missing_arguments")) for row in targets.get("targets", ()) if row.get("available")
    )
    degraded = bool(failed or errors)
    return {
        "schema": "mindie-bench-abi-summary/1",
        "probe_mode": "static_catalog" if static else "namespace_probe" if namespaces is not None else "installed_operator_registry",
        "status": "static_catalog" if static else "degraded" if degraded else "ok",
        "degraded": degraded,
        "available_targets": targets.get("available", []),
        "unavailable_targets": targets.get("unavailable", []),
        "supported_builders": supported,
        "unsupported_builders": len(BUILDER_SPECS) - supported,
        "failed_canaries": failed,
        "abi_error_count": errors,
    }


def build_abi_receipt(
    *,
    allowed_phy_ids: Sequence[int] = (),
    environ: Mapping[str, str] | None = None,
    torch: Any = None,
    torch_npu: Any = None,
    resolver: Any = None,
    sparse_visible_devices: bool = False,
    namespaces: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the abi receipt from an explicit device/torch context."""
    torch = torch if torch is not None else _load_torch()[0]
    torch_npu = torch_npu if torch_npu is not None else _load_torch()[1]
    binding = bind_device(
        torch=torch,
        torch_npu=torch_npu,
        environ=environ,
        allowed_phy_ids=allowed_phy_ids,
        resolver=resolver,
        sparse_visible_devices=sparse_visible_devices,
    )
    modules: dict[str, Any] = {"torch": torch, "torch_npu": torch_npu}
    abi_errors: list[dict[str, Any]] = []
    optional_imports: dict[str, dict[str, str]] = {}
    if namespaces is None:
        namespaces = {"torch_npu": torch_npu}
        ops = getattr(torch, "ops", None)
        probe_optional = getattr(torch, "__file__", None) is not None or ops is not None
        probe_modules = (*_OPTIONAL_PACKAGES, *_KDA_MODULES) if probe_optional else ()
        for label in probe_modules:
            if any(name in _OPTIONAL_PACKAGES and label.startswith(name + ".") and result["status"] != "available"
                   for name, result in optional_imports.items()):
                continue
            try:
                module = importlib.import_module(label)
            except TimeoutError:
                raise
            except Exception as exc:
                reason = _bounded_text(exc)
                missing_name = exc.name if isinstance(exc, ModuleNotFoundError) else None
                missing = isinstance(exc, ModuleNotFoundError) and (
                    (missing_name and (label == missing_name or label.startswith(missing_name + ".")))
                    or (missing_name is None and str(exc) == f"No module named {label!r}")
                )
                unsupported = isinstance(exc, (RuntimeError, ValueError)) and (
                    "unsupported ascend device" in str(exc).casefold()
                )
                if missing or unsupported:
                    optional_imports[label] = {"status": "unavailable", "reason": reason}
                else:
                    optional_imports[label] = {"status": "error", "reason": reason}
                    abi_errors.append({"target": label, "stage": "import", "reason": reason})
                if label in _OPTIONAL_PACKAGES:
                    modules[label] = None
            else:
                optional_imports[label] = {"status": "available"}
                if label in _OPTIONAL_PACKAGES:
                    modules[label] = module
                namespaces[label] = module
        for name in (NPU_OPS_NAMESPACE, CANN_OPS_NAMESPACE, "_C_ascend"):
            container = getattr(ops, name, None) if ops is not None else None
            if container is not None:
                namespaces[name] = container
    operators = inspect_operator_schemas(namespaces)
    abi_errors.extend(operators["abi_errors"])
    device = _device_receipt(torch_npu, binding["ordinal"], torch=torch)
    for target, facts in (("mem_get_info", device["memory"]), ("get_device_properties", device["properties"])):
        if "error" in facts:
            abi_errors.append({"target": target, "stage": "device", "reason": facts["error"]})
    canaries = _canaries(torch, operators, binding["ordinal"])
    for canary in canaries:
        if canary["status"] not in {"ok", "unavailable"} and not canary["name"].startswith("schema:"):
            abi_errors.append({"target": f"canary:{canary['name']}", "stage": "canary",
                               "reason": canary.get("reason", canary["status"])})
    summary = collect_abi_summary(device.get("soc_arch"), operators=operators, canaries=canaries)
    degraded = summary["degraded"] or bool(abi_errors)
    receipt = {
        "schema": ABI_SCHEMA,
        "status": "degraded" if degraded else "ok",
        "degraded": degraded,
        "abi_errors": abi_errors,
        "optional_imports": optional_imports,
        "device": binding,
        "device_facts": device,
        "operators": operators,
        "canaries": canaries,
        "software": software_versions(modules),
        "provenance": {
            "source_uri": capture_uri("bench-abi", "schema.json"),
            "probe": "installed_operator_registry",
            "device_count_probed_before_bind": False,
        },
    }
    return portable_receipt(receipt, home=os.environ.get("HOME"))


def _canaries(
    torch: Any, operators: Mapping[str, Any], ordinal: int = 0
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    add = getattr(torch, "add", None)
    ones = getattr(torch, "ones", None)
    npu = getattr(torch, "npu", None)
    if callable(add) and callable(ones):
        device = f"npu:{int(ordinal)}"
        kwargs = {"device": device} if npu is not None else {}

        def run_vector_add() -> Any:
            dtype = getattr(torch, "float32", None)
            left = ones(1, dtype=dtype, **kwargs)
            return add(left, left).item()

        results.append(run_numeric_canary("vector_add_unit", run_vector_add, lambda: 2.0))
    schema_failures = {
        entry["target"].split(".", 1)[0]: (
            "incompatible_overloads" if entry.get("stage") == "binding" else "schema_query_failed"
        )
        for entry in operators["abi_errors"]
    }
    for target in operators["targets"]:
        name = f"schema:{target['key']}"
        if target["key"] in schema_failures:
            results.append({"name": name, "status": "failed", "reason": schema_failures[target["key"]]})
        elif target["available"] and target.get("missing_arguments"):
            results.append({"name": name, "status": "failed", "reason": "required_arguments_missing"})
        elif target["available"]:
            results.append({"name": name, "status": "ok", "overload_count": len(target["overloads"])})
        else:
            results.append(
                {
                    "name": name,
                    "status": "unavailable",
                    "reason": "operator_absent",
                }
            )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    args = _abi_parser().parse_args(list(argv or ()))
    try:
        lease_overlay = resolve_lease_overlay(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler bench abi: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    if args.export_builders:
        from .operators import export_builder_catalog

        _emit(portable_receipt(export_builder_catalog(), home=os.environ.get("HOME")), args.output)
        return 0
    eff_phy = effective_allowed_phy_ids(args, lease_overlay)
    allowed = (
        tuple(lease_overlay["allowed_phy_ids"])
        if lease_overlay is not None
        else parse_allowed_phy_ids(
            eff_phy
            if eff_phy is not None
            else os.environ.get(ALLOWED_PHY_IDS_ENV)
        )
    )
    standalone_env = (
        {}
        if lease_overlay is not None
        else build_standalone_override_env(args)
    )
    if lease_overlay is None and os.environ.get(VISIBLE_DEVICES_ENV, "").strip():
        standalone_env.pop(VISIBLE_DEVICES_ENV, None)
    env_overlay = lease_overlay if lease_overlay is not None else (standalone_env or None)
    with scoped_lease_env(env_overlay):
        try:
            torch, torch_npu = _load_torch()
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Could not import the PyTorch NPU runtime: %s", exc)
            _emit(
                {"schema": ABI_SCHEMA, "status": "torch_npu_unavailable", "reason": _bounded_text(exc)},
                args.output,
            )
            return _EXIT_UNAVAILABLE
        try:
            receipt = build_abi_receipt(
                allowed_phy_ids=allowed,
                torch=torch,
                torch_npu=torch_npu,
                sparse_visible_devices=bool(args.sparse_visible_devices),
            )
        except ProfilerUsageError as exc:
            payload = portable_receipt(
                {"schema": ABI_SCHEMA, "status": "binding_rejected", "reason": _bounded_text(exc)},
                home=os.environ.get("HOME"),
            )
            _emit(payload, args.output)
            return _EXIT_REJECTED
    if lease_overlay is not None:
        receipt["lease"] = lease_receipt_metadata(lease_overlay)
    _emit(receipt, args.output)
    return 0


def _emit(payload: Mapping[str, Any], output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, target)
        print(json.dumps({"output": str(target), "status": payload.get("status")}, sort_keys=True))
        return
    sys.stdout.write(text)


__all__ = [
    "ABI_SCHEMA", "ABI_TARGETS", "ALLOWED_PHY_IDS_ENV", "LOCAL_RANK_ENV",
    "MAX_DEVICE_ORDINAL", "PHYSICAL_DIE_SCHEMA", "S0_VRAM_CAP_BYTES",
    "S0_VRAM_CAP_RATIO", "S0_VRAM_DEFAULT_CAP_BYTES",
    "S0_VRAM_RESERVE_BYTES", "VISIBLE_DEVICES_ENV", "bind_device",
    "build_abi_receipt", "capture_uri", "device_properties",
    "inspect_operator_schemas", "main", "measure_memory", "parse_allowed_phy_ids",
    "parse_device_mask", "portable_receipt", "portable_violations",
    "resolve_allowed_phy_ids", "resolve_local_rank", "resolve_physical_die",
    "run_numeric_canary", "scrub_portable", "software_versions", "vram_budget",
]

if __name__ == "__main__":
    raise SystemExit(main())
