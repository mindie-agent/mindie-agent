# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Case-level declaration and provenance for operator selections."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

AUTOMATIC_LOWERINGS_KEY = "automatic_lowerings"
RECIPE_BINDING_ORIGINS_KEY = "recipe_binding_origins"
ALLOWED_BINDING_ORIGINS = frozenset({"caller", "stack_profile", "body_default"})
_ORIGIN_PRECEDENCE = {"body_default": 0, "stack_profile": 1, "caller": 2}


def record_binding_origin(metadata, section: str, name: str, origin: str):
    """Record whether a kernel binding came from ``caller``, ``stack_profile`` or ``body_default``."""
    if origin not in ALLOWED_BINDING_ORIGINS:
        raise ModelingError(f"recipe_binding_origin_invalid:{origin}")
    values = dict(metadata or ())
    table = dict(values.get(RECIPE_BINDING_ORIGINS_KEY) or {})
    key = f"{section}.{name}"
    existing = table.get(key)
    if existing is None or _ORIGIN_PRECEDENCE.get(origin, 0) >= _ORIGIN_PRECEDENCE.get(existing, 0):
        table[key] = origin
    values[RECIPE_BINDING_ORIGINS_KEY] = table
    return values


def with_automatic_lowering(metadata, selector):
    """Declare that a structural default, not the caller, installed ``selector``.

    The distinction is load-bearing: an automatically selected binding keeps
    analytical execution when a per-call geometry falls outside the source
    domain, while an explicitly requested binding fails during preflight.
    """
    values = dict(metadata or ())
    names = [str(name) for name in values.get(AUTOMATIC_LOWERINGS_KEY) or ()]
    if selector not in names:
        names.append(selector)
    values[AUTOMATIC_LOWERINGS_KEY] = tuple(names)
    return values


def is_automatic_lowering(metadata, selector):
    """Accept either a runtime metadata mapping or its parsed pair sequence."""
    return selector in tuple(dict(metadata or ()).get(AUTOMATIC_LOWERINGS_KEY) or ())


def selected_note(family, binding, native_kind, reason):
    """One resolved native selection, as exported by every entry point."""
    return {"family": str(family), "binding": str(binding),
            "native_kind": str(native_kind), "reason": str(reason)}


def fallback_note(family, reason):
    """One family that retained analytical execution, with its exact cause."""
    return {"family": str(family), "fallback": "analytical", "reason": str(reason)}


def operator_selection_summary(*, arch_family, phase, notes):
    """Deterministic projection of resolved selections and fallbacks."""
    selected, degraded = [], []
    for note in notes or ():
        if "fallback" in note:
            degraded.append(dict(note))
        elif "binding" in note:
            selected.append(dict(note))
    return {
        "arch_family": str(arch_family),
        "phase": str(phase),
        "selected_native": selected,
        "degraded_fallbacks": degraded,
        "selection_warnings": [
            f"{note['family']}->{note['fallback']}:{note['reason']}" for note in degraded
        ],
    }


def binding_origin(runtime: Software | None, section: str, name: str) -> str | None:
    """Return ``caller | stack_profile | body_default`` for an installed kernel binding."""
    if runtime is None:
        return None
    section_map = runtime.kernels.get(section) or {}
    if name not in section_map:
        return None
    meta = dict(runtime.metadata)
    table = meta.get(RECIPE_BINDING_ORIGINS_KEY)
    if isinstance(table, dict):
        declared = table.get(f"{section}.{name}")
        if declared in ALLOWED_BINDING_ORIGINS:
            return str(declared)
    if section == "lowerings" and is_automatic_lowering(meta, name):
        return "body_default"
    return "caller"


def _arch_key(sku: str) -> str:
    raw = str(sku or "").strip()
    if not raw:
        return "other"
    profiles = _ensure_registered_profiles()
    entry = profiles.get(raw)
    if entry is None and raw in DERIVED_ASCEND_SKUS:
        entry = profiles.get(DERIVED_ASCEND_SKUS[raw]["base"])
    if isinstance(entry, Mapping):
        arch = str(entry.get("architecture") or "").strip().lower()
        if arch in {"a2", "a3", "a5"}:
            return arch
    low = raw.lower()
    if low in {"a5", "arch35", "dav_3510"} or low.startswith(("ascend950", "ascend910_95")):
        return "a5"
    if low in {"a3", "arch22"} or low.startswith("ascend910_93"):
        return "a3"
    if low in {"a2", "arch20"} or low.startswith("ascend910b"):
        return "a2"
    return "other"



def _ensure_registered_profiles() -> dict[str, Any]:
    return ascend_profiles()
