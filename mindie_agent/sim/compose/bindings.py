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

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias, TypeVar

from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import plain_json_value

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

_CaseValue: TypeAlias = (
    None | JsonNull | bool | int | float | str | Sequence["_CaseValue"] | Mapping[str, "_CaseValue"]
)
_CaseRecord: TypeAlias = dict[str, _CaseValue]

AUTOMATIC_LOWERINGS_KEY = "automatic_lowerings"
RECIPE_BINDING_ORIGINS_KEY = "recipe_binding_origins"
ALLOWED_BINDING_ORIGINS = frozenset({"caller", "stack_profile", "body_default"})
_ORIGIN_PRECEDENCE = {"body_default": 0, "stack_profile": 1, "caller": 2}


_Field = TypeVar("_Field")


def _copy_declarations(
    entries: Mapping[str, _Field] | Iterable[tuple[str, _Field]] | None,
) -> dict[str, _Field]:
    return dict(entries or ())


def _declaration_record(value: _CaseValue, label: str) -> _CaseRecord:
    """Read a legacy record written as a mapping or a sequence of key-value pairs."""
    if value is None or value is JsonNull.NULL or not value:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    record: _CaseRecord = {}
    for pair in _declaration_items(value):
        key, entry = _declaration_items(pair)
        if not isinstance(key, str):
            raise ModelingError(f"{label}:{key!r}")
        record[key] = entry
    return record


def record_binding_origin(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    section: str,
    name: str,
    origin: str,
) -> _CaseRecord:
    """Record whether a kernel binding came from ``caller``, ``stack_profile`` or ``body_default``."""
    if origin not in ALLOWED_BINDING_ORIGINS:
        raise ModelingError(f"recipe_binding_origin_invalid:{origin}")
    values = _copy_declarations(metadata)
    table = _declaration_record(values.get(RECIPE_BINDING_ORIGINS_KEY), "recipe_binding_origin_key_invalid")
    key = f"{section}.{name}"
    existing = table.get(key)
    existing_rank = _ORIGIN_PRECEDENCE.get(existing, 0) if isinstance(existing, str) else 0
    if _ORIGIN_PRECEDENCE[origin] >= existing_rank:
        table[key] = origin
    values[RECIPE_BINDING_ORIGINS_KEY] = table
    return values


def _declaration_items(value: _CaseValue) -> Sequence[_CaseValue]:
    if value is None or value is JsonNull.NULL or not value:
        return ()
    if isinstance(value, (Sequence, Mapping)):
        return tuple(value) if isinstance(value, Mapping) else value
    raise TypeError(f"expected iterable declaration, got {type(value).__name__}")


def with_automatic_lowering(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    selector: str,
) -> _CaseRecord:
    """Declare that a structural default, not the caller, installed ``selector``.

    The distinction is load-bearing: an automatically selected binding keeps
    analytical execution when a per-call geometry falls outside the source
    domain, while an explicitly requested binding fails during preflight.
    """
    values = _copy_declarations(metadata)
    names = [str(name) for name in _declaration_items(values.get(AUTOMATIC_LOWERINGS_KEY))]
    if selector not in names:
        names.append(selector)
    values[AUTOMATIC_LOWERINGS_KEY] = tuple(names)
    return values


def is_automatic_lowering(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    selector: str,
) -> bool:
    """Accept either a runtime metadata mapping or its parsed pair sequence."""
    values = _copy_declarations(metadata)
    return selector in tuple(_declaration_items(values.get(AUTOMATIC_LOWERINGS_KEY)))


def selected_note(family: str, binding: str, native_kind: str, reason: str) -> dict[str, str]:
    """One resolved native selection, as exported by every entry point."""
    return {"family": str(family), "binding": str(binding),
            "native_kind": str(native_kind), "reason": str(reason)}


def binding_note(family: str, reason: str) -> dict[str, str]:
    """One family that retained analytical execution, with its exact cause."""
    return {"family": str(family), "fallback": "analytical", "reason": str(reason)}


def operator_selection_summary(
    *, arch_family: str, phase: str, notes: Iterable[Mapping[str, _CaseValue]] | None,
) -> _CaseRecord:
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
    section_map = runtime.kernels.get(section)
    if not isinstance(section_map, (dict, list, str)) or name not in section_map:
        return None
    table = declared_field(runtime.metadata, RECIPE_BINDING_ORIGINS_KEY)
    if table.present and isinstance(table.value, dict):
        declared = table.value.get(f"{section}.{name}")
        if isinstance(declared, str) and declared in ALLOWED_BINDING_ORIGINS:
            return declared
    if section == "lowerings" and is_automatic_lowering(runtime.metadata, name):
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
    if entry is not None:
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


def _ensure_registered_profiles() -> dict[str, _CaseRecord]:
    return {
        sku: {key: plain_json_value(value) for key, value in row.items()}
        for sku, row in ascend_profiles().items()
    }
