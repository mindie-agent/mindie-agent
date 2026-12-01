# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared dependency redirection for graph contractions."""
from collections.abc import Iterable, Mapping

from mindie_agent.sim.schema.operators import (
    CONTROL_METADATA_KEYS,
    control_value_names,
    metadata_pairs,
)


def remap_dependencies(
    dependencies: Iterable[str], aliases: Mapping[str, str],
) -> tuple[str, ...]:
    """Redirect producer IDs and retain first-occurrence order."""
    return tuple(dict.fromkeys(aliases.get(dep, dep) for dep in dependencies))


def rewritten_control_metadata(metadata: tuple,
                               replacements: Mapping[str, str]) -> tuple:
    """Rewrite raw pairs; deduplicate targets across each key's declarations.

    Keep pair order and mapping payloads, choosing the first payload when
    contraction merges targets.  Positional data bindings are never deduplicated.
    """
    if not replacements:
        return metadata
    updated = []
    seen: dict[str, set[str]] = {}
    for key, value in metadata_pairs(metadata):
        if key not in CONTROL_METADATA_KEYS or not isinstance(
                value, (str, tuple, list, Mapping)):
            updated.append((key, value))
            continue
        used = seen.setdefault(key, set())
        names = {}
        items = value.items() if isinstance(value, Mapping) else (
            (name, None) for name in control_value_names(value))
        for item, payload in items:
            name = replacements.get(str(item), str(item))
            if name not in used:
                used.add(name)
                names[name] = payload
        if isinstance(value, str):
            if names:
                updated.append((key, next(iter(names))))
        else:
            updated.append((key, names if isinstance(value, Mapping) else tuple(names)))
    return tuple(updated)


def contraction_sources(op_id: str, metadata: Mapping) -> tuple[str, ...]:
    """Carry the original nodes of an atomic graph contraction into physical IR."""
    boundary = metadata.get("fusion_boundary") or metadata.get("transform_boundary") or {}
    return tuple(dict.fromkeys(boundary.get("replaced_occurrences")
                               or metadata.get("fusion_semantic_ids") or (op_id,)))


def contraction_features(family: str, sources: tuple[str, ...]) -> tuple[str, ...]:
    if family == "add_rmsnorm_quant" and len(sources) > 1:
        return ("add_rmsnorm_quant_fusion",)
    return ()
