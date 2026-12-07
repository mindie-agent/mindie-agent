# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Versioned Ascend SKU declarations and task-local profile bindings."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from mindie_agent.sim.backends.ascend import (
    _SCOPED_PROFILES,
    profile,
    read_sku_profile_file,
    resolved_custom_sku_profile,
)
from mindie_agent.sim.backends.ascend import (
    ResolvedSkuProfile as ResolvedSkuProfile,
)
from mindie_agent.sim.schema.common import ModelingError


def resolve_sku_profile(sku: str, profile_override: ResolvedSkuProfile | None = None, *, profiles_path: str | Path | None = None,) -> ResolvedSkuProfile | None:
    if profile_override is not None:
        if profile_override.sku != sku:
            raise ModelingError(f"resolved_sku_profile_sku_mismatch:{sku}:{profile_override.sku}")
        return profile_override
    if profiles_path is not None:
        records = read_sku_profile_file(profiles_path)
        if sku not in records:
            raise ModelingError(f"resolved_sku_profile_missing:{sku}")
        return ResolvedSkuProfile.from_dict(sku, records[sku])
    match = resolved_custom_sku_profile(sku)
    if match.present:
        return match.value
    declaration = profile(sku)
    return None if not declaration.present else ResolvedSkuProfile.from_declaration(sku, declaration.value, abi_template_sku=sku)

@contextmanager
def temporary_scaffold_profile(sku: str, profile_override: ResolvedSkuProfile | None) -> Iterator[None]:
    if profile_override is None:
        yield
        return
    if profile_override.sku != sku:
        raise ModelingError(f"resolved_sku_profile_sku_mismatch:{sku}:{profile_override.sku}")
    token = _SCOPED_PROFILES.set((*_SCOPED_PROFILES.get(), profile_override))
    try:
        yield
    finally:
        _SCOPED_PROFILES.reset(token)
