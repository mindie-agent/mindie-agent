# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve onboarding profiles with task-local scaffold overrides."""
from __future__ import annotations

import importlib
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

import mindie_agent.sim.backends as _backends_pkg
import mindie_agent.sim.compose.inputs as _compose_inputs_mod

_ascend_mod = importlib.import_module("mindie_agent.sim.backends.ascend")

_BASE_ASCEND_PROFILES = _ascend_mod.profiles
_SCOPED_SCAFFOLD_PROFILES: ContextVar[tuple[tuple[str, Mapping[str, Any]], ...]] = ContextVar(
    "mindie_sim_onboarding_scoped_scaffold_profiles", default=()
)
_PROFILE_HOOK_LOCK = threading.Lock()
_PROFILE_HOOK_INSTALLED = False

def _scoped_ascend_profiles() -> dict[str, Any]:
    base = _BASE_ASCEND_PROFILES()
    scoped = _SCOPED_SCAFFOLD_PROFILES.get()
    if not scoped:
        return base
    merged = dict(base)
    for k, v in scoped:
        merged[k] = v
    return merged


def _ensure_scoped_profiles_hook() -> None:
    global _PROFILE_HOOK_INSTALLED
    if _PROFILE_HOOK_INSTALLED:
        return
    with _PROFILE_HOOK_LOCK:
        if _PROFILE_HOOK_INSTALLED:
            return
        _ascend_mod.profiles = _scoped_ascend_profiles
        _backends_pkg.ascend_profiles = _scoped_ascend_profiles
        _compose_inputs_mod.ascend_profiles = _scoped_ascend_profiles
        _PROFILE_HOOK_INSTALLED = True


def resolve_sku_profile(sku: str, profile_override: Mapping[str, Any] | None = None) -> Mapping[str, Any] | None:
    if profile_override is not None:
        return profile_override
    for k, v in reversed(_SCOPED_SCAFFOLD_PROFILES.get()):
        if k == sku:
            return v
    found = _BASE_ASCEND_PROFILES().get(sku)
    return found if isinstance(found, Mapping) else None


@contextmanager
def temporary_scaffold_profile(sku: str, profile_override: Mapping[str, Any] | None) -> Iterator[None]:
    if profile_override is None:
        yield
        return
    _ensure_scoped_profiles_hook()
    token = _SCOPED_SCAFFOLD_PROFILES.set((*_SCOPED_SCAFFOLD_PROFILES.get(), (sku, deepcopy(dict(profile_override)))))
    try:
        yield
    finally:
        _SCOPED_SCAFFOLD_PROFILES.reset(token)
