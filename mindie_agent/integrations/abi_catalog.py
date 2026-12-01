# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only eligibility projection of the sealed Sim CANN matrices."""

from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.cann_abi import parse_cann_version


@dataclass(frozen=True, slots=True)
class AbiEligibilityView:
    available: bool
    min_version: str | None = None
    verified_versions: tuple[str, ...] = ()
    device_kernel_expansion: tuple[str, ...] = ()
    fallback_reason: Literal[
        "symbol_uncatalogued", "release_outside_abi_window", "optional_provider_missing"
    ] | None = None


def resolve_abi_eligibility(
    symbol: str, soc_arch: str, cann_version: str, *,
    installed_providers: frozenset[str] = frozenset(),
) -> AbiEligibilityView:
    from mindie_agent.sim.backends.abi_registry import default_abi_registry

    registry = default_abi_registry()
    version = parse_cann_version(cann_version)
    shipping = tuple(entry for entry in registry.lookup(symbol, soc_arch)
                     if entry.vllm_ascend_track == "merged")
    if not shipping:
        return AbiEligibilityView(False, fallback_reason="symbol_uncatalogued")
    window = tuple(entry for entry in shipping if entry.supports_cann_version(version))
    available = tuple(entry for entry in window if entry.optional_provider_pkg is None
                      or entry.optional_provider_pkg in installed_providers)
    versions = (entry.min_cann_version for entry in shipping if entry.min_cann_version is not None)
    minimum = min(versions, default=None)
    matches = available or shipping
    return AbiEligibilityView(
        bool(available),
        minimum.raw_version if minimum else None,
        tuple(sorted({stamp.raw_version for entry in matches for stamp in entry.verified_cann_versions})),
        tuple(dict.fromkeys(kernel for entry in available for kernel in entry.device_kernel_expansion)),
        None if available else "optional_provider_missing" if window else "release_outside_abi_window",
    )
