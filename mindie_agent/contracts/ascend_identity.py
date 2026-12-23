# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend hardware names, topology selectors, and compute ISA tokens."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Literal, cast

ChipFamily = Literal["A2", "A3", "A5", "310P", "unknown"]
ComputeIsa = Literal["2201", "3510"]

HARDWARE_TOPOLOGY_ALIASES = MappingProxyType(
    {
        "800i-a2": ("Ascend910B4", "a2_standard"),
        "800i-a2-64g": ("Ascend910B4-1", "a2_standard"),
        "a2-8p": ("Ascend910B4", "a2_standard"),
        "800i-a3": ("Ascend910_9392", "a3_16p"),
        "800i-a3-8p": ("Ascend910_9392", "a3_8p"),
        "a3-8p": ("Ascend910_9392", "a3_8p"),
        "800i-a3-16p": ("Ascend910_9392", "a3_16p"),
        "a3-16p": ("Ascend910_9392", "a3_16p"),
        "a3-pod": ("Ascend910_9392", "a3_superpod"),
        "a5-pod": ("Ascend950DT_9581", "a5_pod"),
        "atlas-950-superpod": ("Ascend950DT_9581", "a5_pod"),
        "950dt-96g-pod": ("Ascend950DT_9582", "a5_pod"),
        "a5-96g-pod": ("Ascend950DT_9582", "a5_pod"),
        "950dt-144g-pod": ("Ascend950DT_9581", "a5_pod"),
        "a5-144g-pod": ("Ascend950DT_9581", "a5_pod"),
        "a5-pod-dt": ("Ascend950DT_9581", "a5_pod"),
        "a5-pod-pr": ("Ascend950PR_9579", "a5_pod"),
        "a5-server-dt": ("Ascend950DT_9581", "a5_server"),
        "a5-server-pr": ("Ascend950PR_9579", "a5_server"),
        "a5-server-pr-pcie-16p": ("Ascend950PR_9579", "a5_pcie_16p"),
    }
)
_OBSERVED_SOCS = {
    "910b1": "Ascend910B1",
    "910b2": "Ascend910B2",
    "910b2c": "Ascend910B2C",
    "910b3": "Ascend910B3",
    "910b4-1": "Ascend910B4-1",
    "910c": "Ascend910C",
    "910_9362": "Ascend910_9362",
    "910_9372": "Ascend910_9372",
    "910_9381": "Ascend910_9381",
    "910_9382": "Ascend910_9382",
    "910_9391": "Ascend910_9391",
    "910_9392": "Ascend910_9392",
    "950dt": "Ascend950DT",
    "950dt_9572": "Ascend950DT_9572",
    "950dt_9581": "Ascend950DT_9581",
    "950dt_9582": "Ascend950DT_9582",
    "950pr": "Ascend950PR",
    "950pr_9579": "Ascend950PR_9579",
    "950pr_958b": "Ascend950PR_958b",
    "310p1": "Ascend310P1",
    "310p3": "Ascend310P3",
    "910b4": "Ascend910B4",
}
_SKU_ALIASES = {
    "a2": "Ascend910B4",
    "910b": "Ascend910B4",
    "910b4-64g": "Ascend910B4-1",
    "a2-64g": "Ascend910B4-1",
    "a3": "Ascend910_9392",
    "910c": "Ascend910_9392",
    **dict.fromkeys(
        ("a5", "950", "950dt", "950dt_a5", "910_9599", "950dt-96g"), "Ascend950DT_9582"
    ),
    "9572": "Ascend950DT_9572",
    "950dt-144g": "Ascend950DT_9581",
    **dict.fromkeys(("950pr", "950pr_a5"), "Ascend950PR_9579"),
}


def _stem(value: str) -> str:
    compact = "".join(value.split()).casefold()
    return compact[6:] if compact.startswith("ascend") else compact


def normalize_soc_name(value: str, *, hbm_mb: int | None = None) -> str:
    """Canonicalize an observed SoC without treating generic names as exact catalog SKUs."""
    stem = _stem(value)
    if stem == "910b4" and hbm_mb is not None and hbm_mb >= 60_000:
        return "Ascend910B4-1"
    if stem in _OBSERVED_SOCS:
        return _OBSERVED_SOCS[stem]
    if stem.startswith(("910_95", "910_93", "910b", "950", "310p")):
        return f"Ascend{stem.upper()}"
    return "".join(value.split())


def resolve_ascend_sku(value: str, *, hbm_mb: int | None = None) -> tuple[str, str | None] | None:
    """Resolve a registered spelling to its SKU and optional topology preset."""
    stem = _stem(value)
    sku, topology = HARDWARE_TOPOLOGY_ALIASES.get(
        stem,
        (_SKU_ALIASES.get(stem, _OBSERVED_SOCS.get(stem)), None),
    )
    if sku is None:
        return None
    if sku == "Ascend910B4":
        sku = normalize_soc_name(sku, hbm_mb=hbm_mb)
    if stem in {"a5", "950", "950dt"} and hbm_mb is not None and hbm_mb >= 130_000:
        sku = "Ascend950DT_9581"
    return sku, topology


def ascend_sku_aliases(value: str) -> tuple[str, ...]:
    """Return the shorthand and topology aliases that select the same catalog SKU."""
    resolved = resolve_ascend_sku(value)
    if resolved is None:
        return ()
    return tuple(alias for alias in (*_SKU_ALIASES, *HARDWARE_TOPOLOGY_ALIASES)
                 if alias != _stem(value) and cast(tuple[str, str | None], resolve_ascend_sku(alias))[0] == resolved[0])


def detect_chip_family(value: str, *, has_dual_die: bool = False) -> ChipFamily:
    """Classify a hardware token, using dual-die evidence for generic 910 names."""
    stem = _stem(value)
    if stem.startswith(("a5", "950", "910_95")) or stem in {"9572", "9599"}:
        return "A5"
    if stem.startswith(("a3", "800i-a3", "910_93", "910c")):
        return "A3"
    if stem.startswith(("a2", "800i-a2", "910b")):
        return "A2"
    if stem.startswith("310p"):
        return "310P"
    if (sku := resolve_ascend_sku(value)) is not None and sku[1] is not None:
        return detect_chip_family(sku[0])
    return "A3" if has_dual_die and stem.startswith("910") else "unknown"


_ISA_2201 = re.compile(
    r"(?<![a-z0-9])(?:npu_arch_2201|dav[-_]2201|dav[-_]c220|arch22|2201)(?![a-z0-9])"
)
_ISA_3510 = re.compile(
    r"(?<![a-z0-9])(?:npu_arch_3510|dav[-_]3510|dav[-_]c310|arch35|3510)(?![a-z0-9])"
)


def normalize_compute_isa(value: str) -> ComputeIsa | None:
    """Normalize an ISA token without inferring a product family from 2201."""
    token = value.strip().casefold()
    if _ISA_2201.search(token):
        return "2201"
    if _ISA_3510.search(token):
        return "3510"
    return None
