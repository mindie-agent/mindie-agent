# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Plane-3 onboarding diagnostics kept outside executable admission."""

from dataclasses import dataclass
from typing import Literal

from .stage_e_admission import ProvenanceTier

__all__ = ["DiagnosticGapItem", "OnboardingGapLedger"]


@dataclass(frozen=True, slots=True)
class DiagnosticGapItem:
    category: str
    target: str
    detail: str
    blocking: bool = True


@dataclass(frozen=True, slots=True)
class OnboardingGapLedger:
    model_id: str
    hw_sku: str
    runtime_stack: str
    gaps: tuple[DiagnosticGapItem, ...]
    summary: str
    provenance_tier: Literal[ProvenanceTier.DIAGNOSTIC_UNSEALED] = ProvenanceTier.DIAGNOSTIC_UNSEALED
    production_prediction: Literal[False] = False

    def __post_init__(self) -> None:
        if self.provenance_tier != ProvenanceTier.DIAGNOSTIC_UNSEALED or self.production_prediction is not False:
            raise ValueError("onboarding gap ledgers require unsealed diagnostic provenance")
