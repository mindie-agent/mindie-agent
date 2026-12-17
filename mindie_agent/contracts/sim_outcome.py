# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Domain outcomes shared by Sim report producers and the integration adapter."""

from enum import StrEnum


class DomainOutcome(StrEnum):
    OK = "ok"
    INFEASIBLE = "infeasible"
    PARTIAL = "partial"


class SimDomainError(StrEnum):
    HBM_OOM = "SIM_INFEASIBLE_HBM_OOM"
    BUDGET_EXHAUSTED = "SIM_BUDGET_EXHAUSTED"
