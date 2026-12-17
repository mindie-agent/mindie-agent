# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wire vocabulary shared by the single-kernel scorecard and its CLI.

The tier is an explicit policy selection, independent of model identity.
"""

from __future__ import annotations

from typing import Final, Literal, TypeAlias, get_args

RooflineTier: TypeAlias = Literal["deepseek_strict", "standard"]
RooflineRegime: TypeAlias = Literal[
    "compute_bound", "hbm_bound", "fixpipe_bound", "vector_bound", "launch_bound", "link_bound",
]

ROOFLINE_TIERS: Final[tuple[RooflineTier, ...]] = get_args(RooflineTier)
STRICT_TIER: Final[RooflineTier] = "deepseek_strict"
