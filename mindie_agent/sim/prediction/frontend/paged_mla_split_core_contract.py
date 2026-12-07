# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate Arch22 paged MLA caller geometry."""
from __future__ import annotations

from typing import TYPE_CHECKING

from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Sequence

_HEAD_TILE_CHOICES = (8, 16)


IMPLEMENTATION = 'ascend_paged_mla_decode_arch22'


def validate_domain(
    contexts: Sequence[int], heads: int, *, page_size: int | None = None, retained_kv_rows: int = 0,
) -> None:
    """Shared admission predicate for Arch22 SplitCore paged MLA."""
    if (not contexts or any(type(c) is not int or c < KEY_TILE for c in contexts)
            or heads not in _HEAD_TILE_CHOICES
            or (page_size is not None
                and (type(page_size) is not int or page_size < 1 or KEY_TILE % page_size))):
        raise ModelingError('paged_mla_arch22_requires_q1_heads8_or16_context_ge512_page_divisor512')
    if type(retained_kv_rows) is not int or not 0 <= retained_kv_rows <= KEY_TILE:
        raise ModelingError('paged_mla_arch22_retained_rows_must_fit_source_s2_tile')


KEY_TILE = 512
