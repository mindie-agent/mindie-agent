# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog predicates shared by cache planners."""
from __future__ import annotations


def execution(model):
    return dict(model.metadata).get("attention_execution", {})


def independent_draft(draft):
    return bool(getattr(draft, "independent_context", False))  # ALLOWED_REFLECT: legacy drafts without context fields


def kv_producer_dtype(dtype: str, native: str, *, is_mla: bool, role: str) -> str:
    """Dense C8 PD producers write native KV for conversion at handoff."""
    return native if dtype == "int8" and not is_mla and role == "pd_prefill" else dtype
