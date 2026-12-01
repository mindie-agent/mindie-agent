# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor value lineage, use-def tracking and value rewriting.

[Role] Own typed value representations, producer/consumer uses, and SSA value rewrites.
[Invariants] Exact producer-consumer edge conservation across rewrites.
[Timeouts & Locks] Pure in-memory analysis; no locks.
[Side-Effect Policy] Pure functional transforms.
"""
from __future__ import annotations
