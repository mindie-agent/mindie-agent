# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator fusion feasibility, UB residency, graph rewriting and recipe synthesis.

[Role] Group fusion contract, UB buffer budgeting, region analysis, and
  fused recipe synthesis under one cohesive package.
[Invariants] Conserves external tensor edges and physical work.
[Timeouts & Locks] Pure in-memory analysis; no locks.
[Side-Effect Policy] Read-only graph analysis and rewriting.
"""
from __future__ import annotations
