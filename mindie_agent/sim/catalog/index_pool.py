# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Causal pooled-index geometry, separate from the token KV cache.

[Role] Count compressed index keys and expanded token selections exactly.
[Invariants] A complete pool contributes one index key and pool_size KV rows.
  The unfinished causal tail is appended after selected complete pools. KV
  rows remain uncompressed; pool selection never caps the index scan at top-k.
[Timeouts & Locks] Constant-space integer arithmetic; no I/O or locks.
[Side-Effect Policy] Pure structural accounting, without measured latencies.
"""
from dataclasses import dataclass

ZERO = 0
ONE = 1
TWO = 2


def completed_prefix(tokens, pool_size):
    """Sum floor(n / pool_size) for n in [1, tokens]."""
    groups, tail = divmod(tokens, pool_size)
    return pool_size * groups * (groups - 1) // 2 + groups * (tail + 1)


def selected_tokens(position, topk, pool_size=1, always_select_tail=False):
    """Valid token indices for one query after seeing ``position`` tokens."""
    pools, tail = divmod(position, pool_size)
    return min(pools, topk // pool_size) * pool_size + (tail if always_select_tail else 0)


@dataclass(frozen=True)
class PoolSelection:
    scanned_pools: int
    selected_pools: int
    selected_tokens: int
    causal_tail_tokens: int
    completed_pools: int
    historical_pool_rows: int
    retained_tail_rows: int


def pool_selection(query, context, topk, pool_size, *, always_select_tail,
                   noncausal=False, kv_len=None):
    """Aggregate independent causal or noncausal queries, including pool crossings."""
    if min(query, context) < ZERO or pool_size <= ZERO or topk <= ZERO or topk % pool_size:
        raise ValueError("index_pool_requires_nonnegative_query_context_and_integral_topk_pools")
    pool_topk = topk // pool_size
    completed = (context + query) // pool_size - context // pool_size
    if noncausal:
        horizon = max(ZERO, int(kv_len) if kv_len is not None else int(context) + int(query))
        pools, tail_rem = divmod(horizon, pool_size)
        scanned = query * pools
        selected = query * min(pools, pool_topk)
        tails = query * tail_rem if always_select_tail else ZERO
        return PoolSelection(
            scanned, selected, selected * pool_size + tails, tails, completed,
            context % pool_size if completed else ZERO, min(query, pool_size),
        )
    scanned = (completed_prefix(context + query, pool_size)
               - completed_prefix(context, pool_size))
    unsaturated = min(query, max(ZERO, topk - context - ONE))
    selected = (completed_prefix(context + unsaturated, pool_size)
                - completed_prefix(context, pool_size)
                + (query - unsaturated) * pool_topk)
    tails = (query * context + query * (query + ONE) // TWO - pool_size * scanned
             if always_select_tail else ZERO)
    return PoolSelection(
        scanned, selected, selected * pool_size + tails, tails, completed,
        context % pool_size if completed else ZERO, min(query, pool_size),
    )
