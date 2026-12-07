# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""External shared-owner weight accounting.

[Role]
  Keep target-owned DSpark embedding/LM-head aliases separate from checkpoint
  bytes while retaining their consumer traffic and physical dependency.

[Invariants]
  * source_owned=False terms never become checkpoint parameter/weight bytes.
  * Runtime external-owner bytes are reported separately for union/dedup with
    the co-located target residency.
  * Lazy imports avoid import cycles with the weight geometry module.

[Timeouts & Locks]
  Pure arithmetic; no I/O.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.weight_terms import WeightTerm


def external_shared_weight_terms(model: ModelSpec) -> list[WeightTerm]:
    from mindie_agent.sim.catalog.draft_weights import draft_terms

    if not model.is_standalone_draft or not model.auxiliary.present:
        return []
    draft = model.auxiliary.value.dspark
    if not draft.present:
        raise ModelingError("standalone_draft_geometry_missing")
    return [
        term for term in draft_terms(
            draft.value, model, standalone_heads_only=True,
        ) if not term.source_owned
    ]


def external_shared_weight_bytes(
    model: ModelSpec, parallel: ParallelSpec, node_ranks: int = 1,
) -> float:
    from mindie_agent.sim.catalog.weight_terms import term_bytes

    quant = model.quant.value if model.quant.present else QuantSpec("bf16")
    return float(sum(
        term_bytes(term, quant, parallel, node_ranks)
        for term in external_shared_weight_terms(model)
    ))


__all__ = [
    "external_shared_weight_terms", "external_shared_weight_bytes",
]
