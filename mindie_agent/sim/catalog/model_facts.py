# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable catalog metadata and model-wide weight totals."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from mindie_agent.sim.ir.total_values import JsonValue

from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model import ModelSpec


def with_catalog_facts(model: ModelSpec, facts: Sequence[tuple[str, JsonValue]]) -> ModelSpec:
    merged = {key: project_json(value) for key, value in facts}
    merged["state_bytes_per_request"] = model.state_bytes_per_request
    merged["body_layers"] = model.body_layers
    return replace(model, catalog_facts=tuple(sorted(merged.items())))


def _model_weight_totals(model: ModelSpec) -> tuple[float, float, float, float]:
    from mindie_agent.sim.catalog.weights import (
        body_parameter_count,
        body_weight_bytes,
        draft_weight_summary,
    )
    params = body_parameter_count(model)
    weights = body_weight_bytes(model)
    if model.is_standalone_draft:
        # Body already includes the five draft layers plus input/Markov/
        # confidence/projector heads; nothing else is optional.
        return float(params), float(weights), 0.0, 0.0
    draft_params, draft_bytes = draft_weight_summary(model)
    return float(params), float(weights), float(draft_params), float(draft_bytes)


def with_weight_facts(model: ModelSpec) -> ModelSpec:
    from mindie_agent.sim.catalog.weights import (
        cache_row_bytes_by_layer,
        external_shared_weight_bytes,
        external_shared_weight_terms,
    )
    from mindie_agent.sim.schema.parallel import ParallelSpec as _ParallelSpec

    total_params, total_bytes, draft_params, draft_bytes = _model_weight_totals(model)
    external_params = sum(
        term.logical_parameters for term in external_shared_weight_terms(model)
    )
    external_bytes = external_shared_weight_bytes(model, _ParallelSpec())
    return with_catalog_facts(model, list(model.catalog_facts) + [
        ("parameter_count_body", total_params),
        ("resident_weight_bytes_body", total_bytes),
        ("parameter_count_optional_draft", draft_params),
        ("optional_draft_weight_bytes", draft_bytes),
        ("external_shared_parameters", external_params),
        ("external_shared_weight_bytes", external_bytes),
        ("cache_row_bytes_by_layer", [[layer, size] for layer, size in cache_row_bytes_by_layer(model)]),
    ])
