# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Group GQA sequences and aggregate traffic declarations."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree, owned_positions
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import active_layer_dcp
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import _view_store_q
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import _qsa_view_uses_fia
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec


def _gqa_history_pairs(
    indexed_views: Sequence[tuple[int, RequestView]],
    base_per_view_pairs: Sequence[tuple[float, list[float]]],
    eff_cp: int, interleave: int, window: int,
    *, chunked_pf: bool = False, use_global_q: bool = False,
) -> tuple[list[float], list[tuple[float, list[float]]]]:
    """Disjoint history-only pairs per rank for MTP/chunked-prefill DCP split."""
    rank_pairs = [0.0] * eff_cp
    per_view = []
    min_q = 1 if chunked_pf else 2
    for v_pos, (_, view) in enumerate(indexed_views):
        q_logical = int(view.logical_q_len)
        q_hist = (
            (0 if view.padding else int(view.global_q_len or q_logical))
            if use_global_q else q_logical
        )
        if q_hist >= min_q and view.context > 0:
            hi = int(view.context) - 1
            if window <= 0:
                vp = [float(q_hist * owned_positions(0, hi, eff_cp, interleave, r))
                      for r in range(eff_cp)]
            else:
                vp = [0.0] * eff_cp
                max_i = min(q_hist, max(0, int(window) - 1))
                full_i = max(0, min(max_i, int(window) - int(view.context)))
                if full_i > 0:
                    for r in range(eff_cp):
                        vp[r] += float(full_i * owned_positions(0, hi, eff_cp, interleave, r))
                for i in range(full_i, max_i):
                    lo = int(view.context) + i - int(window) + 1
                    for r in range(eff_cp):
                        vp[r] += float(owned_positions(lo, hi, eff_cp, interleave, r))
            total_p = float(sum(vp))
        else:
            total_p, vp = base_per_view_pairs[v_pos]
        for r in range(eff_cp):
            rank_pairs[r] += vp[r]
        per_view.append((total_p, vp))
    return rank_pairs, per_view


def _group_gqa_phase_views(
    views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec, *,
    dp_width: int, cacheless: bool, cohort_decode_views: Sequence[RequestView],
    qsa_dispatch: bool = False, split_fia_phases: bool = False,
) -> list[tuple[int, bool, bool, list[tuple[int, RequestView]]]]:
    layer_dcp = layer_dcp_degree(plan, parallel)
    phase_groups: list[tuple[int, bool, bool, list[tuple[int, RequestView]]]] = []
    group_map: dict[tuple[int, bool, str, str], list[tuple[int, RequestView]]] = {}
    has_dp_decode = dp_width > 1 and layer_dcp > 1 and bool(cohort_decode_views)
    for index, view in enumerate(views):
        if has_dp_decode and view.phase != "prefill":
            continue
        chunked_pf = (
            view.phase == "prefill" and view.context > 0
            and _view_store_q(view) > 0
            and layer_dcp > 1 and not cacheless
        )
        eff_cp = layer_dcp if chunked_pf else active_layer_dcp(plan, parallel, view.phase)
        qsa_branch = (
            ("fia" if _qsa_view_uses_fia(view) else "gbsa")
            if qsa_dispatch else ""
        )
        gkey = (eff_cp, chunked_pf, qsa_branch, view.phase if split_fia_phases else "")
        if gkey not in group_map:
            bucket: list[tuple[int, RequestView]] = []
            group_map[gkey] = bucket
            phase_groups.append((eff_cp, chunked_pf, qsa_branch == "fia", bucket))
        group_map[gkey].append((index, view))
    if has_dp_decode:
        phase_groups.append((layer_dcp, False, False, list(enumerate(cohort_decode_views))))
    return phase_groups


def _collect_input_ports(batches: list[OpSpec]) -> tuple[dict[str, str], ...]:
    """Collect deduplicated consumer input ports from per-request batch ops."""
    from mindie_agent.sim.prediction.program.implementation_audit import input_ports

    merged: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for item in batches:
        for port in input_ports(item):
            key = tuple(sorted(port.items()))
            if key not in seen:
                seen.add(key)
                merged.append(port)
    return tuple(merged)

def _reconcile_prefix_cert_metadata(op: OpSpec) -> OpSpec:
    """Bound certified attention footprint by the realized HBM traffic."""
    attention = op.execution.attention
    memory = op.execution.memory
    certified_kv = attention.cert_kv_hbm_read_bytes
    certified_hbm = memory.cert_hbm_bytes
    if certified_kv.present:
        certified_kv = Slot.of(min(certified_kv.value, op.hbm_bytes))
    if certified_hbm.present:
        certified_hbm = Slot.of(min(certified_hbm.value, op.hbm_bytes))
    if certified_kv == attention.cert_kv_hbm_read_bytes and certified_hbm == memory.cert_hbm_bytes:
        return op
    return op.with_execution(replace(
        op.execution,
        attention=replace(attention, cert_kv_hbm_read_bytes=certified_kv),
        memory=replace(memory, cert_hbm_bytes=certified_hbm),
    ))
