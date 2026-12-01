# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind forward and inverse expert traffic from one complete active cohort.

[Role] Give dispatch and combine the same directed source/destination ledger.
[Invariants] Combine transposes dispatch; it never reuses a rank's source total
  as its return total. Scope is this graph, stage and explicit collective ID.
  Unequal DP batches do not imply known unequal expert routing. An explicit
  forward/reverse row-width pair converts rows before transposition; absent it
  preserves the historical byte transpose.
[Timeouts & Locks] O(active graphs + participating ranks squared), no I/O.
[Side-Effect Policy] Returns replaced immutable ops; no engine history.
"""

import math
from collections.abc import Mapping
from dataclasses import replace

from mindie_agent.sim.prediction.collectives.peer_traffic import PeerTraffic
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.workload import RequestView


def _peer_row_widths(metadata):
    """Read the explicit forward-row -> reverse-row byte conversion, if declared."""
    raw = metadata.get("peer_traffic_row_format")
    if raw is None:
        return None
    if isinstance(raw, dict) and set(raw) == {"forward_bytes", "reverse_bytes"}:
        widths = (raw["forward_bytes"], raw["reverse_bytes"])
        if any(type(value) is not int or value <= 0 for value in widths):
            raise ModelingError("peer_traffic_framed_row_width_requires_positive_bytes")
        return widths
    if not isinstance(raw, dict) or set(raw) != {
            "elements", "forward_dtype", "reverse_dtype"}:
        raise ModelingError("peer_traffic_row_format_requires_elements_and_dtypes")
    elements = raw["elements"]
    if type(elements) is not int or elements < 1:
        raise ModelingError("peer_traffic_row_elements_must_be_positive_integer")
    return (elements * dtype_bytes(raw["forward_dtype"]),
            elements * dtype_bytes(raw["reverse_dtype"]))


def _scale_peer_descriptor(forward, ratio):
    """Scale peer-traffic payloads by a positive scalar (row-width or column fraction)."""
    if forward.get("kind") == "uniform_peers":
        source = forward.get("source_bytes")
        return {**forward, "source_bytes": [float(value) * ratio for value in source]}
    if forward.get("kind") == "two_tier":
        updated = dict(forward)
        if "source_bytes" in updated:
            updated["source_bytes"] = [float(value) * ratio for value in updated["source_bytes"]]
        if "intra_row_bytes" in updated:
            updated["intra_row_bytes"] = float(updated["intra_row_bytes"]) * ratio
        if "inter_row_bytes" in updated:
            updated["inter_row_bytes"] = float(updated["inter_row_bytes"]) * ratio
        return updated
    if forward.get("kind") == "matrix":
        rows = forward.get("payload_bytes")
        return {**forward, "payload_bytes": [
            [float(value) * ratio for value in row] for row in rows]}
    raise ModelingError("peer_traffic_row_format_requires_declared_payload")


def _peer_rows_at_reverse_width(forward, widths):
    """Transpose declared forward rows, then encode each return cell at BF16 width."""
    forward_bytes, reverse_bytes = widths
    return _scale_peer_descriptor(forward, reverse_bytes / forward_bytes)


def _sum_peer_descriptors(descriptors):
    """Sum split forward collective peer descriptors into one complete cohort."""
    if len(descriptors) == 1:
        return descriptors[0]
    first = descriptors[0]
    kind = first.get("kind")
    if any(item.get("kind") != kind for item in descriptors[1:]):
        raise ModelingError("dispatch_peer_traffic_declarations_differ")
    if kind == "uniform_peers":
        return {
            **first,
            "source_bytes": [
                math.fsum(float(item["source_bytes"][idx]) for item in descriptors)
                for idx in range(len(first["source_bytes"]))
            ],
        }
    if kind == "two_tier":
        updated = dict(first)
        if "source_bytes" in first:
            updated["source_bytes"] = [
                math.fsum(float(item["source_bytes"][idx]) for item in descriptors)
                for idx in range(len(first["source_bytes"]))
            ]
        if "intra_row_bytes" in first:
            updated["intra_row_bytes"] = math.fsum(
                float(item["intra_row_bytes"]) for item in descriptors
            )
        if "inter_row_bytes" in first:
            updated["inter_row_bytes"] = math.fsum(
                float(item["inter_row_bytes"]) for item in descriptors
            )
        return updated
    if kind == "matrix":
        size = len(first["payload_bytes"])
        return {
            **first,
            "payload_bytes": [
                [
                    math.fsum(float(item["payload_bytes"][src][dst]) for item in descriptors)
                    for dst in range(size)
                ]
                for src in range(size)
            ],
        }
    raise ModelingError("dispatch_peer_traffic_declarations_differ")


def _resolve_forward_group(
    part_id, group, stage, axis, owner, declarations, replacements,
):
    """Validate and bind one forward collective part over a physical group."""
    source_ops = []
    for rank in group:
        if rank not in owner or (owner[rank], stage, part_id) not in declarations:
            raise ModelingError("inverse_traffic_requires_complete_dispatch_cohort")
        source_ops.append(declarations[owner[rank], stage, part_id])
    for op in source_ops:
        source_meta = dict(op.metadata)
        if (source_meta.get("group_axis", "ep") != axis
                or op.family not in {"alltoall", "alltoallv"}):
            raise ModelingError("inverse_traffic_requires_matching_dispatch_group")
    widths = [_peer_row_widths(dict(op.metadata)) for op in source_ops]
    declared_widths = next((value for value in widths if value is not None), None)
    if declared_widths is not None and any(value != declared_widths for value in widths):
        raise ModelingError("dispatch_peer_traffic_row_widths_differ")
    explicit = [dict(op.metadata).get("peer_traffic") for op in source_ops]
    if any(value is not None for value in explicit):
        if all(isinstance(v, dict) and v.get("kind") == "two_tier" for v in explicit):
            sig0 = (explicit[0].get("ranks_per_node"),
                    explicit[0].get("intra_share"),
                    explicit[0].get("inter_share"))
            if any((v.get("ranks_per_node"), v.get("intra_share"), v.get("inter_share")) != sig0
                   for v in explicit):
                raise ModelingError("dispatch_peer_traffic_declarations_differ")
            if sig0[1] is not None and sig0[2] is not None:
                forward = {
                    "kind": "two_tier",
                    "ranks_per_node": int(sig0[0]),
                    "intra_share": float(sig0[1]),
                    "inter_share": float(sig0[2]),
                    "source_bytes": [op.link_bytes for op in source_ops],
                    "direction": "forward",
                }
            else:
                if any(value != explicit[0] for value in explicit):
                    raise ModelingError("dispatch_peer_traffic_declarations_differ")
                forward = explicit[0]
        else:
            if any(value != explicit[0] for value in explicit):
                all_stat_deepep = all(
                    isinstance(v, dict) and v.get("kind") == "matrix"
                    and dict(op.metadata).get("deepep_mode")
                    and dict(op.metadata).get("routing_basis") == "probability_moments"
                    for v, op in zip(explicit, source_ops)
                )
                if all_stat_deepep:
                    forward = {
                        **explicit[0],
                        "payload_bytes": tuple(
                            tuple(explicit[idx]["payload_bytes"][idx])
                            for idx in range(len(group))
                        ),
                    }
                else:
                    raise ModelingError("dispatch_peer_traffic_declarations_differ")
            else:
                forward = explicit[0]
    else:
        if any(op.family == "alltoallv" for op in source_ops):
            raise ModelingError("alltoallv_requires_explicit_peer_matrix")
        forward = {"kind": "uniform_peers",
                   "source_bytes": [op.link_bytes for op in source_ops],
                   "direction": "forward"}
    plan = PeerTraffic.from_mapping(forward, len(group))
    for index, op in enumerate(source_ops):
        if not math.isclose(plan.row_total(index), op.link_bytes, rel_tol=1e-12, abs_tol=1e-9):
            raise ModelingError("dispatch_peer_traffic_row_total_mismatch")
        key = owner[group[index]], op.op_id
        replacement = replace(op, metadata=tuple({**dict(op.metadata), "peer_traffic": forward}.items()))
        if key in replacements and replacements[key] != replacement:
            raise ModelingError("representative_dispatch_groups_require_equal_traffic")
        replacements[key] = replacement
    return forward, declared_widths


def bind_cohort_traffic(case, graphs):
    graphs = {replica: tuple(ops) for replica, ops in graphs.items()}
    inverse = [(r, op) for r, ops in graphs.items() for op in ops
               if dict(op.metadata).get("reverse_of_collective")]
    if not inverse:
        return graphs
    topology = Topology(
        case.machine, case.runtime.parallel,
        collective_startup_mode=case.runtime.collective_startup_mode)
    declarations = {}
    for replica, ops in graphs.items():
        for op in ops:
            meta = dict(op.metadata)
            if "collective_id" in meta:
                key = replica, int(meta.get("source_stage", op.stage)), meta["collective_id"]
                if key in declarations:
                    raise ModelingError(f"cohort_traffic_duplicate_collective_identity:{key}")
                declarations[key] = op
    replacements = {}
    owner_by_stage = {}
    group_plan_cache = {}
    for replica, reverse in inverse:
        meta = dict(reverse.metadata)
        stage = int(meta.get("source_stage", reverse.stage))
        axis = meta.get("group_axis", "ep")
        source_id = meta["reverse_of_collective"]
        part_ids = tuple(meta.get("reverse_of_collective_parts") or (source_id,))
        col_fraction = float(meta.get("reverse_column_fraction", 1.0))
        owner = owner_by_stage.get(stage)
        if owner is None:
            owner = {rank: r for r in graphs for rank in topology.ranks(r, stage)}
            owner_by_stage[stage] = owner
        own_ranks = set(topology.ranks(replica, stage))
        descriptors, totals = [], []
        for group in topology.groups(axis, replica, stage, metadata=meta):
            cache_key = (stage, axis, part_ids, col_fraction, group, _peer_row_widths(meta))
            cached = group_plan_cache.get(cache_key)
            if cached is not None:
                backward, return_plan = cached
                descriptors.append(backward)
                totals.extend(return_plan.row_total(i) for i, rank in enumerate(group) if rank in own_ranks)
                continue
            resolved_parts = [
                _resolve_forward_group(
                    part_id, group, stage, axis, owner, declarations, replacements,
                )
                for part_id in part_ids
            ]
            forward_parts = [item[0] for item in resolved_parts]
            part_widths = [item[1] for item in resolved_parts]
            declared_widths = next((value for value in part_widths if value is not None), None)
            if declared_widths is not None and any(value != declared_widths for value in part_widths):
                raise ModelingError("dispatch_peer_traffic_row_widths_differ")
            forward = _sum_peer_descriptors(forward_parts)
            reverse_widths = _peer_row_widths(meta)
            if declared_widths is None and reverse_widths is not None:
                raise ModelingError("reverse_peer_row_width_requires_dispatch_rows")
            if (declared_widths is not None and reverse_widths is not None
                    and reverse_widths != declared_widths):
                raise ModelingError("dispatch_and_reverse_peer_row_widths_differ")
            routed_forward = (forward if declared_widths is None else
                              _peer_rows_at_reverse_width(forward, declared_widths))
            if col_fraction != 1.0:
                routed_forward = _scale_peer_descriptor(routed_forward, col_fraction)
            backward = {**routed_forward, "direction": (
                "transpose" if routed_forward.get("direction", "forward") == "forward" else "forward")}
            return_plan = PeerTraffic.from_mapping(backward, len(group))
            group_plan_cache[cache_key] = (backward, return_plan)
            descriptors.append(backward)
            totals.extend(return_plan.row_total(i) for i, rank in enumerate(group) if rank in own_ranks)
        if any(item != descriptors[0] for item in descriptors):
            raise ModelingError("representative_combine_groups_require_equal_traffic")
        if any(not math.isclose(value, totals[0], rel_tol=1e-12, abs_tol=1e-9) for value in totals):
            raise ModelingError("representative_tp_sources_require_equal_return_rows")
        if meta.get("peer_traffic") is not None and (
                meta["peer_traffic"] != descriptors[0]
                or not math.isclose(reverse.link_bytes, totals[0], rel_tol=1e-12, abs_tol=1e-9)):
            raise ModelingError("bound_combine_traffic_disagrees_with_dispatch")
        replacements[replica, reverse.op_id] = replace(
            reverse, link_bytes=totals[0],
            metadata=tuple({**meta, "peer_traffic": descriptors[0]}.items()))
    return {r: tuple(replacements.get((r, op.op_id), op) for op in ops)
            for r, ops in graphs.items()}


def synchronize_moe_allgather_cohort(
    case, phase: str, logical_views: Mapping[int, tuple], *, pad_idle: bool,
    default_context: int = 0, prefix: str = "analysis",
) -> tuple[dict[int, tuple], int | None]:
    """Synchronize DP replica extents for captured idle lanes and MoE collectives."""

    from ..graph import GraphPolicy

    gp = GraphPolicy()
    participants = tuple(logical_views.keys())
    active_rows = {
        r: sum(v.q_len + v.draft_proposal_tokens for v in logical_views[r])
        for r in participants
    }
    cohort_bucket = 0
    if pad_idle:
        for r in participants:
            if logical_views[r]:
                b_sel, _ = gp.select(logical_views[r], case.runtime)
                cohort_bucket = max(cohort_bucket, int(b_sel or active_rows[r]))
    non_sp_allgather = False
    requires_nonzero_local = False
    if (len(participants) > 1
            and case.model.num_experts > 0
            and case.runtime.parallel.ep > 1
            and any(active_rows.values())):
        from mindie_agent.sim.prediction.operators.mc2.mc2_graph import (
            select_common as select_moe_comm,
        )
        moe_features = FeatureConfig.from_runtime(
            case.runtime, case.model, machine=case.machine)
        sel = select_moe_comm(
            case.runtime, moe_features,
            tokens=max(active_rows.values(), default=0),
            top_k=case.model.top_k, experts=case.model.num_experts,
            ep=case.runtime.parallel.ep,
        )
        sel_kind = str(sel.get("kind") or "") if isinstance(sel, Mapping) else ""
        rmeta = dict(case.runtime.metadata)
        if "sequence_parallel" not in case.runtime.kernels:
            non_sp_allgather = bool(
                sel_kind == "allgather_comm"
                or str(rmeta.get("moe_comm_mode") or "").strip().lower() == "allgather"
            )
        requires_nonzero_local = bool(
            (sel_kind == "arch22_v2_caller" and not sel.get("global_bs"))
            or (isinstance(sel, Mapping) and sel.get("requires_nonzero_local_tokens"))
            or bool(rmeta.get("eager_dp_dummy_run"))
        )
    max_dp_rows = (
        max(cohort_bucket, max(active_rows.values(), default=0))
        if pad_idle else max(active_rows.values(), default=0)
    )
    eager_dp_dummy = (
        not pad_idle and not non_sp_allgather
        and phase == "decode"
        and any(active_rows.values())
        and bool(case.runtime.parallel.ep_spans_dp)
        and requires_nonzero_local
    )
    views: dict[int, tuple] = {}
    for r in participants:
        cur = logical_views[r]
        cur_rows = active_rows[r]
        if not cur and pad_idle:
            probe = RequestView(
                f"{prefix}{r}:bucket_probe", 0, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False)
            b0, _ = gp.select((probe,), case.runtime)
            phys = int(cohort_bucket or b0 or 0)
            views[r] = ((RequestView(
                f"{prefix}{r}:padding", phys, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False),)
                if phys else ())
        elif non_sp_allgather and cur_rows < max_dp_rows:
            pad_q = max_dp_rows - cur_rows
            views[r] = (*cur, RequestView(
                f"{prefix}{r}:dp_allgather_pad", pad_q, default_context, False,
                phase, padding=True, draft_verify=False, draft_prepare=False))
        elif not cur and eager_dp_dummy:
            views[r] = (RequestView(
                f"{prefix}{r}:dummy_run", 1, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False),)
        else:
            views[r] = cur
    padded_total = (
        len(participants) * max_dp_rows
        if (non_sp_allgather and max_dp_rows > 0) else None
    )
    return views, padded_total
