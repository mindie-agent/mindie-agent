# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical shared/private cache ownership ranges and batch footprints.

[Role]
  Turn declared prefix identities into physical cache ranges.  A shared prefix
  owner is reserved once per DP replica; each request owns only its private
  suffix/COW tail, recurrent state and draft cache.  The same ranges feed
  capacity admission and read-traffic planning.

[Invariants]
  * Token ranges are intersected with actual ownership; a partially filled
    prefix block that receives private tokens is a private COW tail.
  * Sliding-window prefixes retain only live window rows; compressed groups
    share only complete groups entirely inside the immutable prefix.
  * Different prefix keys never pool; private mode ignores the key and charges
    each request exactly as before.  B=1/P=0/private reproduce old totals.
  * State and draft state stay per request; target-shared draft components use
    the inherited draft plans, not ``draft.layers * dense_row * tokens``.

[Timeouts & Locks]
  Bounded by requests x layers; no I/O or locks.

[Side-Effect Policy]
  Pure immutable records.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.cache_pages import CachePageGroup
from mindie_agent.sim.catalog.cache_pools import HybridPoolReceipt, PoolAllocatorContract
from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, JsonNull, wire_integer, wire_mapping
from mindie_agent.sim.catalog.config import _float, _int, _required_int, config_sequence, entry_value
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.catalog.cache_components import (
    layer_cache_components,
    layer_stage_map,
    producer_kv_head_range,
    recurrent_checkpoint_bytes,
)
from mindie_agent.sim.catalog.cache_sizes import _ceil_div
from mindie_agent.sim.catalog.context_parallel import (
    cp_interleave,
    layer_dcp_degree,
    layer_dcp_factors,
)
from mindie_agent.sim.ir.workload_distribution import CacheOwnershipSpec, RecurrentStateSnapshot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

from .cache_draft import (
    _active_draft_kind as _active_draft_kind,
)
from .cache_draft import (
    _draft_c8_mla_override as _draft_c8_mla_override,
)
from .cache_draft import (
    _draft_cache_model as _draft_cache_model,
)
from .cache_draft import (
    _draft_cache_parallel as _draft_cache_parallel,
)
from .cache_draft import (
    _effective_draft_sequence_tokens as _effective_draft_sequence_tokens,
)
from .cache_draft import (
    _resolve_runtime_arch_family as _resolve_runtime_arch_family,
)
from .cache_draft import (
    draft_cache_components as draft_cache_components,
)

ZERO = 0
ONE = 1
ZERO_FLOAT = 0.0
DEFAULT_INTERLEAVE = 128
FIRST = 0
SECOND = 1
SHARING_SHARED = "shared"
SHARING_PRIVATE = "private"
STATE_COMPONENTS = frozenset({
    "recurrent_state", "conv_state", "replay_records", "state_transient",
    "compressor_state", "index_compressor_state", "index_pool_tail",
    "ple_conv_state",
})


def derive_cache_ownership_spec(
    model: ModelSpec, parallel: ParallelSpec, *, layer_index: Slot[int] = EMPTY_SLOT,
    rank: int = 0, pool_id: Literal["colocated", "pd_prefill", "pd_decode", "dram_pool", "ssd_pool"] = "colocated",
    instance_id: int = 0, page_size_tokens: int = DEFAULT_INTERLEAVE,
    capacity_pages_per_rank: int, max_recurrent_snapshots_per_rank: int = 0,
    recurrent_snapshots: Sequence[RecurrentStateSnapshot] = (), runtime: Slot[Software] = EMPTY_SLOT,
) -> CacheOwnershipSpec:
    """Describe the producer group for this rank's K/V heads and token shards."""
    if (not 0 <= rank < parallel.world_size or page_size_tokens < 1
            or min(capacity_pages_per_rank, max_recurrent_snapshots_per_rank, instance_id) < 0):
        raise ModelingError("cache_ownership_invalid_geometry")
    stage_width = parallel.tp * parallel.pcp
    replica_width = stage_width * parallel.pp
    dp_replica, replica_rank = divmod(rank, replica_width)
    stage = replica_rank // stage_width
    stages = layer_stage_map(
        model, parallel, runtime.value.pp_layer_partition.value_or(()) if runtime.present else (),
    )
    plans = tuple(model.layer_plans)
    stage_plans = tuple(plan for plan, owner in zip(plans, stages, strict=True) if owner == stage)
    if not layer_index.present:
        producer = next((plan for plan in stage_plans
                         if plan.attention in {"gqa", "mla", "projection_only"}
                         and plan.cache_kind != "none"
                         and not 0 <= plan.kv_owner_layer_id < plan.index), None)
    else:
        plan = plans[layer_index.value]
        owner_index = plan.kv_owner_layer_id
        producer = plans[owner_index] if 0 <= owner_index < plan.index else plan
        if producer.attention not in {"gqa", "mla", "projection_only"} or producer.cache_kind == "none":
            producer = None
    producer_ranks: tuple[int, ...]
    axis: MeshAxisName
    if producer is None:
        head_range, producer_ranks, axis = (0, 0), (), "replicated"
    else:
        producer_stage = stages[producer.index]
        head_range = producer_kv_head_range(producer, parallel, rank % parallel.tp)
        pcp_width, tp_width, dp_width = layer_dcp_factors(producer, parallel)
        replica_start = (dp_replica // dp_width) * dp_width
        producer_ranks = tuple(
            replica * replica_width + producer_stage * stage_width + lane
            for replica in range(replica_start, replica_start + dp_width)
            for lane in range(stage_width)
            if producer_kv_head_range(producer, parallel, lane % parallel.tp) == head_range
        )
        axis = "dcp" if dp_width * pcp_width * tp_width > 1 else "replicated"
        if axis == "replicated" and pool_id == "pd_prefill" and parallel.pcp > 1:
            axis = "pcp"
    snapshot_cap = max_recurrent_snapshots_per_rank
    snapshot_bytes = recurrent_checkpoint_bytes(model, stage_plans, parallel)
    if recurrent_snapshots:
        view_bytes: dict[str, int] = {}
        for snapshot in recurrent_snapshots:
            backing = snapshot.backing_alloc_id or snapshot.snapshot_key
            size = snapshot.conv_ring_bytes + snapshot.ssm_state_bytes
            view_bytes[backing] = max(view_bytes.get(backing, 0), size)
        snapshot_bytes = max(snapshot_bytes, max(view_bytes.values()))
    return CacheOwnershipSpec(
        pool_id, instance_id, dp_replica, producer_ranks, head_range, axis,
        capacity_pages_per_rank, page_size_tokens, snapshot_cap, snapshot_cap * snapshot_bytes,
    )
WINDOW_BOUND_COMPONENTS = frozenset({"window", "gqa_kv", "mla_kv"})
@dataclass(frozen=True)
class CacheRange:
    """One physical cache interval with explicit sharing ownership and page IDs."""

    layer: int
    component: str
    representation: str
    start_token: int
    end_token: int
    prefix_key: str
    generation: int
    sharing: str
    rank: Slot[int]
    allocated_bytes: float
    valid_bytes: float
    owner_key: str = ""
    page_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class BatchCacheFootprint:
    """Per-stage physical footprint for one DP replica's request batch."""

    shared_once_bytes: tuple[float, ...]
    private_per_request_bytes: tuple[float, ...]
    state_bytes: tuple[float, ...]
    draft_bytes: tuple[float, ...]
    boundary_padding_bytes: tuple[float, ...]
    total_bytes: tuple[float, ...]
    requests: int = ZERO
    stages: int = ZERO

    def _sum(self, values: tuple[float, ...]) -> float:
        return float(math.fsum(values))

    @property
    def shared_once_total(self) -> float:
        return self._sum(self.shared_once_bytes)

    @property
    def private_total(self) -> float:
        return self._sum(self.private_per_request_bytes)

    @property
    def state_total(self) -> float:
        return self._sum(self.state_bytes)

    @property
    def draft_total(self) -> float:
        return self._sum(self.draft_bytes)

    @property
    def total(self) -> float:
        return self._sum(self.total_bytes)

    def to_dict(self) -> JsonObject:
        return {
            "shared_once_bytes": list(self.shared_once_bytes),
            "private_per_request_bytes": list(self.private_per_request_bytes),
            "state_bytes": list(self.state_bytes),
            "draft_bytes": list(self.draft_bytes),
            "boundary_padding_bytes": list(self.boundary_padding_bytes),
            "total_bytes": list(self.total_bytes),
            "requests": int(self.requests),
            "stages": int(self.stages),
        }


def _layer_stages(model: ModelSpec, parallel: ParallelSpec, runtime: Slot[Software] = EMPTY_SLOT) -> dict[int, int]:
    stage_map = layer_stage_map(
        model, parallel, runtime.value.pp_layer_partition.value_or(()) if runtime.present else (),
    )
    return {int(plan.index): stage_map[int(plan.index)]
            for plan in model.layer_plans
            if 0 <= int(plan.index) < len(stage_map)}


def _block_tokens(tokens: int, interleave: int) -> int:
    if interleave <= ONE:
        return int(tokens)
    return (int(tokens) // int(interleave)) * int(interleave)


def _component_prefix_tokens(plan: LayerPlan, tokens: int) -> int:
    ratio = max(ZERO, int(plan.compress_ratio or ZERO))
    if ratio > ONE:
        return (int(tokens) // ratio) * ratio
    return int(tokens)


def _page_id_span(start_token: int, end_token: int, page_tokens: int) -> tuple[int, ...]:
    lo = max(0, int(start_token))
    hi = max(lo, int(end_token))
    if hi <= lo:
        return ()
    stride = max(1, int(page_tokens))
    first_page = lo // stride
    last_page = _ceil_div(hi, stride)
    return tuple(range(first_page, last_page))


def _rank_owned_subintervals(
    layer: LayerPlan,
    parallel: ParallelSpec,
    start: int,
    end: int,
    *,
    interleave: int,
    rank: int,
    owner_spans: Slot[Sequence[tuple[int, int]]],
) -> tuple[tuple[int, int], ...]:
    """Exact disjoint half-open token intervals owned by ``rank`` inside ``[start, end)``."""
    lo_bound, hi_bound = max(0, int(start)), max(0, int(end))
    if hi_bound <= lo_bound:
        return ()
    if owner_spans.present:
        spans = tuple((int(lo), int(hi)) for lo, hi in owner_spans.value)
        r_idx = int(rank)
        if not 0 <= r_idx < len(spans):
            raise ModelingError(f"cache_owner_rank_out_of_range:{rank}")
        out: list[tuple[int, int]] = []
        lo, hi = spans[r_idx]
        a, b = max(lo_bound, lo), min(hi_bound, hi)
        if b > a:
            out.append((a, b))
        if r_idx == len(spans) - 1:
            max_hi = max((span_hi for _, span_hi in spans), default=0)
            tail_a = max(lo_bound, max_hi)
            if hi_bound > tail_a:
                out.append((tail_a, hi_bound))
        return tuple(out)
    cp = layer_dcp_degree(layer, parallel)
    if cp <= 1:
        return ((lo_bound, hi_bound),)
    pcp_f, tp_g, dp_w = layer_dcp_factors(layer, parallel)
    tp_dim = max(1, int(parallel.tp))
    pcp_dim = max(1, int(parallel.pcp))
    pp_dim = max(1, int(parallel.pp))
    dp_dim = max(1, int(parallel.dp))
    r_int = int(rank)
    tp_i = r_int % tp_dim
    pcp_i = (r_int // tp_dim) % pcp_dim
    dp_i = (r_int // (tp_dim * pcp_dim * pp_dim)) % dp_dim
    if dp_w > 1:
        cp_rank = ((dp_i % dp_w) * (pcp_f * tp_g) + (pcp_i % pcp_f) * tp_g + (tp_i % tp_g)) % cp
    else:
        cp_rank = ((tp_i % tp_g) * pcp_f + (pcp_i % pcp_f)) % cp
    stride = max(1, int(interleave))
    first_chunk = lo_bound // stride
    chunk = first_chunk + ((cp_rank - (first_chunk % cp)) % cp)
    out = []
    while chunk * stride < hi_bound:
        a = max(lo_bound, chunk * stride)
        b = min(hi_bound, (chunk + 1) * stride)
        if b > a:
            out.append((a, b))
        chunk += cp
    return tuple(out)


def _rank_owned_interval(
    layer: LayerPlan,
    parallel: ParallelSpec,
    start: int,
    end: int,
    *,
    interleave: int,
    rank: int,
    owner_spans: Slot[Sequence[tuple[int, int]]],
) -> int:
    """Exact token count owned by ``rank`` in half-open interval ``[start, end)``."""
    return sum(
        b - a
        for a, b in _rank_owned_subintervals(
            layer, parallel, start, end,
            interleave=interleave, rank=rank, owner_spans=owner_spans,
        )
    )


def cache_component_ranges(
    model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec, *, sequence_tokens: int,
    prefix_tokens: int, interleave: int, rank: Slot[int],
    capacity_padded: bool, owner_spans: Slot[Sequence[tuple[int, int]]] = EMPTY_SLOT, runtime: Slot[Software] = EMPTY_SLOT,
    query_tokens: Slot[int] = EMPTY_SLOT, block_size: Slot[int] = EMPTY_SLOT,
    generation: int = 0, phase: str = "decode",
) -> tuple[CacheRange, ...]:
    """Physical shared-prefix and private-suffix ranges for one layer.

    Always computes ``valid_bytes`` from ``capacity_padded=False`` and
    ``allocated_bytes`` from ``capacity_padded=True`` (when requested), and
    preserves explicit ``phase`` through every ``layer_cache_components`` call.
    """
    length = max(0, int(sequence_tokens))
    page_tokens = max(
        1,
        block_size.value_or(runtime.value.kv_block_size if runtime.present else interleave),
    )
    prefix = max(0, min(int(prefix_tokens), length))
    prefix = _component_prefix_tokens(layer, prefix)
    prefix = _block_tokens(prefix, page_tokens)
    unpadded = layer_cache_components(
        model, layer, parallel, length, capacity_padded=False,
        interleave=interleave, block_size=Slot.of(page_tokens), rank=rank,
        owner_spans=owner_spans, runtime=runtime,
        query_tokens=query_tokens,
        phase=phase,
    )
    if prefix <= 0:
        prefix_values = {name: 0.0 for name in unpadded}
    else:
        prefix_values = layer_cache_components(
            model, layer, parallel, prefix, capacity_padded=False,
            interleave=interleave, block_size=Slot.of(page_tokens), rank=rank,
            owner_spans=owner_spans, runtime=runtime,
            query_tokens=query_tokens,
            phase=phase,
        )
    if capacity_padded:
        allocated = layer_cache_components(
            model, layer, parallel, length, capacity_padded=True,
            interleave=interleave, block_size=Slot.of(page_tokens), rank=rank,
            owner_spans=owner_spans, runtime=runtime,
            query_tokens=query_tokens,
            phase=phase,
        )
    else:
        allocated = unpadded
    win = max(0, int(layer.window or 0))
    gen = int(generation)
    rank_label = str(rank.value) if rank.present else "None"
    ranges: list[CacheRange] = []
    for name, value in unpadded.items():
        valid = float(value)
        allocated_value = float(allocated.get(name, valid))
        if name in STATE_COMPONENTS or valid <= 0.0:
            component = str(name)
            ranges.append(CacheRange(
                int(layer.index), component, str(component), 0, length,
                "", gen, SHARING_PRIVATE, rank, allocated_value, valid,
                f"layer{layer.index}:{component}:private:{rank_label}", (),
            ))
            continue
        if win > 0 and str(name) in WINDOW_BOUND_COMPONENTS:
            win_start = max(0, length - win)
            sh_start = win_start
            sh_end = max(win_start, min(prefix, length))
            if sh_end <= sh_start:
                shared = 0.0
            elif rank.present:
                owned_live = _rank_owned_interval(
                    layer, parallel, win_start, length,
                    interleave=interleave, rank=rank.value, owner_spans=owner_spans,
                )
                owned_shared = _rank_owned_interval(
                    layer, parallel, sh_start, sh_end,
                    interleave=interleave, rank=rank.value, owner_spans=owner_spans,
                )
                shared = (
                    valid * (float(owned_shared) / float(owned_live))
                    if owned_live > 0 and owned_shared > 0 else 0.0
                )
            else:
                live_len = max(0, length - win_start)
                live_shared = max(0, sh_end - win_start)
                shared = (
                    valid * (float(live_shared) / float(live_len))
                    if live_len > 0 and live_shared > 0 else 0.0
                )
        else:
            shared = min(valid, float(prefix_values.get(name, 0.0)))
            sh_start = 0
            sh_end = prefix
        private = max(0.0, valid - shared)
        if shared > 0.0:
            if rank.present:
                sub_spans = _rank_owned_subintervals(
                    layer, parallel, sh_start, sh_end,
                    interleave=interleave, rank=rank.value, owner_spans=owner_spans,
                )
                total_sub = sum(b - a for a, b in sub_spans)
                if sub_spans and total_sub > 0:
                    for sub_a, sub_b in sub_spans:
                        sub_bytes = shared * (float(sub_b - sub_a) / float(total_sub))
                        ranges.append(CacheRange(
                            int(layer.index), str(name), str(name), sub_a, sub_b,
                            "", gen, SHARING_SHARED, rank, sub_bytes, sub_bytes,
                            f"layer{layer.index}:{name}:{sub_a}:{sub_b}:shared",
                            _page_id_span(sub_a, sub_b, page_tokens),
                        ))
                else:
                    ranges.append(CacheRange(
                        int(layer.index), str(name), str(name), sh_start, sh_end,
                        "", gen, SHARING_SHARED, rank, shared, shared,
                        f"layer{layer.index}:{name}:{sh_start}:{sh_end}:shared",
                        _page_id_span(sh_start, sh_end, page_tokens),
                    ))
            else:
                ranges.append(CacheRange(
                    int(layer.index), str(name), str(name), sh_start, sh_end,
                    "", gen, SHARING_SHARED, rank, shared, shared,
                    f"layer{layer.index}:{name}:{sh_start}:{sh_end}:shared",
                    _page_id_span(sh_start, sh_end, page_tokens),
                ))
        ranges.append(CacheRange(
            int(layer.index), str(name), str(name), sh_end, length,
            "", gen, SHARING_PRIVATE, rank, max(0.0, allocated_value - shared),
            private, f"layer{layer.index}:{name}:private:{rank_label}",
            _page_id_span(sh_end, length, page_tokens),
        ))
    return tuple(ranges)


def _prefixed(ranges: Sequence[CacheRange], prefix_key: str,
              generation: int) -> tuple[CacheRange, ...]:
    return tuple(
        CacheRange(
            item.layer, item.component, item.representation, item.start_token,
            item.end_token, prefix_key, generation, item.sharing, item.rank,
            item.allocated_bytes, item.valid_bytes,
            (f"prefix:{prefix_key}:g{generation}:{item.owner_key}"
             if item.sharing == SHARING_SHARED else item.owner_key),
            item.page_ids)
        for item in ranges)


def _group_members(group: Mapping[str, JsonValue]) -> tuple[tuple[int, str], ...]:
    return tuple(
        (_required_int(member, "layer"), str(member["component"]))
        for value in config_sequence(group.get("members", JsonNull.NULL), "cache_page_group_members")
        for member in (wire_mapping(value, "cache_page_group_member"),)
    )


def _group_layers(group: Mapping[str, JsonValue]) -> tuple[int, ...]:
    return tuple(wire_integer(value, "cache_page_group_layer") for value in config_sequence(
        group.get("layers", JsonNull.NULL), "cache_page_group_layers",
    ))


def _resolve_group_stage(
    group: Mapping[str, JsonValue],
    layer_stages: Mapping[int, int],
    stages: int,
) -> int:
    layers = _group_layers(group)
    if layers and layers[0] in layer_stages:
        return layer_stages[layers[0]]
    members = _group_members(group)
    if members and members[0][0] in layer_stages:
        return layer_stages[members[0][0]]
    return max(0, stages - 1)


def _paired_group_covered_members(
    groups: Sequence[Mapping[str, JsonValue]],
) -> tuple[set[int], set[tuple[int, str]]]:
    full_layers: set[int] = set()
    member_pairs: set[tuple[int, str]] = set()
    for group in groups:
        if group.get("auxiliary") is True:
            continue
        members = _group_members(group)
        if members:
            member_pairs.update(members)
        else:
            full_layers.update(_group_layers(group))
    return full_layers, member_pairs


def _paired_sfa_batch_footprint(
    case: Case,
    *,
    requests: Sequence[RequestView],
    phase: str,
    padded: bool,
    layer_stages: Mapping[int, int],
    stages: int,
    shared_mode: bool,
) -> BatchCacheFootprint:
    from mindie_agent.sim.catalog.paired_sfa import page_groups
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    model, runtime = case.model, case.runtime
    parallel = runtime.parallel
    query_tokens = max(
        (max(1, int(v.q_len or 1)) for v in requests),
        default=1,
    )
    groups = page_groups(case, layer_stages, query_tokens, phase=phase)
    covered_layers, covered_members = _paired_group_covered_members(groups)
    shared_once = [0.0] * stages
    private = [0.0] * stages
    state = [0.0] * stages
    draft = [0.0] * stages
    boundary = [0.0] * stages
    shared_page_sets: dict[tuple[str, int, int], set[int]] = {}
    interleave = cp_interleave(Slot.of(runtime))
    block_size = max(1, (runtime.kv_block_size or DEFAULT_INTERLEAVE))
    active_draft = _active_draft_kind(model, Slot.of(runtime))

    for view in requests:
        length = max(0, int(view.kv_len or 0))
        q_tok = max(1, int(view.q_len or 1))
        declared = max(0, min(int(view.prefix_tokens or 0), length))
        generation = view.prefix_identity.generation
        key = (
            canonical_prefix_cache_key("shared", view.prefix_cache_key)
            if shared_mode else f"private:{view.request_id}"
        )
        for group_idx, group in enumerate(groups):
            stage = _resolve_group_stage(group, layer_stages, stages)
            tpp = max(1, _required_int(group, "tokens_per_page"))
            page_bytes = (
                _float(group, "bytes_per_group_page")
                + _float(group, "metadata_bytes_per_page")
            )
            is_aux = bool(group.get("auxiliary", False))
            fixed = _int(group, "fixed_pages")
            rec_pages = _int(group, "recycling_pages")
            if fixed > 0:
                fixed_bytes = float(fixed + rec_pages) * page_bytes
                private[stage] += fixed_bytes
                state[stage] += fixed_bytes
                continue
            cap = _int(group, "resident_tokens")
            base_len = (
                _effective_draft_sequence_tokens(model, active_draft, length, Slot.of(runtime))
                if is_aux else length
            )
            eff_len = min(base_len, cap) if cap > 0 else base_len
            eff_declared = 0 if is_aux else min(declared, eff_len)
            prefix_pages = eff_declared // tpp if (shared_mode and not is_aux) else 0
            history_pages = _ceil_div(eff_len, tpp) if eff_len > 0 else 0
            if prefix_pages > 0:
                page_key = (key, generation, group_idx)
                seen = shared_page_sets.setdefault(page_key, set())
                new_ids = set(range(prefix_pages)) - seen
                if new_ids:
                    shared_once[stage] += float(len(new_ids)) * page_bytes
                    seen.update(new_ids)
            priv_history_pages = max(0, history_pages - prefix_pages)
            if is_aux:
                draft[stage] += float(priv_history_pages) * page_bytes
            else:
                private[stage] += float(priv_history_pages + rec_pages) * page_bytes
                state[stage] += float(rec_pages) * page_bytes

        # Account for separately allocated components excluded from paired pools
        # (for example RecoverSSM replay_records / state_transient).
        for plan in model.layer_plans:
            if plan.index in covered_layers:
                continue
            comps = layer_cache_components(
                model, plan, parallel, length, capacity_padded=bool(padded),
                interleave=interleave, block_size=Slot.of(block_size), runtime=Slot.of(runtime),
                query_tokens=Slot.of(q_tok), phase=phase,
            )
            stage = layer_stages[int(plan.index)]
            for comp_name, comp_bytes in comps.items():
                if (int(plan.index), str(comp_name)) in covered_members:
                    continue
                val = float(comp_bytes)
                if val <= 0.0:
                    continue
                private[stage] += val
                if comp_name in STATE_COMPONENTS:
                    state[stage] += val

    totals = tuple(
        shared_once[s] + private[s] + draft[s] + boundary[s] for s in range(stages)
    )
    return BatchCacheFootprint(
        tuple(shared_once), tuple(private), tuple(state),
        tuple(draft), tuple(boundary), totals,
        requests=len(requests), stages=stages,
    )


def _union_elementary_spans(spans: Sequence[tuple[int, int, float]]) -> float:
    """Exact piecewise-constant union integral without inflating non-overlapping tails."""
    if not spans:
        return 0.0
    points = sorted({pt for lo, hi, _ in spans for pt in (lo, hi) if hi > lo})
    if len(points) < 2:
        return 0.0
    total = 0.0
    for idx in range(len(points) - 1):
        a, b = points[idx], points[idx + 1]
        if b <= a:
            continue
        active = [rate for lo, hi, rate in spans if lo <= a and hi >= b]
        if active:
            total += float(b - a) * max(active)
    return total


def _stage_shareable_prefix_range(
    contract: PoolAllocatorContract,
    stage: int,
    *,
    length: int,
    declared_prefix: int,
    eff_block: int,
) -> range:
    """Shareable physical block range on one stage (respects SWA window expiry)."""
    from mindie_agent.sim.catalog.cache_pools import REGIME_ALIASED_WINDOW_COMPRESSED

    if declared_prefix <= 0 or length <= 0 or eff_block <= 0:
        return range(0)
    if (
        contract.pool_regime == REGIME_ALIASED_WINDOW_COMPRESSED
        and stage < len(contract.alias_backing_pitches_by_stage)
        and not contract.alias_backing_pitches_by_stage[stage]
    ):
        win = int(contract.swa_max_window or 0)
        win_start = max(0, length - win) if win > 0 else 0
        shared_hi = min(declared_prefix, length)
        if shared_hi <= win_start:
            return range(0)
        return range(_ceil_div(win_start, eff_block), shared_hi // eff_block)
    max_shareable = min(declared_prefix // eff_block, _ceil_div(length, eff_block))
    return range(max(0, max_shareable))


def _record_hybrid_prefix_blocks(
    req_hybrid: HybridPoolReceipt,
    *,
    stages: int,
    shared_mode: bool,
    length: int,
    declared_prefix: int,
    key: str,
    generation: int,
    private_pool_bytes: list[int],
    shared_block_units: dict[tuple[str, int, int, int], int],
) -> bool:
    """Accumulate order-invariant private & shared-prefix pool block bytes for one request."""
    contract = req_hybrid.contract
    eff_block = contract.normalized_block_size
    any_shared = False
    for st in range(stages):
        unit_b = int(req_hybrid.pool_unit_bytes_by_stage[st])
        blk_range = (
            _stage_shareable_prefix_range(
                contract, st, length=length, declared_prefix=declared_prefix, eff_block=eff_block,
            )
            if (shared_mode and declared_prefix >= eff_block)
            else range(0)
        )
        if blk_range:
            any_shared = True
            for blk_id in blk_range:
                bkey = (key, generation, st, int(blk_id))
                if unit_b > shared_block_units.get(bkey, 0):
                    shared_block_units[bkey] = unit_b
        private_pool_bytes[st] += max(
            0, int(req_hybrid.total_pool_bytes_by_stage[st]) - len(blk_range) * unit_b,
        )
    return any_shared


def _hybrid_batch_footprint(
    case: Case,
    *,
    requests: Sequence[RequestView],
    phase: str,
    layer_stages: Mapping[int, int],
    stages: int,
    shared_mode: bool,
    block_size: int,
    interleave: int,
    draft_kind: str,
) -> BatchCacheFootprint:
    """Physical batch footprint for G3 hybrid block-pool regimes with 0 B Memory parity."""
    from mindie_agent.sim.catalog.cache_pools import evaluate_hybrid_pool_receipt

    model, parallel, runtime = case.model, case.runtime.parallel, case.runtime
    is_prefill = str(phase or "decode").strip().lower() == "prefill"
    shared: dict[tuple[int, str, str, int, int], list[tuple[int, int, float]]] = {}
    shared_subsumed: dict[tuple[int, str, str, int, int], list[tuple[int, int, float]]] = {}
    private = [0.0] * stages
    state = [0.0] * stages
    draft = [0.0] * stages
    boundary = [0.0] * stages
    subsumed_priv = [0.0] * stages
    private_pool_bytes = [0] * stages
    shared_block_units: dict[tuple[str, int, int, int], int] = {}
    has_shared_blocks = False
    per_req_shapes: list[tuple[int, int]] = []
    cp_deg = int(parallel.cp or 1)

    for view in requests:
        length = max(0, int(view.kv_len or 0))
        q_tok = 1 if is_prefill else max(1, int(view.q_len or 1))
        declared_prefix = max(0, min(int(view.prefix_tokens or 0), length))
        req_hybrid = evaluate_hybrid_pool_receipt(
            model, parallel, length, num_requests=1, block_size=Slot.of(block_size),
            runtime=Slot.of(runtime), draft_kind=Slot.of(draft_kind), query_tokens=Slot.of(q_tok), phase=phase,
        )
        contract = req_hybrid.contract
        eff_block = contract.normalized_block_size
        eff_interleave = eff_block if cp_deg <= 1 else interleave
        sub_layers = set(contract.subsumed_layers)
        sub_comps = set(contract.subsumed_components)
        generation = view.prefix_identity.generation
        if shared_mode:
            from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key
            key = canonical_prefix_cache_key("shared", view.prefix_cache_key)
        else:
            key = f"private:{view.request_id}"
        if _record_hybrid_prefix_blocks(
            req_hybrid,
            stages=stages, shared_mode=shared_mode, length=length,
            declared_prefix=declared_prefix, key=key, generation=generation,
            private_pool_bytes=private_pool_bytes, shared_block_units=shared_block_units,
        ):
            has_shared_blocks = True
        per_req_shapes.append((length, q_tok))

        for layer in model.layer_plans:
            ranges = cache_component_ranges(
                model, layer, parallel, sequence_tokens=length,
                prefix_tokens=declared_prefix, interleave=eff_interleave,
                block_size=Slot.of(eff_block), rank=EMPTY_SLOT, capacity_padded=True,
                runtime=Slot.of(runtime), query_tokens=Slot.of(q_tok), generation=generation,
                phase=phase,
            )
            stage = layer_stages[int(layer.index)]
            for item in _prefixed(ranges, key, generation):
                is_sub = int(item.layer) in sub_layers and str(item.component) in sub_comps
                if item.sharing == SHARING_SHARED and item.valid_bytes > 0.0:
                    span_len = max(1, item.end_token - item.start_token)
                    rate = float(item.valid_bytes) / float(span_len)
                    grp_key = (int(item.layer), item.component, key, generation, stage)
                    shared.setdefault(grp_key, []).append((int(item.start_token), int(item.end_token), rate))
                    if is_sub:
                        shared_subsumed.setdefault(grp_key, []).append((int(item.start_token), int(item.end_token), rate))
                    continue
                alloc_val = float(item.allocated_bytes)
                valid_val = float(item.valid_bytes)
                private[stage] += valid_val
                boundary[stage] += max(0.0, alloc_val - valid_val)
                if item.component in STATE_COMPONENTS:
                    state[stage] += valid_val
                if is_sub:
                    subsumed_priv[stage] += alloc_val
        if draft_kind:
            draft_seq = _effective_draft_sequence_tokens(model, draft_kind, length, Slot.of(runtime))
            values = draft_cache_components(
                model, parallel, draft_kind=draft_kind, sequence_tokens=draft_seq,
                runtime=Slot.of(runtime), capacity_padded=True, query_tokens=Slot.of(q_tok), phase=phase,
            )
            d_kv = float(values.get("draft_kv", 0.0))
            d_st = float(values.get("draft_state", 0.0))
            draft[-1] += d_kv
            state[-1] += d_st
            private[-1] += d_st
            if contract.subsumed_draft_kv:
                subsumed_priv[-1] += d_kv

    shared_once = [0.0] * stages
    for (_lyr, _comp, _key, _gen, stage), spans in shared.items():
        shared_once[stage] += _union_elementary_spans(spans)
    shared_sub_once = [0.0] * stages
    for (_lyr, _comp, _key, _gen, stage), spans in shared_subsumed.items():
        shared_sub_once[stage] += _union_elementary_spans(spans)

    uniform_non_shared = (
        bool(per_req_shapes)
        and not has_shared_blocks
        and len(set(per_req_shapes)) == 1
    )
    if uniform_non_shared:
        ln0, qt0 = per_req_shapes[0]
        batch_hybrid = evaluate_hybrid_pool_receipt(
            model, parallel, ln0, num_requests=len(requests), block_size=Slot.of(block_size),
            runtime=Slot.of(runtime), draft_kind=Slot.of(draft_kind), query_tokens=Slot.of(qt0), phase=phase,
        )
        for st in range(stages):
            boundary[st] += float(batch_hybrid.stride_reserve_by_stage[st])
    else:
        shared_pool_bytes = [0] * stages
        for (_k, _g, st, _blk), unit_b in shared_block_units.items():
            shared_pool_bytes[st] += unit_b
        for st in range(stages):
            pool_target = float(private_pool_bytes[st] + shared_pool_bytes[st])
            boundary[st] += max(0.0, pool_target - (shared_sub_once[st] + subsumed_priv[st]))

    total = [
        shared_once[st] + private[st] + draft[st] + boundary[st]
        for st in range(stages)
    ]
    return BatchCacheFootprint(
        tuple(float(value) for value in shared_once),
        tuple(float(value) for value in private),
        tuple(float(value) for value in state),
        tuple(float(value) for value in draft),
        tuple(float(value) for value in boundary),
        tuple(float(value) for value in total),
        requests=len(requests), stages=stages,
    )


def _explicit_group_stage_costs(
    group: CachePageGroup, stage_map: tuple[int, ...],
) -> list[tuple[int, float]]:
    meta = float(group.metadata_bytes_per_page)
    if group.bytes_per_group_page:
        return [(int(stage_map[group.layers[0]]), float(group.bytes_per_group_page) + meta)]
    per_layer = float(group.bytes_per_layer_page) + meta
    return [(int(stage_map[layer]), per_layer) for layer in group.layers]


def _explicit_group_shareable_pages(
    group: CachePageGroup, *, length: int, declared: int, total_pages: int, shared_mode: bool,
) -> range:
    if not shared_mode or group.allocation != "live":
        return range(0)
    tpp = max(1, int(group.tokens_per_page))
    if group.resident_tokens.present and length > group.resident_tokens.value:
        win_start = length - group.resident_tokens.value
        sh_lo = _ceil_div(win_start, tpp)
        sh_hi = min(declared, length) // tpp
        return range(sh_lo, sh_hi) if sh_hi > sh_lo else range(0)
    eff_len = min(length, group.resident_tokens.value_or(length))
    eff_decl = min(declared, eff_len)
    if eff_decl <= 0:
        return range(0)
    shareable_cap = max(0, total_pages - group.recycling_pages)
    return range(min(shareable_cap, eff_decl // tpp))


def _explicit_page_group_batch_footprint(
    case: Case,
    *,
    requests: Sequence[RequestView],
    phase: str,
    padded: bool,
    stages: int,
    shared_mode: bool,
) -> BatchCacheFootprint:
    """Physical batch footprint for explicit ``runtime.memory['cache_page_groups']``."""
    from mindie_agent.sim.catalog.cache_pages import CachePages
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    model, runtime = case.model, case.runtime
    parallel = runtime.parallel
    raw_groups = tuple(wire_mapping(value, "cache_page_group") for value in config_sequence(
        runtime.memory.get("cache_page_groups", JsonNull.NULL), "cache_page_groups",
    ))
    stage_map = layer_stage_map(
        model, parallel, runtime.pp_layer_partition.value_or(()),
    )
    max_q = max((max(1, int(v.q_len or 1)) for v in requests), default=1)
    comp_names = {
        plan.index: set(layer_cache_components(
            model, plan, parallel, runtime.max_model_len,
            capacity_padded=False, runtime=Slot.of(runtime), query_tokens=Slot.of(max_q), phase=phase,
        ))
        for plan in model.layer_plans
    }
    pages_obj = CachePages(raw_groups, comp_names, stage_map)
    shared_once = [0.0] * stages
    private = [0.0] * stages
    state = [0.0] * stages
    draft = [0.0] * stages
    boundary = [0.0] * stages
    seen_shared_pages: dict[tuple[str, int, int], set[int]] = {}
    shared_spans: dict[tuple[int, str, str, int, int], list[tuple[int, int, float]]] = {}
    interleave = cp_interleave(Slot.of(runtime))
    block_size = max(1, (runtime.kv_block_size or DEFAULT_INTERLEAVE))
    is_prefill = str(phase or "decode").strip().lower() == "prefill"
    has_aux = any(group.auxiliary for group in pages_obj.groups)
    active_draft = _active_draft_kind(model, Slot.of(runtime))
    draft_kind = "" if has_aux else active_draft

    for view in requests:
        length = max(0, int(view.kv_len or 0))
        q_tok = 1 if is_prefill else max(1, int(view.q_len or 1))
        declared = max(0, min(int(view.prefix_tokens or 0), length))
        generation = view.prefix_identity.generation
        p_key = (
            canonical_prefix_cache_key("shared", view.prefix_cache_key)
            if shared_mode else f"private:{view.request_id}"
        )
        for group_idx, group in enumerate(pages_obj.groups):
            eff_len = (
                _effective_draft_sequence_tokens(model, active_draft, length, Slot.of(runtime))
                if group.auxiliary else length
            )
            total_pages = group.pages(eff_len, runtime.max_model_len)
            stage_costs = _explicit_group_stage_costs(group, stage_map)
            if group.fixed_pages:
                for st, cost in stage_costs:
                    val = float(total_pages) * cost
                    if group.auxiliary:
                        draft[st] += val
                    else:
                        private[st] += val
                        state[st] += val
                continue
            shareable_ids = (
                range(0) if group.auxiliary
                else _explicit_group_shareable_pages(
                    group, length=eff_len, declared=declared,
                    total_pages=total_pages, shared_mode=shared_mode,
                )
            )
            if shareable_ids:
                seen = seen_shared_pages.setdefault((p_key, generation, group_idx), set())
                new_ids = set(shareable_ids) - seen
                if new_ids:
                    for st, cost in stage_costs:
                        shared_once[st] += float(len(new_ids)) * cost
                    seen.update(new_ids)
            priv_pages = max(0, total_pages - len(shareable_ids))
            for st, cost in stage_costs:
                if group.auxiliary:
                    draft[st] += float(priv_pages) * cost
                else:
                    private[st] += float(priv_pages) * cost
                    if group.recycling_pages > 0:
                        state[st] += float(min(priv_pages, group.recycling_pages)) * cost
        for plan in model.layer_plans:
            layer_cov = pages_obj.covered.get(plan.index, ())
            ranges = cache_component_ranges(
                model, plan, parallel, sequence_tokens=length,
                prefix_tokens=declared if shared_mode else 0,
                interleave=interleave, rank=EMPTY_SLOT, capacity_padded=padded,
                runtime=Slot.of(runtime), query_tokens=Slot.of(q_tok), block_size=Slot.of(block_size),
                generation=generation, phase=phase,
            )
            stage = int(stage_map[plan.index])
            for item in ranges:
                if item.component in layer_cov:
                    continue
                if item.sharing == SHARING_SHARED and item.valid_bytes > 0.0:
                    span_len = max(1, item.end_token - item.start_token)
                    rate = float(item.valid_bytes) / float(span_len)
                    s_key = (stage, item.component, p_key, generation, plan.index)
                    shared_spans.setdefault(s_key, []).append(
                        (int(item.start_token), int(item.end_token), rate)
                    )
                    continue
                private[stage] += float(item.valid_bytes)
                boundary[stage] += max(0.0, float(item.allocated_bytes) - float(item.valid_bytes))
                if item.component in STATE_COMPONENTS:
                    state[stage] += float(item.valid_bytes)
        if draft_kind:
            draft_seq = _effective_draft_sequence_tokens(model, draft_kind, length, Slot.of(runtime))
            values = draft_cache_components(
                model, parallel, draft_kind=draft_kind, sequence_tokens=draft_seq,
                runtime=Slot.of(runtime), capacity_padded=bool(padded), query_tokens=Slot.of(q_tok),
                phase=phase,
            )
            draft[-1] += float(values.get("draft_kv", 0.0))
            d_st = float(values.get("draft_state", 0.0))
            state[-1] += d_st
            private[-1] += d_st

    for (stage, _comp, _p_key, _gen, _layer), spans in shared_spans.items():
        shared_once[stage] += _union_elementary_spans(spans)
    totals = tuple(
        shared_once[s] + private[s] + draft[s] + boundary[s] for s in range(stages)
    )
    return BatchCacheFootprint(
        tuple(float(v) for v in shared_once),
        tuple(float(v) for v in private),
        tuple(float(v) for v in state),
        tuple(float(v) for v in draft),
        tuple(float(v) for v in boundary),
        totals,
        requests=len(requests), stages=stages,
    )


def batch_cache_footprint(
    case: Case, *, requests: Sequence[RequestView], replica: int, phase: str,
    padded: bool,
) -> BatchCacheFootprint:
    """Physical batch footprint for one DP replica and phase."""
    del replica
    model, parallel = case.model, case.runtime.parallel
    stages = max(1, int(parallel.pp))
    runtime = case.runtime
    layer_stages = _layer_stages(model, parallel, Slot.of(runtime))
    shared_mode = runtime.prefix_cache_mode == "shared"
    if entry_value(model.metadata, "cache_allocator").value_or("") == "paired_sfa":
        return _paired_sfa_batch_footprint(
            case, requests=requests, phase=phase, padded=padded,
            layer_stages=layer_stages, stages=stages, shared_mode=shared_mode,
        )
    if padded and runtime.memory.get("cache_page_groups"):
        return _explicit_page_group_batch_footprint(
            case, requests=requests, phase=phase, padded=padded,
            stages=stages, shared_mode=shared_mode,
        )
    block_size = max(1, (runtime.kv_block_size or DEFAULT_INTERLEAVE))
    interleave = cp_interleave(Slot.of(runtime))
    draft_kind = _active_draft_kind(model, Slot.of(runtime))
    if padded and requests:
        from mindie_agent.sim.catalog.cache_pools import (
            REGIME_UNIFORM_INDEPENDENT,
            resolve_pool_allocator_contract,
        )
        eff_draft = draft_kind if str(phase) == "decode" else ""
        contract = resolve_pool_allocator_contract(
            model, parallel, block_size=Slot.of(block_size), runtime=Slot.of(runtime),
            draft_kind=Slot.of(eff_draft), phase=phase,
        )
        if contract.pool_regime != REGIME_UNIFORM_INDEPENDENT:
            return _hybrid_batch_footprint(
                case, requests=requests, phase=phase, layer_stages=layer_stages,
                stages=stages, shared_mode=shared_mode, block_size=block_size,
                interleave=interleave, draft_kind=eff_draft,
            )
    shared: dict[tuple[int, str, str, int, int], list[tuple[int, int, float]]] = {}
    private = [0.0] * stages
    state = [0.0] * stages
    draft = [0.0] * stages
    boundary = [0.0] * stages
    is_prefill = str(phase or "decode").strip().lower() == "prefill"
    for view in requests:
        length = int(view.kv_len or 0)
        q_tok = 1 if is_prefill else max(1, int(view.q_len or 1))
        declared_prefix = max(0, min(int(view.prefix_tokens or 0), length))
        if shared_mode:
            from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key
            key = canonical_prefix_cache_key(
                "shared", view.prefix_cache_key)
        else:
            key = f"private:{view.request_id}"
        generation = view.prefix_identity.generation
        for layer in model.layer_plans:
            ranges = cache_component_ranges(
                model, layer, parallel, sequence_tokens=length,
                prefix_tokens=declared_prefix, interleave=interleave,
                block_size=Slot.of(block_size), rank=EMPTY_SLOT, capacity_padded=bool(padded),
                runtime=Slot.of(runtime), query_tokens=Slot.of(q_tok), generation=generation,
                phase=phase,
            )
            stage = layer_stages[int(layer.index)]
            for item in _prefixed(ranges, key, generation):
                if item.sharing == SHARING_SHARED and item.valid_bytes > 0.0:
                    span_len = max(1, item.end_token - item.start_token)
                    rate = float(item.valid_bytes) / float(span_len)
                    grp_key = (int(item.layer), item.component, key, generation, stage)
                    shared.setdefault(grp_key, []).append(
                        (int(item.start_token), int(item.end_token), rate))
                    continue
                private[stage] += float(item.valid_bytes)
                boundary[stage] += max(
                    0.0, float(item.allocated_bytes) - float(item.valid_bytes))
                if item.component in STATE_COMPONENTS:
                    state[stage] += float(item.valid_bytes)
        if draft_kind and (str(phase) == "decode" or bool(view.draft_prepare)):
            draft_seq = _effective_draft_sequence_tokens(model, draft_kind, length, Slot.of(runtime))
            values = draft_cache_components(
                model, parallel, draft_kind=draft_kind, sequence_tokens=draft_seq,
                runtime=Slot.of(runtime), capacity_padded=bool(padded), query_tokens=Slot.of(q_tok),
                phase=phase)
            draft[-1] += float(values.get("draft_kv", 0.0))
            state[-1] += float(values.get("draft_state", 0.0))
            private[-1] += float(values.get("draft_state", 0.0))
    shared_once = [0.0] * stages
    for (_lyr, _comp, _key, _gen, stage), spans in shared.items():
        shared_once[stage] += _union_elementary_spans(spans)
    total = [
        shared_once[stage] + private[stage] + draft[stage] + boundary[stage]
        for stage in range(stages)
    ]
    return BatchCacheFootprint(
        tuple(float(value) for value in shared_once),
        tuple(float(value) for value in private),
        tuple(float(value) for value in state),
        tuple(float(value) for value in draft),
        tuple(float(value) for value in boundary),
        tuple(float(value) for value in total),
        requests=len(requests), stages=stages)
